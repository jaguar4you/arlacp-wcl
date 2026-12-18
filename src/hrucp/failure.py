"""Threat models T1-T3 for H-RUCP v2.

T1  independent   : each link fails independently (legacy model)
T2  spatial       : Poisson impact points, lethal radius -> correlated cuts
T3  targeted      : adversary removes high-centrality nodes (SIGINT-informed)

All models return a boolean edge mask plus the set of destroyed nodes, so the
simulator can distinguish link loss from controller loss (needed by AR-LACP).

The Gaussian-copula option couples ground and aerial failures with correlation
`uav_correlation` (lambda in Theorem 4), which lets the empirical study sweep
the independence assumption rather than assume it.
"""
from __future__ import annotations
from typing import Dict, Set, Tuple

import math
import networkx as nx
import numpy as np
from scipy.stats import norm

from .config import ThreatConfig


def sample_failure(G: nx.Graph, cfg: ThreatConfig,
                   rng: np.random.Generator) -> Tuple[Dict, Set[int]]:
    """Return (edge_alive dict, destroyed_nodes set)."""
    if cfg.mode == "independent":
        return _independent(G, cfg, rng)
    if cfg.mode == "spatial":
        return _spatial(G, cfg, rng)
    if cfg.mode == "targeted":
        return _targeted(G, cfg, rng)
    raise ValueError(f"unknown threat mode: {cfg.mode}")


# --------------------------------------------------------------------------
def _independent(G, cfg, rng):
    alive, dead_nodes = {}, set()
    zg = rng.standard_normal(G.number_of_edges())
    zc = rng.standard_normal(G.number_of_edges())
    lam = float(np.clip(cfg.uav_correlation, -0.99, 0.99))
    for i, (u, v, a) in enumerate(G.edges(data=True)):
        if a["kind"] == "uav":
            # correlated with the ground failure field through a Gaussian copula
            z = lam * zg[i] + math.sqrt(max(1 - lam ** 2, 0.0)) * zc[i]
            p_fail = 1.0 - a["r"]
            alive[(u, v)] = norm.cdf(z) > p_fail
        else:
            # ground link is operational iff it neither fails intrinsically
            # (prob 1-r) nor is destroyed by combat effects (prob `damage`)
            p_alive = a["r"] * (1.0 - cfg.damage)
            alive[(u, v)] = rng.random() < p_alive
    _kill_controllers(G, cfg, rng, dead_nodes)
    return alive, dead_nodes


def _spatial(G, cfg, rng):
    """Poisson strikes: everything within strike_radius_km of an impact dies."""
    pts = np.array([G.nodes[v]["pos"] for v in G.nodes])
    lo, hi = pts.min(0), pts.max(0)
    n_strikes = rng.poisson(cfg.n_strikes) if cfg.n_strikes > 0 else 0
    impacts = rng.uniform(lo, hi, size=(max(n_strikes, 0), 2))

    alive, dead_nodes = {}, set()
    for v, a in G.nodes(data=True):
        if a["kind"] == "uav":
            continue                      # aerial layer survives ground strikes
        p = np.array(a["pos"])
        if len(impacts) and np.min(np.linalg.norm(impacts - p, axis=1)) <= cfg.strike_radius_km:
            dead_nodes.add(v)

    for u, v, a in G.edges(data=True):
        if u in dead_nodes or v in dead_nodes:
            alive[(u, v)] = False
        elif a["kind"] == "uav":
            alive[(u, v)] = rng.random() < a["r"]
        else:
            mid = 0.5 * (np.array(G.nodes[u]["pos"]) + np.array(G.nodes[v]["pos"]))
            near = (len(impacts) and
                    np.min(np.linalg.norm(impacts - mid, axis=1)) <= 1.4 * cfg.strike_radius_km)
            base = a["r"] * (0.35 if near else 1.0)
            alive[(u, v)] = rng.random() < base
    return alive, dead_nodes


def _targeted(G, cfg, rng):
    """Adversary removes the highest-betweenness ground nodes."""
    ground = [v for v, a in G.nodes(data=True) if a["kind"] == "ground"]
    bc = nx.betweenness_centrality(G.subgraph(ground), weight="d",
                                   k=min(len(ground), 64), seed=int(rng.integers(1 << 30)))
    k = int(cfg.targeted_fraction * len(ground))
    dead_nodes = set(sorted(bc, key=bc.get, reverse=True)[:k])

    alive = {}
    for u, v, a in G.edges(data=True):
        if u in dead_nodes or v in dead_nodes:
            alive[(u, v)] = False
        else:
            alive[(u, v)] = rng.random() < a["r"] * (1.0 - 0.5 * cfg.damage)
    return alive, dead_nodes


def _kill_controllers(G, cfg, rng, dead_nodes):
    if cfg.controller_kill_prob <= 0:
        return
    for v, a in G.nodes(data=True):
        if a.get("is_controller") and rng.random() < cfg.controller_kill_prob:
            dead_nodes.add(v)


def _mean_rel(G) -> float:
    vals = [a["r"] for _, _, a in G.edges(data=True) if a["kind"] != "uav"]
    return float(np.mean(vals)) if vals else 0.9


def surviving_graph(G: nx.Graph, alive: Dict, dead_nodes: Set[int]) -> nx.Graph:
    """Materialise the post-damage graph."""
    H = nx.Graph()
    H.add_nodes_from((v, dict(a)) for v, a in G.nodes(data=True) if v not in dead_nodes)
    for (u, v), ok in alive.items():
        if ok and u in H and v in H:
            H.add_edge(u, v, **G.edges[u, v])
    H.graph.update(G.graph)
    return H
