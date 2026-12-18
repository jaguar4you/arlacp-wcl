"""Data-plane routing rules.

    ospf        min-hop shortest path (no SDN)
    ra_route    reliability-aware, load-aware weight (proposed)
    drsir       DRL-style link-state routing baseline [Casas-Velasco 2022]
    learned     weights supplied by a trained GNN policy (see drl.gnn_routing)
"""
from __future__ import annotations
import math
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np

from .config import RoutingConfig

D_REF = 2.0   # reference per-hop latency (ms); normalises the latency term


def ra_weight(a: dict, util: float, cfg: RoutingConfig,
              scale: Optional[float] = None) -> float:
    """w_RA(e) = (-log r(e) + alpha*d(e)) * (1 + gamma*mu(e)).

    `scale` optionally rescales the reliability term using a learned or
    per-link multiplier (used by GNN-RA).
    """
    base = -math.log(max(a["r"], 1e-9)) + cfg.alpha * (a["d"] / D_REF)
    if scale is not None:
        base *= scale
    return base * (1.0 + cfg.gamma * util)


def route(H: nx.Graph, s: int, g: int, cfg: RoutingConfig, mode: str,
          util: Dict[Tuple[int, int], float],
          link_scale: Optional[Dict[Tuple[int, int], float]] = None
          ) -> Optional[List[int]]:
    """Return a node path or None if the demand cannot be admitted."""
    if s not in H or g not in H:
        return None

    if mode == "ospf":
        # legacy IP routing has no visibility of the SDN aerial overlay
        gv = H.subgraph([v for v, a in H.nodes(data=True) if a["kind"] != "uav"])
        if s not in gv or g not in gv:
            return None
        try:
            return nx.shortest_path(gv, s, g)
        except nx.NetworkXNoPath:
            return None

    view = H
    if not cfg.use_uav:
        view = H.subgraph([v for v, a in H.nodes(data=True) if a["kind"] != "uav"])
        if s not in view or g not in view:
            return None

    def w(u, v, a):
        key = (u, v) if (u, v) in util else (v, u)
        mu = util.get(key, 0.0)
        sc = None
        if link_scale is not None:
            sc = link_scale.get((u, v), link_scale.get((v, u)))
        if mode == "drsir":
            # DRSIR-style: normalised bandwidth/delay/loss composite
            return (a["d"] / 10.0 + (1 - a["r"]) * 3.0 + mu * 1.5)
        return ra_weight(a, mu, cfg, sc)

    try:
        return nx.shortest_path(view, s, g, weight=w)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def path_reliability(H: nx.Graph, path: Iterable[int]) -> float:
    path = list(path)
    r = 1.0
    for u, v in zip(path, path[1:]):
        r *= H.edges[u, v]["r"]
    return r


def path_latency(H: nx.Graph, path: Iterable[int]) -> float:
    path = list(path)
    return sum(H.edges[u, v]["d"] for u, v in zip(path, path[1:]))


def disjoint_backup(H: nx.Graph, s: int, g: int, primary: List[int]
                    ) -> Optional[List[int]]:
    """Best link-disjoint alternative to `primary` (used for Theorem 4)."""
    banned = set(zip(primary, primary[1:]))
    view = nx.Graph()
    view.add_nodes_from(H.nodes(data=True))
    for u, v, a in H.edges(data=True):
        if (u, v) not in banned and (v, u) not in banned:
            view.add_edge(u, v, **a)
    try:
        return nx.shortest_path(view, s, g,
                                weight=lambda u, v, a: -math.log(max(a["r"], 1e-9)))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
