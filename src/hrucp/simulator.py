"""Simulation engine.

The central methodological change relative to the conference version is the
explicit *control-data coupling* of Theorem 5: a demand is carried only if

    (a) an admissible data path exists                      -> probability R
    (b) a forwarding rule is available, either from cache   -> probability q
        or via a live control path to the serving controller-> probability A

so FDR = R * (q + (1-q) * A). This makes placement quality observable in the
data plane, which the placement-only evaluation of the conference version could
not do (all placement baselines produced identical delivery ratios).
"""
from __future__ import annotations
import math
import time
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .config import ExperimentConfig
from .failure import sample_failure, surviving_graph
from .routing import route, path_latency, path_reliability
from .topology import wbeta


# --------------------------------------------------------------------------
def control_metrics(G: nx.Graph, place: Dict[int, int], beta: float
                    ) -> Dict[str, float]:
    """Control latency (ms), availability (max-reliability path product),
    and a relative signalling-overhead proxy."""
    wbeta(G, beta)
    lat, valid, relprod, overhead = [], [], [], 0.0
    PENALTY_MS = 50.0
    for v, a in G.nodes(data=True):
        if a["kind"] != "ground":
            continue
        c = place.get(a["taor"])
        if c is None or c not in G:
            lat.append(PENALTY_MS); valid.append(0.0); relprod.append(0.0)
            continue
        try:
            d = nx.shortest_path(G, v, c, weight="d")
            lat.append(path_latency(G, d))
            p = nx.shortest_path(
                G, v, c, weight=lambda u, x, e: -math.log(max(e["r"], 1e-9)))
            relprod.append(path_reliability(G, p))
            valid.append(1.0)
            overhead += len(p) - 1
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            lat.append(PENALTY_MS); valid.append(0.0); relprod.append(0.0)
    n = max(len(lat), 1)
    return {"ctrl_latency_ms": float(np.mean(lat)),
            # fraction of nodes retaining a valid control path on this snapshot
            # (the "expected percentage of valid control paths" of Hu et al.)
            "ctrl_availability": float(np.mean(valid)),
            "ctrl_path_reliability": float(np.mean(relprod)),
            "ctrl_overhead": overhead / n * 10.0}


# --------------------------------------------------------------------------
def make_demands(G: nx.Graph, n: int, rng: np.random.Generator,
                 rate_mbps: float = 1.2) -> List[Tuple[int, int, float]]:
    """Locality-biased traffic: 65% intra-TAOR, 25% adjacent, 10% global."""
    ground = [v for v, a in G.nodes(data=True) if a["kind"] == "ground"]
    by_taor: Dict[int, List[int]] = {}
    for v in ground:
        by_taor.setdefault(G.nodes[v]["taor"], []).append(v)
    taors = sorted(by_taor)
    out = []
    for _ in range(n):
        s = int(rng.choice(ground))
        ts = G.nodes[s]["taor"]
        u = rng.random()
        if u < 0.65:
            pool = by_taor[ts]
        elif u < 0.90 and len(taors) > 1:
            adj = [t for t in taors if t != ts]
            pool = by_taor[int(rng.choice(adj))]
        else:
            pool = ground
        g = int(rng.choice(pool))
        if g != s:
            out.append((s, g, rate_mbps))
    return out


# --------------------------------------------------------------------------
def run_snapshot(G: nx.Graph, place: Dict[int, int], cfg: ExperimentConfig,
                 mode: str, rng: np.random.Generator,
                 link_scale: Optional[Dict] = None,
                 distributed: bool = False,
                 damaged: Optional[nx.Graph] = None) -> Dict[str, float]:
    """Evaluate one damage snapshot end to end.

    `distributed=True` marks a protocol with NO logically centralised control
    plane (OSPF/BGP): forwarding state is computed hop-by-hop, so there is no
    controller to place, no controller to destroy, and no controller round trip
    gating flow establishment. Its control-plane metrics are reported as NaN
    rather than as numbers computed from a fictitious controller.

    This distinction is not cosmetic. Assigning OSPF an arbitrary placeholder
    controller makes it an unintended beneficiary of the targeted-attack threat
    model (T3), which removes high-centrality nodes: every optimised placement
    selects a central node and is therefore targeted, while an arbitrary
    placeholder sits in the periphery and survives. That produced the
    nonsensical result of a protocol with no control plane attaining the
    highest control availability.
    """
    if distributed:
        for v in G.nodes:
            G.nodes[v]["is_controller"] = False
    else:
        for v in G.nodes:
            G.nodes[v]["is_controller"] = v in set(place.values())
    if damaged is not None:
        # Evaluate on a caller-supplied snapshot. The attrition timeline relocates
        # the controller in response to one damage realisation, so the data plane
        # must be scored on that same realisation; drawing a fresh one re-rolls the
        # controller kill and silently pardons a static placement, making the
        # control-plane and data-plane columns mutually inconsistent.
        H = damaged
    else:
        alive, dead = sample_failure(G, cfg.threat, rng)
        H = surviving_graph(G, alive, dead)

    # ---- control plane on the damaged graph -----------------------------
    if distributed:
        cm = {"ctrl_latency_ms": float("nan"),
              "ctrl_availability": float("nan"),
              "ctrl_path_reliability": float("nan"),
              "ctrl_overhead": float("nan")}
        A = 1.0          # no controller round trip is required
    else:
        cm = control_metrics(H, place, cfg.placement.beta)
        A = cm["ctrl_availability"]
    q = cfg.routing.cache_hit_rate

    # ---- data plane ------------------------------------------------------
    demands = make_demands(G, cfg.demands, rng)
    util: Dict[Tuple[int, int], float] = {}
    residual = {(u, v): a["cap"] for u, v, a in H.edges(data=True)}

    carried = feasible = 0
    rels, lats, thr = [], [], 0.0

    for s, g, rate in demands:
        p = route(H, s, g, cfg.routing, mode, util, link_scale)
        if p is None:
            continue
        feasible += 1

        # capacity admission
        ok = True
        for u, v in zip(p, p[1:]):
            key = (u, v) if (u, v) in residual else (v, u)
            if residual.get(key, 0.0) < rate:
                ok = False
                break
        if not ok:
            continue

        # Theorem 5: rule availability gates the flow
        rule_available = (rng.random() < q) or (rng.random() < A)
        if not rule_available:
            continue

        for u, v in zip(p, p[1:]):
            key = (u, v) if (u, v) in residual else (v, u)
            residual[key] -= rate
            cap = H.edges[u, v]["cap"]
            util[key] = 1.0 - residual[key] / cap

        carried += 1
        thr += rate
        rels.append(path_reliability(H, p))
        lats.append(path_latency(H, p))

    n_dem = max(len(demands), 1)
    out = dict(cm)
    out.update({
        "delivery_pct": 100.0 * carried / n_dem,
        "reachability_pct": 100.0 * feasible / n_dem,
        "path_reliability": float(np.mean(rels)) if rels else 0.0,
        "e2e_latency_ms": float(np.mean(lats)) if lats else 0.0,
        "throughput_mbps": thr,
        "utilisation_pct": 100.0 * float(np.mean(list(util.values()))) if util else 0.0,
    })
    return out


def run_seed(cfg: ExperimentConfig, seed: int, methods: Dict[str, Dict]
             ) -> List[Dict]:
    """Run every method on one topology seed, aggregating over snapshots."""
    from .topology import build_taor_rgg
    from .placement import REGISTRY

    rng = np.random.default_rng(seed)
    G = build_taor_rgg(cfg.topo, rng)

    rows = []
    for name, spec in methods.items():
        t0 = time.perf_counter()
        pl_key = spec.get("placement")
        dist = spec.get("distributed", False)
        # a distributed protocol has no controllers at all -- an empty dict,
        # not a placeholder node
        place = ({} if dist else
                 REGISTRY[pl_key](G, cfg.placement, np.random.default_rng(seed + 7)))
        runtime = time.perf_counter() - t0

        rcfg = cfg.routing.__class__(**{**cfg.routing.__dict__,
                                        "use_uav": spec.get("uav", False)})
        sub = ExperimentConfig(**{**cfg.__dict__, "routing": rcfg})

        accum = []
        for k in range(cfg.snapshots):
            accum.append(run_snapshot(G, place, sub, spec["routing"],
                                      np.random.default_rng(seed * 1000 + k),
                                      distributed=dist))
        agg = {k: float(np.nanmean([a[k] for a in accum])) if not all(
                   np.isnan([a[k] for a in accum])) else float("nan")
               for k in accum[0]}
        agg.update({"method": name, "seed": seed, "placement_runtime_s": runtime})
        rows.append(agg)
    return rows


# --------------------------------------------------------------------------
METHODS = {
    # OSPF/BGP is a distributed protocol: no controller, hence no control-plane
    # metrics and no controller round trip gating flow setup (see run_snapshot).
    "OSPF/BGP":     {"placement": None,        "routing": "ospf",   "uav": False,
                     "distributed": True},
    "C-SDN":        {"placement": "C-SDN",     "routing": "ra",     "uav": False},
    "KM-HSDN":      {"placement": "KM-HSDN",   "routing": "ra",     "uav": False},
    "RCP":          {"placement": "RCP",       "routing": "ra",     "uav": False},
    "CMOPHA":       {"placement": "CMOPHA",    "routing": "ra",     "uav": False},
    "CP-TDMA":      {"placement": "CP-TDMA",   "routing": "ra",     "uav": False},
    "DRSIR":        {"placement": "KM-HSDN",   "routing": "drsir",  "uav": False},
    "H-RUCP-S":     {"placement": "RW-LACP",   "routing": "ra",     "uav": False},
    "H-RUCP-S+UAV": {"placement": "RW-LACP",   "routing": "ra",     "uav": True},
}
