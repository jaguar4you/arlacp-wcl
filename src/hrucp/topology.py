"""Topology generation and mobility for H-RUCP v2.

Provides
  build_taor_rgg      : synthetic TAOR-partitioned random geometric graph
  load_topology_zoo   : wrap a measured GraphML topology into the TAOR abstraction
  RPGMMobility        : reference point group mobility for platoon-level manoeuvre
  structural_metrics  : sigma (shortcut distortion) and gamma_sep (gateway
                        separation) -- the two quantities appearing in Theorem 1
"""
from __future__ import annotations
import math
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from .config import TopologyConfig
from . import channel as chan


# --------------------------------------------------------------------------
# synthetic tactical topology
# --------------------------------------------------------------------------
def build_taor_rgg(cfg: TopologyConfig, rng: np.random.Generator) -> nx.Graph:
    """Build a K-TAOR battlefield graph.

    Nodes carry: pos (km), taor, kind in {'ground','uav'}.
    Edges carry: d (ms), r (reliability), cap (Mbps), kind.
    """
    K = cfg.n_taor
    grid = int(math.ceil(math.sqrt(K)))
    G = nx.Graph()
    nid = 0
    taor_nodes: Dict[int, List[int]] = {}

    # Electronic-warfare emitters are drawn first: with the physical-layer
    # model every link budget depends on the jamming geometry, so the field
    # must exist before any edge is created.
    side = grid * cfg.taor_size_km
    emitters = (rng.uniform(0.0, side, size=(cfg.n_jammers, 2))
                if cfg.n_jammers > 0 else np.empty((0, 2)))
    G.graph["jammers"] = emitters.tolist()

    for t in range(K):
        gx, gy = t % grid, t // grid
        ox, oy = gx * cfg.taor_size_km, gy * cfg.taor_size_km
        members = []
        for _ in range(cfg.nodes_per_taor):
            p = (ox + rng.uniform(0, cfg.taor_size_km),
                 oy + rng.uniform(0, cfg.taor_size_km))
            G.add_node(nid, pos=p, taor=t, kind="ground")
            members.append(nid)
            nid += 1
        taor_nodes[t] = members

    # intra-TAOR ground links (random geometric)
    for t, members in taor_nodes.items():
        for i, u in enumerate(members):
            for v in members[i + 1:]:
                if _dist(G, u, v) <= cfg.ground_range_km:
                    _add_ground_edge(G, u, v, cfg, rng, "intra")
        _ensure_connected(G, members, cfg, rng)

    # inter-TAOR gateway links
    for t in range(K):
        for s in range(t + 1, K):
            for u in taor_nodes[t]:
                for v in taor_nodes[s]:
                    if _dist(G, u, v) <= cfg.gateway_range_km:
                        _add_ground_edge(G, u, v, cfg, rng, "gateway")

    # UAV overlay: one per TAOR, anchored at the fragility-weighted centroid
    for t, members in taor_nodes.items():
        for _ in range(cfg.uavs_per_taor):
            w = np.array([1.0 / max(G.degree(v), 1) for v in members])
            w = w / w.sum()
            pts = np.array([G.nodes[v]["pos"] for v in members])
            anchor = tuple((w[:, None] * pts).sum(axis=0))
            G.add_node(nid, pos=anchor, taor=t, kind="uav")
            for v in members:
                if _euclid(anchor, G.nodes[v]["pos"]) <= cfg.uav_range_km:
                    if cfg.use_channel_model:
                        r_a2g = chan.a2g_reliability(
                            anchor, G.nodes[v]["pos"], emitters, cfg.channel)
                    else:
                        r_a2g = cfg.uav_link_reliability
                    G.add_edge(nid, v,
                               d=cfg.uav_hop_latency_ms,
                               r=r_a2g,
                               cap=cfg.uav_bw_mbps,
                               kind="uav")
            nid += 1

    G.graph["n_taor"] = K
    G.graph["taor_nodes"] = taor_nodes
    if not cfg.use_channel_model:
        _apply_jamming(G, cfg, rng, emitters)
    return G


def _apply_jamming(G, cfg, rng, emitters) -> None:
    """Spatially clustered electronic-warfare degradation.

    Real jamming is emitter-centred, not i.i.d. per link. Clustering the
    degradation is what makes reliability-aware placement materially different
    from latency-only placement: a latency-optimal controller can sit inside a
    jammed pocket, whereas RW-LACP is steered out of it.
    """
    if cfg.n_jammers <= 0 or len(emitters) == 0:
        return
    emitters = np.asarray(emitters, dtype=float)
    lo_r, hi_r = cfg.rel_jammed
    for u, v, a in G.edges(data=True):
        if a["kind"] == "uav":
            continue
        mid = 0.5 * (np.array(G.nodes[u]["pos"]) + np.array(G.nodes[v]["pos"]))
        dmin = float(np.min(np.linalg.norm(emitters - mid, axis=1)))
        if dmin <= cfg.jammer_radius_km:
            # smooth roll-off from the emitter
            frac = 1.0 - dmin / cfg.jammer_radius_km
            a["r"] = float(np.clip(a["r"] - frac * (a["r"] - rng.uniform(lo_r, hi_r)),
                                   0.05, 1.0))


def _dist(G, u, v) -> float:
    return _euclid(G.nodes[u]["pos"], G.nodes[v]["pos"])


def _euclid(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _add_ground_edge(G, u, v, cfg, rng, kind) -> None:
    """Create a G2G link, with r(e) from the SINR outage model by default."""
    if cfg.use_channel_model:
        r = chan.ground_reliability(G.nodes[u]["pos"], G.nodes[v]["pos"],
                                    np.asarray(G.graph.get("jammers", [])),
                                    cfg.channel)
    else:
        lo, hi = cfg.rel_nominal
        r = float(rng.uniform(lo, hi))
    G.add_edge(u, v,
               d=cfg.hop_latency_ms * (1.0 + 0.15 * rng.random()),
               r=r,
               cap=cfg.ground_bw_mbps,
               kind=kind)


def _ensure_connected(G, members, cfg, rng) -> None:
    """Attach isolated components inside a TAOR to keep G_t connected."""
    sub = G.subgraph(members)
    comps = [set(c) for c in nx.connected_components(sub)]
    while len(comps) > 1:
        a, b = comps[0], comps[1]
        u, v = min(((x, y) for x in a for y in b), key=lambda p: _dist(G, *p))
        _add_ground_edge(G, u, v, cfg, rng, "intra")
        comps = [a | b] + comps[2:]


# --------------------------------------------------------------------------
# measured topologies (Internet Topology Zoo)
# --------------------------------------------------------------------------
def load_topology_zoo(path: str, cfg: TopologyConfig, rng: np.random.Generator,
                      n_taor: int = 4) -> nx.Graph:
    """Load a GraphML Topology Zoo file and impose a K-way spatial partition.

    Node coordinates (Longitude/Latitude) are used for the partition when
    available; otherwise spectral clustering on the adjacency is used.
    Link attributes are synthesised from cfg so that the same reliability
    regime applies across synthetic and measured topologies.
    """
    raw = nx.read_graphml(path)
    G = nx.Graph()
    mapping = {}
    for i, (nid, attr) in enumerate(raw.nodes(data=True)):
        lon = float(attr.get("Longitude", rng.uniform(0, 10)))
        lat = float(attr.get("Latitude", rng.uniform(0, 10)))
        mapping[nid] = i
        G.add_node(i, pos=(lon, lat), kind="ground", taor=0)

    for u, v in raw.edges():
        a, b = mapping[u], mapping[v]
        if a != b and not G.has_edge(a, b):
            _add_ground_edge(G, a, b, cfg, rng, "intra")

    G.remove_nodes_from(list(nx.isolates(G)))
    G = nx.convert_node_labels_to_integers(G)

    # spatial K-means partition into pseudo-TAORs
    pts = np.array([G.nodes[v]["pos"] for v in G.nodes])
    labels = _kmeans(pts, n_taor, rng)
    taor_nodes: Dict[int, List[int]] = {t: [] for t in range(n_taor)}
    for v, lab in zip(G.nodes, labels):
        G.nodes[v]["taor"] = int(lab)
        taor_nodes[int(lab)].append(v)

    # relabel edges crossing partitions as gateways
    for u, v, a in G.edges(data=True):
        if G.nodes[u]["taor"] != G.nodes[v]["taor"]:
            a["kind"] = "gateway"

    G.graph["n_taor"] = n_taor
    G.graph["taor_nodes"] = taor_nodes
    return G


def _kmeans(pts: np.ndarray, k: int, rng, iters: int = 60) -> np.ndarray:
    idx = rng.choice(len(pts), size=k, replace=False)
    cent = pts[idx].copy()
    lab = np.zeros(len(pts), dtype=int)
    for _ in range(iters):
        d = ((pts[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == lab).all():
            break
        lab = new
        for j in range(k):
            if (lab == j).any():
                cent[j] = pts[lab == j].mean(0)
    return lab


# --------------------------------------------------------------------------
# mobility
# --------------------------------------------------------------------------
class RPGMMobility:
    """Reference Point Group Mobility: each TAOR is a manoeuvre group."""

    def __init__(self, G: nx.Graph, rng: np.random.Generator,
                 speed_kmps: float = 0.0072, jitter: float = 0.06):
        self.G, self.rng = G, rng
        self.speed, self.jitter = speed_kmps, jitter
        self.heading = {t: rng.uniform(0, 2 * math.pi)
                        for t in range(G.graph["n_taor"])}

    def step(self, dt_s: float = 30.0) -> None:
        for t, h in self.heading.items():
            self.heading[t] = h + self.rng.normal(0, 0.15)
        for v, a in self.G.nodes(data=True):
            h = self.heading[a["taor"]]
            dx = self.speed * dt_s * math.cos(h) + self.rng.normal(0, self.jitter)
            dy = self.speed * dt_s * math.sin(h) + self.rng.normal(0, self.jitter)
            a["pos"] = (a["pos"][0] + dx, a["pos"][1] + dy)


# --------------------------------------------------------------------------
# Theorem 1 structural quantities
# --------------------------------------------------------------------------
def wbeta(G: nx.Graph, beta: float) -> nx.Graph:
    """Attach the reliability-weighted control cost

        w_beta(e) = d(e) - beta * kappa * log r(e),
        kappa     = mean_E[d] / mean_E[-log r]

    The scale factor kappa makes beta DIMENSIONLESS: beta = 0 recovers the pure
    latency (k-median) objective and beta = 1 weights latency and log-reliability
    equally in expectation. Without kappa the two terms differ by more than an
    order of magnitude when d is expressed in milliseconds, so beta in [0, 6]
    would be numerically inert -- a calibration issue that silently suppresses
    the latency-reliability trade-off.
    """
    ds, ls = [], []
    for _, _, a in G.edges(data=True):
        ds.append(a["d"])
        ls.append(-math.log(max(a["r"], 1e-9)))
    kappa = (float(np.mean(ds)) / max(float(np.mean(ls)), 1e-9)) if ds else 1.0
    G.graph["kappa"] = kappa
    for _, _, a in G.edges(data=True):
        a["w"] = a["d"] - beta * kappa * math.log(max(a["r"], 1e-9))
    return G


def structural_metrics(G: nx.Graph, beta: float) -> Dict[str, float]:
    """Compute sigma (shortcut distortion), gamma_sep, max intra-TAOR diameter.

    These are exactly the quantities entering the bound of Theorem 1:
        OPT <= C_dec <= max(sigma, rho) * OPT,  rho = D_max / gamma_sep.
    """
    wbeta(G, beta)
    ground = G.subgraph([v for v, a in G.nodes(data=True) if a["kind"] == "ground"])
    full = dict(nx.all_pairs_dijkstra_path_length(ground, weight="w"))

    sigma, dmax, gsep = 1.0, 0.0, math.inf
    for t, members in G.graph["taor_nodes"].items():
        members = [v for v in members if v in ground]
        sub = ground.subgraph(members)
        if sub.number_of_nodes() < 2 or not nx.is_connected(sub):
            continue
        local = dict(nx.all_pairs_dijkstra_path_length(sub, weight="w"))
        for u in members:
            for v in members:
                if u == v:
                    continue
                lu, fu = local[u].get(v), full[u].get(v)
                if lu is None or not fu:
                    continue
                sigma = max(sigma, lu / fu)
                dmax = max(dmax, lu)

    for u in ground:
        tu = G.nodes[u]["taor"]
        for v, dist in full[u].items():
            if G.nodes[v]["taor"] != tu and dist > 0:
                gsep = min(gsep, dist)

    rho = dmax / gsep if gsep > 0 and math.isfinite(gsep) else math.inf
    return {"sigma": sigma, "gamma_sep": gsep, "D_max": dmax,
            "rho": rho, "bound": max(sigma, rho),
            "separation_condition": bool(sigma <= 1.0 + 1e-9 and dmax <= gsep)}
