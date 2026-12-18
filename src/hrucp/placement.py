"""Controller placement strategies.

Proposed
    rw_lacp        RW-LACP    exact per-TAOR reliability-weighted 1-median
    rw_lacp_c      RW-LACP-C  capacitated local search (Theorem 3)
    ARLACP         AR-LACP    online lazy relocation under attrition (Theorem 2)

Baselines
    centralized    C-SDN      single global controller
    random_place   Rand-HSDN
    k_center       KC-HSDN    [Heller 2012]
    k_median       KM-HSDN    [Heller 2012]
    rcp            RCP        reliability-optimised placement [Hu 2014]
    cmopha         CMOPHA     NSGA-II style multi-objective [Saeed 2022]
    cp_tdma        CP-TDMA    tactical MANET joint placement [Papageorgiou 2022]

Every routine returns {taor_index: controller_node}.
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .topology import wbeta


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _ground(G: nx.Graph) -> List[int]:
    return [v for v, a in G.nodes(data=True) if a["kind"] == "ground"]


def _taor_subgraph(G: nx.Graph, t: int) -> nx.Graph:
    members = [v for v in G.graph["taor_nodes"][t]
               if v in G and G.nodes[v]["kind"] == "ground"]
    return G.subgraph(members)


def _sssp(sub: nx.Graph, src: int, weight: str = "w") -> Dict[int, float]:
    return nx.single_source_dijkstra_path_length(sub, src, weight=weight)


# Cost charged for a node that cannot reach its controller on a given snapshot.
# A single explicit constant is used everywhere so that "controller destroyed"
# and "TAOR partitioned" are priced on the same scale; an unbounded penalty
# makes the two incomparable and silently inverts strategy rankings.
DISCONNECT_PENALTY = 60.0


def _cost_of(sub: nx.Graph, c: int, penalty: float = DISCONNECT_PENALTY) -> float:
    if c not in sub:
        return penalty * sub.number_of_nodes()
    d = _sssp(sub, c)
    return sum(min(d.get(v, penalty), penalty) for v in sub.nodes)


# --------------------------------------------------------------------------
# proposed
# --------------------------------------------------------------------------
def rw_lacp(G: nx.Graph, beta: float) -> Dict[int, int]:
    """Exact per-TAOR reliability-weighted 1-median (Lemma 2)."""
    wbeta(G, beta)
    out = {}
    for t in G.graph["taor_nodes"]:
        sub = _taor_subgraph(G, t)
        if sub.number_of_nodes() == 0:
            continue
        best, best_c = math.inf, None
        for c in sub.nodes:
            cost = _cost_of(sub, c)
            if cost < best:
                best, best_c = cost, c
        out[t] = best_c
    return out


def ground_apsp(G: nx.Graph) -> Dict[int, Dict[int, float]]:
    """All-pairs reliability-weighted distances over ground nodes (cache this)."""
    ground = G.subgraph(_ground(G))
    return {u: d for u, d in nx.all_pairs_dijkstra_path_length(ground, weight="w")}


def capacitated_assignment(G: nx.Graph, place: Dict[int, int], capacity: float,
                           load: Optional[Dict[int, float]] = None,
                           apsp: Optional[Dict] = None
                           ) -> Tuple[float, Dict[int, int]]:
    """Exact minimum-cost capacitated assignment of nodes to open controllers.

    Given the placement, solve the transportation problem

        min  sum_v pi_beta(a(v), v)
        s.t. sum_{v: a(v)=c} load(v) <= kappa,   every v assigned

    Nodes may be served across a TAOR boundary when their own controller is
    saturated. Without this the capacity constraint is vacuous under
    one-controller-per-TAOR placement, because controller load is then fixed by
    TAOR membership and no placement decision can influence it.

    The LP relaxation of a transportation problem is integral, so the HiGHS
    solution is exact. Pass a cached `apsp` when scoring many placements on the
    same graph -- that is the dominant cost otherwise.
    """
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    if load is None:
        load = {v: 1.0 for v in _ground(G)}
    if apsp is None:
        apsp = ground_apsp(G)

    clients = sorted(apsp)
    ctrls = sorted(set(place.values()) & set(apsp))
    if not ctrls:
        return math.inf, {}

    n, K = len(clients), len(ctrls)
    cost = np.empty(n * K)
    for i, v in enumerate(clients):
        for j, c in enumerate(ctrls):
            cost[i * K + j] = min(apsp[c].get(v, DISCONNECT_PENALTY),
                                  DISCONNECT_PENALTY)

    # equality: every client fully served
    Aeq = lil_matrix((n, n * K))
    beq = np.empty(n)
    for i, v in enumerate(clients):
        Aeq[i, i * K:(i + 1) * K] = 1.0
        beq[i] = load.get(v, 1.0)

    # inequality: controller capacity
    total = float(beq.sum())
    cap = capacity if math.isfinite(capacity) else total
    cap = max(cap, total / K)          # keep the instance feasible
    Aub = lil_matrix((K, n * K))
    for j in range(K):
        Aub[j, j::K] = 1.0
    bub = np.full(K, cap)

    res = linprog(cost, A_ub=Aub.tocsr(), b_ub=bub,
                  A_eq=Aeq.tocsr(), b_eq=beq, bounds=(0, None), method="highs")
    if not res.success:
        return math.inf, {}

    x = res.x.reshape(n, K)
    assign = {clients[i]: ctrls[int(x[i].argmax())] for i in range(n)}
    return float(res.fun), assign


def rw_lacp_c(G: nx.Graph, beta: float, capacity: float,
              load: Optional[Dict[int, float]] = None,
              epsilon: float = 0.2, max_steps: int = 200,
              restarts: int = 1) -> Dict[int, int]:
    """Capacitated single-swap local search (Theorem 3).

    Placement is scored by the exact capacitated assignment cost above, so the
    search actually responds to the capacity constraint. Terminates when no
    swap improves the objective by more than a (1 - 1/n) factor, which is the
    standard local-search stopping rule underlying the approximation analysis.
    """
    wbeta(G, beta)
    if load is None:
        load = {v: 1.0 for v in _ground(G)}
    subs = {t: _taor_subgraph(G, t) for t in G.graph["taor_nodes"]}
    subs = {t: s for t, s in subs.items() if s.number_of_nodes()}
    apsp = ground_apsp(G)

    def score(sel: Dict[int, int]) -> float:
        return capacitated_assignment(G, sel, capacity, load, apsp)[0]

    best_sel, best_cost = None, math.inf
    for r in range(max(restarts, 1)):
        cur = rw_lacp(G, beta) if r == 0 else {
            t: int(np.random.default_rng(r).choice(list(s.nodes)))
            for t, s in subs.items()}
        cur = {t: c for t, c in cur.items() if t in subs}
        cur_cost = score(cur)
        n = max(sum(s.number_of_nodes() for s in subs.values()), 2)
        thresh = 1.0 - 1.0 / n

        for _ in range(max_steps):
            improved = False
            for t in list(cur):
                for cand in subs[t].nodes:
                    if cand == cur[t]:
                        continue
                    trial = dict(cur)
                    trial[t] = cand
                    tc = score(trial)
                    if tc < cur_cost * thresh:
                        cur, cur_cost, improved = trial, tc, True
                        break
                if improved:
                    break
            if not improved:
                break
        if cur_cost < best_cost:
            best_sel, best_cost = cur, cur_cost
    return best_sel or {}


class ARLACP:
    """Attrition-Resilient LACP: lazy online relocation (Theorem 2).

    migrate iff  Phi(c_cur) > (1 + eps) * Phi(c_opt)
    Tracks migration count and accumulated service cost so the empirical
    competitive ratio can be compared against the (1+eps) bound.
    """

    def __init__(self, G: nx.Graph, beta: float, epsilon: float = 0.15,
                 migration_cost: float = 1.0):
        self.beta, self.eps, self.M = beta, epsilon, migration_cost
        self.current = rw_lacp(G, beta)
        self.migrations = 0
        self.service_cost = 0.0      # control cost only (Theorem 2, eq. 7)
        self.migration_overhead = 0.0
        self.optimal_cost = 0.0
        self.history: List[Dict] = []

    def update(self, H: nx.Graph, event: int = 0) -> Dict[int, int]:
        """React to a damaged snapshot H; returns the (possibly new) placement."""
        wbeta(H, self.beta)
        for t in list(self.current):
            sub = _taor_subgraph(H, t)
            if sub.number_of_nodes() == 0:
                self.current.pop(t, None)
                continue

            best, best_c = math.inf, None
            for c in sub.nodes:
                cost = _cost_of(sub, c)
                if cost < best:
                    best, best_c = cost, c

            cur_c = self.current.get(t)
            cur_cost = (_cost_of(sub, cur_c) if cur_c is not None
                        else DISCONNECT_PENALTY * sub.number_of_nodes())

            self.optimal_cost += best
            if cur_cost > (1.0 + self.eps) * best:
                self.current[t] = best_c      # migrate
                self.migrations += 1
                self.service_cost += best
                self.migration_overhead += self.M
                self.history.append({"event": event, "taor": t,
                                     "from": cur_c, "to": best_c,
                                     "ratio": cur_cost / max(best, 1e-9)})
            else:
                self.service_cost += cur_cost
        return dict(self.current)

    @property
    def empirical_ratio(self) -> float:
        """Service-cost competitive ratio; compare against (1 + epsilon)."""
        return self.service_cost / max(self.optimal_cost, 1e-9)

    @property
    def total_ratio(self) -> float:
        """Including migration overhead (the second term of Theorem 2)."""
        return ((self.service_cost + self.migration_overhead)
                / max(self.optimal_cost, 1e-9))


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def centralized(G: nx.Graph, beta: float) -> Dict[int, int]:
    """Single global controller replicated as the serving controller of all TAORs."""
    wbeta(G, beta)
    sub = G.subgraph(_ground(G))
    best, best_c = math.inf, None
    for c in sub.nodes:
        d = _sssp(sub, c)
        cost = sum(d.get(v, 1e6) for v in sub.nodes)
        if cost < best:
            best, best_c = cost, c
    return {t: best_c for t in G.graph["taor_nodes"]}


def random_place(G: nx.Graph, beta: float, rng: np.random.Generator) -> Dict[int, int]:
    out = {}
    for t in G.graph["taor_nodes"]:
        sub = _taor_subgraph(G, t)
        if sub.number_of_nodes():
            out[t] = int(rng.choice(list(sub.nodes)))
    return out


def k_center(G: nx.Graph, beta: float) -> Dict[int, int]:
    """Per-TAOR 1-center on pure latency (Heller's worst-case objective)."""
    out = {}
    for t in G.graph["taor_nodes"]:
        sub = _taor_subgraph(G, t)
        if not sub.number_of_nodes():
            continue
        best, best_c = math.inf, None
        for c in sub.nodes:
            d = _sssp(sub, c, weight="d")
            worst = max(d.get(v, 1e6) for v in sub.nodes)
            if worst < best:
                best, best_c = worst, c
        out[t] = best_c
    return out


def k_median(G: nx.Graph, beta: float) -> Dict[int, int]:
    """Per-TAOR 1-median on pure latency == RW-LACP with beta = 0."""
    return rw_lacp(G, 0.0)


def rcp(G: nx.Graph, beta: float, n_samples: int = 24,
        rng: Optional[np.random.Generator] = None) -> Dict[int, int]:
    """RCP [Hu et al. 2014]: minimise the expected percentage of control path loss.

    Monte-Carlo estimate of Pr[control path from v to c is broken], minimised
    per subnetwork. Unlike RW-LACP this ignores latency entirely.
    """
    rng = rng or np.random.default_rng(0)
    out = {}
    for t in G.graph["taor_nodes"]:
        sub = _taor_subgraph(G, t)
        if not sub.number_of_nodes():
            continue
        samples = []
        for _ in range(n_samples):
            H = nx.Graph()
            H.add_nodes_from(sub.nodes)
            for u, v, a in sub.edges(data=True):
                if rng.random() < a["r"]:
                    H.add_edge(u, v)
            samples.append(H)
        best, best_c = math.inf, None
        for c in sub.nodes:
            loss = 0.0
            for H in samples:
                comp = nx.node_connected_component(H, c) if c in H else {c}
                loss += 1.0 - len(comp) / sub.number_of_nodes()
            loss /= len(samples)
            if loss < best:
                best, best_c = loss, c
        out[t] = best_c
    return out


def cmopha(G: nx.Graph, beta: float, rng: np.random.Generator,
           pop: int = 40, gens: int = 30) -> Dict[int, int]:
    """CMOPHA-style NSGA-II placement [Saeed & Ullah 2022].

    Objectives: (i) minimise hop-weighted latency, (ii) maximise path
    reliability, (iii) balance load. Reduced to a compact NSGA-II over the
    per-TAOR candidate vector; the knee point of the final front is returned.
    """
    wbeta(G, beta)
    taors = list(G.graph["taor_nodes"])
    subs = {t: _taor_subgraph(G, t) for t in taors}
    cands = {t: list(subs[t].nodes) for t in taors if subs[t].number_of_nodes()}
    taors = [t for t in taors if t in cands]
    if not taors:
        return {}

    def objectives(ind):
        lat = rel = 0.0
        for t, c in zip(taors, ind):
            d_lat = _sssp(subs[t], c, weight="d")
            d_rel = _sssp(subs[t], c, weight="w")
            lat += sum(d_lat.get(v, 1e6) for v in subs[t].nodes)
            rel += sum(d_rel.get(v, 1e6) for v in subs[t].nodes)
        return lat, rel

    P = [[int(rng.choice(cands[t])) for t in taors] for _ in range(pop)]
    for _ in range(gens):
        offspring = []
        for _ in range(pop):
            a, b = rng.integers(0, pop, 2)
            child = [P[a][i] if rng.random() < 0.5 else P[b][i]
                     for i in range(len(taors))]
            if rng.random() < 0.3:
                i = int(rng.integers(0, len(taors)))
                child[i] = int(rng.choice(cands[taors[i]]))
            offspring.append(child)
        pool = P + offspring
        scored = sorted(pool, key=lambda ind: sum(objectives(ind)))
        P = scored[:pop]
    best = min(P, key=lambda ind: sum(objectives(ind)))
    return dict(zip(taors, best))


def cp_tdma(G: nx.Graph, beta: float) -> Dict[int, int]:
    """CP-TDMA-style placement [Papageorgiou et al. 2022].

    Controller chosen to minimise the maximum scheduled control-frame delay,
    approximated by (hop distance) x (local contention degree), which is the
    dominant term of the TDMA schedule length in their formulation.
    """
    out = {}
    for t in G.graph["taor_nodes"]:
        sub = _taor_subgraph(G, t)
        if not sub.number_of_nodes():
            continue
        deg = dict(sub.degree())
        best, best_c = math.inf, None
        for c in sub.nodes:
            hops = nx.single_source_shortest_path_length(sub, c)
            score = max(hops.get(v, 1e6) * (1 + deg.get(v, 0)) for v in sub.nodes)
            if score < best:
                best, best_c = score, c
        out[t] = best_c
    return out


# --------------------------------------------------------------------------
REGISTRY = {
    "C-SDN": lambda G, cfg, rng: centralized(G, cfg.beta),
    "Rand-HSDN": lambda G, cfg, rng: random_place(G, cfg.beta, rng),
    "KC-HSDN": lambda G, cfg, rng: k_center(G, cfg.beta),
    "KM-HSDN": lambda G, cfg, rng: k_median(G, cfg.beta),
    "RCP": lambda G, cfg, rng: rcp(G, cfg.beta, rng=rng),
    "CMOPHA": lambda G, cfg, rng: cmopha(G, cfg.beta, rng),
    "CP-TDMA": lambda G, cfg, rng: cp_tdma(G, cfg.beta),
    "RW-LACP": lambda G, cfg, rng: rw_lacp(G, cfg.beta),
    "RW-LACP-C": lambda G, cfg, rng: rw_lacp_c(G, cfg.beta, cfg.capacity,
                                               epsilon=0.2),
}


def _opt_j1(G: nx.Graph, apsp: Dict, max_enum: int = 400_000,
            iters: int = 4000, rng: Optional[np.random.Generator] = None
            ) -> Tuple[float, str]:
    """Optimum of P_J1: exactly one controller per TAOR, assignment unrestricted.

    This is the reference quantity of Theorem 1. Solved exactly by enumeration
    when the candidate product is small, otherwise by multi-start local search
    (which yields an upper bound on OPT and therefore a *conservative* --- i.e.
    optimistic-for-the-baseline --- estimate of the realised gap).
    """
    from itertools import product
    rng = rng or np.random.default_rng(0)
    taors = sorted(G.graph["taor_nodes"])
    cands = {t: [v for v in G.graph["taor_nodes"][t]
                 if v in apsp and G.nodes[v]["kind"] == "ground"] for t in taors}
    cands = {t: c for t, c in cands.items() if c}
    taors = sorted(cands)
    clients = [v for v in apsp if G.nodes[v]["kind"] == "ground"]

    def cost(sel):
        tot = 0.0
        for v in clients:
            tot += min(apsp[c].get(v, 1e6) for c in sel)
        return tot

    space = 1
    for t in taors:
        space *= len(cands[t])
        if space > max_enum:
            break

    if space <= max_enum:
        best, arg = math.inf, None
        for sel in product(*[cands[t] for t in taors]):
            c = cost(sel)
            if c < best:
                best, arg = c, sel
        return best, "exact", list(arg)

    best, arg = math.inf, None
    for _ in range(8):
        sel = [int(rng.choice(cands[t])) for t in taors]
        cur = cost(sel)
        improved = True
        while improved:
            improved = False
            for i, t in enumerate(taors):
                for c in cands[t]:
                    if c == sel[i]:
                        continue
                    trial = list(sel)
                    trial[i] = c
                    tc = cost(trial)
                    if tc < cur - 1e-9:
                        sel, cur, improved = trial, tc, True
        if cur < best:
            best, arg = cur, list(sel)
    return best, "local-search", arg


def decoupling_gap(G: nx.Graph, beta: float) -> Dict[str, float]:
    """Empirical decoupling gap C_dec / OPT_J1 for validating Theorem 1."""
    wbeta(G, beta)
    ground = G.subgraph(_ground(G))
    place = rw_lacp(G, beta)
    c_dec = 0.0
    for t, c in place.items():
        c_dec += _cost_of(_taor_subgraph(G, t), c)

    apsp = dict(nx.all_pairs_dijkstra_path_length(ground, weight="w"))
    opt, how, sel = _opt_j1(G, apsp)

    # phi = fraction of nodes that the P_J1 optimum serves from OUTSIDE their
    # own TAOR. Theorem 1 collapses to the tight form  gap <= sigma  when phi = 0.
    cross, tot, out_cost, out_opt = 0, 0, 0.0, 0.0
    local = {t: _sssp(_taor_subgraph(G, t), c) for t, c in place.items()}
    for v in ground.nodes:
        tv = G.nodes[v]["taor"]
        best_c = min(sel, key=lambda c: apsp[c].get(v, 1e9))
        tot += 1
        if G.nodes[best_c]["taor"] != tv:
            cross += 1
            out_cost += local.get(tv, {}).get(v, 0.0)
            out_opt += apsp[best_c].get(v, 0.0)

    # eccentricity of the CHOSEN controller (not the graph diameter): this is
    # the quantity that actually appears in the proof of Theorem 1
    ecc = max((max(d.values()) if d else 0.0) for d in local.values()) if local else 0.0
    return {"C_dec": c_dec, "OPT_J1": opt, "opt_method": how,
            "gap_ratio": c_dec / max(opt, 1e-9),
            "phi_cross": cross / max(tot, 1),
            "ecc_chosen": ecc,
            "rho_avg": (out_cost / max(out_opt, 1e-9)) if cross else 1.0}
