"""Experiment E2 -- validation of Theorem 2 (AR-LACP online relocation).

Scenario: a mission timeline of T events during which the network degrades
monotonically (damage rises from d0 to d1) and controllers themselves can be
destroyed. At each event every strategy observes the damaged snapshot and may
relocate its controllers.

Strategies
    Static      RW-LACP once at t = 0, never relocated (the conference design)
    Static-RCP  reliability-only placement [Hu 2014] once at t = 0, never
                relocated. This is the evasion ceiling of Proposition 1: it is
                the one static policy that escapes the centrality-targeting
                adversary, so "relocation beats evasion" is only a claim once
                both are measured on THIS timeline rather than across tables.
    AR-LACP(e)  lazy relocation with threshold e (proposed, Theorem 2)
    Eager       relocate to the per-event optimum every event (upper bound on
                control quality, worst case on migration overhead)

Reported
    empirical competitive ratio  sum Phi(cur) / sum min Phi   vs the (1+e) bound
    migration count              vs  ceil(log_{1+e}(Phi_max / Phi_min))
    control availability and flow-delivery ratio over the timeline

Usage:
    python scripts/exp_arlacp.py --seeds 20 --events 25 --out results
"""
from __future__ import annotations
import argparse, math, os, sys

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hrucp.config import ExperimentConfig, ThreatConfig
from hrucp.topology import build_taor_rgg
from hrucp.failure import sample_failure, surviving_graph
from hrucp.placement import ARLACP, rw_lacp, rcp
from hrucp.simulator import control_metrics, run_snapshot

EPSILONS = [0.05, 0.15, 0.30, 0.50]


def timeline(seed: int, cfg: ExperimentConfig, events: int,
             d0: float, d1: float, mode: str = "spatial"):
    """Yield a monotonically degrading sequence of damaged snapshots."""
    rng = np.random.default_rng(seed)
    G = build_taor_rgg(cfg.topo, rng)
    base = rw_lacp(G, cfg.placement.beta)
    for k in range(events):
        dmg = d0 + (d1 - d0) * k / max(events - 1, 1)
        th = ThreatConfig(mode=mode,
                          damage=dmg,
                          n_strikes=int(2 + 8 * k / max(events - 1, 1)),
                          strike_radius_km=cfg.threat.strike_radius_km,
                          # targeted attack intensifies as the adversary builds
                          # its picture of the control topology
                          targeted_fraction=0.05 + 0.20 * k / max(events - 1, 1),
                          controller_kill_prob=0.12)
        for v in G.nodes:
            G.nodes[v]["is_controller"] = v in set(base.values())
        alive, dead = sample_failure(G, th, np.random.default_rng(seed * 100 + k))
        yield k, G, surviving_graph(G, alive, dead), th


def run_seed(seed: int, cfg: ExperimentConfig, events: int,
             d0: float, d1: float, mode: str = "spatial"):
    rows = []
    snaps = list(timeline(seed, cfg, events, d0, d1, mode))
    G0 = snaps[0][1]
    static = rw_lacp(G0, cfg.placement.beta)
    static_rcp = rcp(G0, cfg.placement.beta,
                     rng=np.random.default_rng(seed * 991 + 7))

    agents = {f"AR-LACP(e={e})": ARLACP(G0, cfg.placement.beta, epsilon=e,
                                        migration_cost=cfg.placement.migration_cost)
              for e in EPSILONS}
    agents["Eager"] = ARLACP(G0, cfg.placement.beta, epsilon=0.0,
                             migration_cost=cfg.placement.migration_cost)

    static_service = static_opt = 0.0
    rcp_service = rcp_opt = 0.0
    phis = []

    for k, G, H, th in snaps:
        sub = ExperimentConfig(**{**cfg.__dict__, "threat": th,
                                  "snapshots": 1, "demands": cfg.demands})

        # --- static baseline -------------------------------------------
        from hrucp.placement import _taor_subgraph, _cost_of
        from hrucp.topology import wbeta
        wbeta(H, cfg.placement.beta)
        for t, c in static.items():
            s = _taor_subgraph(H, t)
            if not s.number_of_nodes():
                continue
            best = min(_cost_of(s, x) for x in s.nodes)
            cur = _cost_of(s, c)
            static_service += cur
            static_opt += best
            phis.append(best)
        cm = control_metrics(H, static, cfg.placement.beta)
        rows.append({"seed": seed, "event": k, "damage": th.damage,
                     "strategy": "Static", **cm,
                     "delivery_pct": run_snapshot(
                         G, static, sub, "ra",
                         np.random.default_rng(seed * 7 + k),
                         damaged=H)["delivery_pct"]})

        # --- reliability-only static baseline (the evasion ceiling) ------
        # Same event sequence, same seeds, same demands as every other arm:
        # this is the row that makes Section V-B's comparison matched.
        for t, c in static_rcp.items():
            s_sub = _taor_subgraph(H, t)
            if not s_sub.number_of_nodes():
                continue
            rcp_service += _cost_of(s_sub, c)
            rcp_opt += min(_cost_of(s_sub, x) for x in s_sub.nodes)
        cm = control_metrics(H, static_rcp, cfg.placement.beta)
        rows.append({"seed": seed, "event": k, "damage": th.damage,
                     "strategy": "Static-RCP", **cm,
                     "delivery_pct": run_snapshot(
                         G, static_rcp, sub, "ra",
                         np.random.default_rng(seed * 7 + k),
                         damaged=H)["delivery_pct"]})

        # --- adaptive strategies ---------------------------------------
        for name, ag in agents.items():
            place = ag.update(H, event=k)
            cm = control_metrics(H, place, cfg.placement.beta)
            rows.append({"seed": seed, "event": k, "damage": th.damage,
                         "strategy": name, **cm,
                         "delivery_pct": run_snapshot(
                             G, place, sub, "ra",
                             np.random.default_rng(seed * 7 + k),
                             damaged=H)["delivery_pct"]})

    summary = [{"seed": seed, "strategy": "Static",
                "empirical_ratio": static_service / max(static_opt, 1e-9),
                "migrations": 0, "eps": np.nan, "bound_ratio": np.inf,
                "mig_bound": np.nan},
               {"seed": seed, "strategy": "Static-RCP",
                "empirical_ratio": rcp_service / max(rcp_opt, 1e-9),
                "migrations": 0, "eps": np.nan, "bound_ratio": np.inf,
                "mig_bound": np.nan}]
    lo, hi = (min(phis) if phis else 1.0), (max(phis) if phis else 1.0)
    for name, ag in agents.items():
        eps = ag.eps
        # Theorem 2 bounds migrations PER TAOR; the timeline has K of them
        K = len(ag.current) or 1
        mb = (K * math.ceil(math.log(max(hi / max(lo, 1e-9), 1.0), 1 + eps))
              if eps > 0 else np.nan)
        summary.append({"seed": seed, "strategy": name,
                        "empirical_ratio": ag.empirical_ratio,
                        "total_ratio": ag.total_ratio,
                        "migrations": ag.migrations, "eps": eps,
                        "bound_ratio": 1 + eps, "mig_bound": mb})
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--events", type=int, default=25)
    ap.add_argument("--d0", type=float, default=0.05)
    ap.add_argument("--d1", type=float, default=0.60)
    ap.add_argument("--demands", type=int, default=200)
    ap.add_argument("--threat", default="spatial",
                    choices=["independent", "spatial", "targeted"],
                    help="attrition mechanism driving the timeline; 'targeted' "
                         "is where AR-LACP matters most, because optimised "
                         "placements select high-centrality nodes that the "
                         "adversary removes first")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = ExperimentConfig(demands=args.demands)
    tl, sm = [], []
    for seed in tqdm(range(args.seeds), desc="E2[AR-LACP]"):
        a, b = run_seed(seed, cfg, args.events, args.d0, args.d1, args.threat)
        tl.extend(a)
        sm.extend(b)

    tag = args.threat
    tdf, sdf = pd.DataFrame(tl), pd.DataFrame(sm)
    tdf.to_csv(os.path.join(args.out, f"E2_timeline_{tag}.csv"), index=False)
    sdf.to_csv(os.path.join(args.out, f"E2_summary_raw_{tag}.csv"), index=False)

    agg = (sdf.groupby("strategy")
              .agg(ratio_mean=("empirical_ratio", "mean"),
                   ratio_max=("empirical_ratio", "max"),
                   total_ratio=("total_ratio", "mean"),
                   bound=("bound_ratio", "mean"),
                   migrations=("migrations", "mean"),
                   mig_bound=("mig_bound", "mean"))
              .round(4))
    agg["ratio_within_bound"] = agg["ratio_mean"] <= agg["bound"] + 1e-6
    agg.to_csv(os.path.join(args.out, f"E2_summary_{tag}.csv"))

    perf = (tdf.groupby("strategy")
               .agg(ctrl_lat=("ctrl_latency_ms", "mean"),
                    ctrl_avail=("ctrl_availability", "mean"),
                    delivery=("delivery_pct", "mean"))
               .round(3))

    print(f"\n=== Theorem 2 [{tag}]: competitive ratio and migration budget ===")
    print(agg.to_string())
    print("\n=== Mission-average performance over the attrition timeline ===")
    print(perf.sort_values("delivery", ascending=False).to_string())

    sdf = sdf[sdf["eps"] > 0] if "eps" in sdf else sdf
    viol = int((sdf.dropna(subset=["eps"])
                .assign(v=lambda d: d.empirical_ratio > d.bound_ratio + 1e-6)["v"]).sum())
    print(f"\ncompetitive bound violated in {viol} / "
          f"{len(sdf.dropna(subset=['eps']))} runs")


if __name__ == "__main__":
    main()
