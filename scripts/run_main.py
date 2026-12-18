"""Main comparison experiment: all methods x all threat models x N seeds.

Usage (Windows PowerShell):
    python scripts\\run_main.py --seeds 30 --snapshots 40 --out results
    python scripts\\run_main.py --threat spatial --seeds 30
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hrucp.config import ExperimentConfig, ThreatConfig
from hrucp.simulator import run_seed, METHODS
from hrucp.topology import build_taor_rgg, structural_metrics
from hrucp.placement import decoupling_gap
from hrucp.stats import compare, to_latex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--snapshots", type=int, default=40)
    ap.add_argument("--demands", type=int, default=400)
    ap.add_argument("--taors", type=int, default=4)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--damage", type=float, default=0.40)
    ap.add_argument("--threat", default="independent",
                    choices=["independent", "spatial", "targeted"])
    ap.add_argument("--reference", default="H-RUCP-S+UAV")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    cfg = ExperimentConfig(seeds=args.seeds, snapshots=args.snapshots,
                           demands=args.demands)
    cfg.topo.n_taor = args.taors
    cfg.placement.beta = args.beta
    cfg.threat = ThreatConfig(mode=args.threat, damage=args.damage)

    tag = f"{args.threat}_K{args.taors}_d{args.damage:.2f}"

    # ---- main sweep ------------------------------------------------------
    rows = []
    for seed in tqdm(range(args.seeds), desc=f"main[{tag}]"):
        rows.extend(run_seed(cfg, seed, METHODS))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"raw_{tag}.csv"), index=False)

    summary = (df.groupby("method")
                 .agg(["mean", "std"])
                 .round(4))
    summary.to_csv(os.path.join(args.out, f"summary_{tag}.csv"))
    print("\n=== Summary (delivery %) ===")
    print(df.groupby("method")["delivery_pct"]
            .agg(["mean", "std"]).sort_values("mean", ascending=False).round(2))

    # ---- Theorem 1 validation -------------------------------------------
    struct = []
    for seed in range(min(args.seeds, 15)):
        rng = np.random.default_rng(seed)
        G = build_taor_rgg(cfg.topo, rng)
        m = structural_metrics(G, args.beta)
        m.update(decoupling_gap(G, args.beta))
        m["seed"] = seed
        struct.append(m)
    sdf = pd.DataFrame(struct)
    sdf["bound_respected"] = sdf["gap_ratio"] <= sdf["bound"] + 1e-6
    sdf.to_csv(os.path.join(args.out, f"theorem1_{tag}.csv"), index=False)
    print("\n=== Theorem 1: decoupling gap vs. bound ===")
    print(sdf[["sigma", "rho", "bound", "gap_ratio",
               "bound_respected"]].describe().round(3))

    # ---- statistics ------------------------------------------------------
    stats_out = {}
    for metric, hib in [("delivery_pct", True),
                        ("ctrl_latency_ms", False),
                        ("ctrl_availability", True),
                        ("path_reliability", True)]:
        series = {m: g[metric].tolist() for m, g in df.groupby("method")}
        if args.reference not in series:
            continue
        tbl = compare(series, args.reference, higher_is_better=hib)
        stats_out[metric] = tbl
        with open(os.path.join(args.out, f"stats_{metric}_{tag}.tex"),
                  "w", encoding="utf-8") as fh:
            fh.write(to_latex(tbl, args.reference, metric))

    with open(os.path.join(args.out, f"stats_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(stats_out, fh, indent=2)

    print(f"\nWritten to {args.out}/  (tag={tag})")


if __name__ == "__main__":
    main()
