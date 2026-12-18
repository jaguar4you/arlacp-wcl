"""Reproduce the placement-exposure measurement behind Proposition 1.

Question: does a placement that minimises control cost select the same nodes a
centrality-targeting adversary removes first?

For every command area of every generated topology we compute
  * Phi(v)  -- the reliability-weighted control cost of hosting the controller
               at v, i.e. the objective the planner minimises;
  * B(v)    -- betweenness centrality, i.e. the score the adversary ranks on;
  * the Spearman rank correlation between them;
  * whether each placement policy's choice falls in T_kappa, the top-kappa
    fraction by betweenness.

A uniform-random placement is targeted with probability exactly kappa, so the
ratio (policy exposure) / kappa is the quantity of interest: 1.0 means the
policy is no more exposed than chance.

    python scripts\\exp_exposure.py --seeds 40 --out results\\exposure
"""
from __future__ import annotations

import argparse
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hrucp.config import TopologyConfig
from hrucp.placement import _cost_of, _taor_subgraph, k_median, rcp, rw_lacp
from hrucp.topology import build_taor_rgg, wbeta

# policy label -> (builder, short description used in the LaTeX table)
POLICIES = {
    "latency-optimal": "1-median on latency only (beta = 0)",
    "reliability-weighted": "RW-LACP (beta as configured)",
    "reliability-only": "RCP, expected control-path loss",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--kappas", type=float, nargs="*",
                    default=[0.10, 0.15, 0.20])
    ap.add_argument("--min-area-nodes", type=int, default=8,
                    help="areas smaller than this are skipped: a top-kappa set "
                         "of fewer than two nodes makes the ratio meaningless")
    ap.add_argument("--out", default="results/exposure")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = TopologyConfig()
    rows, rho_rows = [], []

    for seed in tqdm(range(a.seeds), desc="exposure"):
        G = build_taor_rgg(cfg, np.random.default_rng(seed))
        wbeta(G, a.beta)

        # each builder sets the edge weight it needs; rcp() does not use w at
        # all, so it is called last and its result is order-independent
        placements = {}
        placements["latency-optimal"] = k_median(G, 0.0)
        placements["reliability-weighted"] = rw_lacp(G, a.beta)
        placements["reliability-only"] = rcp(
            G, a.beta, rng=np.random.default_rng(seed + 1))

        for t in G.graph["taor_nodes"]:
            sub = _taor_subgraph(G, t)
            n = sub.number_of_nodes()
            if n < a.min_area_nodes:
                continue

            btw = nx.betweenness_centrality(sub, weight="d")
            bvec = [btw[v] for v in sub.nodes]

            # The edge weight w(e) is graph state shared by every routine that
            # calls wbeta(), and not all of them reset it. Set it explicitly
            # here so the correlation is attached to a named objective rather
            # than to whatever the last placement call happened to leave behind.
            rec = {"seed": seed, "area": t, "n": n}
            for tag, bval in (("lat", 0.0), ("relw", a.beta)):
                wbeta(G, bval)
                phi = {v: _cost_of(sub, v) for v in sub.nodes}
                r, pv = spearmanr([phi[v] for v in sub.nodes], bvec)
                rec[f"rho_{tag}"] = float(r) if not np.isnan(r) else np.nan
                rec[f"p_{tag}"] = float(pv) if not np.isnan(r) else np.nan
            rho_rows.append(rec)

            order = sorted(sub.nodes, key=lambda v: btw[v], reverse=True)
            for kappa in a.kappas:
                size = max(1, int(np.ceil(kappa * n)))
                T = set(order[:size])
                base = size / n          # exact uniform-random exposure
                for name, pl in placements.items():
                    c = pl.get(t)
                    rows.append({"seed": seed, "area": t, "n": n,
                                 "kappa": kappa, "policy": name,
                                 "targeted": bool(c in T), "baseline": base})

    df = pd.DataFrame(rows)
    rdf = pd.DataFrame(rho_rows)
    df.to_csv(os.path.join(a.out, "exposure_raw.csv"), index=False)
    rdf.to_csv(os.path.join(a.out, "rank_correlation.csv"), index=False)

    # ---- rank correlation -------------------------------------------------
    print("\n=== Rank correlation between control cost Phi and betweenness ===")
    print(f"areas analysed : {len(rdf)}")
    for tag, label in (("lat", "latency objective      (beta = 0)"),
                       ("relw", f"reliability-weighted   (beta = {a.beta})")):
        col, pcol = f"rho_{tag}", f"p_{tag}"
        d = rdf.dropna(subset=[col])
        print(f"  {label}: mean {d[col].mean():+.3f}, median {d[col].median():+.3f}, "
              f"negative in {100 * (d[col] < 0).mean():.1f}% of areas "
              f"({100 * ((d[col] < 0) & (d[pcol] < 0.05)).mean():.1f}% at p<.05)")
    print("  Proposition 1 is stated for the latency objective, whose minimiser "
          "is v_1.")

    # ---- exposure ---------------------------------------------------------
    agg = (df.groupby(["kappa", "policy"])
             .agg(exposure=("targeted", "mean"),
                  baseline=("baseline", "mean"),
                  n_areas=("targeted", "size"))
             .reset_index())
    agg["ratio"] = agg["exposure"] / agg["baseline"]
    # Wilson 95% interval on the exposure proportion
    z = 1.959964
    k = df.groupby(["kappa", "policy"])["targeted"].sum().values
    nn = agg["n_areas"].values
    ph = k / nn
    denom = 1 + z ** 2 / nn
    centre = (ph + z ** 2 / (2 * nn)) / denom
    half = z * np.sqrt(ph * (1 - ph) / nn + z ** 2 / (4 * nn ** 2)) / denom
    agg["ci_lo"], agg["ci_hi"] = centre - half, centre + half
    agg.to_csv(os.path.join(a.out, "exposure_summary.csv"), index=False)

    print("\n=== Probability that a placement falls in the adversary's top-kappa ===")
    piv = agg.pivot(index="kappa", columns="policy", values="exposure")
    piv["uniform"] = agg.groupby("kappa")["baseline"].first()
    print(piv.round(3).to_string())
    print("\n--- as a multiple of the uniform baseline ---")
    print(agg.pivot(index="kappa", columns="policy",
                    values="ratio").round(2).to_string())

    # ---- LaTeX table for the letter ---------------------------------------
    order = ["latency-optimal", "reliability-weighted", "reliability-only"]
    lines = [r"\begin{tabular}{c" + "c" * (len(order) + 1) + "}", r"\toprule",
             r"$\kappa$ & " + " & ".join(
                 n.replace("-", "-\\allowbreak ") for n in order)
             + r" & uniform \\", r"\midrule"]
    for kappa in sorted(df["kappa"].unique()):
        cells = []
        for name in order:
            r_ = agg[(agg.kappa == kappa) & (agg.policy == name)].iloc[0]
            cell = f"{r_.exposure:.3f} $({r_.ratio:.1f}\\times)$"
            if name == "latency-optimal":
                cell = r"\textbf{" + f"{r_.exposure:.3f}" + r"} " \
                       + f"$({r_.ratio:.1f}\\times)$"
            cells.append(cell)
        base = agg[agg.kappa == kappa]["baseline"].iloc[0]
        lines.append(f"{kappa:.2f} & " + " & ".join(cells)
                     + f" & {base:.3f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(a.out, "exposure_table.tex"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print(f"\nWritten to {a.out}/  "
          f"(exposure_raw.csv, rank_correlation.csv, exposure_summary.csv, "
          f"exposure_table.tex)")


if __name__ == "__main__":
    main()
