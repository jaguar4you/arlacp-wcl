"""Paired significance test for the claim in Section V-A of the WCL letter.

The released stats_*.json compares every method against the *proposed*
configuration. Section V-A makes a different and more surprising claim: that
OSPF/BGP -- a protocol with no control plane at all -- delivers more traffic
than every *static software-defined* configuration under targeted attack. A
reviewer will ask for that comparison directly, so this script runs it.

For each software-defined baseline it reports the paired difference
(OSPF minus baseline) over the shared seeds, a two-sided Wilcoxon signed-rank
test, Holm-corrected p-values over the family, and Cliff's delta.

    python scripts\\stat_inversion.py --raw results\\wcl\\raw_targeted_K4_d0.40.csv

The overlay row (H-RUCP-S+UAV) is excluded by default: it is not a static
*placement* strategy competing with OSPF on equal terms, and Section V-A is
explicit that the overlay is reported separately. Pass --include-overlay to see
it anyway (OSPF loses that one, which is the point of Table III's last row).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

REF = "OSPF/BGP"
OVERLAY = "H-RUCP-S+UAV"


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b); +1 means a dominates b completely.

    Reported for continuity with earlier runs. It treats the two samples as
    independent, so for a paired design the matched-pairs rank-biserial
    correlation below is the effect size that belongs with the signed-rank
    test actually performed."""
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[None, :]
    return float((a > b).mean() - (a < b).mean())


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation for a Wilcoxon signed-rank test.

    r = (W+ - W-) / (W+ + W-), where W+ and W- are the sums of ranks of the
    positive and negative differences, ranked by |d| with zeros dropped and
    ties averaged. +1 means every pair favours the first condition. This is
    the effect size that pairs with scipy.stats.wilcoxon."""
    d = np.asarray(d, float)
    d = d[d != 0.0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))            # average ranks for ties
    wp = float(ranks[d > 0].sum())
    wn = float(ranks[d < 0].sum())
    tot = wp + wn
    return 0.0 if tot == 0 else (wp - wn) / tot


def ceil_sig(x: float, n: int = 3) -> float:
    """Round UP to n significant figures.

    A p-value printed with plain rounding can understate itself: 1.024e-07
    formatted as %.2e reads 1.02e-07, and a manuscript then claims
    "p <= 1.02e-07", which is false. Always round a reported upper bound away
    from zero."""
    if x <= 0:
        return x
    e = math.floor(math.log10(x))
    f = 10 ** (n - 1 - e)
    return math.ceil(x * f) / f


def effect_label(d: float) -> str:
    ad = abs(d)
    return ("negligible" if ad < 0.147 else
            "small" if ad < 0.33 else
            "medium" if ad < 0.474 else "large")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True,
                    help="raw per-seed CSV, e.g. results/wcl/raw_targeted_K4_d0.40.csv")
    ap.add_argument("--metric", default="delivery_pct")
    ap.add_argument("--include-overlay", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="method names to leave out of the comparison family; "
                         "Holm is then corrected over the methods that remain, "
                         "which is what the paper must report")
    ap.add_argument("--out", default=None,
                    help="optional path for a LaTeX fragment")
    a = ap.parse_args()

    df = pd.read_csv(a.raw)
    if REF not in set(df["method"]):
        sys.exit(f"{REF} not present in {a.raw}")

    wide = df.pivot(index="seed", columns="method", values=a.metric).dropna(
        subset=[REF])
    ref = wide[REF].to_numpy(float)
    n = len(ref)

    others = [m for m in wide.columns if m != REF]
    if not a.include_overlay:
        others = [m for m in others if m != OVERLAY]
    if a.exclude:
        missing = [m for m in a.exclude if m not in others]
        if missing:
            print(f"warning: --exclude names not present: {missing}")
        others = [m for m in others if m not in a.exclude]

    rows = []
    for m in others:
        v = wide[m].to_numpy(float)
        ok = ~np.isnan(v)
        d = ref[ok] - v[ok]
        # a zero difference carries no sign information; Wilcoxon drops them
        if np.allclose(d, 0.0):
            p = 1.0
        else:
            p = float(wilcoxon(d, alternative="two-sided",
                               zero_method="wilcox").pvalue)
        rows.append({"method": m, "n": int(ok.sum()),
                     "mean_ospf": float(ref[ok].mean()),
                     "mean_other": float(v[ok].mean()),
                     "delta": float(d.mean()),
                     "wins": int((d > 0).sum()),
                     "p_raw": p,
                     "rank_biserial": rank_biserial(d),
                     "cliffs_delta": cliffs_delta(ref[ok], v[ok])})

    # Holm, with the running-maximum monotonicity correction
    rows.sort(key=lambda r: r["p_raw"])
    k = len(rows)
    running = 0.0
    for i, r in enumerate(rows):
        running = max(running, min(1.0, (k - i) * r["p_raw"]))
        r["p_holm"] = running
        r["reject"] = running < 0.05
        r["effect"] = effect_label(r["cliffs_delta"])

    out = pd.DataFrame(rows)[["method", "n", "mean_ospf", "mean_other",
                              "delta", "wins", "p_raw", "p_holm",
                              "rank_biserial", "cliffs_delta", "effect",
                              "reject"]]
    print(f"\nPaired comparison: {REF} vs each static SDN configuration")
    print(f"metric = {a.metric}, n = {n} seeds, family size = {k}\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    beaten = out[out["delta"] > 0]
    print(f"\n{REF} delivers more than {len(beaten)}/{k} configurations; "
          f"{int((out['reject'] & (out['delta'] > 0)).sum())} of those at "
          f"p_Holm < 0.05.")
    if len(beaten) == k and (out["reject"] | (out["p_raw"] > 0.05)).all():
        worst = out.loc[out["p_holm"].idxmax()]
        print(f"Weakest link in the claim: {worst['method']} "
              f"(delta = {worst['delta']:+.2f} pp, "
              f"p_Holm = {worst['p_holm']:.3g}, "
              f"Cliff's delta = {worst['cliffs_delta']:+.2f})")

    # --- sentence to paste into Section V-A ------------------------------
    print("\n--- text for Section V-A ---")
    if len(beaten) < k:
        lost = ", ".join(out.loc[out["delta"] <= 0, "method"])
        print(f"The inversion does NOT hold on this scenario: {REF} is not "
              f"ahead of {lost}. Do not write the dominance sentence; report "
              f"the means and say the strategies are not separated.")
    else:
        pmax = ceil_sig(float(out["p_holm"].max()))
        rmin = float(out["rank_biserial"].abs().min())
        dmin = float(out["cliffs_delta"].min())
        sig = "all" if bool(out["reject"].all()) else "some"
        print(f"OSPF/BGP is ahead of all {k} static software-defined "
              f"configurations on the paired differences, {sig} significant "
              f"after Holm correction "
              f"($p_{{\\mathrm{{Holm}}}}\\le{pmax:.3g}$, rank-biserial "
              f"$|r|\\ge{rmin:.2f}$; Cliff's $\\delta\\ge{dmin:.2f}$).")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        out.to_csv(a.out, index=False)
        print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
