"""Statistical comparison pipeline required by Q1 reviewers.

Procedure (Demsar 2006):
  1. Shapiro-Wilk normality check on paired differences
  2. Wilcoxon signed-rank test (paired, same seeds) against the proposed method
  3. Holm-Bonferroni correction across the family of comparisons
  4. Cliff's delta effect size with the standard magnitude thresholds
"""
from __future__ import annotations
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import shapiro, wilcoxon


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def magnitude(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        running = max(running, min(1.0, p * (m - i)))
        out[k] = {"p_raw": p, "p_holm": running,
                  "threshold": thr, "reject_H0": running < alpha}
    return out


def compare(results: Dict[str, List[float]], reference: str,
            alpha: float = 0.05, higher_is_better: bool = True) -> Dict:
    """Paired comparison of every method against `reference`."""
    ref = np.asarray(results[reference], float)
    raw_p, table = {}, {}
    for name, vals in results.items():
        if name == reference:
            continue
        v = np.asarray(vals, float)
        n = min(len(v), len(ref))
        diff = ref[:n] - v[:n]
        if np.allclose(diff, 0):
            p, normal = 1.0, True
        else:
            p = float(wilcoxon(ref[:n], v[:n]).pvalue)
            normal = bool(shapiro(diff).pvalue > 0.05) if 3 <= n <= 5000 else False
        d = cliffs_delta(ref[:n], v[:n])
        raw_p[name] = p
        table[name] = {"mean_ref": float(ref[:n].mean()),
                       "mean_other": float(v[:n].mean()),
                       "delta_mean": float(diff.mean()),
                       "cliffs_delta": d,
                       "effect": magnitude(d),
                       "normal_residuals": normal,
                       "favours_reference": (d > 0) == higher_is_better}
    corrected = holm(raw_p, alpha)
    for name in table:
        table[name].update(corrected[name])
    return table


def to_latex(table: Dict, reference: str, metric: str) -> str:
    """Emit the significance table for the manuscript."""
    lines = [r"\begin{tabular}{lrrrrl}", r"\hline",
             r"Baseline & mean & $\Delta$ & $p_{\mathrm{Holm}}$ & "
             r"Cliff's $\delta$ & effect \\", r"\hline"]
    for name, r in sorted(table.items(), key=lambda kv: kv[1]["p_holm"]):
        star = "$^{*}$" if r["reject_H0"] else ""
        lines.append(
            f"{name} & {r['mean_other']:.2f} & {r['delta_mean']:+.2f} & "
            f"{r['p_holm']:.2e}{star} & {r['cliffs_delta']:+.3f} & {r['effect']} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)
