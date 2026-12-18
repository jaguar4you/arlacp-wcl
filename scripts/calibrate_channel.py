"""Report the physical-layer link budget and the realised reliability field.

Produces the numbers behind Table I of the letter and verifies that the SINR
outage model yields a usable reliability distribution before any experiment is
re-run. Run this first after changing any channel parameter.

    python scripts\\calibrate_channel.py --seeds 20 --out results\\channel
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hrucp import channel as chan
from hrucp.config import TopologyConfig
from hrucp.topology import build_taor_rgg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results/channel")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = TopologyConfig()
    ch = cfg.channel

    # ---- 1. link budget ------------------------------------------------
    print("=== Link budget ===")
    print(f"carrier {ch.fc_ghz:.2f} GHz, bandwidth {ch.bw_mhz:.1f} MHz, "
          f"noise floor {chan.noise_dbm(ch):.1f} dBm")
    print(f"Tx {ch.tx_power_dbm:.0f} dBm, SINR threshold {ch.gamma_th_db:.1f} dB, "
          f"ground exponent {ch.eta_ground:.1f}, Nakagami m = {ch.m_ground:.1f}")
    print(f"emitter {ch.jam_power_dbm:.0f} dBm, exponent {ch.eta_jam_ground:.1f} "
          f"(ground) / {ch.eta_jam_air:.1f} (air), "
          f"elevation discrimination {ch.jam_elev_discrim_db:.0f} dB")
    print(f"UAV altitude {ch.uav_altitude_m:.0f} m, Rician K {ch.rician_k_db:.0f} dB "
          f"-> Nakagami m = {chan.rician_k_to_m(ch.rician_k_db):.2f}")

    g_rows, a_rows = chan.link_budget_table(ch)
    g = pd.DataFrame(g_rows, columns=["length_km", "standoff_km", "sinr_db", "r"])
    aa = pd.DataFrame(a_rows, columns=["length_km", "standoff_km", "sinr_db", "r"])
    g.to_csv(os.path.join(a.out, "link_budget_g2g.csv"), index=False)
    aa.to_csv(os.path.join(a.out, "link_budget_a2g.csv"), index=False)

    print("\n--- G2G reliability: rows = link length (km), "
          "cols = emitter standoff (km) ---")
    print(g.pivot_table(index="length_km", columns="standoff_km",
                        values="r", dropna=False).round(3).to_string())
    print("\n--- A2G reliability ---")
    print(aa.pivot_table(index="length_km", columns="standoff_km",
                         values="r", dropna=False).round(3).to_string())

    # ---- 2. realised field over generated topologies --------------------
    rows = []
    for seed in range(a.seeds):
        G = build_taor_rgg(cfg, np.random.default_rng(seed))
        for u, v, e in G.edges(data=True):
            rows.append({"seed": seed, "kind": e["kind"], "r": e["r"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "realised_reliability.csv"), index=False)

    print(f"\n=== Realised reliability field ({a.seeds} "
          f"topologies) ===")
    summ = (df.assign(seg=np.where(df["kind"] == "uav", "A2G", "G2G"))
              .groupby("seg")["r"]
              .agg(n="count", mean="mean",
                   p05=lambda x: np.percentile(x, 5),
                   p50="median",
                   p95=lambda x: np.percentile(x, 95))
              .round(4))
    summ["frac_below_0.7"] = (df.assign(seg=np.where(df["kind"] == "uav",
                                                     "A2G", "G2G"))
                                .groupby("seg")["r"]
                                .apply(lambda x: float((x < 0.7).mean()))
                                .round(4))
    print(summ.to_string())
    summ.to_csv(os.path.join(a.out, "realised_summary.csv"))

    gl = df[df["kind"] != "uav"]["r"]
    print("\nSanity checks")
    print(f"  G2G links with r < 0.7 (jamming-suppressed): "
          f"{100 * (gl < 0.7).mean():.1f}%  "
          f"[target 15-25% for a comparable operating point]")
    print(f"  G2G median reliability: {gl.median():.3f}  [target 0.93-0.99]")
    al = df[df["kind"] == "uav"]["r"]
    print(f"  A2G mean reliability:   {al.mean():.3f}  [target 0.95-1.00]")
    print(f"\nWritten to {a.out}/")


if __name__ == "__main__":
    main()
