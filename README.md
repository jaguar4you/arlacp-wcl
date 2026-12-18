# AR-LACP — Online Controller Relocation for Jammed Tactical Networks

Simulator, configurations and per-seed outputs for

> J. Cho, "When Optimal Controller Placement Is Self-Defeating: Online
> Relocation for Jammed Tactical Networks," *IEEE Wireless Communications
> Letters* (under review).

Every number in the letter is produced by one of the five scripts below and is
also included as a committed CSV under `results/`, so the tables can be checked
without re-running anything.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Python 3.12. No GPU is required: the letter's experiments are CPU-only.

## Reproducing each number

| Letter | Script | Output under `results/` |
|---|---|---|
| Section II-D reliability field (median *r* = 0.970, 19.3 % below 0.7, aerial 0.993) | `calibrate_channel.py` | `realised_summary.csv`, `realised_reliability.csv` |
| Section III-B rank correlation and exposure (ρ<sub>s</sub> = −0.645; 0.744 / 0.844 / 0.894) | `exp_exposure.py` | `exposure_summary.csv`, `rank_correlation.csv`, `exposure_raw.csv` |
| Table I | `run_main.py` | `raw_targeted_K4_d0.40.csv`, `summary_targeted_K4_d0.40.csv` |
| Section V-A spatial band (20.77–20.99 %) | `run_main.py --threat spatial` | `raw_spatial_K4_d0.40.csv`, `summary_spatial_K4_d0.40.csv` |
| Section V-A paired tests (*p*<sub>Holm</sub>, rank-biserial) | `stat_inversion.py` | printed to stdout; reads `raw_targeted_K4_d0.40.csv` |
| Table II | `exp_arlacp.py` | `E2_summary_targeted.csv`, `E2_timeline_targeted.csv`, and the `_spatial` pair |

```bash
python scripts/calibrate_channel.py --out results
python scripts/exp_exposure.py      --seeds 40 --out results
python scripts/run_main.py          --seeds 30 --threat targeted --out results
python scripts/run_main.py          --seeds 30 --threat spatial   --out results
python scripts/exp_arlacp.py        --seeds 30 --events 25 --threat targeted --out results
python scripts/exp_arlacp.py        --seeds 30 --events 25 --threat spatial   --out results
python scripts/stat_inversion.py    results/raw_targeted_K4_d0.40.csv
```

Seeds are fixed, so a re-run reproduces the committed CSVs exactly.

## Method names: letter vs. code

The code predates the letter and uses internal keys. `run_main.py` writes the
code names; map them as follows.

| Table I row | Key in `results/raw_*.csv` | Placement function |
|---|---|---|
| Distributed routing | `OSPF/BGP` | none (hop-by-hop link-state) |
| Single central controller | `C-SDN` | `centralized` |
| Latency-optimal [3] | `KM-HSDN` | `k_median` |
| Multi-objective [8] | `CMOPHA` | `cmopha` |
| Placement + TDMA [10] | `CP-TDMA` | `cp_tdma` |
| Reliability-only [5] | `RCP` | `rcp` |
| Proposed, static placement | `H-RUCP-S` | `rw_lacp` |
| Proposed + aerial data overlay | `H-RUCP-S+UAV` | `rw_lacp`, overlay on the data plane |

In `results/E2_*.csv`, `Static` is the proposed static placement and
`Static-RCP` is the `Reliability-only` row of Table II.

## What the scripts emit that the letter does not use

These are retained so the committed CSVs are byte-identical to the runs behind
the tables. **The letter makes no claim about any of them.**

- `run_main.py` emits a `DRSIR` row, and `REGISTRY` offers `Rand-HSDN`,
  `KC-HSDN` and `RW-LACP-C`.
- `run_main.py` prints a section headed *"Theorem 1: decoupling gap"* and writes
  `theorem1_*.csv`. That is a result of a longer journal version in preparation
  and is unrelated to Proposition 1 of this letter, which is the static
  frontier of Section III.
- `src/hrucp/placement.py` carries `decoupling_gap`, `rw_lacp_c`, `k_center` and
  `random_place` for the same reason.

## Two damage parameters

`ThreatConfig` carries two that move independently, which matters when reading
the captions:

- `targeted_fraction` — the share of highest-betweenness ground nodes removed.
  Table I uses the default `0.15`; `exp_arlacp.py` ramps it `0.05 → 0.25`.
- `damage` — surviving links keep reliability `r × (1 − 0.5 × damage)`
  (`failure.py`). Table I uses `0.40`, i.e. a factor `0.80`; `exp_arlacp.py`
  ramps `0.05 → 0.60`, i.e. `0.975 → 0.70`.

## Layout

```
src/hrucp/      channel, topology, failure, placement, routing, simulator, stats
scripts/        the five experiment drivers
results/        committed per-seed outputs behind every number in the letter
```

## License

MIT, see `LICENSE`.
