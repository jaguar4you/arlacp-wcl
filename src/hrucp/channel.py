"""Physical-layer link model for the tactical wireless scenario.

Replaces the abstract per-link reliability r(e) of the earlier framework with an
SINR outage probability derived from propagation, fading and jamming geometry.
This is what makes the wireless channel -- not an assumed constant -- the origin
of every reliability figure the network layer consumes.

Ground-to-ground (G2G)
----------------------
Log-distance path loss with exponent eta_g over a Nakagami-m fading channel.
The desired power gain X is Gamma(m, 1/m) with E[X] = 1, so with deterministic
aggregate interference I and thermal noise N the outage probability is

    P_out = Pr[ Pbar_r X / (I + N) < gamma_th ]
          = Pr[ X < gamma_th (I+N) / Pbar_r ]
          = P(m, m*theta),      theta = gamma_th (I+N) / Pbar_r

where P(.,.) is the regularized *lower* incomplete gamma function. Hence

    r = 1 - P_out = Q(m, m*theta)                                    (eq. 1)

with Q the regularized upper incomplete gamma function (scipy gammaincc). This
is exact for integer and non-integer m and costs one special-function call per
link, so the whole topology is built in milliseconds.

A link is bidirectional, so it is usable only if both ends close. We therefore
evaluate the interference at the *worse* endpoint rather than at the midpoint.

Air-to-ground (A2G)
-------------------
Elevation-dependent LoS probability (Al-Hourani form)

    P_LoS(phi) = 1 / (1 + a exp(-b (phi - a))),   phi = atan(h / d_horiz) [deg]

with free-space path loss plus an excess term for each condition. The LoS
component is Rician with factor K, approximated by Nakagami-m using the standard
mapping m = (K+1)^2 / (2K+1); the NLoS component is Rayleigh (m = 1). The link
reliability is the LoS-probability mixture

    r = P_LoS * Q(m_LoS, .) + (1 - P_LoS) * Q(1, .)                  (eq. 2)

Two consequences matter for the paper and both are physical rather than assumed:
the aerial relay enjoys a strong near-free-space desired signal, which is why it
survives a jamming field that closes ground links; and a terrestrial jammer still
reaches it, which is why the ground-air failure correlation of Theorem 4 is a
parameter to be swept rather than a modelling convenience.

All powers are handled in dBm/dB and converted once at the boundary.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.special import gammaincc

__all__ = [
    "ChannelConfig",
    "dbm_to_mw",
    "mw_to_dbm",
    "fspl_db",
    "nakagami_reliability",
    "ground_reliability",
    "a2g_reliability",
    "rician_k_to_m",
]


# --------------------------------------------------------------------------
@dataclass
class ChannelConfig:
    """Physical-layer parameters.

    Defaults describe a dismounted L-band tactical data link opposed by
    man-portable standoff jammers, and are reported verbatim in the manuscript.
    """

    # --- carrier and receiver -------------------------------------------
    fc_ghz: float = 1.0            # carrier frequency
    bw_mhz: float = 5.0            # occupied bandwidth
    noise_figure_db: float = 6.0   # receiver noise figure
    gamma_th_db: float = 3.0       # SINR threshold for the coded waveform

    # --- transmitters ----------------------------------------------------
    tx_power_dbm: float = 37.0     # 5 W manpack radio
    uav_tx_power_dbm: float = 37.0
    ant_gain_db: float = 2.0       # combined Tx+Rx gain, omnidirectional

    # --- ground propagation ---------------------------------------------
    eta_ground: float = 3.0        # path-loss exponent, vegetated terrain
    m_ground: float = 2.0          # Nakagami shape for G2G
    shadowing_db: float = 0.0      # optional log-normal sigma (0 disables)

    # --- jammers ----------------------------------------------------------
    jam_power_dbm: float = 30.0    # 1 W standoff emitter
    eta_jam_ground: float = 3.0    # jammer-to-ground-node exponent
    eta_jam_air: float = 2.2       # jammer-to-UAV exponent (elevated, near LoS)
    jam_elev_discrim_db: float = 6.0   # terrestrial jammer antenna discrimination
                                       # against an airborne receiver
    jam_min_dist_m: float = 50.0       # emitters are not co-located with nodes;
                                       # floors the near-field singularity

    # --- aerial segment ----------------------------------------------------
    uav_altitude_m: float = 1000.0
    a2g_a: float = 4.88            # Al-Hourani LoS constants, suburban/rural
    a2g_b: float = 0.43
    excess_los_db: float = 0.1
    excess_nlos_db: float = 21.0
    rician_k_db: float = 10.0      # LoS Rician factor

    # --- numerical guards --------------------------------------------------
    d_min_m: float = 1.0           # reference distance; also clamps d -> 0
    r_min: float = 1e-3            # never return an exactly-zero reliability
    r_max: float = 1.0 - 1e-6


# --------------------------------------------------------------------------
# unit helpers
# --------------------------------------------------------------------------
def dbm_to_mw(x_dbm: float | np.ndarray) -> float | np.ndarray:
    return 10.0 ** (np.asarray(x_dbm, dtype=float) / 10.0)


def mw_to_dbm(x_mw: float | np.ndarray) -> float | np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(x_mw, dtype=float), 1e-300))


def noise_dbm(cfg: ChannelConfig) -> float:
    """Thermal noise floor: -174 dBm/Hz + 10log10(B) + NF."""
    return -174.0 + 10.0 * math.log10(cfg.bw_mhz * 1e6) + cfg.noise_figure_db


def fspl_db(d_m: float | np.ndarray, fc_ghz: float) -> float | np.ndarray:
    """Free-space path loss in dB at distance d (m) and carrier fc (GHz)."""
    d = np.maximum(np.asarray(d_m, dtype=float), 1.0)
    # 20log10(4 pi d f / c) = 32.44 + 20log10(d[km]) + 20log10(f[MHz])
    return 32.44 + 20.0 * np.log10(d / 1000.0) + 20.0 * np.log10(fc_ghz * 1000.0)


def rician_k_to_m(k_db: float) -> float:
    """Nakagami shape equivalent to a Rician factor K (standard mapping)."""
    k = 10.0 ** (k_db / 10.0)
    return (k + 1.0) ** 2 / (2.0 * k + 1.0)


# --------------------------------------------------------------------------
# outage
# --------------------------------------------------------------------------
def nakagami_reliability(sinr_lin: float | np.ndarray, m: float,
                         gamma_th_lin: float) -> float | np.ndarray:
    """Eq. (1): success probability of a Nakagami-m link at mean SINR.

    `sinr_lin` is the *mean* SINR in linear scale (fading averaged out of the
    desired term); the fading randomness is what the incomplete gamma integrates.
    """
    sinr = np.maximum(np.asarray(sinr_lin, dtype=float), 1e-12)
    theta = gamma_th_lin / sinr
    return gammaincc(m, m * theta)


# --------------------------------------------------------------------------
# path loss with log-distance model
# --------------------------------------------------------------------------
def _logdist_pl_db(d_m: float | np.ndarray, eta: float, cfg: ChannelConfig
                   ) -> float | np.ndarray:
    """PL(d) = PL(d0) + 10 eta log10(d/d0), with d0 = 1 m and FSPL at d0."""
    d = np.maximum(np.asarray(d_m, dtype=float), cfg.d_min_m)
    pl0 = fspl_db(cfg.d_min_m, cfg.fc_ghz)
    return pl0 + 10.0 * eta * np.log10(d / cfg.d_min_m)


def _jammer_power_at_ground_mw(pos_m: np.ndarray, jammers_m: np.ndarray,
                               cfg: ChannelConfig) -> float:
    """Aggregate received jamming power (mW) at a ground point."""
    if jammers_m is None or len(jammers_m) == 0:
        return 0.0
    d = np.maximum(np.linalg.norm(jammers_m - pos_m[None, :], axis=1),
                   cfg.jam_min_dist_m)
    pl = _logdist_pl_db(d, cfg.eta_jam_ground, cfg)
    return float(np.sum(dbm_to_mw(cfg.jam_power_dbm + cfg.ant_gain_db - pl)))


def _jammer_power_at_air_mw(pos_m: np.ndarray, alt_m: float,
                            jammers_m: np.ndarray, cfg: ChannelConfig) -> float:
    """Aggregate received jamming power (mW) at an airborne point.

    Uses the 3-D separation and a lower exponent (the elevated path is closer to
    free space), offset by the elevation discrimination of a jammer antenna that
    is designed for terrestrial coverage.
    """
    if jammers_m is None or len(jammers_m) == 0:
        return 0.0
    dh = np.linalg.norm(jammers_m - pos_m[None, :], axis=1)
    d3 = np.maximum(np.sqrt(dh ** 2 + alt_m ** 2), cfg.jam_min_dist_m)
    pl = _logdist_pl_db(d3, cfg.eta_jam_air, cfg)
    return float(np.sum(dbm_to_mw(
        cfg.jam_power_dbm + cfg.ant_gain_db - cfg.jam_elev_discrim_db - pl)))


# --------------------------------------------------------------------------
# public link-reliability functions
# --------------------------------------------------------------------------
def ground_reliability(pos_u_km: Sequence[float], pos_v_km: Sequence[float],
                       jammers_km: np.ndarray | None,
                       cfg: ChannelConfig) -> float:
    """Reliability of a bidirectional G2G link under the jamming field.

    Both directions must close, so interference is taken at the worse endpoint.
    """
    pu = np.asarray(pos_u_km, dtype=float) * 1000.0
    pv = np.asarray(pos_v_km, dtype=float) * 1000.0
    jm = (np.asarray(jammers_km, dtype=float) * 1000.0
          if jammers_km is not None and len(jammers_km) else np.empty((0, 2)))

    d = float(np.linalg.norm(pu - pv))
    pl = float(_logdist_pl_db(d, cfg.eta_ground, cfg))
    pr_mw = float(dbm_to_mw(cfg.tx_power_dbm + cfg.ant_gain_db - pl))

    n_mw = float(dbm_to_mw(noise_dbm(cfg)))
    i_u = _jammer_power_at_ground_mw(pu, jm, cfg)
    i_v = _jammer_power_at_ground_mw(pv, jm, cfg)
    i_mw = max(i_u, i_v)                      # worse endpoint governs the link

    sinr = pr_mw / (i_mw + n_mw)
    gth = 10.0 ** (cfg.gamma_th_db / 10.0)
    r = float(nakagami_reliability(sinr, cfg.m_ground, gth))
    return float(np.clip(r, cfg.r_min, cfg.r_max))


def a2g_reliability(pos_uav_km: Sequence[float], pos_node_km: Sequence[float],
                    jammers_km: np.ndarray | None,
                    cfg: ChannelConfig) -> float:
    """Reliability of an air-to-ground link, mixed over the LoS probability."""
    pa = np.asarray(pos_uav_km, dtype=float) * 1000.0
    pg = np.asarray(pos_node_km, dtype=float) * 1000.0
    jm = (np.asarray(jammers_km, dtype=float) * 1000.0
          if jammers_km is not None and len(jammers_km) else np.empty((0, 2)))

    h = cfg.uav_altitude_m
    dh = float(np.linalg.norm(pa - pg))
    d3 = math.sqrt(dh ** 2 + h ** 2)

    phi = math.degrees(math.atan2(h, max(dh, 1.0)))
    p_los = 1.0 / (1.0 + cfg.a2g_a * math.exp(-cfg.a2g_b * (phi - cfg.a2g_a)))
    p_los = float(np.clip(p_los, 0.0, 1.0))

    fspl = float(fspl_db(d3, cfg.fc_ghz))
    pr_los = float(dbm_to_mw(cfg.uav_tx_power_dbm + cfg.ant_gain_db
                             - fspl - cfg.excess_los_db))
    pr_nlos = float(dbm_to_mw(cfg.uav_tx_power_dbm + cfg.ant_gain_db
                              - fspl - cfg.excess_nlos_db))

    n_mw = float(dbm_to_mw(noise_dbm(cfg)))
    # interference at the two ends of the aerial link: the airborne receiver and
    # the ground receiver; again the worse one governs
    i_air = _jammer_power_at_air_mw(pa, h, jm, cfg)
    i_gnd = _jammer_power_at_ground_mw(pg, jm, cfg)

    gth = 10.0 ** (cfg.gamma_th_db / 10.0)
    m_los = rician_k_to_m(cfg.rician_k_db)

    r_los = min(
        float(nakagami_reliability(pr_los / (i_air + n_mw), m_los, gth)),
        float(nakagami_reliability(pr_los / (i_gnd + n_mw), m_los, gth)))
    r_nlos = min(
        float(nakagami_reliability(pr_nlos / (i_air + n_mw), 1.0, gth)),
        float(nakagami_reliability(pr_nlos / (i_gnd + n_mw), 1.0, gth)))

    r = p_los * r_los + (1.0 - p_los) * r_nlos
    return float(np.clip(r, cfg.r_min, cfg.r_max))


# --------------------------------------------------------------------------
# calibration report (used by scripts/calibrate_channel.py)
# --------------------------------------------------------------------------
def link_budget_table(cfg: ChannelConfig,
                      distances_km: Iterable[float] = (0.3, 0.6, 0.9, 1.2, 1.55),
                      standoff_km: Iterable[float] = (0.5, 1.0, 1.5, 2.0, 3.0, None)
                      ) -> Tuple[list, list]:
    """Link budgets on an unambiguous geometry.

    The link runs along the x-axis and the emitter sits on the perpendicular
    bisector at `standoff` km from the link midpoint, so the reported standoff
    is the emitter's distance from the link itself. `None` means no emitter.
    Returns (g2g_rows, a2g_rows) of (length, standoff, mean SINR dB, r).
    """
    g_rows, a_rows = [], []
    n_mw = float(dbm_to_mw(noise_dbm(cfg)))

    for d in distances_km:
        pu, pv = (0.0, 0.0), (d, 0.0)
        for off in standoff_km:
            jam = None if off is None else np.array([[d / 2.0, off]])
            r = ground_reliability(pu, pv, jam, cfg)
            pl = float(_logdist_pl_db(d * 1000.0, cfg.eta_ground, cfg))
            pr = float(dbm_to_mw(cfg.tx_power_dbm + cfg.ant_gain_db - pl))
            jm = (np.empty((0, 2)) if jam is None else jam * 1000.0)
            i_mw = max(_jammer_power_at_ground_mw(np.array(pu) * 1000.0, jm, cfg),
                       _jammer_power_at_ground_mw(np.array(pv) * 1000.0, jm, cfg))
            g_rows.append((d, off, float(mw_to_dbm(pr / (i_mw + n_mw))), r))

    for d in (0.5, 1.0, 2.0, 3.0, 4.2):
        pa, pg = (0.0, 0.0), (d, 0.0)
        for off in standoff_km:
            jam = None if off is None else np.array([[d / 2.0, off]])
            a_rows.append((d, off, float("nan"),
                           a2g_reliability(pa, pg, jam, cfg)))
    return g_rows, a_rows
