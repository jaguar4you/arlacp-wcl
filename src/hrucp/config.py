"""Configuration objects for the H-RUCP v2 simulation framework."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Tuple
import json

from .channel import ChannelConfig


@dataclass
class TopologyConfig:
    n_taor: int = 4
    taor_size_km: float = 5.0
    nodes_per_taor: int = 20
    uavs_per_taor: int = 1
    ground_range_km: float = 1.55
    gateway_range_km: float = 2.0
    uav_range_km: float = 4.2
    ground_bw_mbps: float = 45.0
    uav_bw_mbps: float = 20.0
    hop_latency_ms: float = 2.0
    uav_hop_latency_ms: float = 3.0
    # bimodal reliability: nominal links vs chronically jammed links
    rel_nominal: Tuple[float, float] = (0.94, 0.995)
    rel_jammed: Tuple[float, float] = (0.55, 0.80)
    jam_fraction: float = 0.22       # fallback (unclustered)
    n_jammers: int = 3               # spatially clustered EW emitters
    jammer_radius_km: float = 2.6
    uav_link_reliability: float = 0.965   # legacy fallback only

    # --- physical-layer model -------------------------------------------
    # When True, every link reliability r(e) is computed as an SINR outage
    # probability from the propagation, fading and jamming geometry
    # (see channel.py) instead of being drawn from the bands above. The bands
    # are retained only so the legacy abstract model can be reproduced.
    use_channel_model: bool = True
    channel: ChannelConfig = field(default_factory=ChannelConfig)


@dataclass
class ThreatConfig:
    """Threat model. mode in {'independent', 'spatial', 'targeted'}."""
    mode: str = "independent"
    damage: float = 0.40                 # T1: per-link cut probability
    n_strikes: int = 6                   # T2: number of impact points
    strike_radius_km: float = 1.6        # T2: lethal radius
    targeted_fraction: float = 0.15      # T3: fraction of high-centrality nodes removed
    uav_correlation: float = 0.0         # lambda in Theorem 4 (Gaussian copula)
    controller_kill_prob: float = 0.10    # probability an LC node itself is destroyed


@dataclass
class RoutingConfig:
    alpha: float = 0.25       # latency weight relative to -log r
    gamma: float = 2.5        # congestion penalty
    use_uav: bool = True
    cache_hit_rate: float = 0.35   # q in Theorem 5


@dataclass
class PlacementConfig:
    beta: float = 3.0
    capacity: float = float("inf")   # kappa; inf => non-binding
    ar_epsilon: float = 0.15         # AR-LACP lazy threshold
    migration_cost: float = 1.0      # M


@dataclass
class ExperimentConfig:
    seeds: int = 30
    snapshots: int = 40
    demands: int = 400
    topo: TopologyConfig = field(default_factory=TopologyConfig)
    threat: ThreatConfig = field(default_factory=ThreatConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
