"""Public contracts for ferrite physical bounds gating and anomaly downweighting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MagnetGatePolicy:
    """Physical bounds and downweighting parameters for rotary kiln magnetic probes."""

    hcj_min_ka_m: float = 160.0
    hcj_max_ka_m: float = 360.0
    longtail_grades: tuple[str, ...] = ("La-Co", "La-Co-Ca")
    longtail_hcj_min_ka_m: float = 340.0
    longtail_hcj_max_ka_m: float = 450.0
    longtail_min_weight: float = 0.85
    probe_spike_delta_ka_m: float = 85.0
    probe_spike_downweight: float = 0.20
    accretion_rpm_floor: float = 0.45
    accretion_rpm_ceiling: float = 2.40
    accretion_downweight: float = 0.25
    max_shard_quarantine_ratio: float = 0.35
    # --- Batch-level magnetic screening circuit breaker thresholds ---
    # A boat with >= sparse_missing_channel_count unmeasured channels is "high-missing".
    sparse_missing_channel_count: int = 3
    # Batch-wide fraction of active boats whose four probe channels are all missing (blind zone).
    max_blind_ratio: float = 0.10
    # Batch-wide fraction of active boats flagged high-missing (includes fully blind boats).
    max_high_missing_ratio: float = 0.25
    # Batch-wide fraction of active boats whose drum-rpm signal is disconnected/None.
    max_rpm_blackout_ratio: float = 0.20

    def to_dict(self) -> dict[str, Any]:
        return {
            "hcj_min_ka_m": self.hcj_min_ka_m,
            "hcj_max_ka_m": self.hcj_max_ka_m,
            "longtail_grades": list(self.longtail_grades),
            "longtail_hcj_min_ka_m": self.longtail_hcj_min_ka_m,
            "longtail_hcj_max_ka_m": self.longtail_hcj_max_ka_m,
            "longtail_min_weight": self.longtail_min_weight,
            "probe_spike_delta_ka_m": self.probe_spike_delta_ka_m,
            "probe_spike_downweight": self.probe_spike_downweight,
            "accretion_rpm_floor": self.accretion_rpm_floor,
            "accretion_rpm_ceiling": self.accretion_rpm_ceiling,
            "accretion_downweight": self.accretion_downweight,
            "max_shard_quarantine_ratio": self.max_shard_quarantine_ratio,
            "sparse_missing_channel_count": self.sparse_missing_channel_count,
            "max_blind_ratio": self.max_blind_ratio,
            "max_high_missing_ratio": self.max_high_missing_ratio,
            "max_rpm_blackout_ratio": self.max_rpm_blackout_ratio,
        }


@dataclass(frozen=True)
class RecordGateDecision:
    """Deterministic per-boat gating weight and disposition."""

    canonical_key: tuple[str, int, str]
    status: str
    weight: float
    reason: str
    missing_channels: int = 0
    rpm_blackout: bool = False


@dataclass(frozen=True)
class BatchGateReport:
    """Aggregated gating decisions across a batch or shard."""

    decisions: tuple[RecordGateDecision, ...]
    weights_by_key: dict[tuple[str, int, str], float]
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    longtail_preserved_count: int
    padded_count: int
    quarantine_ratio: float
    verdict: str
    high_missing_count: int = 0
    blind_count: int = 0
    rpm_blackout_count: int = 0
    high_missing_ratio: float = 0.0
    blind_ratio: float = 0.0
    rpm_blackout_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_count": self.accepted_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "longtail_preserved_count": self.longtail_preserved_count,
            "padded_count": self.padded_count,
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "verdict": self.verdict,
            "high_missing_count": self.high_missing_count,
            "blind_count": self.blind_count,
            "rpm_blackout_count": self.rpm_blackout_count,
            "high_missing_ratio": round(self.high_missing_ratio, 6),
            "blind_ratio": round(self.blind_ratio, 6),
            "rpm_blackout_ratio": round(self.rpm_blackout_ratio, 6),
        }


@dataclass(frozen=True)
class ShardHealthVerdict:
    """Post-reduction physical sanity verdict over merged coercivity aggregates."""

    verdict: str
    hcj_mean: float
    hcj_std: float
    quarantine_ratio: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "hcj_mean": round(self.hcj_mean, 6),
            "hcj_std": round(self.hcj_std, 6),
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ScreeningBreakerReport:
    """System-decided magnetic screening circuit-breaker verdict for one batch.

    When ``tripped`` is True the batch is contaminated/unobservable and the pipeline
    must not advance coercivity weights or mark the batch as committed.
    """

    tripped: bool
    active_count: int
    quarantined_count: int
    quarantine_ratio: float
    high_missing_count: int
    blind_count: int
    rpm_blackout_count: int
    high_missing_ratio: float
    blind_ratio: float
    rpm_blackout_ratio: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    blocked_boat_keys: tuple[tuple[str, int, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tripped": self.tripped,
            "active_count": self.active_count,
            "quarantined_count": self.quarantined_count,
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "high_missing_count": self.high_missing_count,
            "blind_count": self.blind_count,
            "rpm_blackout_count": self.rpm_blackout_count,
            "high_missing_ratio": round(self.high_missing_ratio, 6),
            "blind_ratio": round(self.blind_ratio, 6),
            "rpm_blackout_ratio": round(self.rpm_blackout_ratio, 6),
            "reasons": list(self.reasons),
            "blocked_boat_count": len(self.blocked_boat_keys),
        }
