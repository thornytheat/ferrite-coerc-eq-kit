"""Service implementation for physical bounds gating and high-coercivity long-tail protection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ferrite_coerc_eq.hysteresis_sum.contracts import HysteresisAggregate
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow, NormalizedShard

from .contracts import BatchGateReport, MagnetGatePolicy, RecordGateDecision, ScreeningBreakerReport, ShardHealthVerdict


def load_gate_policy(config_path: str | Path | None = None) -> MagnetGatePolicy:
    """Load magnetic probe gate bounds from config/flux_bounds.json if available."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "flux_bounds.json"
    if not candidate.is_file():
        return MagnetGatePolicy()
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return MagnetGatePolicy(
        hcj_min_ka_m=float(raw.get("hcj_min_ka_m", 160.0)),
        hcj_max_ka_m=float(raw.get("hcj_max_ka_m", 360.0)),
        longtail_grades=tuple(str(g) for g in raw.get("longtail_grades", ("La-Co", "La-Co-Ca"))),
        longtail_hcj_min_ka_m=float(raw.get("longtail_hcj_min_ka_m", 340.0)),
        longtail_hcj_max_ka_m=float(raw.get("longtail_hcj_max_ka_m", 450.0)),
        longtail_min_weight=float(raw.get("longtail_min_weight", 0.85)),
        probe_spike_delta_ka_m=float(raw.get("probe_spike_delta_ka_m", 85.0)),
        probe_spike_downweight=float(raw.get("probe_spike_downweight", 0.20)),
        accretion_rpm_floor=float(raw.get("accretion_rpm_floor", 0.45)),
        accretion_rpm_ceiling=float(raw.get("accretion_rpm_ceiling", 2.40)),
        accretion_downweight=float(raw.get("accretion_downweight", 0.25)),
        max_shard_quarantine_ratio=float(raw.get("max_shard_quarantine_ratio", 0.35)),
        sparse_missing_channel_count=int(raw.get("sparse_missing_channel_count", 3)),
        max_blind_ratio=float(raw.get("max_blind_ratio", 0.10)),
        max_high_missing_ratio=float(raw.get("max_high_missing_ratio", 0.25)),
        max_rpm_blackout_ratio=float(raw.get("max_rpm_blackout_ratio", 0.20)),
    )


class MagnetGateService:
    """Evaluates per-boat magnetic probe anomalies while preserving doped long-tail powder."""

    def __init__(self, policy: MagnetGatePolicy | None = None) -> None:
        self._policy = policy if policy is not None else load_gate_policy()

    @property
    def policy(self) -> MagnetGatePolicy:
        return self._policy

    def evaluate_row(self, row: NormalizedOxideRow, policy: MagnetGatePolicy | None = None) -> RecordGateDecision:
        """Assign an order-invariant weight and disposition to a single normalized row."""
        pol = policy or self._policy
        key = row.canonical_key()
        if not row.is_active:
            return RecordGateDecision(key, "padded", 0.0, "empty_or_padded_boat")

        hcj = row.hcj_ka_m
        missing_count = sum(1 for flag in row.missing_mask if flag)
        blind = missing_count >= 4
        high_missing = missing_count >= pol.sparse_missing_channel_count
        # A disconnected drum-rpm probe (None / non-finite) is itself an accretion blind spot:
        # it must never silently read as "rpm within bounds".
        rpm = row.raw_drum_rpm
        rpm_blackout = rpm is None or not math.isfinite(rpm)
        accretion_oob = (not rpm_blackout) and (rpm < pol.accretion_rpm_floor or rpm > pol.accretion_rpm_ceiling)
        is_laco = row.dopant_grade in pol.longtail_grades

        if not math.isfinite(hcj) or hcj <= 0.0 or hcj < pol.hcj_min_ka_m:
            return RecordGateDecision(key, "quarantined", 0.0, "hcj_below_physical_floor", missing_count, rpm_blackout)
        if hcj > pol.longtail_hcj_max_ka_m:
            return RecordGateDecision(key, "quarantined", 0.0, "hcj_above_physical_ceiling", missing_count, rpm_blackout)

        # High-missing / fully blind boats are unobservable. La-Co doping never grants a
        # pass-through: missingness and rpm blackouts are quarantined before long-tail review.
        if blind:
            reason = "laco_blind_probe_quarantined" if is_laco else "blind_probe_all_channels_missing"
            return RecordGateDecision(key, "quarantined", 0.0, reason, missing_count, rpm_blackout)
        if high_missing:
            reason = "laco_high_missing_quarantined" if is_laco else "high_missing_sensor_channels"
            return RecordGateDecision(key, "quarantined", 0.0, reason, missing_count, rpm_blackout)
        if rpm_blackout:
            reason = "laco_rpm_blackout_quarantined" if is_laco else "drum_rpm_signal_blackout"
            return RecordGateDecision(key, "quarantined", 0.0, reason, missing_count, rpm_blackout)

        if is_laco and pol.longtail_hcj_min_ka_m <= hcj <= pol.longtail_hcj_max_ka_m:
            if accretion_oob:
                return RecordGateDecision(key, "downweighted", max(pol.accretion_downweight, 0.35), "longtail_with_kiln_accretion", missing_count, False)
            return RecordGateDecision(key, "longtail_preserved", max(pol.longtail_min_weight, 0.90), "high_coercivity_laco_preserved", missing_count, False)

        if hcj > pol.hcj_max_ka_m:
            if (hcj - pol.hcj_max_ka_m) > pol.probe_spike_delta_ka_m:
                return RecordGateDecision(key, "quarantined", 0.0, "probe_spike_exceeded", missing_count, False)
            return RecordGateDecision(key, "downweighted", pol.probe_spike_downweight, "probe_spike_downweighted", missing_count, False)
        if accretion_oob:
            return RecordGateDecision(key, "downweighted", pol.accretion_downweight, "kiln_wall_accretion_rpm", missing_count, False)
        return RecordGateDecision(key, "accepted", 1.0, "nominal", missing_count, False)

    def evaluate_rows(self, rows: Sequence[NormalizedOxideRow], policy: MagnetGatePolicy | None = None) -> BatchGateReport:
        """Evaluate all rows in canonical order and summarize gate disposition counts."""
        pol = policy or self._policy
        decisions: list[RecordGateDecision] = []
        weights_by_key: dict[tuple[str, int, str], float] = {}
        counts = {"accepted": 0, "downweighted": 0, "quarantined": 0, "longtail_preserved": 0, "padded": 0}

        for row in sorted(rows, key=lambda r: r.canonical_key()):
            dec = self.evaluate_row(row, pol)
            decisions.append(dec)
            counts[dec.status] += 1
            if dec.status != "padded":
                weights_by_key[dec.canonical_key] = dec.weight

        active_total = counts["accepted"] + counts["downweighted"] + counts["quarantined"] + counts["longtail_preserved"]
        q_ratio = (counts["quarantined"] / active_total) if active_total > 0 else 0.0
        if active_total == 0:
            verdict = "empty_active_batch"
        elif q_ratio > pol.max_shard_quarantine_ratio:
            verdict = "quarantined_shard"
        elif counts["quarantined"] > 0 or counts["downweighted"] > 0:
            verdict = "degraded"
        else:
            verdict = "pass"

        active_decisions = [d for d in decisions if d.status != "padded"]
        high_missing = sum(1 for d in active_decisions if d.missing_channels >= pol.sparse_missing_channel_count)
        blind = sum(1 for d in active_decisions if d.missing_channels >= 4)
        rpm_blackout = sum(1 for d in active_decisions if d.rpm_blackout)
        denom = float(len(active_decisions)) if active_decisions else 0.0

        return BatchGateReport(
            tuple(decisions), weights_by_key, counts["accepted"], counts["downweighted"],
            counts["quarantined"], counts["longtail_preserved"], counts["padded"], q_ratio, verdict,
            high_missing, blind, rpm_blackout,
            (high_missing / denom) if denom else 0.0,
            (blind / denom) if denom else 0.0,
            (rpm_blackout / denom) if denom else 0.0,
        )

    def evaluate_shards(self, shards: Sequence[NormalizedShard], policy: MagnetGatePolicy | None = None) -> BatchGateReport:
        return self.evaluate_rows([row for shard in shards for row in shard.rows], policy=policy)

    def evaluate_screening_breaker(
        self,
        gate_report: BatchGateReport,
        policy: MagnetGatePolicy | None = None,
    ) -> ScreeningBreakerReport:
        """System-level circuit breaker: decide whether a contaminated batch must be blocked.

        The breaker trips deterministically when probe-wide quarantine ratio, blind-zone
        ratio, high-missing ratio, or drum-rpm blackout ratio exceeds the pinned policy.
        Tripped batches must never advance coercivity weights nor be marked committed.
        """
        pol = policy or self._policy
        active_total = (
            gate_report.accepted_count + gate_report.downweighted_count
            + gate_report.quarantined_count + gate_report.longtail_preserved_count
        )
        reasons: list[str] = []
        if active_total > 0 and gate_report.quarantine_ratio > pol.max_shard_quarantine_ratio:
            reasons.append("quarantine_ratio_exceeds_shard_limit")
        if gate_report.blind_ratio > pol.max_blind_ratio:
            reasons.append("blind_probe_ratio_exceeds_limit")
        if gate_report.high_missing_ratio > pol.max_high_missing_ratio:
            reasons.append("high_missing_ratio_exceeds_limit")
        if gate_report.rpm_blackout_ratio > pol.max_rpm_blackout_ratio:
            reasons.append("rpm_blackout_ratio_exceeds_limit")
        if active_total == 0:
            reasons.append("no_active_samples_after_gating")

        blocked_keys = tuple(
            d.canonical_key
            for d in gate_report.decisions
            if d.status == "quarantined"
        )
        return ScreeningBreakerReport(
            tripped=bool(reasons),
            active_count=active_total,
            quarantined_count=gate_report.quarantined_count,
            quarantine_ratio=gate_report.quarantine_ratio,
            high_missing_count=gate_report.high_missing_count,
            blind_count=gate_report.blind_count,
            rpm_blackout_count=gate_report.rpm_blackout_count,
            high_missing_ratio=gate_report.high_missing_ratio,
            blind_ratio=gate_report.blind_ratio,
            rpm_blackout_ratio=gate_report.rpm_blackout_ratio,
            reasons=tuple(reasons),
            blocked_boat_keys=blocked_keys,
        )

    def assess_aggregate_health(
        self,
        aggregate: HysteresisAggregate,
        gate_report: BatchGateReport,
        policy: MagnetGatePolicy | None = None,
    ) -> ShardHealthVerdict:
        """Validate post-reduction coercivity aggregate against physical operating bounds."""
        pol = policy or self._policy
        warnings: list[str] = []
        hcj_mean, hcj_std = aggregate.hcj_metrics.mean, aggregate.hcj_metrics.std

        if aggregate.active_count == 0:
            warnings.append("no_active_samples_after_gating")
        else:
            if hcj_mean < pol.hcj_min_ka_m or hcj_mean > pol.longtail_hcj_max_ka_m:
                warnings.append("aggregate_hcj_mean_out_of_physical_envelope")
            if hcj_std > pol.probe_spike_delta_ka_m:
                warnings.append("elevated_coercivity_dispersion")
        if gate_report.quarantine_ratio > pol.max_shard_quarantine_ratio:
            warnings.append("quarantine_ratio_exceeds_shard_limit")

        if any(w in warnings for w in ("no_active_samples_after_gating", "quarantine_ratio_exceeds_shard_limit")):
            verdict = "quarantined_shard"
        elif warnings or gate_report.verdict == "degraded":
            verdict = "degraded"
        else:
            verdict = "pass"
        return ShardHealthVerdict(verdict, hcj_mean, hcj_std, gate_report.quarantine_ratio, tuple(warnings))
