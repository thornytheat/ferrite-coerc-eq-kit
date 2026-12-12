"""Unit tests for magnet_gate physical bounds, spike downweighting, and La-Co long-tail preservation."""

from __future__ import annotations

import unittest

from ferrite_coerc_eq.hysteresis_sum.service import HysteresisSumService
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService, load_gate_policy
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow


def _row(
    boat_id: str,
    hcj: float,
    rpm: float | None = 1.20,
    grade: str = "STD",
    missing: tuple[bool, bool, bool, bool] = (False, False, False, False),
    is_active: bool = True,
) -> NormalizedOxideRow:
    return NormalizedOxideRow(
        boat_id=boat_id,
        kiln_zone="KZ-B",
        fired_ts=1765360000,
        features=(0.1, 0.2, 0.0, -0.1),
        missing_mask=missing,
        hcj_ka_m=hcj,
        raw_drum_rpm=rpm,
        dopant_grade=grade,
        is_active=is_active,
        rule_version="v1",
        rule_digest="dig1",
    )


class TestMagnetGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_gate_policy()
        self.svc = MagnetGateService(self.policy)

    def test_laco_high_coercivity_longtail_preserved(self) -> None:
        laco = _row("B-LACO", hcj=415.0, rpm=1.22, grade="La-Co")
        dec = self.svc.evaluate_row(laco)
        self.assertEqual(dec.status, "longtail_preserved")
        self.assertGreaterEqual(dec.weight, self.policy.longtail_min_weight)

    def test_standard_probe_spike_downweighted_and_extreme_quarantined(self) -> None:
        mild_spike = _row("B-MILD", hcj=395.0, grade="STD")
        severe_spike = _row("B-SEVERE", hcj=448.0, grade="STD")
        below_floor = _row("B-LOW", hcj=120.0, grade="STD")
        dec_mild = self.svc.evaluate_row(mild_spike)
        dec_severe = self.svc.evaluate_row(severe_spike)
        dec_low = self.svc.evaluate_row(below_floor)

        self.assertEqual(dec_mild.status, "downweighted")
        self.assertAlmostEqual(dec_mild.weight, self.policy.probe_spike_downweight)
        self.assertEqual(dec_severe.status, "quarantined")
        self.assertEqual(dec_severe.weight, 0.0)
        self.assertEqual(dec_low.status, "quarantined")

    def test_kiln_wall_accretion_rpm_triggers_downweight(self) -> None:
        stalled = _row("B-STALL", hcj=278.0, rpm=0.30, grade="STD")
        overspeed = _row("B-OVER", hcj=280.0, rpm=2.90, grade="STD")
        laco_stall = _row("B-LACO-STALL", hcj=395.0, rpm=0.30, grade="La-Co")
        self.assertEqual(self.svc.evaluate_row(stalled).reason, "kiln_wall_accretion_rpm")
        self.assertEqual(self.svc.evaluate_row(overspeed).weight, self.policy.accretion_downweight)
        self.assertEqual(self.svc.evaluate_row(laco_stall).status, "downweighted")

    def test_sparse_sensor_channels_quarantined_and_padded_ignored(self) -> None:
        sparse = _row("B-SPARSE", hcj=275.0, missing=(True, True, False, True))
        blind = _row("B-BLIND", hcj=275.0, missing=(True, True, True, True))
        pad = _row("B-PAD", hcj=0.0, is_active=False)
        self.assertEqual(self.svc.evaluate_row(sparse).status, "quarantined")
        self.assertEqual(self.svc.evaluate_row(sparse).weight, 0.0)
        self.assertEqual(self.svc.evaluate_row(blind).reason, "blind_probe_all_channels_missing")
        self.assertEqual(self.svc.evaluate_row(pad).status, "padded")
        self.assertEqual(self.svc.evaluate_row(pad).weight, 0.0)

    def test_laco_high_missing_blind_and_rpm_blackout_cannot_passthrough(self) -> None:
        # La-Co doping must not bypass missingness / rpm blackout accretion checks.
        laco_missing = _row("B-LACO-MISS", hcj=405.0, rpm=1.22, grade="La-Co", missing=(True, True, False, True))
        laco_blind = _row("B-LACO-BLIND", hcj=405.0, rpm=1.22, grade="La-Co", missing=(True, True, True, True))
        laco_rpm_gone = _row("B-LACO-RPM", hcj=405.0, rpm=None, grade="La-Co")
        std_rpm_gone = _row("B-STD-RPM", hcj=275.0, rpm=None)
        for dec in (laco_missing, laco_blind, laco_rpm_gone, std_rpm_gone):
            out = self.svc.evaluate_row(dec)
            self.assertEqual(out.status, "quarantined")
            self.assertEqual(out.weight, 0.0)
        self.assertEqual(self.svc.evaluate_row(laco_missing).reason, "laco_high_missing_quarantined")
        self.assertEqual(self.svc.evaluate_row(laco_blind).reason, "laco_blind_probe_quarantined")
        self.assertEqual(self.svc.evaluate_row(laco_rpm_gone).reason, "laco_rpm_blackout_quarantined")
        self.assertTrue(self.svc.evaluate_row(laco_rpm_gone).rpm_blackout)

    def test_laco_rpm_out_of_bounds_still_downweighted_when_signal_present(self) -> None:
        laco_stall = _row("B-LACO-STALL", hcj=395.0, rpm=0.30, grade="La-Co")
        dec = self.svc.evaluate_row(laco_stall)
        self.assertEqual(dec.status, "downweighted")
        self.assertFalse(dec.rpm_blackout)
        self.assertGreaterEqual(dec.weight, 0.35)

    def test_screening_circuit_breaker_trips_on_batch_missingness(self) -> None:
        rows = [_row(f"B-OK-{i}", hcj=275.0) for i in range(7)]
        rows += [_row(f"B-BLIND-{i}", hcj=275.0, missing=(True, True, True, True)) for i in range(3)]
        report = self.svc.evaluate_rows(rows)
        self.assertEqual(report.blind_count, 3)
        self.assertAlmostEqual(report.blind_ratio, 0.30)
        breaker = self.svc.evaluate_screening_breaker(report)
        self.assertTrue(breaker.tripped)
        self.assertIn("blind_probe_ratio_exceeds_limit", breaker.reasons)
        self.assertEqual(len(breaker.blocked_boat_keys), 3)

    def test_screening_circuit_breaker_clean_batch_passes(self) -> None:
        rows = [_row(f"B-OK-{i}", hcj=272.0 + i) for i in range(8)]
        report = self.svc.evaluate_rows(rows)
        breaker = self.svc.evaluate_screening_breaker(report)
        self.assertFalse(breaker.tripped)
        self.assertEqual(breaker.reasons, ())

    def test_high_quarantine_ratio_marks_shard_quarantined(self) -> None:
        rows = [
            _row("B-1", hcj=275.0),
            _row("B-2", hcj=500.0),
            _row("B-3", hcj=520.0),
        ]
        report = self.svc.evaluate_rows(rows)
        self.assertEqual(report.quarantined_count, 2)
        self.assertGreater(report.quarantine_ratio, self.policy.max_shard_quarantine_ratio)
        self.assertEqual(report.verdict, "quarantined_shard")

    def test_aggregate_health_assessment_detects_clean_and_degraded_batches(self) -> None:
        clean_rows = [_row("B-1", 272.0), _row("B-2", 280.0), _row("B-3", 390.0, grade="La-Co")]
        rep = self.svc.evaluate_rows(clean_rows)
        agg = HysteresisSumService().finalize(HysteresisSumService().reduce_rows(clean_rows, rep.weights_by_key))
        verdict = self.svc.assess_aggregate_health(agg, rep)
        self.assertEqual(verdict.verdict, "pass")
        self.assertEqual(rep.longtail_preserved_count, 1)


if __name__ == "__main__":
    unittest.main()
