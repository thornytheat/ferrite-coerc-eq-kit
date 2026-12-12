"""Integration tests for the system-decided magnetic screening circuit breaker.

Covers: contaminated batch hard-block (no weight advance, no committed receipt),
La-Co missing/rpm-blackout passthrough prevention, retry idempotency, breaker
report retrieval, healthy-batch recovery, and benchmark resource guards.
"""

from __future__ import annotations

import json
import unittest

from ferrite_coerc_eq.calcine_batch.contracts import CalcineBoatRecord
from ferrite_coerc_eq.ferrite_ckpt.contracts import BatchScreeningBlockedError
from ferrite_coerc_eq.ferrite_ckpt.service import DEFAULT_CHECKPOINT_ID
from ferrite_coerc_eq.flux_replay.service import FluxReplayService
from ferrite_coerc_eq.http_api import FerriteApiRouter
from ferrite_coerc_eq.magnet_gate.service import load_gate_policy
from ferrite_coerc_eq.oxide_norm.service import load_default_rule
from ferrite_coerc_eq.pipeline import FerriteCoercivityPipeline


def _clean_boat(idx: int) -> CalcineBoatRecord:
    return CalcineBoatRecord(
        f"CLEAN-{idx:02d}", "KZ-B", 1765360000 + idx,
        5.88, 1230.0, 1.22, 19.6, 276.0 + (idx % 5),
    )


def _blind_boat(idx: int) -> CalcineBoatRecord:
    return CalcineBoatRecord(
        f"BLIND-{idx:02d}", "KZ-C", 1765361000 + idx,
        None, None, None, None, 280.0,
    )


class TestScreeningCircuitBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FerriteCoercivityPipeline(":memory:")
        self.router = FerriteApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_contaminated_batch_is_hard_blocked_without_weight_advance(self) -> None:
        clean = [_clean_boat(i) for i in range(10)]
        contaminated = clean + [_blind_boat(i) for i in range(8)]
        ckpt_before = self.pipeline.store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt_before is not None

        with self.assertRaises(BatchScreeningBlockedError) as ctx:
            self.pipeline.align_batch("bad-lot-1", contaminated, chunk_size=6)
        report = ctx.exception.report
        self.assertTrue(report["tripped"])
        self.assertIn("blind_probe_ratio_exceeds_limit", report["reasons"])

        ckpt_after = self.pipeline.store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt_after is not None
        self.assertEqual(ckpt_after.revision, ckpt_before.revision)
        self.assertEqual(ckpt_after.weights, ckpt_before.weights)
        self.assertIsNone(self.pipeline.store.get_receipt("bad-lot-1"))

        events = self.pipeline.list_screening_events(batch_key="bad-lot-1")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["batch_key"], "bad-lot-1")

    def test_blocked_batch_retry_is_idempotent_and_stays_blocked(self) -> None:
        contaminated = [_clean_boat(i) for i in range(6)] + [_blind_boat(i) for i in range(6)]
        with self.assertRaises(BatchScreeningBlockedError) as first:
            self.pipeline.align_batch("bad-lot-retry", contaminated, chunk_size=4)
        # Same payload, different chunking/order -> identical canonical hash -> same event.
        with self.assertRaises(BatchScreeningBlockedError) as second:
            self.pipeline.align_batch("bad-lot-retry", list(reversed(contaminated)), chunk_size=9)
        self.assertEqual(first.exception.report["event_id"], second.exception.report["event_id"])
        self.assertEqual(len(self.pipeline.list_screening_events(batch_key="bad-lot-retry")), 1)

        # A different payload under the same batch_key is a conflicting retry and must not
        # silently replace the recorded breaker event.
        with self.assertRaises(BatchScreeningBlockedError):
            self.pipeline.align_batch("bad-lot-retry", contaminated[:-1], chunk_size=4)
        self.assertEqual(len(self.pipeline.list_screening_events(batch_key="bad-lot-retry")), 2)

    def test_laco_missing_and_rpm_blackout_boats_cannot_pierce_gate(self) -> None:
        records = [_clean_boat(i) for i in range(6)] + [
            CalcineBoatRecord("LACO-BLIND", "KZ-B", 1765362000, None, None, None, None, 402.0, dopant_grade="La-Co"),
            CalcineBoatRecord("LACO-NORPM", "KZ-B", 1765362001, 5.91, 1238.0, None, 20.1, 405.0, dopant_grade="La-Co-Ca"),
        ]
        with self.assertRaises(BatchScreeningBlockedError):
            self.pipeline.align_batch("laco-lot", records, chunk_size=4)
        # Both La-Co boats are on the blocked list despite their high-Hcj long-tail grade.
        events = self.pipeline.list_screening_events(batch_key="laco-lot")
        self.assertEqual(events[0]["report"]["blocked_boat_count"], 2)

    def test_healthy_laco_longtail_batch_still_commits(self) -> None:
        records = [_clean_boat(i) for i in range(8)] + [
            CalcineBoatRecord("LACO-OK", "KZ-B", 1765363000, 5.92, 1240.0, 1.25, 20.4, 408.0, dopant_grade="La-Co"),
        ]
        result = self.pipeline.align_batch("good-laco-lot", records, chunk_size=4)
        self.assertFalse(result["screening_blocked"])
        self.assertEqual(result["gate"]["longtail_preserved_count"], 1)
        self.assertEqual(result["checkpoint"]["revision"], 1)

    def test_healthy_batch_recovers_after_prior_trip(self) -> None:
        contaminated = [_clean_boat(i) for i in range(5)] + [_blind_boat(i) for i in range(7)]
        with self.assertRaises(BatchScreeningBlockedError):
            self.pipeline.align_batch("trip-lot", contaminated)
        recovered = self.pipeline.align_batch("recovery-lot", [_clean_boat(i) for i in range(8)], chunk_size=4)
        self.assertEqual(recovered["checkpoint"]["revision"], 1)
        self.assertFalse(recovered["idempotent_replay"])

    def test_http_align_returns_423_with_report_and_events_queryable(self) -> None:
        contaminated = [_clean_boat(i) for i in range(6)] + [_blind_boat(i) for i in range(6)]
        body = json.dumps({"batch_key": "http-bad-lot", "records": [r.to_dict() for r in contaminated]}).encode("utf-8")
        status, payload = self.router.dispatch("POST", "/ferrite/calcine/align", body)
        self.assertEqual(status, 423)
        self.assertTrue(payload["screening_report"]["tripped"])

        status_q, query = self.router.dispatch("GET", "/ferrite/checkpoints?screening_events=1")
        self.assertEqual(status_q, 200)
        self.assertTrue(any(e["batch_key"] == "http-bad-lot" for e in query["screening_events"]))

        status_f, filtered = self.router.dispatch("GET", "/ferrite/checkpoints?batch_key=http-bad-lot")
        self.assertEqual(status_f, 200)
        self.assertEqual(len(filtered["screening_events"]), 1)

    def test_benchmark_resource_guards_pass(self) -> None:
        metrics = FluxReplayService().run_linear_benchmark(
            lots=240, chunk_size=24, rule=load_default_rule(), policy=load_gate_policy(),
            peak_memory_limit_kb=4096.0, screening_latency_limit_ms=25.0,
        )
        self.assertTrue(metrics.to_dict()["guards_passed"])
        self.assertTrue(metrics.to_dict()["peak_memory_within_limit"])
        self.assertTrue(metrics.to_dict()["screening_latency_within_limit"])


if __name__ == "__main__":
    unittest.main()
