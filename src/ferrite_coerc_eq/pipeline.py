"""Top-level orchestration pipeline connecting all seven ferrite coercivity modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig, CalcineBoatRecord
from ferrite_coerc_eq.calcine_batch.service import CalcineBatchService
from ferrite_coerc_eq.coercive_grad.service import CoerciveGradService, default_model_weights
from ferrite_coerc_eq.ferrite_ckpt.contracts import BatchScreeningBlockedError, RevisionConflictError
from ferrite_coerc_eq.ferrite_ckpt.service import DEFAULT_CHECKPOINT_ID, FerriteCheckpointStore
from ferrite_coerc_eq.flux_replay.service import FluxReplayService, generate_kiln_lots
from ferrite_coerc_eq.hysteresis_sum.service import HysteresisSumService
from ferrite_coerc_eq.magnet_gate.contracts import MagnetGatePolicy
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService, load_gate_policy
from ferrite_coerc_eq.oxide_norm.contracts import OxideScaleRule
from ferrite_coerc_eq.oxide_norm.service import OxideNormService, build_default_rule, load_default_rule, safe_scaled_ratio


class FerriteCoercivityPipeline:
    """Coordinates intake, normalization, gating, reduction, gradient update, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._store = FerriteCheckpointStore(db_path=self._db_path)
        self._batch = CalcineBatchService()
        self._reducer = HysteresisSumService()
        self._replay = FluxReplayService()
        self._store.ensure_initialized(load_default_rule(), load_gate_policy())
        active = self._store.get_active_rule()
        assert active is not None
        self._rule, self._policy = active
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt is not None
        self._grad = CoerciveGradService(self._rule, initial_weights=ckpt.weights)

    @property
    def store(self) -> FerriteCheckpointStore:
        return self._store

    @property
    def active_rule(self) -> OxideScaleRule:
        return self._rule

    @property
    def active_policy(self) -> MagnetGatePolicy:
        return self._policy

    def close(self) -> None:
        self._store.close()

    def _sync_from_store(self) -> tuple[OxideScaleRule, MagnetGatePolicy]:
        active = self._store.get_active_rule()
        if active is not None:
            self._rule, self._policy = active
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        if ckpt is not None:
            self._grad.bind_rule(self._rule, weights=ckpt.weights)
        return self._rule, self._policy

    def health_status(self) -> dict[str, Any]:
        rule, _ = self._sync_from_store()
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        return {
            "status": "ok", "db_path": self._db_path, "active_rule_version": rule.rule_version,
            "active_rule_digest": rule.rule_digest, "checkpoint_revision": ckpt.revision if ckpt is not None else -1,
        }

    def activate_rule(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register and activate a new calcination rule, flushing stale accumulator state."""
        rule_version = str(payload.get("rule_version", "")).strip()
        if not rule_version:
            raise ValueError("rule_version is required")
        new_rule = build_default_rule(
            rule_version=rule_version,
            feature_means=payload.get("feature_means", list(self._rule.feature_means)),
            feature_scales=payload.get("feature_scales", list(self._rule.feature_scales)),
            missing_sentinels=payload.get("missing_sentinels", list(self._rule.missing_sentinels)),
            ridge_lambda=float(payload.get("ridge_lambda", self._rule.ridge_lambda)),
            learning_rate=float(payload.get("learning_rate", self._rule.learning_rate)),
            grad_clip_norm=float(payload.get("grad_clip_norm", self._rule.grad_clip_norm)),
        )
        pol_raw = payload.get("gate_policy")
        new_policy = self._policy if not isinstance(pol_raw, dict) else MagnetGatePolicy(
            float(pol_raw.get("hcj_min_ka_m", self._policy.hcj_min_ka_m)),
            float(pol_raw.get("hcj_max_ka_m", self._policy.hcj_max_ka_m)),
            tuple(pol_raw.get("longtail_grades", self._policy.longtail_grades)),
            float(pol_raw.get("longtail_hcj_min_ka_m", self._policy.longtail_hcj_min_ka_m)),
            float(pol_raw.get("longtail_hcj_max_ka_m", self._policy.longtail_hcj_max_ka_m)),
            float(pol_raw.get("longtail_min_weight", self._policy.longtail_min_weight)),
            float(pol_raw.get("probe_spike_delta_ka_m", self._policy.probe_spike_delta_ka_m)),
            float(pol_raw.get("probe_spike_downweight", self._policy.probe_spike_downweight)),
            float(pol_raw.get("accretion_rpm_floor", self._policy.accretion_rpm_floor)),
            float(pol_raw.get("accretion_rpm_ceiling", self._policy.accretion_rpm_ceiling)),
            float(pol_raw.get("accretion_downweight", self._policy.accretion_downweight)),
            float(pol_raw.get("max_shard_quarantine_ratio", self._policy.max_shard_quarantine_ratio)),
        )
        ckpt = self._store.register_rule(new_rule, policy=new_policy, activate=True)
        self._rule, self._policy = new_rule, new_policy
        changed = self._grad.bind_rule(new_rule, weights=ckpt.weights)
        return {"rule": new_rule.to_dict(), "checkpoint": ckpt.to_dict(), "stale_state_cleared": changed}

    def align_batch(
        self, batch_key: str, raw_records: Iterable[CalcineBoatRecord | dict[str, Any]],
        chunk_size: int = 16, cutoff_ts: int | None = None, window_start_ts: int | None = None,
        expected_revision: int | None = None, pad_tail: bool = False,
    ) -> dict[str, Any]:
        """Run end-to-end kiln batch alignment and persist idempotent checkpoint receipt."""
        if not batch_key or not str(batch_key).strip():
            raise ValueError("batch_key is required")
        batch_key = str(batch_key).strip()
        rule, policy = self._sync_from_store()
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt is not None

        intake = self._batch.ingest_and_slice(
            raw_records, BatchIntakeConfig(max(1, int(chunk_size)), 0.05, cutoff_ts, window_start_ts, pad_tail),
        )
        norm_svc, gate_svc = OxideNormService(rule), MagnetGateService(policy)
        norm_shards = [norm_svc.normalize_shard(s, rule) for s in intake.shards]
        gate_report = gate_svc.evaluate_shards(norm_shards, policy)

        # Idempotent replay: an already-committed identical payload returns its stored receipt
        # before any screening/gradient work, so retries never double-apply weights.
        existing_receipt = self._store.get_receipt(batch_key)
        if existing_receipt is not None and existing_receipt.payload_hash == intake.payload_hash:
            replay_ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
            assert replay_ckpt is not None
            return {
                "batch_key": batch_key, "idempotent_replay": True,
                "rule_version": rule.rule_version, "rule_digest": rule.rule_digest,
                "screening_blocked": False,
                "intake": {
                    "total_input": intake.total_input, "active_count": intake.active_count,
                    "padded_count": intake.padded_count, "future_clipped_count": intake.future_clipped_count,
                    "stale_clipped_count": intake.stale_clipped_count, "payload_hash": intake.payload_hash,
                },
                "gate": gate_report.to_dict(),
                "checkpoint": replay_ckpt.to_dict(), "receipt": existing_receipt.to_dict(),
            }

        states = [self._reducer.reduce_shard(ns, gate_report.weights_by_key) for ns in norm_shards]
        merged = self._reducer.merge_states(states) if states else self._reducer.empty_state(rule.rule_version, rule.rule_digest)
        aggregate = self._reducer.finalize(merged)
        health = gate_svc.assess_aggregate_health(aggregate, gate_report, policy)

        # System-decided magnetic screening circuit breaker. A tripped breaker hard-blocks
        # the contaminated batch: no weight step, no checkpoint advance, no committed receipt.
        breaker = gate_svc.evaluate_screening_breaker(gate_report, policy)
        if breaker.tripped:
            report_dict = breaker.to_dict()
            report_dict["batch_key"] = batch_key
            report_dict["payload_hash"] = intake.payload_hash
            report_dict["gate_verdict"] = gate_report.verdict
            report_dict["health"] = health.to_dict()
            event = self._store.record_screening_block(batch_key, intake.payload_hash, rule, report_dict)
            report_dict["event_id"] = event.event_id
            report_dict["recorded_at"] = event.recorded_at
            raise BatchScreeningBlockedError(batch_key, report_dict)

        grad_worker = CoerciveGradService(rule, initial_weights=ckpt.weights)
        for ns in norm_shards:
            grad_worker.accumulate_shard(ns, gate_report.weights_by_key, rule)
        step = grad_worker.commit_step(rule)

        flat_rows = [row for ns in norm_shards for row in ns.rows]
        reconcile = self._replay.reconcile_residuals(flat_rows, gate_report.weights_by_key, step.previous_weights, step.updated_weights)
        summary = {
            "total_input": intake.total_input, "active_count": intake.active_count,
            "padded_count": intake.padded_count, "future_clipped_count": intake.future_clipped_count,
            "key_fingerprint": aggregate.key_fingerprint, "hcj_mean": round(aggregate.hcj_metrics.mean, 6),
            "hcj_std": round(aggregate.hcj_metrics.std, 6), "gate_verdict": health.verdict,
            "pre_mae": round(reconcile.pre_mae, 6), "post_mae": round(reconcile.post_mae, 6),
        }
        commit = self._store.commit_batch(
            batch_key, intake.payload_hash, step.updated_weights, aggregate.active_count,
            gate_report.quarantined_count, step.total_weight, reconcile.post_mae, summary, expected_revision,
        )
        self._grad.bind_rule(rule, weights=commit.checkpoint.weights)
        return {
            "batch_key": commit.receipt.batch_key, "idempotent_replay": commit.idempotent_replay,
            "rule_version": rule.rule_version, "rule_digest": rule.rule_digest,
            "screening_blocked": False,
            "intake": {
                "total_input": intake.total_input, "active_count": intake.active_count,
                "padded_count": intake.padded_count, "future_clipped_count": intake.future_clipped_count,
                "stale_clipped_count": intake.stale_clipped_count, "payload_hash": intake.payload_hash,
            },
            "aggregate": aggregate.to_dict(), "gate": gate_report.to_dict(), "health": health.to_dict(),
            "screening_breaker": breaker.to_dict(),
            "grad_step": step.to_dict(), "reconciliation": reconcile.to_dict(), "checkpoint": commit.checkpoint.to_dict(),
        }

    def retract_shard(self, batch_key: str, reason: str = "late_kiln_lot_retraction") -> dict[str, Any]:
        """Retract a previously committed kiln batch and restore checkpoint state."""
        res = self._store.retract_lot(batch_key, reason=reason)
        self._sync_from_store()
        return res.to_dict()

    def inspect_checkpoints(self, limit: int = 20) -> dict[str, Any]:
        """Return active rule, checkpoints, recent receipts, breaker events, and snapshot history."""
        rule, policy = self._sync_from_store()
        return {
            "active_rule": rule.to_dict(), "gate_policy": policy.to_dict(),
            "checkpoints": [c.to_dict() for c in self._store.list_checkpoints()],
            "receipts": [r.to_dict() for r in self._store.list_receipts(limit=limit)],
            "screening_events": [e.to_dict() for e in self._store.list_screening_events(limit=limit)],
            "history": self._store.list_history(limit=limit),
        }

    def list_screening_events(self, batch_key: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Return persisted magnetic screening circuit-breaker reports."""
        return [e.to_dict() for e in self._store.list_screening_events(batch_key=batch_key, limit=limit)]

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end multi-zone demonstration including future clipping and retraction."""
        records = generate_kiln_lots(44, seed=1415, include_edge_cases=True)
        cutoff = records[-1].fired_ts
        records.append(CalcineBoatRecord("BOAT-FUTURE-01", "KZ-B", cutoff + 600, 5.91, 1248.0, 1.25, 20.2, 285.0))
        lot1 = self.align_batch("demo-lot-001", records[:24], chunk_size=8, cutoff_ts=cutoff)
        lot2 = self.align_batch("demo-lot-002", records[24:], chunk_size=7, cutoff_ts=cutoff)
        eq = self._replay.verify_five_mode_equivalence(records[:24], self._rule, self._policy, default_model_weights(self._rule), cutoff_ts=cutoff)
        retracted = self.retract_shard("demo-lot-002", reason="late_kiln_recheck")
        return {
            "lot1_revision": lot1["checkpoint"]["revision"], "lot1_hcj_mean": lot1["aggregate"]["hcj_metrics"]["mean"],
            "lot1_longtail_preserved": lot1["gate"]["longtail_preserved_count"], "lot2_future_clipped": lot2["intake"]["future_clipped_count"],
            "five_mode_equivalent": eq.equivalent, "five_mode_max_weight_delta": eq.max_weight_delta,
            "post_retract_revision": retracted["checkpoint"]["revision"],
            "retract_weights_match_lot1": retracted["checkpoint"]["weights"] == lot1["checkpoint"]["weights"],
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Run adversarial numerical, boundary, version-switch, and rollback checks."""
        rule, policy = load_default_rule(), load_gate_policy()
        lots = generate_kiln_lots(64, seed=2611, include_edge_cases=True)
        eq_report = self._replay.verify_five_mode_equivalence(lots, rule, policy, micro_chunk_size=5)

        offset_rows = [CalcineBoatRecord(f"OFF-{i:02d}", "KZ-B", 1765360000 + i, 5.86, 1220.0, 1.20, 19.2, 1e9 + float(i)) for i in range(1, 6)]
        norm_svc = OxideNormService(rule)
        intake_off = self._batch.ingest_and_slice(offset_rows, BatchIntakeConfig(chunk_size=2))
        agg_off = self._reducer.finalize(self._reducer.merge_states([self._reducer.reduce_shard(norm_svc.normalize_shard(s, rule)) for s in intake_off.shards]))
        offset_var_ok = abs(agg_off.hcj_metrics.variance - 2.0) < 1e-9

        hi_r, _, _ = safe_scaled_ratio(2e120, 1e120, 1e120)
        lo_r, _, _ = safe_scaled_ratio(3e-120, 1e-120, 1e-120)
        zv_r, zv_hit, _ = safe_scaled_ratio(5.86, 5.86, 0.0)
        extreme_ok = abs(hi_r - 1.0) < 1e-12 and abs(lo_r - 2.0) < 1e-12 and zv_hit and zv_r == 0.0

        mem_pipe = FerriteCoercivityPipeline(db_path=":memory:")
        try:
            r1 = mem_pipe.align_batch("fault-lot-1", lots[:20], chunk_size=6)
            r1_dup = mem_pipe.align_batch("fault-lot-1", list(reversed(lots[:20])), chunk_size=4)
            conflict_caught = False
            try:
                mem_pipe.align_batch("fault-lot-2", lots[20:40], chunk_size=6, expected_revision=0)
            except RevisionConflictError:
                conflict_caught = True
            r2 = mem_pipe.align_batch("fault-lot-2", lots[20:40], chunk_size=6, expected_revision=r1["checkpoint"]["revision"])
            rb = mem_pipe.retract_shard("fault-lot-2", reason="fault_replay_rollback")
            sw = mem_pipe.activate_rule({"rule_version": "kiln-rule-2026.02", "learning_rate": 0.05})
            ckpt_ok = (
                r1_dup["idempotent_replay"] and conflict_caught
                and rb["checkpoint"]["weights"] == r1["checkpoint"]["weights"]
                and sw["stale_state_cleared"] and sw["checkpoint"]["accum_samples"] == 0 and r2["checkpoint"]["revision"] == 2
            )

            # --- Adversarial magnetic-screening circuit-breaker scenarios ---
            base_ts = 1765360000
            clean = [
                CalcineBoatRecord(f"CLEAN-{i:02d}", "KZ-B", base_ts + i, 5.88, 1230.0, 1.22, 19.6, 276.0 + (i % 5))
                for i in range(10)
            ]
            # Wide-area probe failure: most boats fully blind across all four channels.
            probe_failure = clean + [
                CalcineBoatRecord(f"BLIND-{i:02d}", "KZ-C", base_ts + 100 + i, None, None, None, None, 280.0)
                for i in range(8)
            ]
            # La-Co boats with full missingness or disconnected rpm must not pierce the gate.
            laco_pierce = clean[:6] + [
                CalcineBoatRecord("LACO-BLIND", "KZ-B", base_ts + 200, None, None, None, None, 402.0, dopant_grade="La-Co"),
                CalcineBoatRecord("LACO-NORPM", "KZ-B", base_ts + 201, 5.91, 1238.0, None, 20.1, 405.0, dopant_grade="La-Co-Ca"),
                CalcineBoatRecord("LACO-MISS", "KZ-B", base_ts + 202, None, None, 1.24, None, 401.0, dopant_grade="La-Co"),
            ]
            rev_before = mem_pipe.store.get_checkpoint(DEFAULT_CHECKPOINT_ID).revision
            weights_before = mem_pipe.store.get_checkpoint(DEFAULT_CHECKPOINT_ID).weights

            breaker_blocked = breaker_idempotent = laco_blocked = False
            block_report: dict[str, Any] = {}
            try:
                mem_pipe.align_batch("fault-probe-failure", probe_failure, chunk_size=6)
            except BatchScreeningBlockedError as exc:
                breaker_blocked = True
                block_report = exc.report
                # Retry with the same payload must be idempotent and stay blocked.
                try:
                    mem_pipe.align_batch("fault-probe-failure", list(probe_failure), chunk_size=9)
                except BatchScreeningBlockedError as exc2:
                    breaker_idempotent = exc2.report["event_id"] == exc.report["event_id"]
            try:
                mem_pipe.align_batch("fault-laco-pierce", laco_pierce, chunk_size=5)
            except BatchScreeningBlockedError:
                laco_blocked = True

            ckpt_after = mem_pipe.store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
            events = mem_pipe.list_screening_events(limit=10)
            # Hard guarantee: blocked batches never advance weights and never get a receipt.
            no_advance = (
                ckpt_after.revision == rev_before and ckpt_after.weights == weights_before
                and mem_pipe.store.get_receipt("fault-probe-failure") is None
                and mem_pipe.store.get_receipt("fault-laco-pierce") is None
                and len(events) >= 2
            )
            breaker_ok = (
                breaker_blocked and breaker_idempotent and laco_blocked and no_advance
                and "blind_probe_ratio_exceeds_limit" in block_report.get("reasons", [])
            )

            # A healthy batch after a breaker trip still commits normally (no false lockout).
            recovered = mem_pipe.align_batch("fault-recovered", clean, chunk_size=4)
            recovery_ok = (not recovered["screening_blocked"]) and recovered["checkpoint"]["revision"] == rev_before + 1

            # Rule-switch failure leaves checkpoint and active rule consistent (atomic rollback).
            rule_switch_rollback_ok = self._verify_rule_switch_rollback(mem_pipe)
        finally:
            mem_pipe.close()

        checks = {
            "five_mode_equivalence": eq_report.equivalent,
            "large_offset_variance_preserved": offset_var_ok,
            "extreme_scale_and_zero_var_safe": extreme_ok,
            "checkpoint_idempotency_lock_rollback_and_rule_switch": ckpt_ok,
            "screening_circuit_breaker_blocks_and_reports": breaker_ok,
            "healthy_batch_recovers_after_breaker": recovery_ok,
            "rule_switch_failure_rolls_back_consistently": rule_switch_rollback_ok,
        }
        return {
            "all_passed": all(checks.values()), "checks": checks,
            "five_mode_max_weight_delta": eq_report.max_weight_delta, "large_offset_variance": agg_off.hcj_metrics.variance,
            "breaker_report": block_report,
        }

    def _verify_rule_switch_rollback(self, mem_pipe: "FerriteCoercivityPipeline") -> bool:
        """Simulate a failure mid rule-switch; the SQLite transaction must roll back coherently."""
        import sqlite3

        store = mem_pipe.store
        before = store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert before is not None
        active_before = store.get_active_rule()
        assert active_before is not None
        rule_before, policy_before = active_before

        class RuleSwitchFailure(sqlite3.Error):
            pass

        class FailingConnection(sqlite3.Connection):
            """Connection that aborts the active rule deactivation statement once."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.fail_armed = True

            def execute(self, sql: str, params: Any = ()) -> Any:  # type: ignore[override]
                if self.fail_armed and isinstance(sql, str) and sql.startswith("UPDATE calcine_rules"):
                    self.fail_armed = False
                    raise RuleSwitchFailure("injected rule-switch failure")
                return super().execute(sql, params)

        # Swap the live connection for a failing twin sharing the same in-memory database
        # via a backup, then exercise register_rule's BEGIN/ROLLBACK transaction path.
        old_conn = store._conn
        fail_conn = sqlite3.connect(":memory:", factory=FailingConnection, check_same_thread=False, isolation_level=None)
        fail_conn.row_factory = sqlite3.Row
        old_conn.backup(fail_conn)
        store._conn = fail_conn
        try:
            new_rule = build_default_rule(rule_version="kiln-rule-rollback-probe", learning_rate=0.03)
            try:
                store.register_rule(new_rule, policy=policy_before, activate=True)
            except RuleSwitchFailure:
                pass
            active_after = store.get_active_rule()
            ckpt_after = store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
            assert active_after is not None and ckpt_after is not None
            return (
                active_after[0].rule_version == rule_before.rule_version
                and ckpt_after.rule_version == before.rule_version
                and ckpt_after.revision == before.revision
                and ckpt_after.weights == before.weights
            )
        except Exception:
            return False
        finally:
            store._conn = old_conn
            fail_conn.close()
