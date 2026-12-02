"""SQLite persistence for NeuroRoute RunTrace logs and learning datasets."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.types import RunTrace, SystemName


class RunStore:
    """Lightweight SQLite store shared by router, learning script, bench, and dashboard."""

    def __init__(self, db_path: str | Path = "results/runs.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    system TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    bucket TEXT,
                    split TEXT,
                    difficulty_est REAL,
                    needs_retrieval INTEGER,
                    needs_tool INTEGER,
                    risk TEXT,
                    confidence_raw REAL,
                    confidence_cal REAL,
                    signals_json TEXT,
                    answer TEXT,
                    cost_units REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    wall_latency_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_in INTEGER NOT NULL DEFAULT 0,
                    tokens_out INTEGER NOT NULL DEFAULT 0,
                    n_nodes INTEGER NOT NULL DEFAULT 0,
                    n_escalations INTEGER NOT NULL DEFAULT 0,
                    stop_reason TEXT,
                    low_confidence_flag INTEGER NOT NULL DEFAULT 0,
                    correct INTEGER,
                    config_hash TEXT,
                    trace_json TEXT NOT NULL
                );
                """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_system ON runs(system);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_split ON runs(split);")

    def save_run(
        self,
        trace: RunTrace,
        *,
        bucket: str | None = None,
        split: str | None = None,
        correct: bool | None = None,
    ) -> None:
        est = trace.estimate
        conf = trace.confidence
        signals_json = conf.signals.model_dump_json() if conf else None
        correct_int = None if correct is None else int(bool(correct))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_at, system, query_id, query_text,
                    bucket, split, difficulty_est, needs_retrieval, needs_tool, risk,
                    confidence_raw, confidence_cal, signals_json, answer,
                    cost_units, latency_ms, wall_latency_ms, tokens_in, tokens_out,
                    n_nodes, n_escalations, stop_reason, low_confidence_flag,
                    correct, config_hash, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    bucket = COALESCE(excluded.bucket, runs.bucket),
                    split = COALESCE(excluded.split, runs.split),
                    correct = COALESCE(excluded.correct, runs.correct),
                    answer = excluded.answer,
                    confidence_raw = excluded.confidence_raw,
                    confidence_cal = excluded.confidence_cal,
                    signals_json = excluded.signals_json,
                    cost_units = excluded.cost_units,
                    latency_ms = excluded.latency_ms,
                    wall_latency_ms = excluded.wall_latency_ms,
                    tokens_in = excluded.tokens_in,
                    tokens_out = excluded.tokens_out,
                    n_nodes = excluded.n_nodes,
                    n_escalations = excluded.n_escalations,
                    stop_reason = excluded.stop_reason,
                    low_confidence_flag = excluded.low_confidence_flag,
                    trace_json = excluded.trace_json;
                """,
                (
                    trace.run_id,
                    trace.started_at.isoformat(),
                    trace.system.value,
                    trace.query.id,
                    trace.query.text,
                    bucket,
                    split,
                    est.difficulty if est else None,
                    int(est.needs_retrieval) if est else None,
                    int(est.needs_tool) if est else None,
                    est.risk.value if est else None,
                    conf.raw_value if conf else None,
                    conf.value if conf else None,
                    signals_json,
                    trace.answer,
                    trace.totals.cost_units,
                    trace.totals.latency_ms,
                    trace.totals.wall_latency_ms,
                    trace.totals.tokens_in,
                    trace.totals.tokens_out,
                    trace.totals.n_nodes,
                    trace.totals.n_escalations,
                    trace.stop_reason.value if trace.stop_reason else None,
                    int(trace.low_confidence_flag),
                    correct_int,
                    trace.config_hash,
                    trace.model_dump_json(),
                ),
            )

    def update_label(
        self,
        run_id: str,
        *,
        bucket: str | None = None,
        split: str | None = None,
        correct: bool | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET bucket = COALESCE(?, bucket),
                    split = COALESCE(?, split),
                    correct = COALESCE(?, correct)
                WHERE run_id = ?;
                """,
                (bucket, split, None if correct is None else int(bool(correct)), run_id),
            )

    def get_run(self, run_id: str) -> RunTrace | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT trace_json FROM runs WHERE run_id = ?;", (run_id,)
            ).fetchone()
        if not row:
            return None
        return RunTrace.model_validate_json(row["trace_json"])

    def list_runs(self, limit: int = 50, system: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT run_id, created_at, system, query_id, query_text, bucket, split, "
            "difficulty_est, risk, confidence_raw, confidence_cal, answer, cost_units, "
            "latency_ms, wall_latency_ms, tokens_in, tokens_out, n_nodes, n_escalations, "
            "stop_reason, low_confidence_flag, correct FROM runs "
        )
        params: list[Any] = []
        if system:
            query += "WHERE system = ? "
            params.append(system)
        query += "ORDER BY created_at DESC LIMIT ?;"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_training_rows(self, *, exclude_split: str = "test") -> list[dict[str, Any]]:
        """Fetch logged runs eligible for estimator/calibrator refitting without test leakage."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, system, query_id, query_text, bucket, split,
                       difficulty_est, needs_retrieval, needs_tool, risk,
                       confidence_raw, confidence_cal, signals_json, cost_units,
                       latency_ms, n_escalations, stop_reason, correct, trace_json
                FROM runs
                WHERE (split IS NULL OR split != ?)
                ORDER BY created_at ASC;
                """,
                (exclude_split,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["signals"] = json.loads(item["signals_json"]) if item["signals_json"] else {}
            results.append(item)
        return results

    def count_runs(self, system: str | None = None) -> int:
        with self._connect() as conn:
            if system:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM runs WHERE system = ?;", (system,)
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS n FROM runs;").fetchone()
        return int(row["n"]) if row else 0

    def get_savings_stats(self) -> dict[str, Any]:
        """Compare real logged NeuroRoute runs against real logged always_large_rag baseline runs."""
        with self._connect() as conn:
            nr = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       AVG(cost_units) AS avg_cost,
                       AVG(latency_ms) AS avg_latency,
                       SUM(cost_units) AS total_cost,
                       SUM(latency_ms) AS total_latency,
                       AVG(CASE WHEN n_escalations > 0 THEN 1.0 ELSE 0.0 END) AS escalation_rate
                FROM runs
                WHERE system = ?;
                """,
                (SystemName.NEUROROUTE.value,),
            ).fetchone()

            base = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       AVG(cost_units) AS avg_cost,
                       AVG(latency_ms) AS avg_latency
                FROM runs
                WHERE system = ?;
                """,
                (SystemName.ALWAYS_LARGE_RAG.value,),
            ).fetchone()

        nr_n = int(nr["n"] or 0)
        base_n = int(base["n"] or 0)
        nr_avg_cost = float(nr["avg_cost"] or 0.0)
        nr_avg_lat = float(nr["avg_latency"] or 0.0)
        base_avg_cost = float(base["avg_cost"] or 0.0) if base_n > 0 else None
        base_avg_lat = float(base["avg_latency"] or 0.0) if base_n > 0 else None

        cost_saved_pct: float | None = None
        latency_saved_pct: float | None = None
        total_cost_saved: float | None = None
        if base_avg_cost and base_avg_cost > 0 and nr_n > 0:
            cost_saved_pct = round(((base_avg_cost - nr_avg_cost) / base_avg_cost) * 100.0, 2)
            total_cost_saved = round((base_avg_cost - nr_avg_cost) * nr_n, 4)
        if base_avg_lat and base_avg_lat > 0 and nr_n > 0:
            latency_saved_pct = round(((base_avg_lat - nr_avg_lat) / base_avg_lat) * 100.0, 2)

        return {
            "neuroroute_runs": nr_n,
            "baseline_runs": base_n,
            "has_baseline": base_n > 0,
            "neuroroute_avg_cost": round(nr_avg_cost, 4),
            "neuroroute_avg_latency_ms": round(nr_avg_lat, 2),
            "neuroroute_total_cost": round(float(nr["total_cost"] or 0.0), 4),
            "escalation_rate": round(float(nr["escalation_rate"] or 0.0), 4),
            "baseline_avg_cost": round(base_avg_cost, 4) if base_avg_cost is not None else None,
            "baseline_avg_latency_ms": round(base_avg_lat, 2) if base_avg_lat is not None else None,
            "cost_saved_pct": cost_saved_pct,
            "latency_saved_pct": latency_saved_pct,
            "total_cost_saved": total_cost_saved,
        }
