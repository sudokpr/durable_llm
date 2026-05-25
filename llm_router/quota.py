"""Local quota tracking using SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from llm_router.logging_config import get_logger
from llm_router.providers.gemini_models import GEMINI_MODEL_CATALOG

logger = get_logger(__name__)


@dataclass
class QuotaState:
    model: str
    requests_today: int = 0
    tokens_today: int = 0
    requests_this_minute: int = 0
    tokens_this_minute: int = 0
    last_request_time: float = 0.0
    last_rate_limit_time: float = 0.0
    consecutive_failures: int = 0
    success_count: int = 0
    failure_count: int = 0


@dataclass
class QuotaStatus:
    model: str
    rpm_used: int
    rpm_limit: int
    rpm_available: int
    tpm_used: int
    tpm_limit: int
    tpm_available: int
    rpd_used: int
    rpd_limit: int
    rpd_available: int
    is_exhausted: bool
    retry_after: float | None


class QuotaTracker:
    """Thread-safe SQLite-backed quota tracker."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._local = threading.local()
        self._ensure_db()

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    @contextmanager
    def _cursor(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()

    def _ensure_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS quota (
                    model TEXT PRIMARY KEY,
                    requests_today INTEGER DEFAULT 0,
                    tokens_today INTEGER DEFAULT 0,
                    requests_this_minute INTEGER DEFAULT 0,
                    tokens_this_minute INTEGER DEFAULT 0,
                    last_request_time REAL DEFAULT 0,
                    last_rate_limit_time REAL DEFAULT 0,
                    consecutive_failures INTEGER DEFAULT 0,
                    success_count INTEGER DEFAULT 0,
                    failure_count INTEGER DEFAULT 0,
                    date TEXT DEFAULT ''
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS rate_limit_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    retry_after REAL,
                    timestamp REAL NOT NULL
                )
            """)

    def _get_date_string(self) -> str:
        return datetime.utcnow().strftime("%Y-%m-%d")

    def _reset_daily_if_needed(self, cur: sqlite3.Cursor, model: str, current_date: str):
        cur.execute("SELECT date FROM quota WHERE model = ?", (model,))
        row = cur.fetchone()
        if row and row["date"] != current_date:
            cur.execute(
                "UPDATE quota SET requests_today = 0, tokens_today = 0, date = ? WHERE model = ?",
                (current_date, model),
            )

    def _reset_minute_if_needed(self, cur: sqlite3.Cursor, model: str, current_time: float):
        cur.execute("SELECT last_request_time FROM quota WHERE model = ?", (model,))
        row = cur.fetchone()
        if row:
            elapsed = current_time - row["last_request_time"]
            if elapsed >= 60:
                cur.execute(
                    "UPDATE quota SET requests_this_minute = 0, tokens_this_minute = 0 WHERE model = ?",
                    (model,),
                )

    def record_request(self, model: str, tokens: int = 0, success: bool = True):
        current_time = time.time()
        current_date = self._get_date_string()

        with self._cursor() as cur:
            self._reset_daily_if_needed(cur, model, current_date)
            self._reset_minute_if_needed(cur, model, current_time)

            cur.execute("SELECT 1 FROM quota WHERE model = ?", (model,))
            if cur.fetchone():
                if success:
                    cur.execute("""
                        UPDATE quota SET
                            requests_today = requests_today + 1,
                            tokens_today = tokens_today + ?,
                            requests_this_minute = requests_this_minute + 1,
                            tokens_this_minute = tokens_this_minute + ?,
                            last_request_time = ?,
                            success_count = success_count + 1,
                            consecutive_failures = 0,
                            date = ?
                        WHERE model = ?
                    """, (tokens, tokens, current_time, current_date, model))
                else:
                    cur.execute("""
                        UPDATE quota SET
                            failure_count = failure_count + 1,
                            consecutive_failures = consecutive_failures + 1,
                            last_request_time = ?
                        WHERE model = ?
                    """, (current_time, model))
            else:
                cur.execute("""
                    INSERT INTO quota (model, requests_today, tokens_today, requests_this_minute,
                                       tokens_this_minute, last_request_time, success_count, date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    model, 1 if success else 0, tokens, 1 if success else 0,
                    tokens, current_time, 1 if success else 0, current_date
                ))

    def record_rate_limit(self, model: str, error_type: str, retry_after: float | None = None):
        current_time = time.time()

        with self._cursor() as cur:
            cur.execute("""
                UPDATE quota SET
                    last_rate_limit_time = ?,
                    consecutive_failures = consecutive_failures + 1
                WHERE model = ?
            """, (current_time, model))

            cur.execute("""
                INSERT INTO rate_limit_history (model, error_type, retry_after, timestamp)
                VALUES (?, ?, ?, ?)
            """, (model, error_type, retry_after, current_time))

    def get_quota_status(self, model: str) -> QuotaStatus:
        model_entry = GEMINI_MODEL_CATALOG.get(model)
        if not model_entry:
            return QuotaStatus(
                model=model,
                rpm_used=0, rpm_limit=0, rpm_available=0,
                tpm_used=0, tpm_limit=0, tpm_available=0,
                rpd_used=0, rpd_limit=0, rpd_available=0,
                is_exhausted=True,
                retry_after=None,
            )

        current_time = time.time()
        current_date = self._get_date_string()

        with self._cursor() as cur:
            self._reset_daily_if_needed(cur, model, current_date)
            self._reset_minute_if_needed(cur, model, current_time)

            cur.execute("SELECT * FROM quota WHERE model = ?", (model,))
            row = cur.fetchone()

            if row:
                rpm_used = row["requests_this_minute"]
                tpm_used = row["tokens_this_minute"]
                rpd_used = row["requests_today"]
                last_rate_limit = row["last_rate_limit_time"]
            else:
                rpm_used = tpm_used = rpd_used = 0
                last_rate_limit = 0

        rpm_limit = model_entry.rpm
        tpm_limit = model_entry.tpm
        rpd_limit = model_entry.rpd

        retry_after = None
        if last_rate_limit > 0:
            elapsed = current_time - last_rate_limit
            if elapsed < 60:
                retry_after = 60 - elapsed

        is_exhausted = (
            rpm_used >= rpm_limit or
            tpm_used >= tpm_limit or
            rpd_used >= rpd_limit
        )

        return QuotaStatus(
            model=model,
            rpm_used=rpm_used,
            rpm_limit=rpm_limit,
            rpm_available=max(0, rpm_limit - rpm_used),
            tpm_used=tpm_used,
            tpm_limit=tpm_limit,
            tpm_available=max(0, tpm_limit - tpm_used),
            rpd_used=rpd_used,
            rpd_limit=rpd_limit,
            rpd_available=max(0, rpd_limit - rpd_used),
            is_exhausted=is_exhausted,
            retry_after=retry_after,
        )

    def is_model_available(self, model: str) -> bool:
        status = self.get_quota_status(model)
        return not status.is_exhausted

    def get_recommended_wait(self, model: str) -> float:
        status = self.get_quota_status(model)
        if status.retry_after:
            return status.retry_after
        if status.rpm_used >= status.rpm_limit * 0.9:
            return 30.0
        if status.rpd_used >= status.rpd_limit * 0.9:
            return 3600.0
        return 0.0

    def get_all_statuses(self) -> dict[str, QuotaStatus]:
        statuses = {}
        for model in GEMINI_MODEL_CATALOG:
            statuses[model] = self.get_quota_status(model)
        return statuses

    def get_recent_failures(self, model: str | None = None, minutes: int = 60) -> list[dict[str, Any]]:
        cutoff = time.time() - (minutes * 60)
        with self._cursor() as cur:
            if model:
                cur.execute("""
                    SELECT * FROM rate_limit_history
                    WHERE model = ? AND timestamp > ?
                    ORDER BY timestamp DESC
                """, (model, cutoff))
            else:
                cur.execute("""
                    SELECT * FROM rate_limit_history
                    WHERE timestamp > ?
                    ORDER BY timestamp DESC
                """, (cutoff,))
            return [dict(row) for row in cur.fetchall()]

    def reset(self, model: str | None = None):
        with self._cursor() as cur:
            if model:
                cur.execute("DELETE FROM quota WHERE model = ?", (model,))
            else:
                cur.execute("DELETE FROM quota")
                cur.execute("DELETE FROM rate_limit_history")