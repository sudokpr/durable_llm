"""Metrics collection for LLM Router."""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_router.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RequestMetrics:
    model: str
    latency_ms: float
    success: bool
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class FailureMetrics:
    model: str
    error_type: str
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class FallbackMetrics:
    from_model: str
    to_model: str
    reason: str
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


class MetricsCollector:
    """Thread-safe in-memory metrics collector with optional disk persistence."""

    def __init__(self, persist_path: Path | None = None):
        self.persist_path = persist_path
        self._lock = threading.Lock()
        self._requests: list[RequestMetrics] = []
        self._failures: list[FailureMetrics] = []
        self._fallbacks: list[FallbackMetrics] = []
        self._counters: dict[str, int] = defaultdict(int)
        self._start_time = time.time()

    def record_request(self, model: str, latency_ms: float, success: bool):
        with self._lock:
            self._requests.append(RequestMetrics(model, latency_ms, success))
            self._counters[f"requests_total"] += 1
            if success:
                self._counters[f"requests_success"] += 1
            else:
                self._counters[f"requests_failure"] += 1

    def record_failure(self, model: str, error_type: str):
        with self._lock:
            self._failures.append(FailureMetrics(model, error_type))
            self._counters[f"failure_{error_type}"] += 1

    def record_fallback(self, from_model: str, to_model: str, reason: str):
        with self._lock:
            self._fallbacks.append(FallbackMetrics(from_model, to_model, reason))
            self._counters[f"fallback_total"] += 1

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            uptime = now - self._start_time

            total_requests = self._counters.get("requests_total", 0)
            success_requests = self._counters.get("requests_success", 0)
            failure_requests = self._counters.get("requests_failure", 0)
            total_fallbacks = self._counters.get("fallback_total", 0)

            success_rate = (
                success_requests / total_requests * 100 if total_requests > 0 else 0.0
            )

            recent_requests = [
                r for r in self._requests
                if now - r.timestamp < 3600
            ]
            avg_latency = (
                sum(r.latency_ms for r in recent_requests) / len(recent_requests)
                if recent_requests else 0.0
            )

            model_stats = defaultdict(lambda: {"requests": 0, "success": 0, "failures": 0})
            for r in self._requests:
                model_stats[r.model]["requests"] += 1
                if r.success:
                    model_stats[r.model]["success"] += 1

            for f in self._failures:
                model_stats[f.model]["failures"] += 1

            return {
                "uptime_seconds": uptime,
                "requests_total": total_requests,
                "requests_success": success_requests,
                "requests_failure": failure_requests,
                "success_rate_percent": round(success_rate, 2),
                "average_latency_ms": round(avg_latency, 2),
                "fallbacks_total": total_fallbacks,
                "model_stats": dict(model_stats),
                "timestamp": datetime.utcnow().isoformat(),
            }

    def get_recent_failures(self, minutes: int = 60) -> list[dict[str, Any]]:
        cutoff = time.time() - (minutes * 60)
        with self._lock:
            return [
                {"model": f.model, "error_type": f.error_type, "timestamp": f.timestamp}
                for f in self._failures
                if f.timestamp > cutoff
            ]

    def get_fallback_events(self, minutes: int = 60) -> list[dict[str, Any]]:
        cutoff = time.time() - (minutes * 60)
        with self._lock:
            return [
                {"from": f.from_model, "to": f.to_model, "reason": f.reason, "timestamp": f.timestamp}
                for f in self._fallbacks
                if f.timestamp > cutoff
            ]

    def save(self, path: Path | None = None) -> None:
        path = path or self.persist_path
        if not path:
            return

        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            data = {
                "requests": [asdict(r) for r in self._requests[-1000:]],
                "failures": [asdict(f) for f in self._failures[-500:]],
                "fallbacks": [asdict(fb) for fb in self._fallbacks[-500:]],
                "counters": dict(self._counters),
                "summary": self.get_summary(),
            }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Metrics saved to {path}")

    def load(self, path: Path | None = None) -> None:
        path = path or self.persist_path
        if not path or not path.exists():
            return

        try:
            with open(path) as f:
                data = json.load(f)

            with self._lock:
                self._requests = [RequestMetrics(**r) for r in data.get("requests", [])]
                self._failures = [FailureMetrics(**f) for f in data.get("failures", [])]
                self._fallbacks = [FallbackMetrics(**fb) for fb in data.get("fallbacks", [])]
                self._counters = defaultdict(int, data.get("counters", {}))

            logger.info(f"Metrics loaded from {path}")
        except Exception as e:
            logger.warning(f"Failed to load metrics: {e}")

    def reset(self):
        with self._lock:
            self._requests.clear()
            self._failures.clear()
            self._fallbacks.clear()
            self._counters.clear()
            self._start_time = time.time()