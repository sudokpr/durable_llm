"""Durable batch job system with filesystem persistence."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Awaitable

from llm_router.config import Config, JobsConfig
from llm_router.logging_config import get_logger
from llm_router.metrics import MetricsCollector
from llm_router.providers.gemini import GeminiProvider, GenerationResult

logger = get_logger(__name__)


class JobState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    RETRY_WAIT = "retry_wait"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class BatchJob:
    id: str
    prompt: str
    preferred_model: str | None = None
    state: JobState = JobState.PENDING
    attempts: int = 0
    max_retries: int = 10
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    retry_after: float | None = None
    last_error: str | None = None
    result: str | None = None
    result_model: str | None = None
    fallback_history: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "preferred_model": self.preferred_model,
            "state": self.state.value,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "retry_after": self.retry_after,
            "last_error": self.last_error,
            "result": self.result,
            "result_model": self.result_model,
            "fallback_history": self.fallback_history,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchJob:
        return cls(
            id=data["id"],
            prompt=data["prompt"],
            preferred_model=data.get("preferred_model"),
            state=JobState(data.get("state", "pending")),
            attempts=data.get("attempts", 0),
            max_retries=data.get("max_retries", 10),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            retry_after=data.get("retry_after"),
            last_error=data.get("last_error"),
            result=data.get("result"),
            result_model=data.get("result_model"),
            fallback_history=data.get("fallback_history", []),
            metadata=data.get("metadata", {}),
        )


class JobQueue:
    """Filesystem-backed durable job queue."""

    def __init__(self, config: JobsConfig):
        self.config = config
        self.config.path.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, BatchJob] = {}
        self._load_jobs()

    def _job_path(self, job_id: str) -> Path:
        return self.config.path / f"{job_id}.json"

    def _load_jobs(self):
        for file_path in self.config.path.glob("*.json"):
            try:
                with open(file_path) as f:
                    data = json.load(f)
                    job = BatchJob.from_dict(data)
                    self._jobs[job.id] = job
            except Exception as e:
                logger.warning(f"Failed to load job {file_path}: {e}")

        logger.info(f"Loaded {len(self._jobs)} jobs from disk")

    def _save_job(self, job: BatchJob):
        job.updated_at = time.time()
        path = self._job_path(job.id)
        with open(path, "w") as f:
            json.dump(job.to_dict(), f, indent=2)

    def _delete_job_file(self, job_id: str):
        path = self._job_path(job_id)
        if path.exists():
            path.unlink()

    def submit(self, prompt: str, preferred_model: str | None = None, metadata: dict[str, Any] | None = None) -> BatchJob:
        job_id = str(uuid.uuid4())[:8]
        job = BatchJob(
            id=job_id,
            prompt=prompt,
            preferred_model=preferred_model,
            metadata=metadata or {},
        )
        self._jobs[job_id] = job
        self._save_job(job)
        logger.info(f"Submitted job {job_id}")
        return job

    def get(self, job_id: str) -> BatchJob | None:
        return self._jobs.get(job_id)

    def update(self, job: BatchJob):
        self._jobs[job.id] = job
        self._save_job(job)

    def list_by_state(self, state: JobState) -> list[BatchJob]:
        return [j for j in self._jobs.values() if j.state == state]

    def get_pending(self) -> list[BatchJob]:
        return self.list_by_state(JobState.PENDING)

    def get_retry_waiting(self) -> list[BatchJob]:
        now = time.time()
        jobs = []
        for job in self.list_by_state(JobState.RETRY_WAIT):
            if job.retry_after and job.retry_after <= now:
                jobs.append(job)
        return jobs

    def get_stats(self) -> dict[str, int]:
        stats = {state.value: 0 for state in JobState}
        for job in self._jobs.values():
            stats[job.state.value] += 1
        return stats

    def delete_completed(self, older_than_hours: int = 24):
        cutoff = time.time() - (older_than_hours * 3600)
        to_delete = []
        for job in self._jobs.values():
            if job.state == JobState.COMPLETED and job.updated_at < cutoff:
                to_delete.append(job.id)
        for job_id in to_delete:
            self._delete_job_file(job_id)
            del self._jobs[job_id]
        if to_delete:
            logger.info(f"Deleted {len(to_delete)} completed jobs")


class JobWorker:
    """Worker that processes batch jobs with automatic retry and fallback."""

    def __init__(
        self,
        config: Config,
        provider: GeminiProvider,
        queue: JobQueue,
        metrics: MetricsCollector | None = None,
    ):
        self.config = config
        self.provider = provider
        self.queue = queue
        self.metrics = metrics or MetricsCollector()
        self._running = False
        self._task: asyncio.Task | None = None

    async def process_job(self, job: BatchJob) -> BatchJob:
        job.state = JobState.RUNNING
        job.attempts += 1
        self.queue.update(job)

        logger.info(f"Processing job {job.id} with {job.preferred_model or 'default'}")

        result = await self.provider.generate_text(
            prompt=job.prompt,
            preferred_model=job.preferred_model,
        )

        if result.success:
            job.state = JobState.COMPLETED
            job.result = result.text
            job.result_model = result.model
            logger.info(f"Job {job.id} completed with {result.model}")
        else:
            if job.attempts >= job.max_retries:
                job.state = JobState.FAILED
                job.last_error = result.error.message if result.error else "Unknown error"
                logger.error(f"Job {job.id} failed permanently after {job.attempts} attempts")
            else:
                delay = self._calculate_retry_delay(job, result)
                job.state = JobState.RETRY_WAIT
                job.retry_after = time.time() + delay
                job.last_error = result.error.message if result.error else "Unknown error"
                if result.error and result.error.model:
                    job.fallback_history.append({
                        "from": job.preferred_model or "default",
                        "to": result.error.model,
                        "reason": result.error.message,
                    })
                logger.info(f"Job {job.id} scheduled for retry in {delay:.1f}s")

        self.queue.update(job)
        return job

    def _calculate_retry_delay(self, job: BatchJob, result: GenerationResult) -> float:
        base_delay = self.config.jobs.retry_wait_base
        exponential = min(2 ** (job.attempts - 1), 8)
        delay = base_delay * exponential

        if result.error and result.error.retry_after:
            delay = max(delay, result.error.retry_after)

        return min(delay, self.config.backoff.max_wait)

    async def run_once(self):
        for job in self.queue.get_retry_waiting():
            await self.process_job(job)

        for job in self.queue.get_pending():
            await self.process_job(job)

    async def run_loop(self, interval: float = 5.0):
        self._running = True
        logger.info("Job worker started")

        while self._running:
            try:
                await self.run_once()
            except Exception as e:
                logger.error(f"Worker error: {e}")

            await asyncio.sleep(interval)

        logger.info("Job worker stopped")

    def start(self, interval: float = 5.0):
        self._running = True
        self._task = asyncio.create_task(self.run_loop(interval))

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


def submit_batch_job(
    prompt: str,
    preferred_model: str | None = None,
    metadata: dict[str, Any] | None = None,
    config: Config | None = None,
) -> BatchJob:
    if config is None:
        from llm_router.config import load_config
        config = load_config()

    queue = JobQueue(config.jobs)
    return queue.submit(prompt, preferred_model, metadata)


def get_job_status(job_id: str, config: Config | None = None) -> BatchJob | None:
    if config is None:
        from llm_router.config import load_config
        config = load_config()

    queue = JobQueue(config.jobs)
    return queue.get(job_id)


def list_jobs(state: JobState | None = None, config: Config | None = None) -> list[BatchJob]:
    if config is None:
        from llm_router.config import load_config
        config = load_config()

    queue = JobQueue(config.jobs)
    if state:
        return queue.list_by_state(state)
    return list(queue._jobs.values())