"""Configuration module for LLM Router."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path.home() / ".llm_router" / "config.yaml"
DEFAULT_DATA_DIR = Path.home() / ".llm_router"
DEFAULT_JOBS_DIR = DEFAULT_DATA_DIR / "jobs"
DEFAULT_LOGS_DIR = DEFAULT_DATA_DIR / "logs"
DEFAULT_QUOTA_DB = DEFAULT_DATA_DIR / "quota.db"


@dataclass
class RetryConfig:
    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


@dataclass
class BackoffConfig:
    min_wait: float = 5.0
    max_wait: float = 300.0
    rate_limit_multiplier: float = 1.5


@dataclass
class ModelConfig:
    name: str
    rpm: int = 5
    tpm: int = 250000
    rpd: int = 20
    enabled: bool = True
    tier: str = "standard"
    quality_rank: int = 5
    cost_preference: int = 5
    fallback_priority: int = 10
    intended_use: str = "general"


@dataclass
class LoggingConfig:
    path: Path = field(default_factory=lambda: DEFAULT_LOGS_DIR)
    level: str = "INFO"
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


@dataclass
class JobsConfig:
    path: Path = field(default_factory=lambda: DEFAULT_JOBS_DIR)
    max_concurrent: int = 5
    retry_wait_base: float = 30.0
    max_retries: int = 10


@dataclass
class QuotaConfig:
    db_path: Path = field(default_factory=lambda: DEFAULT_QUOTA_DB)
    track_tokens: bool = True
    track_per_minute: bool = True
    track_per_day: bool = True


@dataclass
class Config:
    api_key: str = ""
    models: list[ModelConfig] = field(default_factory=list)
    default_model: str = "gemini-3-flash"
    retry: RetryConfig = field(default_factory=RetryConfig)
    backoff: BackoffConfig = field(default_factory=BackoffConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    jobs: JobsConfig = field(default_factory=JobsConfig)
    quota: QuotaConfig = field(default_factory=QuotaConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        retry_data = data.get("retry", {})
        retry_config = RetryConfig(**retry_data) if retry_data else RetryConfig()

        backoff_data = data.get("backoff", {})
        backoff_config = BackoffConfig(**backoff_data) if backoff_data else BackoffConfig()

        logging_data = data.get("logging", {})
        log_path = Path(logging_data.get("path", str(DEFAULT_LOGS_DIR)))
        logging_config = LoggingConfig(path=log_path, **{
            k: v for k, v in logging_data.items() if k != "path"
        })

        jobs_data = data.get("jobs", {})
        jobs_path = Path(jobs_data.get("path", str(DEFAULT_JOBS_DIR)))
        jobs_config = JobsConfig(path=jobs_path, **{
            k: v for k, v in jobs_data.items() if k != "path"
        })

        quota_data = data.get("quota", {})
        quota_db_path = Path(quota_data.get("db_path", str(DEFAULT_QUOTA_DB)))
        quota_config = QuotaConfig(db_path=quota_db_path, **{
            k: v for k, v in quota_data.items() if k != "db_path"
        })

        models = []
        for model_data in data.get("models", []):
            models.append(ModelConfig(**model_data))

        return cls(
            api_key=data.get("api_key", ""),
            models=models,
            default_model=data.get("default_model", "gemini-3-flash"),
            retry=retry_config,
            backoff=backoff_config,
            logging=logging_config,
            jobs=jobs_config,
            quota=quota_config,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_key": self.api_key,
            "default_model": self.default_model,
            "retry": {
                "max_retries": self.retry.max_retries,
                "initial_delay": self.retry.initial_delay,
                "max_delay": self.retry.max_delay,
                "exponential_base": self.retry.exponential_base,
                "jitter": self.retry.jitter,
            },
            "backoff": {
                "min_wait": self.backoff.min_wait,
                "max_wait": self.backoff.max_wait,
                "rate_limit_multiplier": self.backoff.rate_limit_multiplier,
            },
            "logging": {
                "path": str(self.logging.path),
                "level": self.logging.level,
                "max_bytes": self.logging.max_bytes,
                "backup_count": self.logging.backup_count,
                "format": self.logging.format,
            },
            "jobs": {
                "path": str(self.jobs.path),
                "max_concurrent": self.jobs.max_concurrent,
                "retry_wait_base": self.jobs.retry_wait_base,
                "max_retries": self.jobs.max_retries,
            },
            "quota": {
                "db_path": str(self.quota.db_path),
                "track_tokens": self.quota.track_tokens,
                "track_per_minute": self.quota.track_per_minute,
                "track_per_day": self.quota.track_per_day,
            },
            "models": [
                {
                    "name": m.name,
                    "rpm": m.rpm,
                    "tpm": m.tpm,
                    "rpd": m.rpd,
                    "enabled": m.enabled,
                    "tier": m.tier,
                    "quality_rank": m.quality_rank,
                    "cost_preference": m.cost_preference,
                    "fallback_priority": m.fallback_priority,
                    "intended_use": m.intended_use,
                }
                for m in self.models
            ],
        }


def load_config(config_path: Path | str | None = None) -> Config:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        default_config = _get_default_config()
        save_config(default_config, path)
        return default_config

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    return Config.from_dict(data)


def save_config(config: Config, config_path: Path | str | None = None) -> None:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)


def _get_default_config() -> Config:
    from llm_router.providers.gemini import GEMINI_MODEL_CATALOG

    models = [ModelConfig(**m) for m in GEMINI_MODEL_CATALOG.values()]

    return Config(
        api_key=os.environ.get("GEMINI_API_KEY", ""),
        models=models,
        default_model="gemini-3-flash",
        retry=RetryConfig(),
        backoff=BackoffConfig(),
        logging=LoggingConfig(),
        jobs=JobsConfig(),
        quota=QuotaConfig(),
    )


def create_example_config(path: Path | str | None = None) -> Path:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    config = _get_default_config()
    save_config(config, path)
    return path