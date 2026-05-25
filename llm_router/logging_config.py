"""Logging configuration for LLM Router."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from llm_router.config import LoggingConfig


_loggers: dict[str, logging.Logger] = {}
_configured: bool = False


def setup_logging(config: LoggingConfig | None = None) -> None:
    global _configured
    if _configured:
        return

    if config is None:
        config = LoggingConfig()

    config.path.mkdir(parents=True, exist_ok=True)

    log_format = config.format
    level = getattr(logging, config.level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if root_logger.handlers:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(log_format))
    root_logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        config.path / "llm_router.log",
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(log_format))
    root_logger.addHandler(file_handler)

    _configured = True


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    if not _configured:
        setup_logging()

    if name not in _loggers:
        logger = logging.getLogger(name)
        if level is not None:
            logger.setLevel(level)
        _loggers[name] = logger
    return _loggers[name]