"""Gemini provider implementation with retry and fallback logic."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import aiohttp

from llm_router.config import Config, ModelConfig
from llm_router.providers.gemini_models import (
    GEMINI_MODEL_CATALOG,
    ModelLadder,
    get_model_entry,
)
from llm_router.logging_config import get_logger
from llm_router.metrics import MetricsCollector

logger = get_logger(__name__)


class ErrorType(Enum):
    RATE_LIMIT = "rate_limit"
    AUTH_FAILURE = "auth_failure"
    TRANSIENT_NETWORK = "transient_network"
    INVALID_PROMPT = "invalid_prompt"
    MODEL_UNAVAILABLE = "model_unavailable"
    QUOTA_EXHAUSTED = "quota_exhausted"
    UNKNOWN = "unknown"


@dataclass
class ProviderError(Exception):
    error_type: ErrorType
    message: str
    retry_after: float | None = None
    model: str | None = None
    is_retryable: bool = True


@dataclass
class GenerationResult:
    text: str
    model: str
    success: bool
    error: ProviderError | None = None
    latency_ms: float = 0.0
    tokens_used: int = 0
    attempts: int = 1


@dataclass
class FallbackEvent:
    from_model: str
    to_model: str
    reason: str
    timestamp: float = field(default_factory=time.time)


class GeminiProvider:
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, config: Config, metrics: MetricsCollector | None = None):
        self.config = config
        self.metrics = metrics or MetricsCollector()
        self._ladder = ModelLadder(
            GEMINI_MODEL_CATALOG,
            [m.name for m in config.models if m.enabled],
        )
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    def _classify_error(self, status: int, data: dict[str, Any] | None) -> tuple[ErrorType, str, bool, float | None]:
        if status == 429:
            retry_after = data.get("error", {}).get("retryAfter", 60) if data else 60
            return ErrorType.RATE_LIMIT, "Rate limit exceeded", True, retry_after

        if status == 403:
            return ErrorType.AUTH_FAILURE, "Authentication failed", False, None

        if status == 400:
            msg = data.get("error", {}).get("message", "") if data else ""
            return ErrorType.INVALID_PROMPT, f"Invalid request: {msg}", False, None

        if status == 404:
            return ErrorType.MODEL_UNAVAILABLE, "Model not found", False, None

        if status >= 500:
            return ErrorType.TRANSIENT_NETWORK, "Server error", True, None

        if data:
            msg = data.get("error", {}).get("message", "") if isinstance(data, dict) else str(data)
            if "quota" in msg.lower():
                return ErrorType.QUOTA_EXHAUSTED, "Quota exhausted", True, None

        return ErrorType.UNKNOWN, "Unknown error", True, None

    async def _make_request(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> tuple[dict[str, Any], float]:
        url = f"{self.BASE_URL}/{model}:generateContent"
        params = {"key": self.config.api_key}

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        session = await self._get_session()
        start = time.time()

        async with session.post(url, json=payload, params=params, timeout=aiohttp.ClientTimeout(total=60)) as resp:
            data = await resp.json()
            latency = (time.time() - start) * 1000

            return {"status": resp.status, "data": data, "latency_ms": latency}

    def _parse_response(self, data: dict[str, Any]) -> str:
        try:
            candidates = data.get("candidates", [])
            if candidates:
                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                if parts:
                    return parts[0].get("text", "")
            return ""
        except (KeyError, IndexError, TypeError):
            return ""

    async def generate_text(
        self,
        prompt: str,
        preferred_model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        _fallback_history: list[FallbackEvent] | None = None,
    ) -> GenerationResult:
        """Generate text with automatic retry and fallback.

        Args:
            prompt: The input prompt.
            preferred_model: Preferred model to use first.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            _fallback_history: Internal list tracking fallback events.

        Returns:
            GenerationResult with text or error information.
        """
        if _fallback_history is None:
            _fallback_history = []

        model = preferred_model or self.config.default_model
        attempts = 0
        max_attempts = self.config.retry.max_retries * len(self._ladder.enabled_models)

        while attempts < max_attempts:
            attempts += 1
            model_entry = get_model_entry(model)

            if not model_entry:
                logger.warning(f"Model {model} not in catalog, trying next fallback")
                model = self._ladder.get_next_fallback(model)
                if not model:
                    return GenerationResult(
                        text="",
                        model=preferred_model or self.config.default_model,
                        success=False,
                        error=ProviderError(
                            ErrorType.MODEL_UNAVAILABLE,
                            "No available models in ladder",
                            model=preferred_model,
                        ),
                    )
                continue

            logger.info(f"Attempting generation with {model} (attempt {attempts})")

            try:
                response = await self._make_request(model, prompt, temperature, max_tokens)
                status = response["status"]
                data = response["data"]
                latency = response["latency_ms"]

                self.metrics.record_request(model, latency, success=status < 400)

                if status == 200:
                    text = self._parse_response(data)
                    logger.info(f"Successfully generated text with {model}")
                    return GenerationResult(
                        text=text,
                        model=model,
                        success=True,
                        latency_ms=latency,
                        attempts=attempts,
                    )

                error_type, msg, is_retryable, retry_after = self._classify_error(status, data)
                self.metrics.record_failure(model, error_type.value)

                logger.warning(f"Error with {model}: {msg} (type: {error_type.value})")

                if not is_retryable:
                    model = self._ladder.get_next_fallback(model)
                    if model:
                        _fallback_history.append(FallbackEvent(
                            from_model=model,
                            to_model=model,
                            reason=f"Non-retryable error: {msg}",
                        ))
                        logger.info(f"Falling back to {model} due to non-retryable error")
                        continue
                    return GenerationResult(
                        text="",
                        model=preferred_model or self.config.default_model,
                        success=False,
                        error=ProviderError(error_type, msg, False, model=model),
                        attempts=attempts,
                    )

                if error_type == ErrorType.RATE_LIMIT and retry_after:
                    wait_time = min(retry_after, self.config.backoff.max_wait)
                    logger.info(f"Rate limited on {model}, waiting {wait_time}s before retry/fallback")
                    await asyncio.sleep(wait_time)

                    model = self._ladder.get_next_fallback(model)
                    if model:
                        _fallback_history.append(FallbackEvent(
                            from_model=model,
                            to_model=model,
                            reason=f"Rate limit, waited {wait_time}s",
                        ))
                        logger.info(f"Falling back to {model}")
                        continue

            except asyncio.TimeoutError:
                logger.warning(f"Timeout on {model}, trying next model")
                self.metrics.record_failure(model, "timeout")
                model = self._ladder.get_next_fallback(model)
                if model:
                    _fallback_history.append(FallbackEvent(
                        from_model=model,
                        to_model=model,
                        reason="Timeout",
                    ))
                continue

            except Exception as e:
                logger.error(f"Unexpected error with {model}: {e}")
                self.metrics.record_failure(model, "exception")
                model = self._ladder.get_next_fallback(model)
                if model:
                    _fallback_history.append(FallbackEvent(
                        from_model=model,
                        to_model=model,
                        reason=f"Exception: {str(e)}",
                    ))
                continue

        return GenerationResult(
            text="",
            model=preferred_model or self.config.default_model,
            success=False,
            error=ProviderError(ErrorType.QUOTA_EXHAUSTED, "All models exhausted after retries"),
            attempts=attempts,
        )

    def generate_text_sync(
        self,
        prompt: str,
        preferred_model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> GenerationResult:
        """Synchronous wrapper for generate_text."""
        return asyncio.run(self.generate_text(prompt, preferred_model, temperature, max_tokens))


class SyncGeminiProvider(GeminiProvider):
    """Synchronous variant of GeminiProvider."""

    def __init__(self, config: Config, metrics: MetricsCollector | None = None):
        super().__init__(config, metrics)
        self._sync_session = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._sync_session is None or self._sync_session.closed:
            self._sync_session = aiohttp.ClientSession()
        return self._sync_session

    def generate_text(
        self,
        prompt: str,
        preferred_model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> GenerationResult:
        """Synchronous text generation."""
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                super().generate_text(prompt, preferred_model, temperature, max_tokens)
            )
        finally:
            loop.close()