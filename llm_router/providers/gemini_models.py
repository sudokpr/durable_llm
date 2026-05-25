"""Gemini model catalog with rate limits and metadata.

This catalog defines the known Gemini models, their rate limits, and metadata
for fallback routing and quota tracking. Limits are sourced from the Gemini
dashboard and may be updated.

Rate limit abbreviations:
- RPM: Requests per minute
- TPM: Tokens per minute
- RPD: Requests per day
"""

from __future__ import annotations

def _build_catalog():
    raw = {
        "gemini-3-flash": {
            "name": "gemini-3-flash",
            "rpm": 5,
            "tpm": 250000,
            "rpd": 20,
            "tier": "premium",
            "quality_rank": 9,
            "cost_preference": 3,
            "fallback_priority": 1,
            "intended_use": "high-quality reasoning",
        },
        "gemini-3.1-flash-lite": {
            "name": "gemini-3.1-flash-lite",
            "rpm": 15,
            "tpm": 250000,
            "rpd": 500,
            "tier": "budget",
            "quality_rank": 4,
            "cost_preference": 9,
            "fallback_priority": 2,
            "intended_use": "bulk summarization",
        },
        "gemini-2.5-flash-lite": {
            "name": "gemini-2.5-flash-lite",
            "rpm": 10,
            "tpm": 250000,
            "rpd": 20,
            "tier": "standard",
            "quality_rank": 5,
            "cost_preference": 7,
            "fallback_priority": 3,
            "intended_use": "cheap preprocessing",
        },
        "gemini-2.5-flash": {
            "name": "gemini-2.5-flash",
            "rpm": 5,
            "tpm": 250000,
            "rpd": 20,
            "tier": "standard",
            "quality_rank": 7,
            "cost_preference": 5,
            "fallback_priority": 4,
            "intended_use": "general purpose",
        },
        "gemini-3.5-flash": {
            "name": "gemini-3.5-flash",
            "rpm": 5,
            "tpm": 250000,
            "rpd": 20,
            "tier": "premium",
            "quality_rank": 8,
            "cost_preference": 4,
            "fallback_priority": 5,
            "intended_use": "high-quality reasoning",
        },
    }
    return {k: ModelCatalogEntry(**v) for k, v in raw.items()}


GEMINI_MODEL_CATALOG = _build_catalog()
    """A catalog entry for a Gemini model with rate limits and metadata."""

    def __init__(
        self,
        rpm: int,
        tpm: int,
        rpd: int,
        tier: str,
        quality_rank: int,
        cost_preference: int,
        fallback_priority: int,
        intended_use: str,
    ):
        super().__init__(
            rpm=rpm,
            tpm=tpm,
            rpd=rpd,
            tier=tier,
            quality_rank=quality_rank,
            cost_preference=cost_preference,
            fallback_priority=fallback_priority,
            intended_use=intended_use,
        )

    @property
    def rpm(self) -> int:
        return self["rpm"]

    @property
    def tpm(self) -> int:
        return self["tpm"]

    @property
    def rpd(self) -> int:
        return self["rpd"]

    @property
    def tier(self) -> str:
        return self["tier"]

    @property
    def quality_rank(self) -> int:
        return self["quality_rank"]

    @property
    def cost_preference(self) -> int:
        return self["cost_preference"]

    @property
    def fallback_priority(self) -> int:
        return self["fallback_priority"]

    @property
    def intended_use(self) -> str:
        return self["intended_use"]

    def safe_requests_per_minute(self, safety_margin: float = 0.8) -> int:
        """Return a safe RPM with a safety margin to avoid hitting limits."""
        return int(self.rpm * safety_margin)

    def safe_tokens_per_minute(self, safety_margin: float = 0.8) -> int:
        """Return a safe TPM with a safety margin to avoid hitting limits."""
        return int(self.tpm * safety_margin)


class ModelLadder:
    """Manages a prioritized fallback ladder of models."""

    def __init__(self, catalog: dict[str, ModelCatalogEntry], enabled_models: list[str] | None = None):
        self.catalog = catalog
        self._enabled_models = enabled_models or list(catalog.keys())
        self._sorted_ladder: list[str] | None = None

    @property
    def enabled_models(self) -> list[str]:
        return self._enabled_models

    def get_sorted_ladder(self) -> list[str]:
        """Return models sorted by fallback priority (lower = higher priority)."""
        if self._sorted_ladder is None:
            self._sorted_ladder = sorted(
                self._enabled_models,
                key=lambda m: self.catalog[m].fallback_priority,
            )
        return self._sorted_ladder

    def get_next_fallback(self, current_model: str) -> str | None:
        """Get the next fallback model after the current one."""
        ladder = self.get_sorted_ladder()
        try:
            idx = ladder.index(current_model)
            if idx + 1 < len(ladder):
                return ladder[idx + 1]
        except ValueError:
            pass
        return None

    def get_model_by_intent(self, intent: str) -> str | None:
        """Get the best model for a given intent/use case."""
        intent_map = {
            "high-quality reasoning": "gemini-3-flash",
            "bulk summarization": "gemini-3.1-flash-lite",
            "cheap preprocessing": "gemini-2.5-flash-lite",
            "general purpose": "gemini-2.5-flash",
            "fallback model": "gemini-2.5-flash-lite",
        }
        return intent_map.get(intent)


GEMINI_MODEL_CATALOG = {k: ModelCatalogEntry(**v) for k, v in GEMINI_MODEL_CATALOG.items()}


def get_model_entry(model_name: str) -> ModelCatalogEntry | None:
    """Get catalog entry for a model."""
    return GEMINI_MODEL_CATALOG.get(model_name)


def get_default_ladder() -> ModelLadder:
    """Get the default model ladder with all enabled models."""
    return ModelLadder(GEMINI_MODEL_CATALOG)


def build_ladder_from_config(enabled_models: list[str]) -> ModelLadder:
    """Build a model ladder from a list of enabled model names."""
    return ModelLadder(GEMINI_MODEL_CATALOG, enabled_models)