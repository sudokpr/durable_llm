"""LLM Router - Lightweight LLM orchestration framework for personal automation."""

__version__ = "0.1.0"

from llm_router.providers.gemini import GeminiProvider
from llm_router.config import Config, load_config
from llm_router.logging_config import get_logger

__all__ = [
    "GeminiProvider",
    "Config",
    "load_config",
    "get_logger",
    "__version__",
]


def generate_text(prompt: str, preferred_model: str | None = None, **kwargs):
    """Generate text using the default provider.

    Args:
        prompt: The prompt to send to the model.
        preferred_model: Preferred model to use (falls back if unavailable).
        **kwargs: Additional arguments passed to provider.

    Returns:
        Generated text response.
    """
    config = load_config()
    provider = GeminiProvider(config)
    return provider.generate_text(prompt, preferred_model=preferred_model, **kwargs)