"""Utility functions for LLM Router."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def chunk_text(text: str, chunk_size: int = 4000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks for processing."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        if start > 0:
            start -= overlap
        chunk = text[start:end]
        chunks.append(chunk)
        start = end

    return chunks


def estimate_tokens(text: str) -> int:
    """Rough estimation of token count (4 chars per token average)."""
    return len(text) // 4


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to max length with suffix."""
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def clean_markdown(text: str) -> str:
    """Remove markdown formatting for plain text output."""
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`[^`]+`", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_json_safe(path: Path) -> dict[str, Any] | None:
    """Safely load JSON file, return None on error."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save_json_safe(data: dict[str, Any], path: Path) -> bool:
    """Safely save JSON file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return True
    except Exception:
        return False


def hash_prompt(prompt: str) -> str:
    """Generate a hash of a prompt for deduplication."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def parse_key_value_pairs(text: str) -> dict[str, str]:
    """Parse key=value pairs from text."""
    pairs = {}
    for line in text.strip().split("\n"):
        if "=" in line:
            key, value = line.split("=", 1)
            pairs[key.strip()] = value.strip()
    return pairs