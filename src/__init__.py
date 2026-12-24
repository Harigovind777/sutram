"""Sutram: Anti-loop Malayalam-English (ml-Latn Manglish) to English translation pipeline."""

from __future__ import annotations

__version__ = "0.1.0"

DEFAULT_MODEL_ID = "sarvamai/sarvam-translate"
SYSTEM_PROMPT = "Translate the following text to English."
DEFAULT_SEED = 42

GOLD_CATEGORIES: tuple[str, ...] = (
    "kerala_slang",
    "vowel_drops",
    "sarcasm",
    "code_switching",
    "idioms_and_mixed",
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_SEED",
    "GOLD_CATEGORIES",
    "SYSTEM_PROMPT",
    "__version__",
]
