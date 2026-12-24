"""Repeating n-gram loop detector and automatic anti-loop retry wrapper.

Addresses repeating-token loops on long or mixed-script Malayalam/Manglish inputs
(sarvamai/sarvam-translate HF discussions #10 and #13).

Penalty Mapping Note (Heuristic Retry Ladder):
- vLLM / OpenAI-compatible servers use `frequency_penalty` in [0.0, 2.0], which is
  *subtractive and count-scaled* (logit -= penalty * token_count).
- Hugging Face `transformers.generate()` uses `repetition_penalty`, which is
  *multiplicative and sign-branched* (logit / penalty if logit > 0 else logit * penalty),
  where 1.0 is neutral and values < 1.0 actually *encourage* repetition.
- This module drives retries with a heuristic ladder of `frequency_penalty` values
  `(0.5, 0.75, 1.0)` mapped to HF `repetition_penalty` values `(1.125, 1.1875, 1.25)`
  via `1.0 + 0.25 * frequency_penalty`.
- For local Hugging Face generation, use `build_hf_repetition_logits_processor()` which
  passes `prompt_ignore_length=prompt_len` to `RepetitionPenaltyLogitsProcessor` so
  code-switched English words, names, and numbers in the Manglish prompt are NOT penalized.
- `no_repeat_ngram_size` is kept at `0` on the initial attempt and enabled only on retries
  at a conservative value (`5`, then `4`; never `2` or `3`).
"""

from __future__ import annotations

import inspect
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from src.chunker import chunk_text, make_token_counter

_WORD_TOKEN_RE = re.compile(r"[\w\u0D00-\u0D7F']+", re.UNICODE)
_CHAR_RUN_RE = re.compile(r"(.)\1{14,}")
_SUBSTR_REPEAT_RE = re.compile(r"(.{6,48}?)\1{3,}", re.DOTALL)


def map_frequency_to_hf_repetition_penalty(frequency_penalty: float) -> float:
    """Heuristically map a vLLM/OpenAI frequency_penalty (0.0..1.0+) to HF repetition_penalty.

    Note: vLLM `frequency_penalty` is subtractive/count-scaled while HF `repetition_penalty`
    is multiplicative/sign-branched. This linear heuristic maps:
        0.0  -> 1.000
        0.5  -> 1.125
        0.75 -> 1.1875
        1.0  -> 1.250
    """
    if frequency_penalty <= 0.0:
        return 1.0
    return round(1.0 + 0.25 * frequency_penalty, 6)


def build_hf_repetition_logits_processor(
    repetition_penalty: float,
    prompt_len: int,
) -> Any | None:
    """Create a prompt-ignoring HF RepetitionPenaltyLogitsProcessor for local generation.

    Uses `RepetitionPenaltyLogitsProcessor(penalty=..., prompt_ignore_length=prompt_len)`
    so code-switched English words, names, and numbers in the Manglish prompt are never
    penalized during decoding. Falls back to a lightweight slice-equivalent wrapper only
    if an older `transformers` build lacks `prompt_ignore_length`.
    """
    if repetition_penalty <= 1.0:
        return None

    from transformers import RepetitionPenaltyLogitsProcessor

    sig = inspect.signature(RepetitionPenaltyLogitsProcessor.__init__)
    if "prompt_ignore_length" in sig.parameters:
        return RepetitionPenaltyLogitsProcessor(
            penalty=repetition_penalty,
            prompt_ignore_length=prompt_len,
        )

    # Safe fallback for older transformers versions without prompt_ignore_length
    base_processor = RepetitionPenaltyLogitsProcessor(penalty=repetition_penalty)

    class _PromptIgnoringRepetitionPenaltyProcessor:
        def __init__(self, inner: Any, ignore_len: int) -> None:
            self._inner = inner
            self._ignore_len = max(0, ignore_len)

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if input_ids.shape[-1] <= self._ignore_len:
                return scores
            generated_ids = input_ids[:, self._ignore_len :]
            return self._inner(generated_ids, scores)

    return _PromptIgnoringRepetitionPenaltyProcessor(base_processor, prompt_len)


@dataclass(frozen=True)
class LoopReport:
    """Diagnostic result from repeating-loop inspection."""

    is_looping: bool
    reason: str
    repeated_ngram: str = ""
    repeat_count: int = 0


@dataclass(frozen=True)
class DecodingParams:
    """Decoding parameters passed to a generation backend on each attempt."""

    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    attempt: int = 0
    split_depth: int = 0


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for the anti-loop retry ladder and sub-chunk fallback."""

    frequency_penalties: tuple[float, ...] = (0.5, 0.75, 1.0)
    retry_no_repeat_ngram_sizes: tuple[int, ...] = (5, 4, 4)
    max_split_depth: int = 3
    min_subchunk_tokens: int = 128

    def __post_init__(self) -> None:
        if len(self.frequency_penalties) != len(self.retry_no_repeat_ngram_sizes):
            raise ValueError(
                "frequency_penalties and retry_no_repeat_ngram_sizes must have equal length."
            )
        for p in self.frequency_penalties:
            if not (0.0 < p <= 2.0):
                raise ValueError(f"Retry frequency_penalty must be in (0.0, 2.0], got {p}.")
        for n in self.retry_no_repeat_ngram_sizes:
            if n != 0 and n < 4:
                raise ValueError(
                    f"Conservative retry no_repeat_ngram_size must be 0 or >= 4, got {n}."
                )


@dataclass(frozen=True)
class RecoveryResult:
    """Final output and telemetry from anti-loop decoding."""

    text: str
    attempts: int
    loop_detected: bool
    recovered: bool
    split_depth: int
    final_params: DecodingParams
    last_report: LoopReport
    history: list[LoopReport] = field(default_factory=list)


GenerateFn = Callable[[str, DecodingParams], str]


def detect_repetition_loop(
    text: str,
    min_ngram_size: int = 1,
    max_ngram_size: int = 12,
    min_repeats_long: int = 3,
    min_repeats_short: int = 5,
    min_repeats_unigram: int = 6,
) -> LoopReport:
    """Detect degenerate token/n-gram repetition loops in generated translation output.

    Designed to catch real decoder loops while avoiding false positives on normal English
    sentences or mild emphatic repetition (e.g., 'very very good').
    """
    cleaned = text.strip()
    if not cleaned:
        return LoopReport(is_looping=False, reason="empty")

    # 1. Check degenerate single-character runs (e.g., "aaaaaaaaaaaaaaa")
    char_match = _CHAR_RUN_RE.search(cleaned)
    if char_match and not char_match.group(1).isspace() and char_match.group(1) not in "-=_*.":
        run = char_match.group(0)
        return LoopReport(
            is_looping=True,
            reason="degenerate_char_run",
            repeated_ngram=char_match.group(1),
            repeat_count=len(run),
        )

    # 2. Check consecutive word n-gram loops across n = min..max
    tokens = [m.group(0).lower() for m in _WORD_TOKEN_RE.finditer(cleaned)]
    num_tokens = len(tokens)

    if num_tokens >= 3:
        upper_n = min(max_ngram_size, num_tokens // 2)
        # Inspect longer n-grams first to report the most informative repeating phrase.
        for n in range(upper_n, max(1, min_ngram_size) - 1, -1):
            if n == 1:
                threshold = min_repeats_unigram
            elif n == 2:
                threshold = min_repeats_short
            else:
                threshold = min_repeats_long

            i = 0
            while i <= num_tokens - n * threshold:
                gram = tuple(tokens[i : i + n])
                count = 1
                j = i + n
                while j + n <= num_tokens and tuple(tokens[j : j + n]) == gram:
                    count += 1
                    j += n
                if count >= threshold:
                    return LoopReport(
                        is_looping=True,
                        reason=f"consecutive_{n}gram_loop",
                        repeated_ngram=" ".join(gram),
                        repeat_count=count,
                    )
                i += 1

    # 3. Check non-adjacent stagnation in the trailing window (catches A-B-A-B loops)
    if num_tokens >= 36:
        tail = tokens[-80:]
        four_grams = [tuple(tail[i : i + 4]) for i in range(len(tail) - 3)]
        if four_grams:
            most_common_gram, freq = Counter(four_grams).most_common(1)[0]
            if freq >= 4:
                return LoopReport(
                    is_looping=True,
                    reason="trailing_4gram_stagnation",
                    repeated_ngram=" ".join(most_common_gram),
                    repeat_count=freq,
                )

    # 4. Check raw substring loops (catches punctuation/whitespace-free glued loops)
    substr_match = _SUBSTR_REPEAT_RE.search(cleaned)
    if substr_match:
        unit = substr_match.group(1).strip()
        if len(unit) >= 4:
            full_len = len(substr_match.group(0))
            repeats = max(4, full_len // len(substr_match.group(1)))
            return LoopReport(
                is_looping=True,
                reason="consecutive_substring_loop",
                repeated_ngram=unit,
                repeat_count=repeats,
            )

    return LoopReport(is_looping=False, reason="clean")


def _split_chunk_in_half(
    text: str,
    min_subchunk_tokens: int,
    tokenizer: Any | None = None,
) -> list[str]:
    """Split a stubborn chunk into two smaller sub-chunks on sentence or word boundaries."""
    count_tokens = make_token_counter(tokenizer)
    total_tokens = count_tokens(text)
    if total_tokens <= min_subchunk_tokens:
        # Still try a sentence/word midpoint split if there are enough words to separate
        words = text.split()
        if len(words) < 6:
            return [text]
        mid = len(words) // 2
        return [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]

    target_budget = max(min_subchunk_tokens, total_tokens // 2)
    subchunks = chunk_text(
        text,
        max_input_tokens=target_budget,
        overlap_sentences=0,
        tokenizer=tokenizer,
    )
    if len(subchunks) >= 2:
        return [c.text for c in subchunks]

    # Fallback midpoint word split when a single sentence didn't split cleanly
    words = text.split()
    if len(words) < 4:
        return [text]
    mid = len(words) // 2
    return [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]


def decode_with_loop_recovery(
    text: str,
    generate_fn: GenerateFn,
    retry_config: RetryConfig | None = None,
    tokenizer: Any | None = None,
    _split_depth: int = 0,
) -> RecoveryResult:
    """Decode a chunk and automatically recover from repeating-token loops.

    Recovery strategy:
    1. Attempt 0: Base decode (`frequency_penalty=0.0`, HF `repetition_penalty=1.0`,
       `no_repeat_ngram_size=0`).
    2. Penalty ladder retries: Escalate `frequency_penalty` across `(0.5, 0.75, 1.0)`
       -> HF `repetition_penalty` `(1.125, 1.1875, 1.25)` with conservative
       `no_repeat_ngram_size` `(5, 4, 4)`.
    3. Sub-chunk fallback: Progressively split stubborn chunks in half (up to
       `max_split_depth`) and recursively decode each smaller sub-chunk.
    """
    cfg = retry_config or RetryConfig()
    history: list[LoopReport] = []
    attempts = 0
    loop_ever_detected = False

    # Build the attempt schedule: base attempt (only at depth 0) + penalty ladder.
    schedule: list[DecodingParams] = []
    if _split_depth == 0:
        schedule.append(
            DecodingParams(
                frequency_penalty=0.0,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                attempt=0,
                split_depth=0,
            )
        )
        for idx, (freq_p, ngram_sz) in enumerate(
            zip(cfg.frequency_penalties, cfg.retry_no_repeat_ngram_sizes),
            start=1,
        ):
            schedule.append(
                DecodingParams(
                    frequency_penalty=freq_p,
                    repetition_penalty=map_frequency_to_hf_repetition_penalty(freq_p),
                    no_repeat_ngram_size=ngram_sz,
                    attempt=idx,
                    split_depth=0,
                )
            )
    else:
        # Sub-chunks already start at the strongest retry penalty tier.
        strongest_fp = cfg.frequency_penalties[-1]
        strongest_ngram = cfg.retry_no_repeat_ngram_sizes[-1]
        schedule.append(
            DecodingParams(
                frequency_penalty=strongest_fp,
                repetition_penalty=map_frequency_to_hf_repetition_penalty(strongest_fp),
                no_repeat_ngram_size=strongest_ngram,
                attempt=0,
                split_depth=_split_depth,
            )
        )

    last_output = ""
    last_params = schedule[0]
    last_report = LoopReport(is_looping=False, reason="clean")

    for params in schedule:
        attempts += 1
        last_params = params
        last_output = generate_fn(text, params)
        last_report = detect_repetition_loop(last_output)
        history.append(last_report)

        if not last_report.is_looping:
            return RecoveryResult(
                text=last_output,
                attempts=attempts,
                loop_detected=loop_ever_detected,
                recovered=loop_ever_detected,
                split_depth=_split_depth,
                final_params=params,
                last_report=last_report,
                history=history,
            )
        loop_ever_detected = True

    # Escalate to progressively smaller sub-chunks if penalty retries still looped.
    if _split_depth < cfg.max_split_depth:
        sub_texts = _split_chunk_in_half(
            text,
            min_subchunk_tokens=cfg.min_subchunk_tokens,
            tokenizer=tokenizer,
        )
        if len(sub_texts) > 1:
            sub_outputs: list[str] = []
            max_depth_seen = _split_depth + 1
            for sub in sub_texts:
                sub_res = decode_with_loop_recovery(
                    sub,
                    generate_fn=generate_fn,
                    retry_config=cfg,
                    tokenizer=tokenizer,
                    _split_depth=_split_depth + 1,
                )
                attempts += sub_res.attempts
                max_depth_seen = max(max_depth_seen, sub_res.split_depth)
                history.extend(sub_res.history)
                sub_outputs.append(sub_res.text.strip())
                last_params = sub_res.final_params

            combined = " ".join(part for part in sub_outputs if part).strip()
            combined_report = detect_repetition_loop(combined)
            history.append(combined_report)
            return RecoveryResult(
                text=combined,
                attempts=attempts,
                loop_detected=True,
                recovered=not combined_report.is_looping,
                split_depth=max_depth_seen,
                final_params=last_params,
                last_report=combined_report,
                history=history,
            )

    # Exhausted all recovery tiers; return best-effort final attempt with telemetry.
    return RecoveryResult(
        text=last_output,
        attempts=attempts,
        loop_detected=True,
        recovered=False,
        split_depth=_split_depth,
        final_params=last_params,
        last_report=last_report,
        history=history,
    )
