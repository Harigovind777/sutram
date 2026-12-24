"""Tokenizer-aware semantic chunker for Malayalam (ml) and Manglish (ml-Latn) text.

Splits long documents cleanly on paragraph and sentence boundaries so each chunk stays
within a safe input token budget (default: 1,800 tokens inside sarvam-translate's 4K-8K
total sequence window), carries optional 1-sentence leading overlap for cross-chunk
continuity, and stitches chunk translations with fuzzy boundary deduplication.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable, Sequence

TokenCounter = Callable[[str], int]

# Malayalam Unicode block: U+0D00..U+0D7F
_MALAYALAM_START = 0x0D00
_MALAYALAM_END = 0x0D7F

# Common abbreviations that should not trigger sentence splits
_ABBREV_PATTERN = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Rs|No|vs|etc|e\.g|i\.e))\.$",
    re.IGNORECASE,
)

# Sentence boundary regex: split after ., !, ?, Malayalam/Indic danda (।), or ellipsis
# when followed by whitespace.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।…])\s+")
_WORD_NORM_RE = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    """A single semantic chunk prepared for translation."""

    index: int
    text: str
    core_text: str
    overlap_prefix: str
    has_leading_overlap: bool
    overlap_sentence_count: int
    token_count: int
    starts_new_paragraph: bool


def estimate_tokens_offline(text: str) -> int:
    """Estimate token count offline without downloading a Hugging Face tokenizer.

    Uses a conservative script-aware heuristic reflecting Gemma-3 BPE behavior:
    - Malayalam Unicode characters (U+0D00..U+0D7F) expand heavily (~1.25 tokens/char).
    - Other non-ASCII characters default to ~1.0 token/char.
    - Latin/ASCII non-whitespace characters (Manglish/English) average ~0.35 tokens/char.
    - Whitespace contributes ~0.15 tokens/char.
    """
    if not text or not text.strip():
        return 0

    weighted = 0.0
    for ch in text:
        code = ord(ch)
        if _MALAYALAM_START <= code <= _MALAYALAM_END:
            weighted += 1.25
        elif code > 127:
            weighted += 1.0
        elif ch.isspace():
            weighted += 0.15
        else:
            weighted += 0.35

    return max(1, math.ceil(weighted))


def make_token_counter(tokenizer: Any | None = None) -> TokenCounter:
    """Return a token counting function from an HF tokenizer, callable, or offline fallback."""
    if tokenizer is None:
        return estimate_tokens_offline

    if callable(tokenizer) and not hasattr(tokenizer, "encode"):
        return tokenizer

    if hasattr(tokenizer, "encode"):
        def _count(text: str) -> int:
            if not text:
                return 0
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(tokenizer.encode(text))

        return _count

    raise TypeError(
        "tokenizer must be None, a callable(str) -> int, or an object with an .encode() method."
    )


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into clean sentences without breaking common abbreviations."""
    cleaned = text.strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    # Treat single newlines inside a paragraph (e.g., WhatsApp chat turns) as boundaries too.
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        raw_parts = _SENTENCE_SPLIT_RE.split(line)
        buffer = ""
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            candidate = f"{buffer} {part}".strip() if buffer else part
            if _ABBREV_PATTERN.search(candidate):
                buffer = candidate
            else:
                sentences.append(candidate)
                buffer = ""
        if buffer:
            sentences.append(buffer)

    return sentences


def _split_oversized_sentence(
    sentence: str,
    max_input_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Break a single oversized sentence on word (or character) boundaries to fit budget."""
    if count_tokens(sentence) <= max_input_tokens:
        return [sentence]

    words = sentence.split()
    segments: list[str] = []
    current_words: list[str] = []

    for word in words:
        # Handle a pathologically long single token (e.g., unbroken URL or repeated chars)
        if count_tokens(word) > max_input_tokens:
            if current_words:
                segments.append(" ".join(current_words))
                current_words = []
            segments.extend(_split_oversized_word(word, max_input_tokens, count_tokens))
            continue

        candidate = " ".join(current_words + [word])
        if current_words and count_tokens(candidate) > max_input_tokens:
            segments.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        segments.append(" ".join(current_words))

    return segments


def _split_oversized_word(
    word: str,
    max_input_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Fallback character-level split when an individual whitespace-free token exceeds budget."""
    pieces: list[str] = []
    start = 0
    n = len(word)
    while start < n:
        low = 1
        high = n - start
        best = 1
        while low <= high:
            mid = (low + high) // 2
            piece = word[start : start + mid]
            if count_tokens(piece) <= max_input_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(word[start : start + best])
        start += best
    return pieces


def chunk_text(
    text: str,
    max_input_tokens: int = 1800,
    overlap_sentences: int = 1,
    tokenizer: Any | None = None,
) -> list[Chunk]:
    """Split text into semantic chunks within `max_input_tokens` with optional overlap.

    Args:
        text: Input Malayalam, Manglish (`ml-Latn`), or mixed-script text.
        max_input_tokens: Strict maximum token count per chunk (default: 1800).
        overlap_sentences: Number of trailing sentences from the previous chunk to prepend
            as leading context to the next chunk (default: 1).
        tokenizer: Optional Hugging Face tokenizer or callable(str) -> int. Uses offline
            script-aware estimation when omitted.

    Returns:
        Ordered list of `Chunk` objects guaranteed to satisfy `chunk.token_count <= max_input_tokens`.
    """
    if max_input_tokens < 1:
        raise ValueError("max_input_tokens must be >= 1.")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0.")

    cleaned = text.strip()
    if not cleaned:
        return []

    count_tokens = make_token_counter(tokenizer)

    # Split into paragraphs first to preserve document structure.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    units: list[tuple[str, bool]] = []  # (sentence_or_segment, starts_new_paragraph)

    for para_idx, para in enumerate(paragraphs):
        para_sentences = split_sentences(para)
        first_in_para = True
        for sent in para_sentences:
            segments = _split_oversized_sentence(sent, max_input_tokens, count_tokens)
            for seg in segments:
                units.append((seg, first_in_para and para_idx > 0))
                first_in_para = False

    chunks: list[Chunk] = []
    current_core: list[str] = []
    current_overlap: list[str] = []
    current_starts_new_para = False

    def _assemble(overlap_list: list[str], core_list: list[str]) -> str:
        return " ".join(overlap_list + core_list).strip()

    def _flush() -> None:
        nonlocal current_core, current_overlap, current_starts_new_para
        if not current_core:
            return
        full_text = _assemble(current_overlap, current_core)
        core_text = " ".join(current_core).strip()
        overlap_prefix = " ".join(current_overlap).strip()
        has_overlap = len(current_overlap) > 0
        chunks.append(
            Chunk(
                index=len(chunks),
                text=full_text,
                core_text=core_text,
                overlap_prefix=overlap_prefix,
                has_leading_overlap=has_overlap,
                overlap_sentence_count=len(current_overlap),
                token_count=count_tokens(full_text),
                starts_new_paragraph=current_starts_new_para,
            )
        )

    for unit_text, starts_para in units:
        if not current_core:
            current_core = [unit_text]
            current_starts_new_para = starts_para
            continue

        # Respect paragraph boundaries when adding the next paragraph would cross the budget
        # or if joining would exceed max_input_tokens.
        candidate_text = _assemble(current_overlap, current_core + [unit_text])
        if count_tokens(candidate_text) <= max_input_tokens and not (
            starts_para and count_tokens(candidate_text) > int(max_input_tokens * 0.85)
        ):
            current_core.append(unit_text)
            continue

        # Flush current chunk and seed next chunk with leading overlap if it fits budget.
        prev_core = list(current_core)
        _flush()

        next_overlap: list[str] = []
        if overlap_sentences > 0:
            candidate_overlap = prev_core[-overlap_sentences:]
            # Trim overlap from the left if overlap + new unit exceeds max_input_tokens.
            while candidate_overlap:
                if count_tokens(_assemble(candidate_overlap, [unit_text])) <= max_input_tokens:
                    next_overlap = candidate_overlap
                    break
                candidate_overlap = candidate_overlap[1:]

        current_overlap = next_overlap
        current_core = [unit_text]
        current_starts_new_para = starts_para

    _flush()
    return chunks


def _normalize_sentence(sentence: str) -> str:
    lowered = sentence.lower().strip()
    no_punct = _WORD_NORM_RE.sub(" ", lowered)
    return " ".join(no_punct.split())


def _sentences_similar(
    prev_sentence: str,
    curr_sentence: str,
    threshold: float = 0.62,
) -> bool:
    """Fuzzy sentence-boundary similarity for paraphrased overlap translations."""
    norm_prev = _normalize_sentence(prev_sentence)
    norm_curr = _normalize_sentence(curr_sentence)
    if not norm_prev or not norm_curr:
        return False
    if norm_prev == norm_curr:
        return True

    seq_ratio = SequenceMatcher(None, norm_prev, norm_curr).ratio()
    if seq_ratio >= threshold:
        return True

    tokens_prev = set(norm_prev.split())
    tokens_curr = set(norm_curr.split())
    union = tokens_prev | tokens_curr
    if not union:
        return False

    jaccard = len(tokens_prev & tokens_curr) / len(union)
    if jaccard >= max(0.50, threshold - 0.08):
        return True

    # Handle slight lexical expansion/contraction where most content words match.
    min_len = min(len(tokens_prev), len(tokens_curr))
    if min_len >= 3:
        containment = len(tokens_prev & tokens_curr) / min_len
        if containment >= 0.75 and seq_ratio >= 0.50:
            return True

    return False


def merge_chunk_translations(
    chunks: Sequence[Chunk],
    translations: Sequence[str],
    deduplicate_overlap: bool = True,
    overlap_similarity_threshold: float = 0.62,
) -> str:
    """Stitch translated chunks back into a coherent document.

    When `deduplicate_overlap=True`, trims leading overlap sentence(s) from a chunk's
    translation ONLY when `chunk.has_leading_overlap` is True AND the leading sentence
    matches the previous chunk's trailing sentence under fuzzy similarity.
    Never trims when `chunk.has_leading_overlap` is False.
    """
    if len(chunks) != len(translations):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match translation count ({len(translations)})."
        )
    if not chunks:
        return ""

    stitched_parts: list[str] = []
    prev_sentences: list[str] = []

    for idx, (chunk, raw_translation) in enumerate(zip(chunks, translations)):
        translated = raw_translation.strip()
        if not translated:
            continue

        curr_sentences = split_sentences(translated)

        if (
            idx > 0
            and deduplicate_overlap
            and chunk.has_leading_overlap
            and prev_sentences
            and len(curr_sentences) > 1
        ):
            max_to_trim = min(
                chunk.overlap_sentence_count,
                len(prev_sentences),
                len(curr_sentences) - 1,
            )
            trimmed = 0
            for offset in range(max_to_trim):
                prev_candidate = prev_sentences[-max_to_trim + offset]
                curr_candidate = curr_sentences[offset]
                if _sentences_similar(
                    prev_candidate,
                    curr_candidate,
                    threshold=overlap_similarity_threshold,
                ):
                    trimmed += 1
                else:
                    break

            # Fallback single-sentence check against the very last sentence of previous chunk
            if trimmed == 0 and _sentences_similar(
                prev_sentences[-1],
                curr_sentences[0],
                threshold=overlap_similarity_threshold,
            ):
                trimmed = 1

            if trimmed > 0:
                curr_sentences = curr_sentences[trimmed:]
                translated = " ".join(curr_sentences).strip()

        if not stitched_parts:
            stitched_parts.append(translated)
        elif chunk.starts_new_paragraph:
            stitched_parts.append("\n\n" + translated)
        else:
            stitched_parts.append(" " + translated)

        prev_sentences = curr_sentences if curr_sentences else prev_sentences

    return "".join(stitched_parts).strip()
