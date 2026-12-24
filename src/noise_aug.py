"""Colloquial Malayalam-English (ml-Latn Manglish) phonetic noise augmenter.

Transforms clean Romanized Malayalam text into realistic Kerala WhatsApp/chat Manglish
by applying deterministic, seed-controlled phonetic and orthographic variations:
- High-frequency vowel drops (e.g., 'njan' -> 'njn', 'evide' -> 'evde', 'ippo' -> 'ipo')
- Internal short-vowel dropping on longer Romanized Malayalam tokens
- Double-vowel length variations ('aa'/'ee'/'oo')
- Retroflex/liquid swaps ('zh' <-> 'l', 'th' -> 't', 'dh' -> 'd')
- Common spoken contractions ('aanu' -> 'aan', 'und' -> 'nd', 'alle' -> 'le')

Preserves Malayalam Unicode script (U+0D00..U+0D7F), URLs, numbers, and common English
code-switched words intact.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from src import DEFAULT_SEED

# Word-level Kerala WhatsApp / spoken Manglish shorthands
LEXICAL_VOWEL_DROPS: dict[str, tuple[str, ...]] = {
    "njan": ("njn", "njan"),
    "evide": ("evde", "evideya", "evda"),
    "evideya": ("evdeya", "evda"),
    "ippo": ("ipo", "ippo"),
    "ippol": ("ipo", "ipl"),
    "avide": ("avde", "avda"),
    "ivide": ("ivde", "ivda"),
    "engane": ("engne", "engna"),
    "enthu": ("enth", "entha"),
    "enthanu": ("entha", "enthan"),
    "ningal": ("ngl", "nngl"),
    "nammal": ("nml", "nmml"),
    "pinne": ("pne", "pinne"),
    "pakshe": ("pkshe", "pakshe"),
    "paranju": ("prnju", "prnj"),
    "parayam": ("prym", "pryam"),
    "cheyyam": ("chym", "chyam"),
    "cheythu": ("chythu", "chthu"),
    "varam": ("vrm", "varam"),
    "vannu": ("vnu", "vannu"),
    "pokam": ("pkm", "pvm"),
    "povam": ("pvm", "povm"),
    "poyi": ("poyi", "pooyi"),
    "vendam": ("vnda", "venda"),
    "venda": ("vnda", "vnd"),
    "ariyam": ("arym", "ariym"),
    "ariyaam": ("arym", "ariym"),
    "ariyilla": ("areela", "arylla"),
    "sugham": ("sghm", "sugam"),
    "machane": ("mchne", "machne"),
    "kure": ("kre", "kure"),
    "appol": ("apo", "appo"),
    "appo": ("apo", "appo"),
    "nalla": ("nla", "nalla"),
    "ithu": ("ith", "itu"),
    "athu": ("ath", "atu"),
    "ellam": ("ellm", "elm"),
    "koode": ("kde", "kude"),
    "enthengilum": ("enthelum", "enthlm"),
    "kurachu": ("krch", "korach"),
    "samayam": ("smym", "smyam"),
    "raavile": ("ravile", "rvle"),
    "innale": ("inle", "innle"),
    "naale": ("nale", "nle"),
}

# Colloquial spoken contractions
CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "aanu": ("aan", "anu", "aa"),
    "aano": ("ano", "aano"),
    "aayi": ("ayi", "aayi"),
    "undu": ("nd", "und"),
    "und": ("nd", "und"),
    "illa": ("lla", "ila"),
    "alle": ("le", "ale"),
    "allo": ("lo", "allo"),
    "enikku": ("enik", "enk"),
    "ninakku": ("ninak", "nnk"),
    "avanu": ("avan", "avnu"),
    "avalkku": ("avalk", "avlk"),
}

# Common English code-switched tokens that should not receive Malayalam phonetic distortion
PROTECTED_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "will",
        "just",
        "bro",
        "dude",
        "bus",
        "train",
        "office",
        "college",
        "meeting",
        "project",
        "deadline",
        "manager",
        "team",
        "call",
        "message",
        "whatsapp",
        "phone",
        "laptop",
        "traffic",
        "weather",
        "movie",
        "ticket",
        "food",
        "coffee",
        "tea",
        "home",
        "work",
        "time",
        "today",
        "tomorrow",
        "yesterday",
        "please",
        "sorry",
        "thanks",
        "actually",
        "basically",
        "literally",
        "seriously",
        "full",
        "scene",
        "post",
        "set",
        "okay",
        "ok",
        "yes",
        "no",
        "why",
        "what",
        "where",
        "when",
        "good",
        "bad",
        "nice",
        "late",
        "early",
        "ready",
        "done",
        "free",
        "busy",
        "money",
        "salary",
        "exam",
        "class",
    }
)

_TOKEN_RE = re.compile(
    r"https?://\S+|\S+@\S+|[\u0D00-\u0D7F]+|[A-Za-z]+|\d+|[^\sA-Za-z\d\u0D00-\u0D7F]+|\s+",
    re.UNICODE,
)
_VOWELS = set("aeiou")


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.capitalize()
    return replacement


def _has_malayalam_script(token: str) -> bool:
    return any(0x0D00 <= ord(ch) <= 0x0D7F for ch in token)


class ManglishNoiseAugmenter:
    """Deterministic phonetic noise augmenter for Romanized Malayalam (ml-Latn Manglish)."""

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        lexical_prob: float = 0.85,
        contraction_prob: float = 0.60,
        vowel_drop_prob: float = 0.30,
        double_vowel_prob: float = 0.35,
        consonant_swap_prob: float = 0.30,
    ) -> None:
        self.seed = seed
        self.lexical_prob = lexical_prob
        self.contraction_prob = contraction_prob
        self.vowel_drop_prob = vowel_drop_prob
        self.double_vowel_prob = double_vowel_prob
        self.consonant_swap_prob = consonant_swap_prob
        self._rng = random.Random(seed)

    def _apply_double_vowel_noise(self, word: str) -> str:
        """Toggle common Manglish long-vowel spellings (aa/ee/oo)."""
        replacements = (
            ("aa", "a"),
            ("ee", "i"),
            ("oo", "u"),
        )
        for src, dst in replacements:
            if src in word and self._rng.random() < self.double_vowel_prob:
                return word.replace(src, dst, 1)

        # Occasional lengthening of a single medial vowel (e.g., 'poyi' -> 'pooyi')
        if len(word) >= 4 and self._rng.random() < self.double_vowel_prob * 0.4:
            for idx in range(1, len(word) - 1):
                if word[idx] in ("a", "e", "o") and word[idx - 1] not in _VOWELS and word[idx + 1] not in _VOWELS:
                    return word[:idx] + word[idx] * 2 + word[idx + 1 :]
        return word

    def _apply_consonant_swap(self, word: str) -> str:
        """Apply common Kerala Manglish consonant spelling variations (zh/l, th/t, dh/d)."""
        if "zh" in word and self._rng.random() < self.consonant_swap_prob:
            replacement = self._rng.choice(("l", "z"))
            return word.replace("zh", replacement, 1)
        if "dh" in word and self._rng.random() < self.consonant_swap_prob * 0.6:
            return word.replace("dh", "d", 1)
        if "th" in word and len(word) >= 5 and self._rng.random() < self.consonant_swap_prob * 0.5:
            return word.replace("th", "t", 1)
        return word

    def _apply_internal_vowel_drop(self, word: str) -> str:
        """Drop a single internal short vowel in longer Romanized Malayalam tokens."""
        if len(word) < 5 or self._rng.random() >= self.vowel_drop_prob:
            return word

        candidates = [
            i
            for i in range(1, len(word) - 1)
            if word[i] in ("a", "e", "i", "u")
            and word[i - 1] not in _VOWELS
            and word[i + 1] not in _VOWELS
        ]
        if not candidates:
            return word

        drop_idx = self._rng.choice(candidates)
        return word[:drop_idx] + word[drop_idx + 1 :]

    def _augment_word(self, token: str) -> str:
        if not token.isalpha() or _has_malayalam_script(token):
            return token

        lower = token.lower()
        if lower in PROTECTED_ENGLISH_WORDS:
            return token

        # 1. High-frequency Kerala chat vowel drops
        if lower in LEXICAL_VOWEL_DROPS and self._rng.random() < self.lexical_prob:
            choices = [c for c in LEXICAL_VOWEL_DROPS[lower] if c != lower] or list(
                LEXICAL_VOWEL_DROPS[lower]
            )
            return _match_case(token, self._rng.choice(choices))

        # 2. Common spoken contractions
        if lower in CONTRACTIONS and self._rng.random() < self.contraction_prob:
            choices = [c for c in CONTRACTIONS[lower] if c != lower] or list(CONTRACTIONS[lower])
            return _match_case(token, self._rng.choice(choices))

        # 3. General phonetic/orthographic transforms
        mutated = lower
        mutated = self._apply_consonant_swap(mutated)
        mutated = self._apply_double_vowel_noise(mutated)
        mutated = self._apply_internal_vowel_drop(mutated)
        return _match_case(token, mutated)

    def augment_text(self, text: str) -> str:
        """Transform a clean Romanized Malayalam sentence into chat-style Manglish."""
        if not text:
            return text
        tokens = _TOKEN_RE.findall(text)
        augmented = [
            self._augment_word(tok) if tok.isalpha() and not _has_malayalam_script(tok) else tok
            for tok in tokens
        ]
        return "".join(augmented)

    def augment_pairs(
        self,
        records: Iterable[dict[str, Any]],
        variants_per_example: int = 1,
        include_original: bool = True,
    ) -> list[dict[str, Any]]:
        """Augment (input, target) dataset pairs while preserving exact English targets."""
        output: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            src_text = rec["input"]
            tgt_text = rec["target"]
            base_id = rec.get("id", f"pair-{idx:05d}")
            category = rec.get("category", "general")

            if include_original:
                output.append(dict(rec))

            for v in range(variants_per_example):
                noisy = self.augment_text(src_text)
                new_rec = dict(rec)
                new_rec["id"] = f"{base_id}-aug{v + 1}"
                new_rec["category"] = category
                new_rec["input"] = noisy
                new_rec["target"] = tgt_text
                new_rec["augmented"] = True
                output.append(new_rec)
        return output


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Augment clean Romanized Malayalam (ml-Latn) pairs with Kerala chat Manglish noise."
    )
    parser.add_argument("--input-file", type=Path, required=True, help="Read-only input JSONL pairs.")
    parser.add_argument("--output-file", type=Path, required=True, help="Output augmented JSONL path.")
    parser.add_argument("--variants", type=int, default=1, help="Noisy variants per clean pair.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic random seed.")
    parser.add_argument(
        "--drop-original",
        action="store_true",
        help="Emit only noisy variants instead of keeping original clean pairs alongside them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.input_file.resolve() == args.output_file.resolve():
        raise ValueError("Refusing to overwrite input file in place; choose a distinct --output-file.")

    records = [
        json.loads(line)
        for line in args.input_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    augmenter = ManglishNoiseAugmenter(seed=args.seed)
    augmented = augmenter.augment_pairs(
        records,
        variants_per_example=args.variants,
        include_original=not args.drop_original,
    )
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as fh:
        for rec in augmented:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(augmented)} records to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
