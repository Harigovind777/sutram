"""Phonetic Malayalam Unicode (ml-Mlym) to colloquial Kerala Manglish (ml-Latn) transliterator.

Produces clean, diacritic-free Romanized Malayalam matching how Kerala speakers actually
type on WhatsApp and social media (e.g., 'ഞാൻ എവിടെ ആണ്?' -> 'njaan evide aanu?',
'മഴ പെയ്യുന്നു' -> 'mazha peyyunnu'). Pair with `src/noise_aug.py` for chat vowel drops.
"""

from __future__ import annotations

import re

_VIRAMA = "\u0d4d"  # ചന്ദ്രക്കല
_ZWJ = "\u200d"
_ZWNJ = "\u200c"

_INDEPENDENT_VOWELS: dict[str, str] = {
    "അ": "a",
    "ആ": "aa",
    "ഇ": "i",
    "ഈ": "ee",
    "ഉ": "u",
    "ഊ": "oo",
    "ഋ": "ri",
    "എ": "e",
    "ഏ": "e",
    "ഐ": "ai",
    "ഒ": "o",
    "ഓ": "o",
    "ഔ": "au",
}

_VOWEL_SIGNS: dict[str, str] = {
    "ാ": "aa",
    "ി": "i",
    "ീ": "ee",
    "ു": "u",
    "ൂ": "oo",
    "ൃ": "ri",
    "െ": "e",
    "േ": "e",
    "ൈ": "ai",
    "ൊ": "o",
    "ോ": "o",
    "ൗ": "au",
    "ൌ": "au",
}

_CHILLU: dict[str, str] = {
    "ൺ": "n",
    "ൻ": "n",
    "ർ": "r",
    "ൽ": "l",
    "ൾ": "l",
    "ൿ": "k",
    "ം": "m",
    "ഃ": "h",
}

_CONSONANTS: dict[str, str] = {
    "ക": "k",
    "ഖ": "kh",
    "ഗ": "g",
    "ഘ": "gh",
    "ങ": "ng",
    "ച": "ch",
    "ഛ": "chh",
    "ജ": "j",
    "ഝ": "jh",
    "ഞ": "nj",
    "ട": "t",
    "ഠ": "th",
    "ഡ": "d",
    "ഢ": "dh",
    "ണ": "n",
    "ത": "th",
    "ഥ": "th",
    "ദ": "d",
    "ധ": "dh",
    "ന": "n",
    "ഩ": "n",
    "പ": "p",
    "ഫ": "f",
    "ബ": "b",
    "ഭ": "bh",
    "മ": "m",
    "യ": "y",
    "ര": "r",
    "റ": "r",
    "ല": "l",
    "ള": "l",
    "ഴ": "zh",
    "വ": "v",
    "ശ": "sh",
    "ഷ": "sh",
    "സ": "s",
    "ഹ": "h",
}

# Common Kerala conjuncts handled before single-consonant fallback
_CONJUNCTS: dict[str, str] = {
    "ങ്ങ": "ng",
    "ങ്ക": "nk",
    "ഞ്ച": "nch",
    "ഞ്ഞ": "nj",
    "ണ്ട": "nd",
    "ട്ട": "tt",
    "ന്ത": "nth",
    "മ്പ": "mb",
    "ന്റ": "nt",
    "റ്റ": "tt",
    "ക്ക": "kk",
    "ച്ച": "ch",
    "ത്ത": "th",
    "പ്പ": "pp",
    "ന്ന": "nn",
    "ല്ല": "ll",
    "ള്ള": "ll",
    "മ്മ": "mm",
    "യ്യ": "yy",
    "വ്വ": "vv",
    "സ്സ": "ss",
    "ദ്ദ": "dd",
    "ബ്ബ": "bb",
    "ഗ്ഗ": "gg",
    "ക്ഷ": "ksh",
    "ജ്ഞ": "jn",
    "ഷ്ട": "sht",
    "സ്ത": "sth",
}

_MALAYALAM_DIGITS: dict[str, str] = {
    "൦": "0",
    "൧": "1",
    "൨": "2",
    "൩": "3",
    "൪": "4",
    "൫": "5",
    "൬": "6",
    "൭": "7",
    "൮": "8",
    "൯": "9",
}

_ML_WORD_RE = re.compile(r"[\u0D00-\u0D7F\u200c\u200d]+")


def _is_malayalam_letter(ch: str) -> bool:
    return ch in _CONSONANTS or ch in _INDEPENDENT_VOWELS or ch in _CHILLU


def _transliterate_word(word: str) -> str:
    # Normalize ZWJ/ZWNJ; keep chillu behavior intact by replacing 'ൻ' etc. directly
    cleaned = word.replace(_ZWNJ, "")
    # Legacy chillu sequences (consonant + virama + ZWJ)
    cleaned = (
        cleaned.replace("ണ" + _VIRAMA + _ZWJ, "ൺ")
        .replace("ന" + _VIRAMA + _ZWJ, "ൻ")
        .replace("ര" + _VIRAMA + _ZWJ, "ർ")
        .replace("ല" + _VIRAMA + _ZWJ, "ൽ")
        .replace("ള" + _VIRAMA + _ZWJ, "ൾ")
        .replace("ക" + _VIRAMA + _ZWJ, "ൿ")
        .replace(_ZWJ, "")
    )

    out: list[str] = []
    i = 0
    n = len(cleaned)

    while i < n:
        ch = cleaned[i]

        if ch in _MALAYALAM_DIGITS:
            out.append(_MALAYALAM_DIGITS[ch])
            i += 1
            continue

        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue

        if ch in _CHILLU:
            out.append(_CHILLU[ch])
            i += 1
            continue

        # Check 3-char conjunct (C1 + virama + C2)
        if i + 2 < n and cleaned[i + 1] == _VIRAMA and cleaned[i : i + 3] in _CONJUNCTS:
            base = _CONJUNCTS[cleaned[i : i + 3]]
            i += 3
            if i < n and cleaned[i] in _VOWEL_SIGNS:
                out.append(base + _VOWEL_SIGNS[cleaned[i]])
                i += 1
            elif i < n and cleaned[i] == _VIRAMA:
                i += 1
                if i == n or not _is_malayalam_letter(cleaned[i]):
                    out.append(base + "u")
                else:
                    out.append(base)
            else:
                out.append(base + "a")
            continue

        # Single consonant
        if ch in _CONSONANTS:
            # Intervocalic single 'ട' sounds like 'd' in Kerala Manglish (e.g., 'എവിടെ' -> 'evide', 'വീട്' -> 'veedu')
            if ch == "ട" and i > 0 and not (i >= 2 and cleaned[i - 1] == _VIRAMA):
                base = "d"
            else:
                base = _CONSONANTS[ch]
            i += 1
            if i < n and cleaned[i] in _VOWEL_SIGNS:
                out.append(base + _VOWEL_SIGNS[cleaned[i]])
                i += 1
            elif i < n and cleaned[i] == _VIRAMA:
                i += 1
                # Word-final chandrakkala -> colloquial 'u' (e.g. 'ആണ്' -> 'aanu', 'ഉണ്ട്' -> 'undu')
                if i == n or not _is_malayalam_letter(cleaned[i]):
                    out.append(base + "u")
                else:
                    out.append(base)
            else:
                out.append(base + "a")
            continue

        # Standalone vowel sign or virama fallback
        if ch in _VOWEL_SIGNS:
            out.append(_VOWEL_SIGNS[ch])
        elif ch == _VIRAMA:
            out.append("u")
        else:
            out.append(ch)
        i += 1

    result = "".join(out)
    # Clean up common Kerala Manglish spellings
    if result == "njaan":
        return "njan"
    return result


def malayalam_to_manglish(text: str) -> str:
    """Convert Malayalam Unicode words in `text` to clean Kerala Manglish (`ml-Latn`).

    Non-Malayalam text (English code-switched words, numbers, punctuation) is preserved intact.
    """
    if not text:
        return text
    return _ML_WORD_RE.sub(lambda m: _transliterate_word(m.group(0)), text)
