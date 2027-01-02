"""Devanagari transcript normalization and hygiene checks for Bhojpuri/Hindi TTS."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from bhojpuri_tts.config import TextConfig

# Devanagari letters & combining marks only (excludes danda \u0964-\u0965, digits \u0966-\u096F,
# and abbreviation sign \u0970 so ratios and tokens stay accurate).
DEVANAGARI_LETTER_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]")
ALPHA_CHAR_RE = re.compile(r"[^\W\d_]", re.UNICODE)
WORD_TOKEN_RE = re.compile(r"[\u0900-\u0963\u0966-\u096F\u0971-\u097F\w]+", re.UNICODE)
DIGIT_RE = re.compile(r"[0-9\u0966-\u096F]")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
MULTI_SPACE_RE = re.compile(r"\s+")
# Inline corpus annotation tags (e.g. Vaani):
# - Curly-brace glosses: `{bike}`, `{दीवार}`, `{j.c.b.}` (non-spoken annotator notes)
# - XML event tags: `<pause>`, `<static_noise>`, `</static_noise>`
# - Square-bracket tags: `[inhaling]`, `[breathing]`, `[laughter]`
CURLY_GLOSS_RE = re.compile(r"\{[^}]*\}")
XML_TAG_RE = re.compile(r"</?[a-zA-Z0-9_ -]+>")
BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
NOISY_EVENT_TAG_RE = re.compile(
    r"<\s*(?:people_talking|static_noise|noise|music|crying|screaming|coughing|babble)\s*>"
    r"|\[\s*(?:laughter|laughing|crying|coughing|screaming|applause|singing)\s*\]",
    re.IGNORECASE,
)
TRUNCATED_END_RE = re.compile(r"(?:--|\.\.\.|…)\s*$")


@dataclass(slots=True)
class TextCheckResult:
    """Outcome of normalizing and validating a single transcript."""

    passed: bool
    text: str
    reason: str | None = None
    word_count: int = 0
    devanagari_ratio: float = 0.0
    repetition_ratio: float = 0.0


REPEATED_PUNCT_RE = re.compile(r"([.,?!।])\1+")


def strip_annotation_tags(text: str) -> str:
    """Remove non-spoken inline corpus annotations (`{gloss}`, `<tag>`, `[breath]`)."""
    text = CURLY_GLOSS_RE.sub(" ", text)
    text = XML_TAG_RE.sub(" ", text)
    text = BRACKET_TAG_RE.sub(" ", text)
    return text


def has_noisy_event_tag(text: str) -> bool:
    """Return True if raw transcript explicitly marks heavy noise/chatter/laughter."""
    return bool(NOISY_EVENT_TAG_RE.search(text))


def is_truncated_utterance(text: str) -> bool:
    """Return True if transcript ends with cut-off markers like `--` or `...`."""
    return bool(TRUNCATED_END_RE.search(text.strip()))


def normalize_devanagari(text: str, *, normalize_punctuation: bool = True) -> str:
    """Normalize Unicode, zero-width chars, stray symbols, and whitespace."""
    if not text:
        return ""

    # Normalize to NFC so combining marks and composed glyphs are consistent
    text = unicodedata.normalize("NFC", str(text))
    text = ZERO_WIDTH_RE.sub("", text)
    text = strip_annotation_tags(text)

    # Unify quotes and pipe-as-danda
    text = text.replace("“", "").replace("”", "").replace('"', "")
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("|", "।")

    if normalize_punctuation:
        # Remove stray symbols/punctuation while preserving Unicode letters so
        # compute_devanagari_ratio can still detect non-Devanagari scripts (English, Urdu, etc.).
        text = "".join(
            ch
            if (
                "\u0900" <= ch <= "\u097f"
                or ch.isalpha()
                or ch.isdigit()
                or ch.isspace()
                or ch in ".,?!।—–'-"
            )
            else " "
            for ch in text
        )
        text = REPEATED_PUNCT_RE.sub(r"\1", text)
        text = re.sub(r"\s+([.,?!।])", r"\1", text)

    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize_words(text: str) -> list[str]:
    """Extract word tokens from Devanagari/mixed text (excluding dandas/punctuation)."""
    return [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]


def has_consecutive_duplicate(tokens: list[str], *, max_consecutive_repeats: int = 1) -> bool:
    """
    Detect stumbles / consecutive repeats (e.g. 'रुपिया रुपिया', 'जीरो जीरो जीरो').

    `max_consecutive_repeats=1` rejects any immediate repeat (`a a`).
    `max_consecutive_repeats=2` allows 2x reduplication (`धीरे धीरे`) while rejecting `a a a`.
    """
    if len(tokens) < 2:
        return False
    run_len = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run_len += 1
            if run_len > max_consecutive_repeats:
                return True
        else:
            run_len = 1
    return False


def compute_devanagari_ratio(text: str) -> float:
    """Fraction of letter/mark characters belonging to Devanagari (excludes digits & dandas)."""
    deva_count = len(DEVANAGARI_LETTER_RE.findall(text))
    non_deva_letters = sum(
        1 for ch in text if not ("\u0900" <= ch <= "\u097f") and ALPHA_CHAR_RE.match(ch)
    )
    total = deva_count + non_deva_letters
    if total == 0:
        return 0.0
    return deva_count / total


def compute_repetition_ratio(tokens: list[str]) -> float:
    """Fraction of tokens that are repeats of an earlier token in the utterance."""
    if not tokens:
        return 1.0
    unique_count = len(set(tokens))
    return 1.0 - (unique_count / len(tokens))


def clean_and_validate_text(raw_text: str, cfg: TextConfig) -> TextCheckResult:
    """Normalize a transcript and run all hygiene checks."""
    raw_str = str(raw_text or "")
    if has_noisy_event_tag(raw_str):
        return TextCheckResult(passed=False, text="", reason="text_noisy_event_tag")
    if is_truncated_utterance(raw_str):
        return TextCheckResult(passed=False, text="", reason="text_truncated")

    text = normalize_devanagari(raw_str, normalize_punctuation=cfg.normalize_punctuation)
    if not text:
        return TextCheckResult(passed=False, text="", reason="text_empty")

    if len(text) < cfg.min_chars:
        return TextCheckResult(passed=False, text=text, reason="text_too_short_chars")

    if cfg.reject_digits and DIGIT_RE.search(text):
        return TextCheckResult(passed=False, text=text, reason="text_contains_digits")

    deva_ratio = compute_devanagari_ratio(text)
    if deva_ratio < cfg.min_devanagari_ratio:
        return TextCheckResult(
            passed=False,
            text=text,
            reason="text_low_devanagari_ratio",
            devanagari_ratio=round(deva_ratio, 4),
        )

    tokens = tokenize_words(text)
    word_count = len(tokens)
    if word_count < cfg.min_words:
        return TextCheckResult(
            passed=False,
            text=text,
            reason="text_too_short_words",
            word_count=word_count,
            devanagari_ratio=round(deva_ratio, 4),
        )

    if has_consecutive_duplicate(tokens, max_consecutive_repeats=cfg.max_consecutive_repeats):
        return TextCheckResult(
            passed=False,
            text=text,
            reason="text_consecutive_repeat",
            word_count=word_count,
            devanagari_ratio=round(deva_ratio, 4),
        )

    rep_ratio = compute_repetition_ratio(tokens)
    if rep_ratio > cfg.max_repetition_ratio:
        return TextCheckResult(
            passed=False,
            text=text,
            reason="text_excessive_repetition",
            word_count=word_count,
            devanagari_ratio=round(deva_ratio, 4),
            repetition_ratio=round(rep_ratio, 4),
        )

    return TextCheckResult(
        passed=True,
        text=text,
        word_count=word_count,
        devanagari_ratio=round(deva_ratio, 4),
        repetition_ratio=round(rep_ratio, 4),
    )
