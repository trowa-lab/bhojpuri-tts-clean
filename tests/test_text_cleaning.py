"""Unit tests for Devanagari transcript normalization and hygiene checks."""

from bhojpuri_tts.config import TextConfig
from bhojpuri_tts.text_cleaning import (
    clean_and_validate_text,
    compute_devanagari_ratio,
    compute_repetition_ratio,
    has_consecutive_duplicate,
    normalize_devanagari,
    tokenize_words,
)


def test_normalize_devanagari_removes_zero_width_and_stray_chars():
    raw = "  रउआ\u200b के\ufeff हाल   का बा???  @#$  |  "
    cleaned = normalize_devanagari(raw)
    assert "\u200b" not in cleaned
    assert "\ufeff" not in cleaned
    assert "???" not in cleaned
    assert "@#$" not in cleaned
    assert cleaned.endswith("।")


def test_consecutive_duplicate_detection_including_sentence_final_danda():
    assert has_consecutive_duplicate(tokenize_words("रुपिया रुपिया दे द")) is True
    assert has_consecutive_duplicate(tokenize_words("रुपिया रुपिया।")) is True
    assert has_consecutive_duplicate(tokenize_words("जीरो जीरो जीरो")) is True
    assert has_consecutive_duplicate(tokenize_words("हम आज बाजार जा तानी")) is False

    # Allow 2x reduplication when max_consecutive_repeats=2, still reject 3x
    assert (
        has_consecutive_duplicate(tokenize_words("धीरे धीरे चलअ"), max_consecutive_repeats=2)
        is False
    )
    assert (
        has_consecutive_duplicate(tokenize_words("जीरो जीरो जीरो"), max_consecutive_repeats=2)
        is True
    )


def test_devanagari_ratio_calculation():
    assert compute_devanagari_ratio("हम आज घर जा तानी।") == 1.0
    assert compute_devanagari_ratio("hello world") == 0.0
    mixed = compute_devanagari_ratio("हम आज market जा तानी")
    assert 0.5 < mixed < 0.9


def test_repetition_ratio():
    assert compute_repetition_ratio(["हम", "आज", "बाजार", "गइल"]) == 0.0
    assert compute_repetition_ratio(["हम", "का", "हम", "का"]) == 0.5


def test_clean_and_validate_text_passes_clean_bhojpuri():
    cfg = TextConfig()
    res = clean_and_validate_text("हम आज सुबह खेत में काम करे गइल रहीं।", cfg)
    assert res.passed is True
    assert res.reason is None
    assert res.word_count >= 3
    assert res.devanagari_ratio == 1.0


def test_clean_and_validate_text_rejects_bad_cases():
    cfg = TextConfig()
    assert clean_and_validate_text("", cfg).reason == "text_empty"
    assert clean_and_validate_text("हाँ", cfg).reason == "text_too_short_chars"
    assert (
        clean_and_validate_text("हम आज रुपिया रुपिया मांगत बानी", cfg).reason
        == "text_consecutive_repeat"
    )
    assert (
        clean_and_validate_text("हम आज रुपिया रुपिया।", cfg).reason
        == "text_consecutive_repeat"
    )
    assert (
        clean_and_validate_text("this is pure english sentence", cfg).reason
        == "text_low_devanagari_ratio"
    )
    assert (
        clean_and_validate_text("हम आज market जा तानी।", cfg).reason
        == "text_low_devanagari_ratio"
    )

    strict_cfg = TextConfig(reject_digits=True)
    assert (
        clean_and_validate_text("हमरा पास 500 रुपिया बा", strict_cfg).reason
        == "text_contains_digits"
    )


def test_vaani_annotation_tags_glosses_and_rejections():
    cfg = TextConfig()

    # Clean utterance with {gloss}, [inhaling], and <pause> should PASS cleanly with tags removed
    raw_ok = (
        "एगो बाइक {bike} बा ऑरेंज {orange} [inhaling] "
        "और सफ़ेद रंग में <pause> घेरल बा।"
    )
    res = clean_and_validate_text(raw_ok, cfg)
    assert res.passed is True
    assert "{" not in res.text and "}" not in res.text
    assert "[" not in res.text and "<" not in res.text
    assert "bike" not in res.text and "orange" not in res.text
    assert res.devanagari_ratio == 1.0

    # Noisy event tags should be rejected
    raw_noisy = "नीचे गिरल बा <static_noise> एगो पानी के बोतल </static_noise>"
    assert clean_and_validate_text(raw_noisy, cfg).reason == "text_noisy_event_tag"

    raw_chatter = "पीछे एक दीवाल बा <people_talking> और कुछ लोग </people_talking>"
    assert clean_and_validate_text(raw_chatter, cfg).reason == "text_noisy_event_tag"

    raw_laugh = "ई एगो घर बा [laughter] सीरी बनल बा।"
    assert clean_and_validate_text(raw_laugh, cfg).reason == "text_noisy_event_tag"

    # Truncated utterances ending in `--` should be rejected
    raw_cut = "एगो फैक्ट्री {factory} ह जेकरा में जे.सी.बी. {j.c.b.} चलता गिट्टी बालू --"
    assert clean_and_validate_text(raw_cut, cfg).reason == "text_truncated"
