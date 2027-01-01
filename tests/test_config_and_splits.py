"""Unit tests for YAML config loading, validation, deduplication, and splits."""

from pathlib import Path

import pandas as pd
import pytest

from bhojpuri_tts.config import AudioConfig, PipelineConfig, SplitsConfig, load_config
from bhojpuri_tts.splits import build_train_eval_splits, deduplicate_records


def test_load_default_config():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    assert cfg.audio.target_sr == 24000
    assert "rural_women_bhojpuri" in cfg.sources
    assert "train_synthetic" not in cfg.sources["rural_women_bhojpuri"].splits
    assert 0.0 < cfg.splits.hindi_ratio < 0.2


def test_config_validation_catches_invalid_bounds():
    bad = PipelineConfig(audio=AudioConfig(min_duration_sec=10.0, max_duration_sec=5.0))
    with pytest.raises(ValueError, match="min_duration_sec"):
        bad.validate()

    bad_hi = PipelineConfig(splits=SplitsConfig(hindi_ratio=1.0))
    with pytest.raises(ValueError, match="hindi_ratio"):
        bad_hi.validate()


def test_deduplicate_keeps_highest_snr():
    df = pd.DataFrame(
        [
            {"text": "हम घर जा तानी", "snr_db": 18.0, "audio_sha1": "aaa"},
            {"text": "हम घर जा तानी", "snr_db": 26.0, "audio_sha1": "bbb"},
            {"text": "रउआ कइसे बानी", "snr_db": 22.0, "audio_sha1": "bbb"},
        ]
    )
    out, removed = deduplicate_records(df, SplitsConfig())
    assert len(out) == 1
    assert out.iloc[0]["snr_db"] == 26.0
    assert removed["dup_text"] == 1
    assert removed["dup_audio"] == 1


def test_build_train_eval_splits_leak_free_and_hindi_ratio():
    rows = []
    # 4 preferred eval clips
    for i in range(4):
        rows.append(
            {
                "text": f"बेंचमार्क वाक्य संख्या {i}",
                "language": "bho",
                "source": "rural_women_bhojpuri",
                "source_split": "benchmark",
                "snr_db": 20.0 + i,
            }
        )
    # 100 Bhojpuri train clips
    for i in range(100):
        rows.append(
            {
                "text": f"भोजपुरी प्रशिक्षण वाक्य {i}",
                "language": "bho",
                "source": "syspin",
                "source_split": "train",
                "snr_db": 24.0,
            }
        )
    # 50 Hindi clips (should be capped to ~10% of final training set)
    for i in range(50):
        rows.append(
            {
                "text": f"हिंदी प्रशिक्षण वाक्य {i}",
                "language": "hi",
                "source": "fleurs",
                "source_split": "hi_in:train",
                "snr_db": 25.0 + (i % 5),
            }
        )

    df = pd.DataFrame(rows)
    cfg = SplitsConfig(eval_max_clips=4, hindi_ratio=0.10)
    train_df, eval_df = build_train_eval_splits(df, cfg, seed=42)

    assert len(eval_df) == 4
    assert set(eval_df["source_split"]) == {"benchmark"}
    assert set(train_df["text"]).isdisjoint(set(eval_df["text"]))

    hi_frac = (train_df["language"] == "hi").mean()
    assert 0.08 <= hi_frac <= 0.11


def test_build_train_eval_splits_does_not_starve_single_clip_train():
    df = pd.DataFrame(
        [
            {
                "text": "एकलौत भोजपुरी वाक्य परीक्षण",
                "language": "bho",
                "source": "syspin",
                "source_split": "train",
                "snr_db": 25.0,
                "audio_sha1": "abc123",
            }
        ]
    )
    train_df, eval_df = build_train_eval_splits(df, SplitsConfig(eval_max_clips=5), seed=42)
    assert len(train_df) == 1
    assert len(eval_df) == 0
