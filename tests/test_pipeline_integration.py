"""Integration test running the full pipeline with a mocked source adapter."""

from pathlib import Path

import numpy as np

from bhojpuri_tts.config import (
    AudioConfig,
    PipelineConfig,
    SourceConfig,
    SplitsConfig,
    StorageConfig,
)
from bhojpuri_tts.pipeline import run_pipeline, verify_dataset_output
from bhojpuri_tts.sources import RawSample


def _speech_like(
    sr: int = 16000,
    dur: float = 3.5,
    freq: float = 240.0,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sig[: int(0.3 * sr)] = 0.0
    sig[-int(0.3 * sr) :] = 0.0
    return (sig + 0.002 * rng.standard_normal(sig.shape)).astype(np.float32)


def test_full_pipeline_end_to_end(tmp_path: Path, monkeypatch):
    fake_samples = [
        RawSample(
            source="rural_women_bhojpuri",
            source_split="benchmark",
            speaker_id="rw_001",
            language="bho",
            text="आज गांव में बहुत सुहावन मौसम बा।",
            wav=_speech_like(freq=220.0, seed=1),
            sample_rate=16000,
            license="CC-BY-SA-4.0",
        ),
        RawSample(
            source="rural_women_bhojpuri",
            source_split="train_real",
            speaker_id="rw_002",
            language="bho",
            text="हम सुबह खेत में पानी पटावे गइल रहीं।",
            wav=_speech_like(freq=260.0, seed=2),
            sample_rate=16000,
            license="CC-BY-SA-4.0",
        ),
        # Should be rejected: consecutive duplicate word
        RawSample(
            source="rural_women_bhojpuri",
            source_split="train_real",
            speaker_id="rw_003",
            language="bho",
            text="हमरा रुपिया रुपिया चाहीं।",
            wav=_speech_like(freq=300.0, seed=3),
            sample_rate=16000,
            license="CC-BY-SA-4.0",
        ),
        # Should be rejected: too quiet
        RawSample(
            source="rural_women_bhojpuri",
            source_split="train_real",
            speaker_id="rw_004",
            language="bho",
            text="रउआ कइसे बानी सब ठीक बा नू।",
            wav=np.zeros(16000 * 3, dtype=np.float32),
            sample_rate=16000,
            license="CC-BY-SA-4.0",
        ),
    ]

    monkeypatch.setattr(
        "bhojpuri_tts.pipeline.iter_source_samples",
        lambda src, cache_dir: iter(fake_samples),
    )

    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        storage=StorageConfig(
            output_dir=out_dir,
            cache_dir=tmp_path / "cache",
            temp_dir=tmp_path / "temp",
        ),
        audio=AudioConfig(target_sr=24000, min_duration_sec=2.0, max_duration_sec=12.0),
        splits=SplitsConfig(eval_max_clips=1, hindi_ratio=0.07),
        sources={
            "rural_women_bhojpuri": SourceConfig(
                name="rural_women_bhojpuri",
                enabled=True,
                speaker_prefix="rw",
                splits=["train_real", "benchmark"],
            )
        },
    )

    monkeypatch.setenv("HF_HOME", str(tmp_path / "existing_hf_home"))
    summary = run_pipeline(cfg)
    import os

    assert os.environ["HF_HOME"] == str(tmp_path / "existing_hf_home")
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path / "cache" / "hub")
    assert os.environ["HF_DATASETS_CACHE"] == str(tmp_path / "cache" / "datasets")
    assert summary["seen_total"] == 4
    assert summary["kept_before_dedup"] == 2
    assert summary["eval_clips"] == 1
    assert summary["train_clips"] == 1
    assert summary["rejections"]["text_consecutive_repeat"] == 1
    assert summary["rejections"]["audio_too_quiet"] == 1
    assert (out_dir / "DATASET_CARD.md").is_file()

    verify = verify_dataset_output(out_dir, expected_sr=24000)
    assert verify["ok"] is True
    assert verify["missing_files"] == 0
    assert verify["bad_sample_rate"] == 0
