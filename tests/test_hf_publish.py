"""Unit tests for Hugging Face Dataset Card rendering and organized artifact uploads."""

from pathlib import Path
from types import SimpleNamespace

from bhojpuri_tts.hf_publish import (
    publish_artifacts_to_hub,
    render_dataset_card,
    write_dataset_card,
)


def _sample_summary() -> dict:
    return {
        "train_clips": 93,
        "train_minutes": 8.45,
        "train_bho_clips": 86,
        "train_hi_clips": 7,
        "train_hi_pct": 7.53,
        "eval_clips": 10,
        "eval_minutes": 0.92,
        "unique_speakers": 14,
        "target_sr": 24000,
        "source_stats": {
            "rural_women_bhojpuri": {"seen": 100, "kept": 60},
            "fleurs": {"seen": 60, "kept": 43},
        },
        "rejections": {
            "audio_low_snr": 22,
            "text_consecutive_repeat": 9,
            "dup_text": 0,
        },
    }


def test_render_dataset_card_contains_live_stats_and_no_placeholders():
    summary = _sample_summary()
    card = render_dataset_card(summary, "trowa-lab/bhojpuri-tts-real-clean")

    assert card.startswith("---\nlicense: cc-by-sa-4.0\n")
    assert "trowa-lab/bhojpuri-tts-real-clean" in card
    assert "93 clips (8.45 minutes)" in card
    assert "10 clips (0.92 minutes)" in card
    assert "92.47% `bho` (86 clips)" in card
    assert "7.53% `hi` (7 clips)" in card
    assert "`rural_women_bhojpuri` | 100 | 60 | ok" in card
    assert "`audio_low_snr` | 22" in card
    assert "`dup_text`" not in card  # zero-count rejections omitted
    assert "<train_clips>" not in card
    assert "<eval_clips>" not in card


def test_publish_artifacts_to_hub_uploads_readme_and_reports(tmp_path: Path, monkeypatch):
    summary = _sample_summary()
    for fname in ("summary.json", "speaker_report.csv", "train_metadata.csv", "eval_metadata.csv"):
        (tmp_path / fname).write_text("ok\n", encoding="utf-8")

    calls: list[dict] = []

    class FakeHfApi:
        def create_repo(self, **kwargs):
            calls.append({"action": "create_repo", **kwargs})

        def upload_file(self, **kwargs):
            calls.append({"action": "upload_file", **kwargs})

    import sys

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeHfApi))

    uploaded = publish_artifacts_to_hub(
        "trowa-lab/bhojpuri-tts-real-clean",
        tmp_path,
        summary,
        private=False,
    )

    assert uploaded == [
        "README.md",
        "reports/summary.json",
        "reports/speaker_report.csv",
        "reports/train_metadata.csv",
        "reports/eval_metadata.csv",
    ]
    assert (tmp_path / "DATASET_CARD.md").is_file()
    assert calls[0]["action"] == "create_repo"
    assert calls[0]["repo_type"] == "dataset"
    assert all(c["repo_type"] == "dataset" for c in calls if c["action"] == "upload_file")


def test_write_dataset_card_handles_empty_summary(tmp_path: Path):
    card_path = write_dataset_card(tmp_path, {}, "trowa-lab/empty-test")
    text = card_path.read_text(encoding="utf-8")
    assert "0 clips (0.00 minutes)" in text
    assert "| _(none)_ | 0 | 0 | ok |" in text
    assert "| _(none)_ | 0 |" in text
