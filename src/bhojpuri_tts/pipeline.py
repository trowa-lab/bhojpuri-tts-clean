"""End-to-end curation pipeline: ingest -> filter -> standardize -> split -> export."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from bhojpuri_tts.audio_processing import load_dnsmos_scorer, process_audio_clip
from bhojpuri_tts.config import PipelineConfig
from bhojpuri_tts.hf_publish import publish_artifacts_to_hub, write_dataset_card
from bhojpuri_tts.sources import iter_source_samples
from bhojpuri_tts.splits import build_train_eval_splits, deduplicate_records
from bhojpuri_tts.text_cleaning import clean_and_validate_text

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = [
    "audio",
    "text",
    "language",
    "source",
    "source_split",
    "speaker_id",
    "license",
    "duration",
    "word_count",
    "devanagari_ratio",
    "repetition_ratio",
    "snr_db",
    "rms",
    "clip_ratio",
    "dnsmos_ovrl",
    "audio_sha1",
]


def configure_runtime_storage(cfg: PipelineConfig) -> None:
    """Create output/cache/temp dirs and redirect HF cache + OS temp env vars."""
    for directory in (cfg.storage.output_dir, cfg.storage.cache_dir, cfg.storage.temp_dir):
        directory.mkdir(parents=True, exist_ok=True)
    # Redirect cache dirs without overwriting HF_HOME so tokens saved by
    # `huggingface_hub.login()` (under ~/.cache/huggingface/token) remain discoverable.
    os.environ["HF_HUB_CACHE"] = str(cfg.storage.cache_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cfg.storage.cache_dir / "datasets")
    os.environ["TMPDIR"] = str(cfg.storage.temp_dir)
    os.environ["TEMP"] = str(cfg.storage.temp_dir)
    os.environ["TMP"] = str(cfg.storage.temp_dir)


def run_pipeline(
    cfg: PipelineConfig,
    *,
    push_to_hub: str = "",
    private_repo: bool = False,
) -> dict[str, Any]:
    """Execute the full multi-source Bhojpuri TTS curation pipeline."""
    cfg.validate()
    configure_runtime_storage(cfg)

    wav_dir = cfg.storage.output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dnsmos_scorer = load_dnsmos_scorer(cfg.audio.use_dnsmos)

    rejection_counts: dict[str, int] = {}
    source_stats: dict[str, dict[str, int]] = {}
    records: list[dict[str, Any]] = []
    seen_total = 0
    clip_idx = 0

    for src_name, src_cfg in cfg.sources.items():
        if not src_cfg.enabled:
            logger.info("Source '%s' disabled; skipping.", src_name)
            continue

        source_stats[src_name] = {"seen": 0, "kept": 0}
        try:
            iterator = iter_source_samples(src_cfg, cfg.storage.cache_dir)
            for sample in tqdm(iterator, desc=f"Processing {src_name}"):
                seen_total += 1
                source_stats[src_name]["seen"] += 1

                text_res = clean_and_validate_text(sample.text, cfg.text)
                if not text_res.passed:
                    reason = text_res.reason or "text_rejected"
                    rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                    continue

                audio_res = process_audio_clip(
                    sample.wav,
                    sample.sample_rate,
                    cfg.audio,
                    min_snr_db=src_cfg.min_snr_db,
                    min_dnsmos_ovrl=src_cfg.min_dnsmos_ovrl,
                    dnsmos_scorer=dnsmos_scorer,
                )
                if not audio_res.passed or audio_res.wav is None:
                    reason = audio_res.reason or "audio_rejected"
                    rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                    continue

                clip_idx += 1
                safe_spk = "".join(
                    c if c.isalnum() or c in "_-" else "_" for c in sample.speaker_id
                )
                out_name = f"{sample.source}_{clip_idx:06d}_{safe_spk}.wav"
                out_path = wav_dir / out_name
                sf.write(out_path, audio_res.wav, audio_res.sample_rate, subtype=cfg.audio.subtype)

                source_stats[src_name]["kept"] += 1
                records.append(
                    {
                        "audio": str(out_path),
                        "text": text_res.text,
                        "language": sample.language,
                        "source": sample.source,
                        "source_split": sample.source_split,
                        "speaker_id": sample.speaker_id,
                        "license": sample.license,
                        "duration": audio_res.duration,
                        "word_count": text_res.word_count,
                        "devanagari_ratio": text_res.devanagari_ratio,
                        "repetition_ratio": text_res.repetition_ratio,
                        "snr_db": audio_res.snr_db,
                        "rms": audio_res.rms,
                        "clip_ratio": audio_res.clip_ratio,
                        "dnsmos_ovrl": audio_res.dnsmos_ovrl,
                        "audio_sha1": audio_res.audio_sha1,
                    }
                )
        except Exception as exc:
            logger.exception("Error while processing source '%s': %s", src_name, exc)
            source_stats[src_name]["error"] = 1

    raw_df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    raw_df["dnsmos_ovrl"] = pd.to_numeric(raw_df["dnsmos_ovrl"], errors="coerce").astype("float64")

    dedup_df, dup_counts = deduplicate_records(raw_df, cfg.splits)
    rejection_counts["dup_text"] = dup_counts["dup_text"]
    rejection_counts["dup_audio"] = dup_counts["dup_audio"]

    train_df, eval_df = build_train_eval_splits(dedup_df, cfg.splits, seed=cfg.project.seed)

    meta_dir = cfg.storage.output_dir
    train_df.to_csv(meta_dir / "train_metadata.csv", index=False, encoding="utf-8")
    eval_df.to_csv(meta_dir / "eval_metadata.csv", index=False, encoding="utf-8")

    if not dedup_df.empty:
        speaker_df = (
            dedup_df.groupby(["speaker_id", "source", "language"], as_index=False)
            .agg(
                clips=("duration", "count"),
                total_minutes=("duration", lambda s: round(float(s.sum()) / 60.0, 2)),
                avg_snr_db=("snr_db", lambda s: round(float(s.mean()), 2)),
            )
            .sort_values(["total_minutes", "avg_snr_db"], ascending=False, kind="mergesort")
        )
        speaker_df.to_csv(meta_dir / "speaker_report.csv", index=False, encoding="utf-8")

    bho_train_clips = int((train_df["language"] == "bho").sum()) if not train_df.empty else 0
    hi_train_clips = int((train_df["language"] == "hi").sum()) if not train_df.empty else 0
    total_train = len(train_df)
    failed_sources = [name for name, st in source_stats.items() if st.get("error")]

    summary: dict[str, Any] = {
        "seen_total": seen_total,
        "kept_before_dedup": len(raw_df),
        "kept_after_dedup": len(dedup_df),
        "train_clips": total_train,
        "train_minutes": round(float(train_df["duration"].sum()) / 60.0, 2) if total_train else 0.0,
        "train_bho_clips": bho_train_clips,
        "train_hi_clips": hi_train_clips,
        "train_hi_pct": round(100.0 * hi_train_clips / total_train, 2) if total_train else 0.0,
        "eval_clips": len(eval_df),
        "eval_minutes": round(float(eval_df["duration"].sum()) / 60.0, 2)
        if not eval_df.empty
        else 0.0,
        "unique_speakers": int(dedup_df["speaker_id"].nunique()) if not dedup_df.empty else 0,
        "target_sr": cfg.audio.target_sr,
        "failed_sources": failed_sources,
        "source_stats": source_stats,
        "rejections": rejection_counts,
    }
    (meta_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    target_repo = push_to_hub or cfg.project.dataset_repo
    write_dataset_card(meta_dir, summary, target_repo)

    if total_train > 0 or len(eval_df) > 0:
        _export_hf_parquet(
            train_df,
            eval_df,
            cfg,
            summary=summary,
            push_to_hub=push_to_hub,
            private_repo=private_repo,
        )

    return summary


def _export_hf_parquet(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cfg: PipelineConfig,
    *,
    summary: dict[str, Any],
    push_to_hub: str = "",
    private_repo: bool = False,
) -> None:
    try:
        from datasets import Audio, Dataset, DatasetDict
    except ImportError:
        logger.warning("`datasets` not installed; skipped Parquet export (CSVs were written).")
        return

    parquet_dir = cfg.storage.output_dir / "hf_parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    splits_dict: dict[str, Dataset] = {}
    if not train_df.empty:
        ds_train = Dataset.from_pandas(train_df, preserve_index=False)
        ds_train = ds_train.cast_column("audio", Audio(sampling_rate=cfg.audio.target_sr))
        ds_train.to_parquet(str(parquet_dir / "train.parquet"))
        splits_dict["train"] = ds_train

    if not eval_df.empty:
        ds_eval = Dataset.from_pandas(eval_df, preserve_index=False)
        ds_eval = ds_eval.cast_column("audio", Audio(sampling_rate=cfg.audio.target_sr))
        ds_eval.to_parquet(str(parquet_dir / "eval.parquet"))
        splits_dict["eval"] = ds_eval

    if push_to_hub and splits_dict:
        dd = DatasetDict(splits_dict)
        logger.info("Pushing dataset splits to Hugging Face Hub: %s", push_to_hub)
        dd.push_to_hub(push_to_hub, private=private_repo)
        publish_artifacts_to_hub(
            push_to_hub,
            cfg.storage.output_dir,
            summary,
            private=private_repo,
        )


def verify_dataset_output(output_dir: Path, expected_sr: int = 24000) -> dict[str, Any]:
    """Run automated integrity checks on generated train/eval metadata & WAV files."""
    train_csv = output_dir / "train_metadata.csv"
    eval_csv = output_dir / "eval_metadata.csv"
    issues: list[str] = []

    if not train_csv.is_file() or not eval_csv.is_file():
        return {"ok": False, "issues": ["Missing train_metadata.csv or eval_metadata.csv"]}

    try:
        train_df = pd.read_csv(train_csv)
    except pd.errors.EmptyDataError:
        train_df = pd.DataFrame(columns=[*OUTPUT_COLUMNS, "split"])

    try:
        eval_df = pd.read_csv(eval_csv)
    except pd.errors.EmptyDataError:
        eval_df = pd.DataFrame(columns=[*OUTPUT_COLUMNS, "split"])

    if not train_df.empty and not eval_df.empty:
        text_overlap = set(train_df["text"].astype(str)).intersection(
            set(eval_df["text"].astype(str))
        )
        if text_overlap:
            issues.append(f"Train/eval text leakage detected: {len(text_overlap)} overlapping")

        if "audio_sha1" in train_df.columns and "audio_sha1" in eval_df.columns:
            hash_overlap = set(train_df["audio_sha1"].astype(str)).intersection(
                set(eval_df["audio_sha1"].astype(str))
            )
            if hash_overlap:
                issues.append(
                    f"Train/eval audio leakage detected: {len(hash_overlap)} overlapping hashes"
                )

    missing_files = 0
    bad_sr = 0
    for df in (train_df, eval_df):
        if "audio" not in df.columns:
            continue
        for p in df["audio"]:
            wav_path = Path(str(p))
            if not wav_path.is_file():
                missing_files += 1
                continue
            info = sf.info(wav_path)
            if info.samplerate != expected_sr:
                bad_sr += 1

    if missing_files:
        issues.append(f"Missing audio files: {missing_files}")
    if bad_sr:
        issues.append(f"WAV files with sample_rate != {expected_sr}: {bad_sr}")

    return {
        "ok": len(issues) == 0,
        "train_clips": len(train_df),
        "eval_clips": len(eval_df),
        "missing_files": missing_files,
        "bad_sample_rate": bad_sr,
        "issues": issues,
    }
