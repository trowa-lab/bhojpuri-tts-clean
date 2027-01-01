"""Pluggable dataset source adapters yielding standardized RawSample objects."""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from bhojpuri_tts.config import SourceConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RawSample:
    """Normalized record yielded by any upstream dataset adapter."""

    source: str
    source_split: str
    speaker_id: str
    language: str
    text: str
    wav: np.ndarray
    sample_rate: int
    license: str = ""
    extra_meta: dict[str, str] | None = None


def _clean_cell(val: Any, default: str = "") -> str:
    """Convert pandas/HF cell values to stripped strings without turning NaN into 'nan'."""
    if val is None or isinstance(val, (list, dict, tuple, np.ndarray)):
        return default
    if isinstance(val, float) and np.isnan(val):
        return default
    if pd.isna(val):
        return default
    s = str(val).strip()
    return s if s else default


def _normalize_lang(val: Any) -> str:
    s = _clean_cell(val).lower()
    if s in {"bho", "bhojpuri", "bho_in", "bho_deva"}:
        return "bho"
    if s in {"hi", "hin", "hindi", "hi_in", "hin_deva"}:
        return "hi"
    return s


def _extract_hf_audio(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Extract (array, sampling_rate) from decoded or raw-bytes Hugging Face Audio dicts."""
    if not isinstance(audio_obj, dict):
        raise ValueError(
            "Expected Hugging Face audio dict with 'array'/'sampling_rate' or 'bytes' "
            "(note: datasets>=4.0 uses AudioDecoder; keep datasets<4.0)."
        )
    if "array" in audio_obj and "sampling_rate" in audio_obj:
        return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj["sampling_rate"])
    if audio_obj.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)
    if audio_obj.get("path") and Path(str(audio_obj["path"])).is_file():
        wav, sr = sf.read(str(audio_obj["path"]), dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)
    raise ValueError("Hugging Face audio dict missing usable 'array', 'bytes', or 'path'.")


def _iter_rural_women(src: SourceConfig, cache_dir: Path) -> Iterator[RawSample]:
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    allowed_langs = {_normalize_lang(lang_code) for lang_code in src.languages}
    emitted = 0
    api = HfApi()
    repo_files = api.list_repo_files(src.repo_id, repo_type="dataset")

    for split_name in src.splits:
        if split_name == "train_synthetic":
            logger.warning("Skipping 'train_synthetic' split by design (real speech only for TTS).")
            continue

        # Download ONLY the parquet shards for this exact split so `load_dataset` never
        # triggers downloading the 34 GB `train_synthetic` shards.
        prefix = f"data/{split_name}-"
        split_files = sorted(
            f for f in repo_files if f.startswith(prefix) and f.endswith(".parquet")
        )
        if not split_files:
            raise FileNotFoundError(
                f"No parquet shards found for split '{split_name}' in {src.repo_id}."
            )

        logger.info(
            "Downloading %d shard(s) for %s split='%s' (skipping train_synthetic) ...",
            len(split_files),
            src.repo_id,
            split_name,
        )
        local_shards = [
            hf_hub_download(
                repo_id=src.repo_id,
                filename=remote_file,
                repo_type="dataset",
                cache_dir=str(cache_dir),
            )
            for remote_file in split_files
        ]
        ds = load_dataset(
            "parquet",
            data_files={split_name: local_shards},
            split=split_name,
            cache_dir=str(cache_dir / "datasets"),
        )

        for row in ds:
            if src.max_samples > 0 and emitted >= src.max_samples:
                return
            lang = _normalize_lang(row.get("lang") or row.get("language") or "bho")
            if allowed_langs and lang not in allowed_langs:
                continue
            text = _clean_cell(row.get("text")) or _clean_cell(row.get("prompt_text"))
            wav, sr = _extract_hf_audio(row["audio"])
            raw_spk = _clean_cell(row.get("speaker_id"), default="unknown")
            emitted += 1
            yield RawSample(
                source=src.name,
                source_split=split_name,
                speaker_id=f"{src.speaker_prefix}_{raw_spk}",
                language=lang,
                text=text,
                wav=wav,
                sample_rate=sr,
                license=src.license,
                extra_meta={
                    "district": _clean_cell(row.get("district")),
                    "state": _clean_cell(row.get("state")),
                    "age_group": _clean_cell(row.get("age_group")),
                    "scenario": _clean_cell(row.get("scenario")),
                },
            )


def _iter_syspin(src: SourceConfig, cache_dir: Path) -> Iterator[RawSample]:
    allowed_langs = {_normalize_lang(lang_code) for lang_code in src.languages}
    emitted = 0

    if src.local_dir:
        base = Path(src.local_dir)
        meta_path = base / "metadata.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"SYSPIN local_dir '{base}' must contain a metadata.csv file "
                "(columns: audio/path, text, speaker_id, language)."
            )
        df = pd.read_csv(meta_path)
        for _, row in df.iterrows():
            if src.max_samples > 0 and emitted >= src.max_samples:
                return
            lang = _normalize_lang(
                _clean_cell(row.get("language")) or _clean_cell(row.get("lang")) or "bho"
            )
            if allowed_langs and lang not in allowed_langs:
                continue
            rel_audio = _clean_cell(row.get("audio")) or _clean_cell(row.get("path"))
            if not rel_audio:
                continue
            audio_path = Path(rel_audio) if Path(rel_audio).is_absolute() else base / rel_audio
            if not audio_path.is_file():
                logger.warning("Missing SYSPIN audio file: %s", audio_path)
                continue
            wav, sr = sf.read(audio_path, dtype="float32")
            raw_spk = _clean_cell(row.get("speaker_id"), default="spk0")
            split_name = _clean_cell(row.get("split"), default="train")
            emitted += 1
            yield RawSample(
                source=src.name,
                source_split=split_name,
                speaker_id=f"{src.speaker_prefix}_{raw_spk}",
                language=lang,
                text=_clean_cell(row.get("text")),
                wav=wav,
                sample_rate=int(sr),
                license=src.license,
            )
        return

    if src.repo_id:
        from datasets import load_dataset

        for split_name in src.splits:
            logger.info("Loading %s split='%s' ...", src.repo_id, split_name)
            kwargs: dict[str, Any] = {
                "split": split_name,
                "cache_dir": str(cache_dir / "datasets"),
            }
            if src.hf_config:
                ds = load_dataset(src.repo_id, src.hf_config, **kwargs)
            else:
                ds = load_dataset(src.repo_id, **kwargs)
            for row in ds:
                if src.max_samples > 0 and emitted >= src.max_samples:
                    return
                lang = _normalize_lang(row.get("language") or row.get("lang") or "bho")
                if allowed_langs and lang not in allowed_langs:
                    continue
                wav, sr = _extract_hf_audio(row["audio"])
                raw_spk = _clean_cell(row.get("speaker_id"), default="spk0")
                text = _clean_cell(row.get("text")) or _clean_cell(row.get("transcription"))
                emitted += 1
                yield RawSample(
                    source=src.name,
                    source_split=split_name,
                    speaker_id=f"{src.speaker_prefix}_{raw_spk}",
                    language=lang,
                    text=text,
                    wav=wav,
                    sample_rate=sr,
                    license=src.license,
                )
        return

    logger.warning(
        "Source 'syspin' is enabled but neither `local_dir` nor `repo_id` is configured. Skipping."
    )


def _iter_vaani(src: SourceConfig, cache_dir: Path) -> Iterator[RawSample]:
    from datasets import load_dataset

    allowed_langs = {_normalize_lang(lang_code) for lang_code in src.languages}
    emitted = 0

    for split_name in src.splits:
        cfg_name = src.hf_config or None
        logger.info(
            "Loading %s config=%r split='%s' (streaming=True) ...",
            src.repo_id,
            cfg_name,
            split_name,
        )
        kwargs: dict[str, Any] = {
            "split": split_name,
            "streaming": True,
            "cache_dir": str(cache_dir / "datasets"),
        }
        if cfg_name:
            ds = load_dataset(src.repo_id, cfg_name, **kwargs)
        else:
            ds = load_dataset(src.repo_id, **kwargs)
        for row in ds:
            if src.max_samples > 0 and emitted >= src.max_samples:
                return
            lang = _normalize_lang(row.get("language") or row.get("lang") or cfg_name or "")
            if allowed_langs and lang not in allowed_langs:
                continue
            text = _clean_cell(row.get("transcript")) or _clean_cell(row.get("text"))
            wav, sr = _extract_hf_audio(row["audio"])
            # Do not fall back to district as speaker_id (that merges many real speakers into one).
            raw_spk = _clean_cell(row.get("speaker_id"), default="unknown")
            emitted += 1
            yield RawSample(
                source=src.name,
                source_split=split_name,
                speaker_id=f"{src.speaker_prefix}_{raw_spk}",
                language=lang or "bho",
                text=text,
                wav=wav,
                sample_rate=sr,
                license=src.license,
                extra_meta={
                    "district": _clean_cell(row.get("district")),
                    "state": _clean_cell(row.get("state")),
                },
            )


def _iter_fleurs(src: SourceConfig, cache_dir: Path) -> Iterator[RawSample]:
    from datasets import load_dataset

    cfg_entries = src.configs or [{"name": "bho_in", "language": "bho", "splits": src.splits}]

    for entry in cfg_entries:
        cfg_name = str(entry["name"])
        lang = _normalize_lang(entry.get("language") or cfg_name)
        splits = list(entry.get("splits") or src.splits)
        emitted_for_cfg = 0

        for split_name in splits:
            logger.info("Loading %s config='%s' split='%s' ...", src.repo_id, cfg_name, split_name)
            ds = load_dataset(
                src.repo_id,
                cfg_name,
                split=split_name,
                cache_dir=str(cache_dir / "datasets"),
            )
            for row in ds:
                if src.max_samples > 0 and emitted_for_cfg >= src.max_samples:
                    break
                text = _clean_cell(row.get("raw_transcription")) or _clean_cell(
                    row.get("transcription")
                )
                wav, sr = _extract_hf_audio(row["audio"])
                # FLEURS `id` is an utterance ID, not a speaker ID.
                utt_id = _clean_cell(row.get("id"))
                emitted_for_cfg += 1
                yield RawSample(
                    source=src.name,
                    source_split=f"{cfg_name}:{split_name}",
                    speaker_id=f"{src.speaker_prefix}_{cfg_name}_unknown",
                    language=lang,
                    text=text,
                    wav=wav,
                    sample_rate=sr,
                    license=src.license,
                    extra_meta={"utterance_id": utt_id},
                )


def iter_source_samples(src: SourceConfig, cache_dir: Path) -> Iterator[RawSample]:
    """Dispatch to the appropriate upstream adapter for `src`."""
    if not src.enabled:
        return

    name = src.name.lower()
    if name == "rural_women_bhojpuri":
        yield from _iter_rural_women(src, cache_dir)
    elif name == "syspin":
        yield from _iter_syspin(src, cache_dir)
    elif name == "vaani":
        yield from _iter_vaani(src, cache_dir)
    elif name == "fleurs":
        yield from _iter_fleurs(src, cache_dir)
    else:
        raise ValueError(f"Unknown source adapter: '{src.name}'")
