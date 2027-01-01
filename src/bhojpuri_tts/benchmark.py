"""Benchmark harness comparing stock IndicF5 baseline vs fine-tuned model."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from bhojpuri_tts.text_cleaning import normalize_devanagari

logger = logging.getLogger(__name__)


def _synthesize_with_indicf5(
    model: Any,
    text: str,
    ref_audio_path: str,
    ref_text: str,
    out_path: Path,
) -> float:
    """Generate a single WAV with an IndicF5-compatible model and return sample rate."""
    audio = model(text, ref_audio_path=ref_audio_path, ref_text=ref_text)
    arr = np.asarray(audio)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32)
    sr = 24000
    sf.write(out_path, arr, sr, subtype="PCM_16")
    return float(sr)


def _normalize_for_scoring(text: str) -> str:
    """Normalize Devanagari text before CER/WER so punctuation doesn't skew scores."""
    cleaned = normalize_devanagari(text, normalize_punctuation=True)
    for ch in ("।", ".", ",", "?", "!", "'", "-", "—", "–"):
        cleaned = cleaned.replace(ch, " ")
    return " ".join(cleaned.split())


def compute_asr_metrics(
    references: list[str],
    hypotheses: list[str],
) -> dict[str, float]:
    """Compute normalized corpus-level WER and CER using jiwer."""
    from jiwer import cer, wer

    if not references or len(references) != len(hypotheses):
        return {"wer": 1.0, "cer": 1.0}
    norm_refs = [_normalize_for_scoring(r) for r in references]
    norm_hyps = [_normalize_for_scoring(h) for h in hypotheses]
    return {
        "wer": round(float(wer(norm_refs, norm_hyps)), 4),
        "cer": round(float(cer(norm_refs, norm_hyps)), 4),
    }


def _pick_reference_index(target_idx: int, speaker_ids: list[str]) -> int:
    """
    Pick a reference utterance distinct from `target_idx` (avoiding target leakage).
    Prefers another utterance from the same speaker when available.
    """
    total = len(speaker_ids)
    if total < 2:
        raise ValueError("Benchmark requires at least 2 eval clips to avoid self-conditioning leak.")
    target_spk = speaker_ids[target_idx]
    for j in range(total):
        if j != target_idx and speaker_ids[j] == target_spk:
            return j
    return (target_idx + 1) % total


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_benchmark(
    *,
    eval_parquet: Path,
    baseline_model: str,
    candidate_model: str,
    asr_model: str,
    output_dir: Path,
    max_samples: int = 30,
    asr_language: str = "hi",
) -> dict[str, Any]:
    """
    Compare `baseline_model` (e.g. `ai4bharat/IndicF5`) vs `candidate_model`
    on the exact same held-out `eval` Parquet split using non-leaking reference clips.

    Requires optional dependencies: `pip install -e ".[hf,benchmark]"`.
    """
    from datasets import load_dataset
    from transformers import AutoModel, pipeline

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_ds = load_dataset("parquet", data_files=str(eval_parquet), split="train")
    if max_samples > 0:
        eval_ds = eval_ds.select(range(min(max_samples, len(eval_ds))))
    if len(eval_ds) < 2:
        raise ValueError("eval_parquet must contain at least 2 clips for zero-shot benchmarking.")

    # Stage reference WAVs once so both models receive identical reference audio.
    refs_dir = output_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)
    speaker_ids: list[str] = []
    texts: list[str] = []
    ref_paths: list[Path] = []
    for idx, row in enumerate(eval_ds):
        texts.append(str(row["text"]))
        speaker_ids.append(str(row.get("speaker_id", "unknown")))
        ref_wav_path = refs_dir / f"ref_{idx:03d}.wav"
        ref_arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        ref_sr = int(row["audio"]["sampling_rate"])
        sf.write(ref_wav_path, ref_arr, ref_sr, subtype="PCM_16")
        ref_paths.append(ref_wav_path)

    asr = pipeline(
        "automatic-speech-recognition",
        model=asr_model,
        generate_kwargs={"language": asr_language, "task": "transcribe"} if asr_language else None,
    )
    results: dict[str, Any] = {"eval_samples": len(eval_ds), "models": {}}

    for label, model_id in (("baseline", baseline_model), ("candidate", candidate_model)):
        logger.info("Running benchmark for %s (%s) ...", label, model_id)
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        model_dir = output_dir / label
        model_dir.mkdir(parents=True, exist_ok=True)

        hyps: list[str] = []
        for idx, target_text in enumerate(texts):
            ref_idx = _pick_reference_index(idx, speaker_ids)
            gen_wav_path = model_dir / f"gen_{idx:03d}.wav"
            _synthesize_with_indicf5(
                model,
                target_text,
                str(ref_paths[ref_idx]),
                texts[ref_idx],
                gen_wav_path,
            )
            asr_out = asr(str(gen_wav_path))
            hyps.append(str(asr_out.get("text", "")).strip())

        metrics = compute_asr_metrics(texts, hyps)
        metrics["model_id"] = model_id
        results["models"][label] = metrics

        del model
        _free_gpu_memory()

    report_path = output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Benchmark report saved to %s", report_path)
    return results
