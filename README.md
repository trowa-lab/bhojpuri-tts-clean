# bhojpuri-tts-clean

Open-source curation, quality-filtering, standardization, and benchmarking pipeline for building a clean **real-speech Bhojpuri TTS dataset** (`trowa-lab/bhojpuri-tts-real-clean`) and evaluating fine-tuned **F5-TTS / `ai4bharat/IndicF5`** models against stock IndicF5.

## Why This Pipeline Exists
Raw crowdsourced and field-recorded Indic speech datasets contain background village chatter, clipping, stumbles, repeated words, and mixed synthetic audio. This pipeline enforces reproducible, strict hygiene rules across four compatible open datasets:

| Source | Role | Upstream License | Notes |
| :--- | :--- | :--- | :--- |
| [ai4bharat/Rural_Women_Bhojpuri](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri) | Rural women speech (`train_real` + `benchmark` **only**; `train_synthetic` skipped) | `CC-BY-SA-4.0` | Sets combined dataset license to `CC-BY-SA-4.0` |
| **SYSPIN Bhojpuri** | Studio-clean core speech | `CC-BY-4.0` | Configure via `local_dir` or HF mirror `repo_id` |
| [ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) | Conversational / regional diversity | `CC-BY-4.0` | Gated repo; accept terms & login with `HF_TOKEN` |
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) (`bho_in` + `hi_in`) | Clean read speech + small Hindi anchor | `CC-BY-4.0` | Small Hindi mix prevents Devanagari forgetting |

## Architecture
```text
src/bhojpuri_tts/
├── config.py            # Typed YAML config loader + strict validation
├── text_cleaning.py     # Devanagari normalization, duplicate/repeat & script-ratio checks
├── audio_processing.py  # DC removal, clipping, SNR proxy, optional DNSMOS, trim+fade, resample, LUFS
├── sources.py           # Pluggable source adapters (Rural Women, SYSPIN, Vaani, FLEURS)
├── splits.py            # Dedup, leak-free eval/train split, Hindi mix ratio balancer
├── pipeline.py          # End-to-end orchestration + Parquet/JSON/CSV export + HF Hub push
├── benchmark.py         # Stock IndicF5 vs fine-tune eval (CER/WER, DNSMOS, speaker similarity)
└── cli.py               # `bhojpuri-tts` CLI (`build`, `verify`, `benchmark`)
```

## Quickstart (Cloud: Kaggle / Colab / Linux GPU)

```bash
# 1. Install package with audio + Hugging Face extras
pip install -e ".[audio,hf]"

# Optional: neural clarity scoring (DNSMOS)
pip install -e ".[dnsmos]"

# Optional: benchmarking (IndicF5, WER/CER, speaker similarity)
pip install -e ".[benchmark]"

# 2. Authenticate for gated datasets (e.g. Vaani) or Hub uploads
huggingface-cli login   # or export HF_TOKEN=...

# 3. Build cleaned dataset locally in Parquet + WAV
bhojpuri-tts build \
  --config configs/default.yaml \
  --output-dir /content/bhojpuri_out \
  --cache-dir /content/hf_cache \
  --use-dnsmos

# 4. Verify output integrity (zero train/eval leakage, sample rate, duration bounds)
bhojpuri-tts verify --output-dir /content/bhojpuri_out

# 5. Push to Hugging Face Hub (CC-BY-SA-4.0)
bhojpuri-tts build \
  --config configs/default.yaml \
  --output-dir /content/bhojpuri_out \
  --cache-dir /content/hf_cache \
  --push-to-hub trowa-lab/bhojpuri-tts-real-clean
```

## Running Tests Locally
```bash
pip install -e ".[dev]"
pytest
```

## Filtering Stages
1. **Transcript hygiene:** NFC Unicode normalization, zero-width char removal, stray punctuation normalization, minimum word/character count, Devanagari script ratio (`>= 0.80`), consecutive repeated token rejection (`रुपिया रुपिया`), excessive token repetition ratio check.
2. **Acoustic purity:** NaN/Inf guard, DC offset removal, minimum RMS check, clipping ratio cap, frame-percentile SNR proxy (`dB`), optional `speechmos` DNSMOS filter (with per-source thresholds — stricter on field audio).
3. **Standardization:** Mono mixdown, polyphase resampling to **24,000 Hz**, silence trim with **0.15s** padding + **5ms** cosine fade-in/out to prevent clicks, **-23 LUFS** loudness normalization with `-1 dBFS` peak limiting, 16-bit PCM WAV export.
4. **Deduplication & Leak-Free Splits:** Exact normalized-text dedup + SHA-1 audio dedup. `eval` split is held out from `rural_women_bhojpuri` `benchmark` (zero text overlap with `train`). Hindi training rows are subsampled to `--hindi-ratio` (default `7%` of final training clips).

## Benchmarking Against Stock `IndicF5`
```bash
bhojpuri-tts benchmark \
  --eval-parquet /content/bhojpuri_out/hf_parquet/eval.parquet \
  --candidate-model ./path/to/your-finetuned-model \
  --baseline-model ai4bharat/IndicF5 \
  --asr-model openai/whisper-small \
  --output-dir /content/benchmark_results
```

## License
- **Pipeline code:** MIT (`LICENSE`)
- **Combined dataset:** `CC-BY-SA-4.0` (required due to upstream `ai4bharat/Rural_Women_Bhojpuri`; credit AI4Bharat, SYSPIN, ARTPARK-IISc Vaani, and Google FLEURS). See [DATASET_CARD.md](DATASET_CARD.md).
