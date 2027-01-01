"""Command-line interface for bhojpuri-tts-clean."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from bhojpuri_tts.config import load_config
from bhojpuri_tts.pipeline import run_pipeline, verify_dataset_output


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bhojpuri-tts",
        description="Curate, filter, verify, and benchmark a clean Bhojpuri TTS dataset.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # `build`
    p_build = subparsers.add_parser("build", help="Run full multi-source dataset build pipeline.")
    p_build.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p_build.add_argument("--output-dir", type=Path, default=None)
    p_build.add_argument("--cache-dir", type=Path, default=None)
    p_build.add_argument("--temp-dir", type=Path, default=None)
    p_build.add_argument("--hindi-ratio", type=float, default=None)
    p_build.add_argument(
        "--use-dnsmos",
        action="store_true",
        help="Enable neural DNSMOS filtering.",
    )
    p_build.add_argument("--push-to-hub", default="", help="Optional HF dataset repo ID to push.")
    p_build.add_argument(
        "--private",
        action="store_true",
        help="Create/push the Hugging Face dataset repo as private.",
    )

    # `verify`
    p_verify = subparsers.add_parser("verify", help="Verify generated dataset outputs.")
    p_verify.add_argument("--output-dir", type=Path, required=True)
    p_verify.add_argument("--expected-sr", type=int, default=24000)

    # `benchmark`
    p_bench = subparsers.add_parser(
        "benchmark", help="Benchmark candidate TTS model against stock IndicF5."
    )
    p_bench.add_argument("--eval-parquet", type=Path, required=True)
    p_bench.add_argument("--baseline-model", default="ai4bharat/IndicF5")
    p_bench.add_argument("--candidate-model", required=True)
    p_bench.add_argument("--asr-model", default="openai/whisper-small")
    p_bench.add_argument("--asr-language", default="hi")
    p_bench.add_argument("--output-dir", type=Path, default=Path("./outputs/benchmark"))
    p_bench.add_argument("--max-samples", type=int, default=30)

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.command == "build":
        cfg = load_config(args.config)
        if args.output_dir is not None:
            cfg.storage.output_dir = args.output_dir
        if args.temp_dir is not None:
            cfg.storage.temp_dir = args.temp_dir
        elif args.output_dir is not None:
            cfg.storage.temp_dir = args.output_dir / "temp"
        if args.cache_dir is not None:
            cfg.storage.cache_dir = args.cache_dir
        if args.hindi_ratio is not None:
            cfg.splits.hindi_ratio = args.hindi_ratio
        if args.use_dnsmos:
            cfg.audio.use_dnsmos = True
        summary = run_pipeline(
            cfg,
            push_to_hub=args.push_to_hub,
            private_repo=args.private,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if not summary.get("failed_sources") else 1

    if args.command == "verify":
        report = verify_dataset_output(args.output_dir, expected_sr=args.expected_sr)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1

    if args.command == "benchmark":
        from bhojpuri_tts.benchmark import run_benchmark

        report = run_benchmark(
            eval_parquet=args.eval_parquet,
            baseline_model=args.baseline_model,
            candidate_model=args.candidate_model,
            asr_model=args.asr_model,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
            asr_language=args.asr_language,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
