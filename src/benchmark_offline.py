from __future__ import annotations

import argparse
from pathlib import Path

from utils import build_prompt, get_gpu_name, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]


def resolve_output_path(mode: str, output: str | None) -> Path:
    if output:
        return ROOT_DIR / output
    if mode == "output_len":
        return ROOT_DIR / "results" / "output_length_ablation.csv"
    return ROOT_DIR / "results" / "input_length_ablation.csv"


def run_benchmark(args: argparse.Namespace) -> None:
    try:
        from model_runner import ModelRunner
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency while importing ModelRunner. "
            "Please run `pip install -r requirements.txt` in your llmbench environment."
        ) from exc

    output_path = resolve_output_path(args.mode, args.output)
    runner = ModelRunner(args.model, dtype=args.dtype, device=args.device)
    gpu_name = get_gpu_name()

    if args.mode == "output_len":
        prompt_lengths = [64]
        output_lengths = [16, 32, 64, 128, 256]
    else:
        prompt_lengths = [32, 128, 512, 1024]
        output_lengths = [64]

    rows = []
    for repeat_idx in range(args.repeats):
        for prompt_words in prompt_lengths:
            prompt = build_prompt(prompt_words)
            for max_new_tokens in output_lengths:
                metrics = runner.generate_once(prompt, max_new_tokens=max_new_tokens)
                row = {
                    "mode": args.mode,
                    "model": args.model,
                    "gpu": gpu_name,
                    "repeat": repeat_idx,
                    "prompt_words": prompt_words,
                    "max_new_tokens": max_new_tokens,
                    "input_tokens": metrics["input_tokens"],
                    "output_tokens": metrics["output_tokens"],
                    "latency_sec": metrics["latency_sec"],
                    "tokens_per_second": metrics["tokens_per_second"],
                    "peak_memory_mb": metrics["peak_memory_mb"],
                }
                rows.append(row)
                print(
                    f"[{args.mode}] repeat={repeat_idx} prompt_words={prompt_words} "
                    f"max_new_tokens={max_new_tokens} latency={metrics['latency_sec']:.3f}s "
                    f"tps={metrics['tokens_per_second']:.2f}"
                )

    save_csv(output_path, rows)
    print(f"Saved {len(rows)} rows to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline ablation benchmarks for LLM serving latency and memory."
    )
    parser.add_argument(
        "--mode",
        choices=["output_len", "input_len"],
        required=True,
        help="Run output length ablation or input length ablation.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        help="Model dtype: float16, bfloat16, or float32.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Execution device. Use cuda for GPU benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of repeats per experiment point.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Relative output CSV path. Defaults to results/<mode>.csv.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_benchmark(args)
    except Exception as exc:
        raise SystemExit(f"benchmark_offline.py failed: {exc}")
