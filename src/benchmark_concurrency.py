from __future__ import annotations

import argparse
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from utils import build_prompt, percentile, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]


async def run_single_concurrency_level(
    runner: ModelRunner,
    concurrency: int,
    num_requests: int,
    prompt_words: int,
    max_new_tokens: int,
) -> tuple[list[dict], dict]:
    prompt = build_prompt(prompt_words)
    loop = asyncio.get_running_loop()
    server_lock = asyncio.Lock()
    counter_lock = asyncio.Lock()
    executor = ThreadPoolExecutor(max_workers=1)
    experiment_start = time.perf_counter()
    next_request_id = 0
    rows: list[dict] = []

    async def allocate_request_id() -> int | None:
        nonlocal next_request_id
        async with counter_lock:
            if next_request_id >= num_requests:
                return None
            request_id = next_request_id
            next_request_id += 1
            return request_id

    async def client_task(client_id: int) -> None:
        del client_id
        while True:
            request_id = await allocate_request_id()
            if request_id is None:
                return

            submit_time = time.perf_counter() - experiment_start
            async with server_lock:
                start_time = time.perf_counter() - experiment_start
                metrics = await loop.run_in_executor(
                    executor,
                    runner.generate_once,
                    prompt,
                    max_new_tokens,
                )
                end_time = time.perf_counter() - experiment_start

            row = {
                "request_id": request_id,
                "concurrency": concurrency,
                "submit_time": submit_time,
                "start_time": start_time,
                "end_time": end_time,
                "queue_wait_sec": start_time - submit_time,
                "latency_sec": metrics["latency_sec"],
                "end_to_end_latency_sec": end_time - submit_time,
                "input_tokens": metrics["input_tokens"],
                "output_tokens": metrics["output_tokens"],
                "tokens_per_second": metrics["tokens_per_second"],
                "peak_memory_mb": metrics["peak_memory_mb"],
            }
            rows.append(row)
            print(
                f"[concurrency={concurrency}] request={request_id} "
                f"queue={row['queue_wait_sec']:.3f}s service={row['latency_sec']:.3f}s "
                f"e2e={row['end_to_end_latency_sec']:.3f}s"
            )

    try:
        await asyncio.gather(*(client_task(i) for i in range(concurrency)))
    finally:
        executor.shutdown(wait=True)

    rows.sort(key=lambda item: item["request_id"])
    total_wall_time = max(row["end_time"] for row in rows) if rows else 0.0
    total_output_tokens = sum(int(row["output_tokens"]) for row in rows)
    e2e_latencies = [float(row["end_to_end_latency_sec"]) for row in rows]

    summary = {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "prompt_words": prompt_words,
        "max_new_tokens": max_new_tokens,
        "avg_latency": sum(e2e_latencies) / len(e2e_latencies) if e2e_latencies else 0.0,
        "p50_latency": percentile(e2e_latencies, 50),
        "p95_latency": percentile(e2e_latencies, 95),
        "p99_latency": percentile(e2e_latencies, 99),
        "total_wall_time": total_wall_time,
        "total_output_tokens": total_output_tokens,
        "overall_tokens_per_second": (
            total_output_tokens / total_wall_time if total_wall_time > 0 else 0.0
        ),
    }
    return rows, summary


async def main_async(args: argparse.Namespace) -> None:
    try:
        from model_runner import ModelRunner
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency while importing ModelRunner. "
            "Please run `pip install -r requirements.txt` in your llmbench environment."
        ) from exc

    runner = ModelRunner(args.model, dtype=args.dtype, device=args.device)
    all_rows: list[dict] = []
    summaries: list[dict] = []

    for concurrency in args.concurrency:
        if concurrency <= 0:
            raise ValueError("All concurrency values must be positive integers.")
        rows, summary = await run_single_concurrency_level(
            runner=runner,
            concurrency=concurrency,
            num_requests=args.num_requests,
            prompt_words=args.prompt_words,
            max_new_tokens=args.max_new_tokens,
        )
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"[summary] concurrency={concurrency} avg_latency={summary['avg_latency']:.3f}s "
            f"p95={summary['p95_latency']:.3f}s throughput={summary['overall_tokens_per_second']:.2f} tok/s"
        )

    save_csv(ROOT_DIR / args.output, all_rows)
    save_csv(ROOT_DIR / args.summary_output, summaries)
    print(f"Saved request-level results to {ROOT_DIR / args.output}")
    print(f"Saved summary results to {ROOT_DIR / args.summary_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concurrency benchmark that simulates queueing on a single-GPU LLM worker."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name.",
    )
    parser.add_argument("--dtype", default="float16", help="Model dtype.")
    parser.add_argument("--device", default="cuda", help="Execution device.")
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Closed-loop client concurrency levels to test.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=16,
        help="Total number of requests per concurrency level.",
    )
    parser.add_argument(
        "--prompt-words",
        type=int,
        default=64,
        help="Prompt length in words for each request.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum decode length per request.",
    )
    parser.add_argument(
        "--output",
        default="results/concurrency_requests.csv",
        help="Relative path for request-level CSV output.",
    )
    parser.add_argument(
        "--summary-output",
        default="results/concurrency_summary.csv",
        help="Relative path for summary CSV output.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except Exception as exc:
        raise SystemExit(f"benchmark_concurrency.py failed: {exc}")
