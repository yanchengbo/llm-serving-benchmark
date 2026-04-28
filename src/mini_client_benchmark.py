from __future__ import annotations

import argparse
import asyncio
import csv
import time
from pathlib import Path
from typing import Any

from utils import append_csv, build_prompt, percentile, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]
aiohttp = None


def validate_append_compatibility(path: Path, sample_row: dict[str, Any]) -> None:
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        existing_header = next(reader, None)
    expected_header = list(sample_row.keys())
    if existing_header != expected_header:
        raise RuntimeError(
            f"Cannot append to {path} because its header does not match the current "
            "mini benchmark schema. Please remove the old file or choose a new output path."
        )


async def run_single_concurrency_level(
    session: Any,
    url: str,
    concurrency: int,
    num_requests: int,
    prompt_words: int,
    max_new_tokens: int,
    server_metadata: dict[str, Any],
) -> tuple[list[dict], dict]:
    prompt = build_prompt(prompt_words)
    experiment_start = time.perf_counter()
    counter_lock = asyncio.Lock()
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
            local_request_id = await allocate_request_id()
            if local_request_id is None:
                return

            submit_time = time.perf_counter() - experiment_start
            request_start = time.perf_counter()
            async with session.post(
                url,
                json={"prompt": prompt, "max_new_tokens": max_new_tokens},
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise RuntimeError(
                        f"Mini server returned HTTP {response.status}: {error_text}"
                    )
                payload = await response.json()
            request_end = time.perf_counter()

            metrics = payload["metrics"]
            row = {
                "client_request_id": local_request_id,
                "server_request_id": payload["request_id"],
                "concurrency": concurrency,
                "scheduler_policy": server_metadata.get("scheduler", "unknown"),
                "server_max_batch_size": server_metadata.get("max_batch_size", "unknown"),
                "submit_time": submit_time,
                "client_latency_sec": request_end - request_start,
                "queue_wait_sec": float(metrics["queue_wait_sec"]),
                "ttft_sec": float(metrics["ttft_sec"]),
                "tpot_sec": float(metrics["tpot_sec"]),
                "e2e_latency_sec": float(metrics["e2e_latency_sec"]),
                "input_tokens": int(metrics["input_tokens"]),
                "output_tokens": int(metrics["output_tokens"]),
                "tokens_per_second": float(metrics["tokens_per_second"]),
                "peak_memory_mb": float(metrics["peak_memory_mb"]),
            }
            rows.append(row)
            print(
                f"[mini concurrency={concurrency}] request={local_request_id} "
                f"queue={row['queue_wait_sec']:.3f}s ttft={row['ttft_sec']:.3f}s "
                f"e2e={row['e2e_latency_sec']:.3f}s"
            )

    await asyncio.gather(*(client_task(i) for i in range(concurrency)))
    rows.sort(key=lambda item: item["client_request_id"])

    queue_waits = [float(row["queue_wait_sec"]) for row in rows]
    ttfts = [float(row["ttft_sec"]) for row in rows]
    tpots = [float(row["tpot_sec"]) for row in rows]
    e2es = [float(row["e2e_latency_sec"]) for row in rows]
    total_output_tokens = sum(int(row["output_tokens"]) for row in rows)
    total_wall_time = time.perf_counter() - experiment_start

    summary = {
        "concurrency": concurrency,
        "scheduler_policy": server_metadata.get("scheduler", "unknown"),
        "server_max_batch_size": server_metadata.get("max_batch_size", "unknown"),
        "num_requests": num_requests,
        "prompt_words": prompt_words,
        "max_new_tokens": max_new_tokens,
        "avg_queue_wait": sum(queue_waits) / len(queue_waits) if queue_waits else 0.0,
        "avg_ttft": sum(ttfts) / len(ttfts) if ttfts else 0.0,
        "p95_ttft": percentile(ttfts, 95),
        "avg_tpot": sum(tpots) / len(tpots) if tpots else 0.0,
        "avg_e2e_latency": sum(e2es) / len(e2es) if e2es else 0.0,
        "p95_e2e_latency": percentile(e2es, 95),
        "overall_tokens_per_second": (
            total_output_tokens / total_wall_time if total_wall_time > 0 else 0.0
        ),
    }
    return rows, summary


async def main_async(args: argparse.Namespace) -> None:
    global aiohttp
    if aiohttp is None:
        try:
            import aiohttp as aiohttp_module
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "mini_client_benchmark.py requires aiohttp. "
                "Please run `pip install -r requirements.txt`."
            ) from exc
        aiohttp = aiohttp_module

    timeout = aiohttp.ClientTimeout(total=args.request_timeout_sec)
    connector = aiohttp.TCPConnector(limit=0)
    all_rows: list[dict] = []
    summaries: list[dict] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        health_url = args.url.rsplit("/", 1)[0] + "/health"
        try:
            async with session.get(health_url) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Mini server health check returned HTTP {response.status}"
                    )
                server_metadata = await response.json()
        except Exception as exc:
            raise RuntimeError(
                "Failed to query mini server health endpoint before benchmarking. "
                f"Expected a live server near {health_url}. Original error: {exc}"
            ) from exc

        for concurrency in args.concurrency:
            rows, summary = await run_single_concurrency_level(
                session=session,
                url=args.url,
                concurrency=concurrency,
                num_requests=args.num_requests,
                prompt_words=args.prompt_words,
                max_new_tokens=args.max_new_tokens,
                server_metadata=server_metadata,
            )
            all_rows.extend(rows)
            summaries.append(summary)
            print(
                f"[mini summary] scheduler={summary['scheduler_policy']} "
                f"batch={summary['server_max_batch_size']} concurrency={concurrency} "
                f"avg_queue={summary['avg_queue_wait']:.3f}s "
                f"avg_ttft={summary['avg_ttft']:.3f}s p95_ttft={summary['p95_ttft']:.3f}s "
                f"p95_e2e={summary['p95_e2e_latency']:.3f}s "
                f"throughput={summary['overall_tokens_per_second']:.2f} tok/s"
            )

    output_path = ROOT_DIR / args.output
    summary_path = ROOT_DIR / args.summary_output
    if args.append:
        if all_rows:
            validate_append_compatibility(output_path, all_rows[0])
        if summaries:
            validate_append_compatibility(summary_path, summaries[0])
        for row in all_rows:
            append_csv(output_path, row)
        for row in summaries:
            append_csv(summary_path, row)
    else:
        save_csv(output_path, all_rows)
        save_csv(summary_path, summaries)
    print(f"Saved mini server request-level results to {output_path}")
    print(f"Saved mini server summary results to {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the local mini LLM serving engine over HTTP."
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/generate",
        help="Mini server generate endpoint.",
    )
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
        help="Total requests per concurrency level.",
    )
    parser.add_argument(
        "--prompt-words",
        type=int,
        default=64,
        help="Prompt length in words.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum output tokens requested from the mini server.",
    )
    parser.add_argument(
        "--request-timeout-sec",
        type=float,
        default=300.0,
        help="HTTP client timeout.",
    )
    parser.add_argument(
        "--output",
        default="results/mini_server_benchmark.csv",
        help="Relative path for request-level CSV output.",
    )
    parser.add_argument(
        "--summary-output",
        default="results/mini_server_benchmark_summary.csv",
        help="Relative path for summary CSV output.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append rows to existing output CSVs instead of overwriting them.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except Exception as exc:
        raise SystemExit(f"mini_client_benchmark.py failed: {exc}")
