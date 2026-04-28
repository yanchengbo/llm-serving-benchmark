from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from utils import build_prompt, percentile, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]
aiohttp = None


def load_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "vllm_client_benchmark.py requires transformers for token counting. "
            "Please run `pip install -r requirements.txt`."
        ) from exc

    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer for '{model_name}'. Original error: {exc}"
        ) from exc


async def stream_completion(
    session: aiohttp.ClientSession,
    url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    experiment_start: float,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    submit_time = time.perf_counter() - experiment_start
    first_token_time: float | None = None
    pieces: list[str] = []

    async with session.post(url, json=payload) as response:
        if response.status != 200:
            error_text = await response.text()
            raise RuntimeError(
                f"vLLM server returned HTTP {response.status} for {url}: {error_text}"
            )

        async for raw_line in response.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data: "):
                continue

            data = line[6:].strip()
            if data == "[DONE]":
                break

            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue

            choices = payload.get("choices", [])
            if not choices:
                continue

            text_delta = choices[0].get("text", "")
            if text_delta:
                if first_token_time is None:
                    first_token_time = time.perf_counter() - experiment_start
                pieces.append(text_delta)

    end_time = time.perf_counter() - experiment_start
    if first_token_time is None:
        first_token_time = end_time

    generated_text = "".join(pieces)
    return {
        "submit_time": submit_time,
        "first_token_time": first_token_time,
        "end_time": end_time,
        "generated_text": generated_text,
    }


async def run_single_concurrency_level(
    session: aiohttp.ClientSession,
    tokenizer: Any,
    base_url: str,
    model_name: str,
    concurrency: int,
    num_requests: int,
    prompt_words: int,
    max_tokens: int,
) -> tuple[list[dict], dict]:
    prompt = build_prompt(prompt_words)
    url = base_url.rstrip("/") + "/completions"
    input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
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
            request_id = await allocate_request_id()
            if request_id is None:
                return

            result = await stream_completion(
                session=session,
                url=url,
                model_name=model_name,
                prompt=prompt,
                max_tokens=max_tokens,
                experiment_start=experiment_start,
            )

            output_tokens = len(
                tokenizer.encode(result["generated_text"], add_special_tokens=False)
            )
            ttft_sec = result["first_token_time"] - result["submit_time"]
            e2e_latency_sec = result["end_time"] - result["submit_time"]
            decode_span_sec = max(result["end_time"] - result["first_token_time"], 0.0)
            tpot_sec = decode_span_sec / output_tokens if output_tokens > 0 else 0.0

            row = {
                "request_id": request_id,
                "concurrency": concurrency,
                "submit_time": result["submit_time"],
                "first_token_time": result["first_token_time"],
                "end_time": result["end_time"],
                "ttft_sec": ttft_sec,
                "e2e_latency_sec": e2e_latency_sec,
                "tpot_sec": tpot_sec,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "end_to_end_tokens_per_second": (
                    output_tokens / e2e_latency_sec if e2e_latency_sec > 0 else 0.0
                ),
                "decode_tokens_per_second": (
                    output_tokens / decode_span_sec if decode_span_sec > 0 else 0.0
                ),
            }
            rows.append(row)
            print(
                f"[vllm concurrency={concurrency}] request={request_id} "
                f"ttft={row['ttft_sec']:.3f}s e2e={row['e2e_latency_sec']:.3f}s "
                f"tpot={row['tpot_sec']:.4f}s output_tokens={output_tokens}"
            )

    await asyncio.gather(*(client_task(i) for i in range(concurrency)))
    rows.sort(key=lambda item: item["request_id"])

    ttfts = [float(row["ttft_sec"]) for row in rows]
    e2es = [float(row["e2e_latency_sec"]) for row in rows]
    tpots = [float(row["tpot_sec"]) for row in rows]
    total_output_tokens = sum(int(row["output_tokens"]) for row in rows)
    total_wall_time = max((float(row["end_time"]) for row in rows), default=0.0)

    summary = {
        "concurrency": concurrency,
        "num_requests": num_requests,
        "prompt_words": prompt_words,
        "max_tokens": max_tokens,
        "avg_ttft_sec": sum(ttfts) / len(ttfts) if ttfts else 0.0,
        "p50_ttft_sec": percentile(ttfts, 50),
        "p95_ttft_sec": percentile(ttfts, 95),
        "avg_e2e_latency_sec": sum(e2es) / len(e2es) if e2es else 0.0,
        "p50_e2e_latency_sec": percentile(e2es, 50),
        "p95_e2e_latency_sec": percentile(e2es, 95),
        "avg_tpot_sec": sum(tpots) / len(tpots) if tpots else 0.0,
        "total_wall_time": total_wall_time,
        "total_output_tokens": total_output_tokens,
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
                "vllm_client_benchmark.py requires aiohttp. "
                "Please run `pip install -r requirements.txt`."
            ) from exc
        aiohttp = aiohttp_module

    tokenizer = load_tokenizer(args.model)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout_sec)
    connector = aiohttp.TCPConnector(limit=0)
    all_rows: list[dict] = []
    summaries: list[dict] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for concurrency in args.concurrency:
            if concurrency <= 0:
                raise ValueError("All concurrency values must be positive integers.")
            rows, summary = await run_single_concurrency_level(
                session=session,
                tokenizer=tokenizer,
                base_url=args.base_url,
                model_name=args.model,
                concurrency=concurrency,
                num_requests=args.num_requests,
                prompt_words=args.prompt_words,
                max_tokens=args.max_tokens,
            )
            all_rows.extend(rows)
            summaries.append(summary)
            print(
                f"[vllm summary] concurrency={concurrency} "
                f"avg_ttft={summary['avg_ttft_sec']:.3f}s "
                f"p95_ttft={summary['p95_ttft_sec']:.3f}s "
                f"p95_e2e={summary['p95_e2e_latency_sec']:.3f}s "
                f"throughput={summary['overall_tokens_per_second']:.2f} tok/s"
            )

    save_csv(ROOT_DIR / args.output, all_rows)
    save_csv(ROOT_DIR / args.summary_output, summaries)
    print(f"Saved vLLM request-level results to {ROOT_DIR / args.output}")
    print(f"Saved vLLM summary results to {ROOT_DIR / args.summary_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark a vLLM OpenAI-compatible server with streaming requests to "
            "measure TTFT, TPOT, and end-to-end latency."
        )
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="Base URL of the OpenAI-compatible server, without the /completions suffix.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model name exposed by the server and used for local token counting.",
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
        help="Total number of requests per concurrency level.",
    )
    parser.add_argument(
        "--prompt-words",
        type=int,
        default=64,
        help="Prompt length in words for each request.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Maximum output tokens requested from the server.",
    )
    parser.add_argument(
        "--request-timeout-sec",
        type=float,
        default=300.0,
        help="Per-request timeout for the HTTP client.",
    )
    parser.add_argument(
        "--output",
        default="results/vllm_requests.csv",
        help="Relative path for request-level CSV output.",
    )
    parser.add_argument(
        "--summary-output",
        default="results/vllm_summary.csv",
        help="Relative path for summary CSV output.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except Exception as exc:
        raise SystemExit(f"vllm_client_benchmark.py failed: {exc}")
