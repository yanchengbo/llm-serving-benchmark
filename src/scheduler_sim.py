from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from utils import percentile, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]
np = None
pd = None


@dataclass
class Request:
    request_id: int
    arrival_time: float
    prompt_words: int
    max_new_tokens: int
    estimated_service_time: float


def fit_service_time_model(benchmark_csvs: list[Path]) -> tuple[float, float, float]:
    global np, pd
    if np is None or pd is None:
        try:
            import numpy as np_module
            import pandas as pd_module
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "scheduler_sim.py requires numpy and pandas. "
                "Please run `pip install -r requirements.txt`."
            ) from exc
        np = np_module
        pd = pd_module

    frames = []
    for path in benchmark_csvs:
        if path.exists():
            frames.append(pd.read_csv(path))

    if not frames:
        return 0.02, 0.0008, 0.012

    df = pd.concat(frames, ignore_index=True)
    required_columns = {"input_tokens", "output_tokens", "latency_sec"}
    if not required_columns.issubset(df.columns):
        return 0.02, 0.0008, 0.012

    features = np.column_stack(
        [
            np.ones(len(df)),
            df["input_tokens"].to_numpy(dtype=float),
            df["output_tokens"].to_numpy(dtype=float),
        ]
    )
    target = df["latency_sec"].to_numpy(dtype=float)
    coeffs, *_ = np.linalg.lstsq(features, target, rcond=None)
    intercept, prefill_coef, decode_coef = [max(float(value), 0.0) for value in coeffs]
    return intercept, prefill_coef, decode_coef


def estimate_service_time(
    prompt_words: int,
    max_new_tokens: int,
    intercept: float,
    prefill_coef: float,
    decode_coef: float,
) -> float:
    estimated_input_tokens = prompt_words * 1.35
    service_time = (
        intercept
        + prefill_coef * estimated_input_tokens
        + decode_coef * max_new_tokens
    )
    return max(service_time, 0.01)


def generate_requests(
    num_requests: int,
    seed: int,
    intercept: float,
    prefill_coef: float,
    decode_coef: float,
) -> list[Request]:
    global np
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(scale=0.35, size=num_requests))
    requests: list[Request] = []
    for request_id in range(num_requests):
        if rng.random() < 0.7:
            prompt_words = int(rng.choice([32, 64, 128, 192]))
            max_new_tokens = int(rng.choice([32, 48, 64]))
        else:
            prompt_words = int(rng.choice([512, 768, 1024]))
            max_new_tokens = int(rng.choice([64, 96, 128]))

        requests.append(
            Request(
                request_id=request_id,
                arrival_time=float(arrivals[request_id]),
                prompt_words=prompt_words,
                max_new_tokens=max_new_tokens,
                estimated_service_time=estimate_service_time(
                    prompt_words,
                    max_new_tokens,
                    intercept,
                    prefill_coef,
                    decode_coef,
                ),
            )
        )
    return requests


def pick_next_request(
    pending: list[Request],
    current_time: float,
    strategy: str,
    last_bucket: str | None,
    bucket_threshold: int,
) -> Request:
    available = [req for req in pending if req.arrival_time <= current_time]
    if not available:
        next_arrival = min(req.arrival_time for req in pending)
        available = [req for req in pending if req.arrival_time == next_arrival]

    if strategy == "fifo":
        return min(available, key=lambda req: (req.arrival_time, req.request_id))

    if strategy == "shortest_prompt_first":
        return min(
            available,
            key=lambda req: (req.prompt_words, req.arrival_time, req.request_id),
        )

    short_queue = [
        req for req in available if req.prompt_words <= bucket_threshold
    ]
    long_queue = [
        req for req in available if req.prompt_words > bucket_threshold
    ]

    if short_queue and (last_bucket != "short" or not long_queue):
        return min(short_queue, key=lambda req: (req.arrival_time, req.request_id))
    if long_queue:
        return min(long_queue, key=lambda req: (req.arrival_time, req.request_id))
    return min(short_queue, key=lambda req: (req.arrival_time, req.request_id))


def simulate_strategy(
    requests: list[Request],
    strategy: str,
    bucket_threshold: int,
) -> tuple[list[dict], dict]:
    global np
    pending = list(requests)
    current_time = 0.0
    last_bucket: str | None = None
    rows: list[dict] = []

    while pending:
        next_request = pick_next_request(
            pending=pending,
            current_time=current_time,
            strategy=strategy,
            last_bucket=last_bucket,
            bucket_threshold=bucket_threshold,
        )
        if current_time < next_request.arrival_time:
            current_time = next_request.arrival_time

        start_time = current_time
        end_time = start_time + next_request.estimated_service_time
        wait_time = start_time - next_request.arrival_time
        response_time = end_time - next_request.arrival_time
        bucket = "short" if next_request.prompt_words <= bucket_threshold else "long"

        rows.append(
            {
                "strategy": strategy,
                "request_id": next_request.request_id,
                "arrival_time": next_request.arrival_time,
                "prompt_words": next_request.prompt_words,
                "max_new_tokens": next_request.max_new_tokens,
                "estimated_service_time": next_request.estimated_service_time,
                "start_time": start_time,
                "end_time": end_time,
                "wait_time": wait_time,
                "response_time": response_time,
                "bucket": bucket,
            }
        )

        current_time = end_time
        last_bucket = bucket if strategy == "length_bucket" else None
        pending.remove(next_request)

    wait_times = [row["wait_time"] for row in rows]
    response_times = [row["response_time"] for row in rows]
    summary = {
        "strategy": strategy,
        "avg_wait_time": float(np.mean(wait_times)) if wait_times else 0.0,
        "p95_wait_time": percentile(wait_times, 95),
        "avg_response_time": float(np.mean(response_times)) if response_times else 0.0,
        "p95_response_time": percentile(response_times, 95),
        "makespan": max(row["end_time"] for row in rows) if rows else 0.0,
    }
    return rows, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate serving schedulers for mixed short and long LLM requests."
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=64,
        help="Number of synthetic requests to simulate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic request generation.",
    )
    parser.add_argument(
        "--bucket-threshold",
        type=int,
        default=256,
        help="Prompt length threshold used by the length_bucket strategy.",
    )
    parser.add_argument(
        "--benchmark-csvs",
        nargs="*",
        default=[
            "results/output_length_ablation.csv",
            "results/input_length_ablation.csv",
        ],
        help="Optional benchmark CSVs used to fit a simple prefill/decode service-time model.",
    )
    parser.add_argument(
        "--output",
        default="results/scheduler_summary.csv",
        help="Relative path for scheduler summary CSV output.",
    )
    parser.add_argument(
        "--detail-output",
        default="results/scheduler_requests.csv",
        help="Relative path for per-request scheduler traces.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    global np, pd
    if np is None or pd is None:
        try:
            import numpy as np_module
            import pandas as pd_module
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "scheduler_sim.py requires numpy and pandas. "
                "Please run `pip install -r requirements.txt`."
            ) from exc
        np = np_module
        pd = pd_module

    benchmark_csvs = [ROOT_DIR / path for path in args.benchmark_csvs]
    intercept, prefill_coef, decode_coef = fit_service_time_model(benchmark_csvs)
    requests = generate_requests(
        num_requests=args.num_requests,
        seed=args.seed,
        intercept=intercept,
        prefill_coef=prefill_coef,
        decode_coef=decode_coef,
    )

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for strategy in ["fifo", "shortest_prompt_first", "length_bucket"]:
        rows, summary = simulate_strategy(
            requests=requests,
            strategy=strategy,
            bucket_threshold=args.bucket_threshold,
        )
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"[{strategy}] avg_wait={summary['avg_wait_time']:.3f}s "
            f"p95_wait={summary['p95_wait_time']:.3f}s "
            f"avg_response={summary['avg_response_time']:.3f}s"
        )

    save_csv(ROOT_DIR / args.output, summaries)
    save_csv(ROOT_DIR / args.detail_output, all_rows)
    print(f"Saved scheduler summary to {ROOT_DIR / args.output}")
    print(f"Saved scheduler detail to {ROOT_DIR / args.detail_output}")


if __name__ == "__main__":
    try:
        main(parse_args())
    except Exception as exc:
        raise SystemExit(f"scheduler_sim.py failed: {exc}")
