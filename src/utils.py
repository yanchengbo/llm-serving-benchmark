from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Sequence

import torch


def build_prompt(num_words: int) -> str:
    """Build a deterministic prompt with roughly the requested word count."""
    if num_words <= 0:
        raise ValueError("num_words must be a positive integer.")

    seed_text = (
        "You are analyzing large language model serving performance. "
        "Explain how prefill latency, decode latency, kv cache growth, "
        "gpu memory pressure, request batching, and scheduling trade offs "
        "affect tail latency and throughput in a production inference service. "
        "Provide concise technical observations with practical systems detail."
    )
    words = seed_text.split()
    repeated_words = []
    while len(repeated_words) < num_words:
        repeated_words.extend(words)
    content = " ".join(repeated_words[:num_words])
    return (
        "Please answer the following systems question in a clear and technical way.\n\n"
        f"{content}\n\n"
        "Focus on serving behavior rather than model training."
    )


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return float("nan")
    if not 0 <= p <= 100:
        raise ValueError("Percentile p must be within [0, 100].")

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (len(ordered) - 1) * (p / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def get_gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.cuda.current_device())
    return "cpu"


def get_peak_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_gpu_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def save_csv(path: str | Path, rows: Iterable[dict]) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows provided for CSV output: {path_obj}")

    fieldnames = list(rows[0].keys())
    with path_obj.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: str | Path, row: dict) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    file_exists = path_obj.exists()
    with path_obj.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
