from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".cache" / "matplotlib"))
plt = None
pd = None


def ensure_dirs(results_dir: Path, reports_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (ROOT_DIR / ".cache" / "matplotlib").mkdir(parents=True, exist_ok=True)


def require_plot_deps() -> None:
    global plt, pd
    if plt is not None and pd is not None:
        return
    try:
        import matplotlib.pyplot as plt_module
        import pandas as pd_module
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "analyze_results.py requires matplotlib and pandas. "
            "Please run `pip install -r requirements.txt`."
        ) from exc
    plt = plt_module
    pd = pd_module


def load_mini_server_summary(results_dir: Path):
    require_plot_deps()
    candidate_paths = [
        results_dir / "mini_server_compare_summary.csv",
        results_dir / "mini_server_benchmark_summary.csv",
    ]
    existing_paths = [path for path in candidate_paths if path.exists()]
    if not existing_paths:
        return None

    frames = []
    for path in existing_paths:
        frame = pd.read_csv(path)
        frame["source_file"] = path.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def plot_output_length(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    require_plot_deps()
    path = results_dir / "output_length_ablation.csv"
    if not path.exists():
        notes.append("- `output_length_ablation.csv` not found, so output-length plots were skipped.")
        return

    df = pd.read_csv(path)
    grouped = (
        df.groupby("max_new_tokens", as_index=False)[["latency_sec", "tokens_per_second"]]
        .mean()
        .sort_values("max_new_tokens")
    )

    plt.figure(figsize=(8, 5))
    plt.plot(grouped["max_new_tokens"], grouped["latency_sec"], marker="o")
    plt.title("Output Length vs Latency")
    plt.xlabel("max_new_tokens")
    plt.ylabel("Latency (sec)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "output_length_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(grouped["max_new_tokens"], grouped["tokens_per_second"], marker="o")
    plt.title("Output Length vs Throughput")
    plt.xlabel("max_new_tokens")
    plt.ylabel("Output Tokens / sec")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "output_length_throughput.png", dpi=160)
    plt.close()

    slowest = grouped.loc[grouped["latency_sec"].idxmax()]
    notes.append(
        "- Output-length ablation: longer decode lengths increased end-to-end latency; "
        f"the slowest tested point was `max_new_tokens={int(slowest['max_new_tokens'])}` "
        f"with mean latency `{slowest['latency_sec']:.3f}s`."
    )


def plot_input_length(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    require_plot_deps()
    path = results_dir / "input_length_ablation.csv"
    if not path.exists():
        notes.append("- `input_length_ablation.csv` not found, so input-length plots were skipped.")
        return

    df = pd.read_csv(path)
    grouped = (
        df.groupby("prompt_words", as_index=False)[["latency_sec", "peak_memory_mb"]]
        .mean()
        .sort_values("prompt_words")
    )

    plt.figure(figsize=(8, 5))
    plt.plot(grouped["prompt_words"], grouped["latency_sec"], marker="o")
    plt.title("Input Length vs Latency")
    plt.xlabel("Prompt Words")
    plt.ylabel("Latency (sec)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "input_length_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(grouped["prompt_words"], grouped["peak_memory_mb"], marker="o")
    plt.title("Input Length vs Peak GPU Memory")
    plt.xlabel("Prompt Words")
    plt.ylabel("Peak GPU Memory (MB)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "input_length_memory.png", dpi=160)
    plt.close()

    max_mem = grouped.loc[grouped["peak_memory_mb"].idxmax()]
    notes.append(
        "- Input-length ablation: larger prompts increased prefill cost and peak memory use; "
        f"the highest measured memory point was `prompt_words={int(max_mem['prompt_words'])}` "
        f"at `{max_mem['peak_memory_mb']:.1f} MB`."
    )


def plot_concurrency(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    require_plot_deps()
    path = results_dir / "concurrency_summary.csv"
    if not path.exists():
        notes.append("- `concurrency_summary.csv` not found, so concurrency plots were skipped.")
        return

    df = pd.read_csv(path).sort_values("concurrency")

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["p50_latency"], marker="o", label="P50 latency")
    plt.plot(df["concurrency"], df["p95_latency"], marker="o", label="P95 latency")
    plt.title("Concurrency vs End-to-End Latency")
    plt.xlabel("Concurrency")
    plt.ylabel("Latency (sec)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "concurrency_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["overall_tokens_per_second"], marker="o")
    plt.title("Concurrency vs Overall Throughput")
    plt.xlabel("Concurrency")
    plt.ylabel("Overall Output Tokens / sec")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "concurrency_throughput.png", dpi=160)
    plt.close()

    worst_tail = df.loc[df["p95_latency"].idxmax()]
    notes.append(
        "- Concurrency ablation: queueing raised tail latency under closed-loop load; "
        f"the highest measured P95 was at concurrency `{int(worst_tail['concurrency'])}` "
        f"with `{worst_tail['p95_latency']:.3f}s`."
    )


def plot_scheduler(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    require_plot_deps()
    path = results_dir / "scheduler_summary.csv"
    if not path.exists():
        notes.append("- `scheduler_summary.csv` not found, so scheduler plots were skipped.")
        return

    df = pd.read_csv(path)
    x = range(len(df))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar([i - width / 2 for i in x], df["avg_response_time"], width=width, label="Avg response")
    plt.bar([i + width / 2 for i in x], df["p95_response_time"], width=width, label="P95 response")
    plt.xticks(list(x), df["strategy"])
    plt.title("Scheduler Strategy Comparison")
    plt.xlabel("Strategy")
    plt.ylabel("Response Time (sec)")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "scheduler_comparison.png", dpi=160)
    plt.close()

    best = df.loc[df["p95_response_time"].idxmin()]
    notes.append(
        "- Scheduler simulation: simple policies can lower short-request tail latency; "
        f"the best P95 response time in this run came from `{best['strategy']}` "
        f"at `{best['p95_response_time']:.3f}s`."
    )


def plot_vllm_streaming(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    require_plot_deps()
    path = results_dir / "vllm_summary.csv"
    if not path.exists():
        notes.append("- `vllm_summary.csv` not found, so streaming TTFT plots were skipped.")
        return

    df = pd.read_csv(path).sort_values("concurrency")

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["p50_ttft_sec"], marker="o", label="P50 TTFT")
    plt.plot(df["concurrency"], df["p95_ttft_sec"], marker="o", label="P95 TTFT")
    plt.plot(df["concurrency"], df["p95_e2e_latency_sec"], marker="o", label="P95 E2E")
    plt.title("vLLM Streaming Latency vs Concurrency")
    plt.xlabel("Concurrency")
    plt.ylabel("Latency (sec)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "vllm_streaming_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["overall_tokens_per_second"], marker="o")
    plt.title("vLLM Streaming Throughput vs Concurrency")
    plt.xlabel("Concurrency")
    plt.ylabel("Overall Output Tokens / sec")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "vllm_streaming_throughput.png", dpi=160)
    plt.close()

    best = df.loc[df["p95_ttft_sec"].idxmin()]
    notes.append(
        "- Optional vLLM backend: streaming metrics expose TTFT and TPOT directly; "
        f"the lowest measured P95 TTFT was at concurrency `{int(best['concurrency'])}` "
        f"with `{best['p95_ttft_sec']:.3f}s`."
    )


def plot_mini_server(results_dir: Path, reports_dir: Path, notes: list[str]) -> None:
    df = load_mini_server_summary(results_dir)
    if df is None or df.empty:
        notes.append("- No mini serving engine summary CSV was found, so mini serving engine plots were skipped.")
        return

    if "scheduler_policy" in df.columns and df["scheduler_policy"].nunique() > 1:
        preferred_scheduler = "fifo" if "fifo" in set(df["scheduler_policy"]) else None
        if preferred_scheduler is not None:
            df = df[df["scheduler_policy"] == preferred_scheduler]
    if "server_max_batch_size" in df.columns and df["server_max_batch_size"].nunique() > 1:
        preferred_batch = 4 if 4 in set(df["server_max_batch_size"]) else None
        if preferred_batch is not None:
            df = df[df["server_max_batch_size"] == preferred_batch]

    df = df.sort_values("concurrency")

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["p95_ttft"], marker="o", label="P95 TTFT")
    plt.plot(df["concurrency"], df["p95_e2e_latency"], marker="o", label="P95 E2E")
    plt.title("Mini Serving Engine Latency vs Concurrency")
    plt.xlabel("Concurrency")
    plt.ylabel("Latency (sec)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "mini_server_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["concurrency"], df["overall_tokens_per_second"], marker="o")
    plt.title("Mini Serving Engine Throughput vs Concurrency")
    plt.xlabel("Concurrency")
    plt.ylabel("Overall Output Tokens / sec")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "mini_server_throughput.png", dpi=160)
    plt.close()

    best = df.loc[df["p95_ttft"].idxmin()]
    notes.append(
        "- Mini serving engine: queue plus scheduler behavior is visible through TTFT and end-to-end latency; "
        f"the best measured P95 TTFT in this run was at concurrency `{int(best['concurrency'])}` "
        f"with `{best['p95_ttft']:.3f}s`."
    )


def plot_mini_server_live_comparisons(
    results_dir: Path,
    reports_dir: Path,
    notes: list[str],
) -> None:
    df = load_mini_server_summary(results_dir)
    if df is None or df.empty:
        return
    if "scheduler_policy" not in df.columns:
        return

    scheduler_count = df["scheduler_policy"].nunique()
    if scheduler_count > 1:
        plt.figure(figsize=(9, 5))
        for scheduler_policy, group in df.groupby("scheduler_policy"):
            ordered = group.sort_values("concurrency")
            plt.plot(
                ordered["concurrency"],
                ordered["p95_e2e_latency"],
                marker="o",
                label=str(scheduler_policy),
            )
        plt.title("Mini Serving Scheduler Comparison")
        plt.xlabel("Concurrency")
        plt.ylabel("P95 E2E Latency (sec)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(reports_dir / "mini_server_scheduler_comparison.png", dpi=160)
        plt.close()

        best_row = df.loc[df["p95_e2e_latency"].idxmin()]
        notes.append(
            "- Live mini-server scheduler comparison: among the recorded runs, "
            f"`{best_row['scheduler_policy']}` achieved the lowest P95 E2E latency "
            f"at `{best_row['p95_e2e_latency']:.3f}s`."
        )

    if "server_max_batch_size" not in df.columns:
        return

    batch_count = df["server_max_batch_size"].nunique()
    if batch_count > 1:
        plt.figure(figsize=(9, 5))
        for batch_size, group in df.groupby("server_max_batch_size"):
            ordered = group.sort_values("concurrency")
            plt.plot(
                ordered["concurrency"],
                ordered["overall_tokens_per_second"],
                marker="o",
                label=f"batch={batch_size}",
            )
        plt.title("Mini Serving Batch Size Comparison")
        plt.xlabel("Concurrency")
        plt.ylabel("Overall Output Tokens / sec")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(reports_dir / "mini_server_batch_size_comparison.png", dpi=160)
        plt.close()

        best_row = df.loc[df["overall_tokens_per_second"].idxmax()]
        notes.append(
            "- Live mini-server batch-size comparison: among the recorded runs, "
            f"`batch_size={best_row['server_max_batch_size']}` produced the highest "
            f"observed throughput at `{best_row['overall_tokens_per_second']:.2f} tok/s`."
        )


def write_summary(reports_dir: Path, notes: list[str]) -> None:
    summary_lines = [
        "# Experiment Summary",
        "",
        "This report aggregates the benchmark CSV files found in `results/`.",
        "",
        "## Key Takeaways",
        "- Output length increases usually raise end-to-end latency because decode cost grows token by token.",
        "- Input length increases usually raise prefill cost and KV-cache-related memory usage.",
        "- Higher concurrency and queueing can improve overall GPU utilization, but often worsen P95 latency.",
        "- Simple scheduling strategies may reduce short-request tail latency, but fairness for long requests still matters.",
        "- When an OpenAI-compatible backend is available, TTFT and TPOT make streaming behavior visible in a way offline latency alone cannot.",
        "- A teaching-oriented mini serving engine is useful for understanding queue wait, scheduling policy, and approximate TTFT even without vLLM-style continuous batching.",
        "",
        "## Run-Specific Notes",
    ]
    summary_lines.extend(notes if notes else ["- No benchmark CSV files were found."])
    summary_lines.append("")
    (reports_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate plots and a markdown summary from benchmark CSV results."
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Relative directory containing benchmark CSV files.",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Relative directory where plots and summary.md will be saved.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    results_dir = ROOT_DIR / args.results_dir
    reports_dir = ROOT_DIR / args.reports_dir
    ensure_dirs(results_dir, reports_dir)

    notes: list[str] = []
    plot_output_length(results_dir, reports_dir, notes)
    plot_input_length(results_dir, reports_dir, notes)
    plot_concurrency(results_dir, reports_dir, notes)
    plot_scheduler(results_dir, reports_dir, notes)
    plot_vllm_streaming(results_dir, reports_dir, notes)
    plot_mini_server(results_dir, reports_dir, notes)
    plot_mini_server_live_comparisons(results_dir, reports_dir, notes)
    write_summary(reports_dir, notes)
    print(f"Saved plots and summary to {reports_dir}")


if __name__ == "__main__":
    try:
        main(parse_args())
    except Exception as exc:
        raise SystemExit(f"analyze_results.py failed: {exc}")
