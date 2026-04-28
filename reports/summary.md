# Experiment Summary

This report aggregates the benchmark CSV files found in `results/`.

## Key Takeaways
- Output length increases usually raise end-to-end latency because decode cost grows token by token.
- Input length increases usually raise prefill cost and KV-cache-related memory usage.
- Higher concurrency and queueing can improve overall GPU utilization, but often worsen P95 latency.
- Simple scheduling strategies may reduce short-request tail latency, but fairness for long requests still matters.
- When an OpenAI-compatible backend is available, TTFT and TPOT make streaming behavior visible in a way offline latency alone cannot.
- A teaching-oriented mini serving engine is useful for understanding queue wait, scheduling policy, and approximate TTFT even without vLLM-style continuous batching.

## Run-Specific Notes
- Output-length ablation: longer decode lengths increased end-to-end latency; the slowest tested point was `max_new_tokens=256` with mean latency `7.465s`.
- Input-length ablation: larger prompts increased prefill cost and peak memory use; the highest measured memory point was `prompt_words=1024` at `1197.9 MB`.
- Concurrency ablation: queueing raised tail latency under closed-loop load; the highest measured P95 was at concurrency `4` with `7.420s`.
- Scheduler simulation: simple policies can lower short-request tail latency; the best P95 response time in this run came from `shortest_prompt_first` at `108.553s`.
- Optional vLLM backend: streaming metrics expose TTFT and TPOT directly; the lowest measured P95 TTFT was at concurrency `2` with `0.074s`.
- Mini serving engine: queue plus scheduler behavior is visible through TTFT and end-to-end latency; the best measured P95 TTFT in this run was at concurrency `2` with `0.037s`.
- Live mini-server scheduler comparison: among the recorded runs, `length_bucket` achieved the lowest P95 E2E latency at `1.977s`.
