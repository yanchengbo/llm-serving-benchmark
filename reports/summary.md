# Experiment Summary

This report aggregates the benchmark CSV files found in `results/`.

## Key Takeaways
- Output length increases usually raise end-to-end latency because decode cost grows token by token.
- Input length increases usually raise prefill cost and KV-cache-related memory usage.
- Higher concurrency and queueing can improve overall GPU utilization, but often worsen P95 latency.
- Simple scheduling strategies may reduce short-request tail latency, but fairness for long requests still matters.

## Run-Specific Notes
- Output-length ablation: longer decode lengths increased end-to-end latency; the slowest tested point was `max_new_tokens=256` with mean latency `7.465s`.
- Input-length ablation: larger prompts increased prefill cost and peak memory use; the highest measured memory point was `prompt_words=1024` at `1197.9 MB`.
- Concurrency ablation: queueing raised tail latency under closed-loop load; the highest measured P95 was at concurrency `4` with `7.420s`.
- Scheduler simulation: simple policies can lower short-request tail latency; the best P95 response time in this run came from `shortest_prompt_first` at `108.553s`.
