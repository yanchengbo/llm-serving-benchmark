# LLM Serving Benchmark and Scheduling Playground

This project is a compact single-GPU benchmark playground for AI Infra and LLM Serving work. It focuses on the systems-side behavior of autoregressive inference: prefill cost, decode cost, KV cache growth, GPU memory pressure, concurrency, queueing, and simple scheduling trade-offs.

The goal is not to build a production-grade serving engine. The goal is to create a hands-on benchmark system that helps us reason about latency, throughput, long-context cost, and request scheduling on a practical developer machine.

## Why This Project Matters

LLM serving is fundamentally a systems problem. Even for a small model on one GPU, the user-visible experience depends on:

- Latency: how long a single request takes.
- Throughput: how many output tokens the system can produce per second.
- KV cache memory: how prompt length and decode length consume GPU memory over time.
- Prefill vs decode: prompt ingestion is different from token-by-token generation.
- Concurrency and queueing: multiple requests can increase utilization but also hurt tail latency.
- Scheduling: short and long requests compete for the same GPU worker.

This repository turns those ideas into runnable experiments and plots.

## Experiment Environment

- GPU: NVIDIA RTX 2080 Ti, around 11 GB VRAM
- OS: Linux
- Python: 3.10
- Frameworks: PyTorch + Hugging Face Transformers
- Default model: `Qwen/Qwen2.5-0.5B-Instruct`

The default configuration is intentionally conservative so it can run on an 11 GB GPU without relying on vLLM.

## Project Structure

```text
llm-serving-benchmark/
├── README.md
├── requirements.txt
├── src/
│   ├── model_runner.py
│   ├── benchmark_offline.py
│   ├── benchmark_concurrency.py
│   ├── scheduler_sim.py
│   ├── analyze_results.py
│   └── utils.py
├── scripts/
│   ├── run_output_len_ablation.sh
│   ├── run_input_len_ablation.sh
│   ├── run_concurrency_ablation.sh
│   └── run_scheduler_sim.sh
├── results/
└── reports/
```

## Installation

Assuming your `conda` environment is already created:

```bash
conda activate llmbench
pip install -r requirements.txt
```

If this is the first time you are using the model, Transformers will download it from Hugging Face.

## Metrics and Serving Concepts

### Core Metrics

- `latency_sec`: model execution time for a single request.
- `tokens_per_second`: output tokens divided by generation latency.
- `P50 / P95 / P99`: median and tail latency percentiles. Tail metrics matter for user experience and SLOs.
- `peak_memory_mb`: peak allocated GPU memory during a request.

### Serving Concepts

- `prefill`: processing the input prompt. Longer prompts usually make prefill slower.
- `decode`: generating output tokens one by one. Longer outputs usually make total latency higher.
- `KV Cache`: cached attention keys and values for previous tokens. This improves autoregressive generation efficiency, but it consumes GPU memory and grows with context length.

## Experiments

### 1. Output Length Ablation

Fixed prompt length, vary `max_new_tokens`.

Purpose:

- show how decode length affects latency
- show how throughput changes as generation gets longer

Run:

```bash
bash scripts/run_output_len_ablation.sh
```

Or directly:

```bash
python src/benchmark_offline.py --mode output_len --repeats 3 --output results/output_length_ablation.csv
```

### 2. Input Length Ablation

Fixed output length, vary prompt length.

Purpose:

- approximate prefill scaling with input length
- observe how peak GPU memory grows with longer context

Run:

```bash
bash scripts/run_input_len_ablation.sh
```

Or directly:

```bash
python src/benchmark_offline.py --mode input_len --repeats 3 --output results/input_length_ablation.csv
```

### 3. Concurrency Ablation

This repository uses a queue-based single-worker serving simulation instead of unsafe true GPU multithreading. Multiple clients submit requests concurrently, but one GPU worker processes them one by one.

Why this is still useful:

- it captures queue wait time
- it shows how P95 latency grows under contention
- it reflects an important serving reality: when the worker is saturated, queueing dominates user-perceived latency

Run:

```bash
bash scripts/run_concurrency_ablation.sh
```

Or directly:

```bash
python src/benchmark_concurrency.py \
  --concurrency 1 2 4 \
  --num-requests 16 \
  --prompt-words 64 \
  --max-new-tokens 64
```

Generated outputs:

- `results/concurrency_requests.csv`
- `results/concurrency_summary.csv`

### 4. Scheduler Simulation

This is a simplified scheduler playground for mixed short and long requests. It does not require every strategy to run the model directly. Instead, it uses a lightweight service-time model calibrated from benchmark CSVs when available.

Supported policies:

- `fifo`
- `shortest_prompt_first`
- `length_bucket`

Purpose:

- compare wait time and response time under mixed load
- demonstrate the trade-off between short-request tail latency and fairness to long requests

Run:

```bash
bash scripts/run_scheduler_sim.sh
```

Or directly:

```bash
python src/scheduler_sim.py --num-requests 64
```

Generated outputs:

- `results/scheduler_summary.csv`
- `results/scheduler_requests.csv`

## Result Analysis

After running the experiments, generate plots and a markdown summary:

```bash
python src/analyze_results.py
```

This writes figures into `reports/`:

- `output_length_latency.png`
- `output_length_throughput.png`
- `input_length_latency.png`
- `input_length_memory.png`
- `concurrency_latency.png`
- `concurrency_throughput.png`
- `scheduler_comparison.png`
- `summary.md`

## Result Interpretation Template

You can use the following structure when writing up results:

1. Output length ablation
   Longer decode lengths increased end-to-end latency because decode runs token by token.
2. Input length ablation
   Longer prompts increased prefill cost and usually raised peak GPU memory due to larger activations and KV cache usage.
3. Concurrency ablation
   Higher offered load improved overall GPU utilization or sustained throughput, but queueing increased P95 latency.
4. Scheduler simulation
   Short-request-aware policies reduced tail latency for short jobs, but may hurt fairness for long jobs compared with FIFO.

## Example Workflow

```bash
bash scripts/run_output_len_ablation.sh
bash scripts/run_input_len_ablation.sh
bash scripts/run_concurrency_ablation.sh
bash scripts/run_scheduler_sim.sh
python src/analyze_results.py
```

## Notes on Implementation

- `src/model_runner.py`
  wraps a Hugging Face causal LM and records latency, token counts, and peak GPU memory
- `src/benchmark_offline.py`
  runs the offline ablation sweeps for input length and output length
- `src/benchmark_concurrency.py`
  simulates a serving queue with concurrent request submission and a single GPU worker
- `src/scheduler_sim.py`
  compares simple dispatch policies using a service-time approximation
- `src/analyze_results.py`
  turns CSV outputs into figures and a short report

## Limitations

- This is a single-card small-model benchmark, not a production serving cluster.
- The Transformers backend here does not provide continuous batching like vLLM.
- The scheduler simulation is not a real inference-engine scheduler.
- Peak allocated memory from PyTorch is useful, but it is still an approximation of full runtime memory behavior.

## Future Work

- Integrate a vLLM OpenAI-compatible server as an optional backend.
- Compare Transformers baseline against vLLM on the same GPU.
- Add prefix caching or context caching benchmarks.
- Investigate speculative decoding.
- Extend to multi-GPU tensor parallel or pipeline parallel experiments.

## Resume-Friendly Project Description

You can describe this project on a resume like this:

> Built a single-GPU LLM serving benchmark and scheduling playground using PyTorch and Hugging Face Transformers on an RTX 2080 Ti; measured latency, throughput, GPU memory, prompt-length scaling, decode-length scaling, queueing effects, and simple scheduling strategies to analyze prefill/decode trade-offs and tail-latency behavior in autoregressive inference.

## Recommended Command Set

If you want the smallest useful run first:

```bash
python src/benchmark_offline.py --mode output_len --repeats 1
python src/benchmark_offline.py --mode input_len --repeats 1
python src/benchmark_concurrency.py --concurrency 1 2 --num-requests 8
python src/scheduler_sim.py --num-requests 32
python src/analyze_results.py
```
