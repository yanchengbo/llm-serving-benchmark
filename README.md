# LLM Serving Benchmark and Scheduling Playground

This project is a compact single-GPU benchmark playground for AI Infra and LLM Serving work. It focuses on the systems-side behavior of autoregressive inference: prefill cost, decode cost, KV cache growth, GPU memory pressure, concurrency, queueing, and simple scheduling trade-offs.

The goal is not to build a production-grade serving engine from scratch. The goal is to create a hands-on benchmark system that helps us reason about latency, throughput, long-context cost, streaming behavior, and request scheduling on a practical developer machine. The repository now includes both a stable Transformers baseline and an optional vLLM/OpenAI-compatible client benchmark for more production-style serving measurements.

## Why This Project Matters

LLM serving is fundamentally a systems problem. Even for a small model on one GPU, the user-visible experience depends on:

- Latency: how long a single request takes.
- Throughput: how many output tokens the system can produce per second.
- TTFT and TPOT: how quickly the first token arrives and how fast subsequent tokens stream out.
- KV cache memory: how prompt length and decode length consume GPU memory over time.
- Prefill vs decode: prompt ingestion is different from token-by-token generation.
- Concurrency and queueing: multiple requests can increase utilization but also hurt tail latency.
- Scheduling: short and long requests compete for the same GPU worker or serving backend.

This repository turns those ideas into runnable experiments and plots.

## Experiment Environment

- GPU: NVIDIA RTX 2080 Ti, around 11 GB VRAM
- OS: Linux
- Python: 3.10
- Frameworks: PyTorch + Hugging Face Transformers
- Optional serving backend: vLLM OpenAI-compatible server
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
│   ├── request_scheduler.py
│   ├── mini_server.py
│   ├── mini_client_benchmark.py
│   ├── vllm_client_benchmark.py
│   ├── scheduler_sim.py
│   ├── analyze_results.py
│   └── utils.py
├── scripts/
│   ├── run_output_len_ablation.sh
│   ├── run_input_len_ablation.sh
│   ├── run_concurrency_ablation.sh
│   ├── run_mini_server.sh
│   ├── run_mini_client_benchmark.sh
│   ├── run_vllm_benchmark.sh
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
- `TTFT`: time to first token. This captures prompt processing, scheduling delay, and the first decode step.
- `TPOT`: time per output token after the first token arrives. This is a useful proxy for decode efficiency and streaming smoothness.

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

### 4. Mini LLM Serving Engine

The repository now includes a small HTTP serving module built on top of the same Transformers model runner. This mini engine is meant to make the serving path explicit:

- model weights are loaded once at server startup and kept resident on the GPU
- client requests enter a queue
- a scheduler decides the next micro-batch to drain
- a background worker processes requests and returns generation metrics
- each request records queue wait, approximate TTFT, TPOT, and end-to-end latency

Supported scheduler policies:

- `fifo`
- `shortest_prompt_first`
- `length_bucket`

This module is intentionally simpler than vLLM. It does not implement true token-level continuous batching, paged KV cache management, or prefix caching reuse. Its value is that it makes queueing, scheduling, and serving lifecycle behavior concrete in a small codebase.

Start the mini server:

```bash
bash scripts/run_mini_server.sh
```

Or directly:

```bash
python src/mini_server.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --scheduler fifo \
  --max-batch-size 4 \
  --port 8000
```

Then, in a second terminal, run the client benchmark:

```bash
bash scripts/run_mini_client_benchmark.sh
```

Or directly:

```bash
python src/mini_client_benchmark.py \
  --url http://127.0.0.1:8000/generate \
  --concurrency 1 2 4 \
  --num-requests 16 \
  --prompt-words 64 \
  --max-new-tokens 64
```

Generated outputs:

- `results/mini_server_benchmark.csv`
- `results/mini_server_benchmark_summary.csv`

Implementation note:

- TTFT is approximate in this mini engine. The current implementation measures a first `generate(max_new_tokens=1)` call and then continues generation in a second call. This is a useful teaching approximation, but it does not preserve KV cache between calls the way a production inference engine would.

Live comparison workflow:

The mini client benchmark now records server metadata such as scheduler policy and batch size. If you append multiple runs into the same summary CSV, `analyze_results.py` can generate comparison plots automatically.

Example scheduler comparison:

```bash
SCHEDULER_POLICY=fifo bash scripts/run_mini_server.sh
APPEND_RESULTS=--append bash scripts/run_mini_client_benchmark.sh
```

When `APPEND_RESULTS=--append` is set and you do not override output paths manually, the benchmark script now writes to:

- `results/mini_server_compare.csv`
- `results/mini_server_compare_summary.csv`

This keeps comparison runs separate from older one-off benchmark files.

Then restart the server and repeat:

```bash
SCHEDULER_POLICY=shortest_prompt_first bash scripts/run_mini_server.sh
APPEND_RESULTS=--append bash scripts/run_mini_client_benchmark.sh

SCHEDULER_POLICY=length_bucket bash scripts/run_mini_server.sh
APPEND_RESULTS=--append bash scripts/run_mini_client_benchmark.sh
```

Example batch-size comparison:

```bash
MAX_BATCH_SIZE=1 bash scripts/run_mini_server.sh
APPEND_RESULTS=--append bash scripts/run_mini_client_benchmark.sh
```

Then repeat with `MAX_BATCH_SIZE=2` and `MAX_BATCH_SIZE=4`.

### 5. Optional vLLM Streaming Benchmark

To move beyond a pure single-process Transformers baseline, the repository includes an optional benchmark client for a vLLM OpenAI-compatible server. This benchmark uses `aiohttp` streaming requests and records:

- `TTFT`
- `TPOT`
- end-to-end latency
- overall output tokens per second

This is useful because TTFT and streaming cadence are often more representative of real online serving quality than offline completion latency alone.

Before running the client benchmark, start a vLLM server. The current vLLM docs show the OpenAI-compatible server being launched with `vllm serve ...` and accessed through the `/v1` API surface.

Example server command:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 \
  --generation-config vllm
```

Run the benchmark client:

```bash
bash scripts/run_vllm_benchmark.sh
```

Or directly:

```bash
python src/vllm_client_benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --concurrency 1 2 4 \
  --num-requests 16 \
  --prompt-words 64 \
  --max-tokens 64
```

Generated outputs:

- `results/vllm_requests.csv`
- `results/vllm_summary.csv`

If vLLM is unstable or unsupported on the target GPU, this benchmark can be skipped. The Transformers backend remains the stable baseline.

### 6. Scheduler Simulation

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
- `mini_server_latency.png` when `results/mini_server_benchmark_summary.csv` exists
- `mini_server_throughput.png` when `results/mini_server_benchmark_summary.csv` exists
- `mini_server_scheduler_comparison.png` when the mini summary contains multiple scheduler policies
- `mini_server_batch_size_comparison.png` when the mini summary contains multiple batch sizes
- `vllm_streaming_latency.png` when `results/vllm_summary.csv` exists
- `vllm_streaming_throughput.png` when `results/vllm_summary.csv` exists
- `scheduler_comparison.png`
- `summary.md`

## Key Findings From the Current RTX 2080 Ti Run

Based on the current benchmark results committed in `results/` and summarized in `reports/summary.md`:

1. Output length scaling
   Increasing `max_new_tokens` from `16` to `256` raised mean latency from about `0.64s` to `7.46s`, while steady-state throughput stayed near `34 tok/s`. This matches the expected decode-dominated scaling pattern.
2. Input length scaling
   Increasing `prompt_words` up to `1024` raised peak GPU memory to about `1197.9 MB`. Latency changed less dramatically than output-length scaling, which is reasonable for a small 0.5B model where decode remains a large fraction of total time.
3. Queueing and concurrency
   Increasing closed-loop concurrency from `1` to `4` kept throughput almost flat, from about `33.8` to `34.6 tok/s`, but pushed P95 end-to-end latency up from about `2.00s` to `7.42s`. This demonstrates that, on a saturated single worker, queueing drives tail latency more than service-rate improvements.
4. Mini serving engine
   In the current live mini-server run, average queue wait increased from about `0.011s` at concurrency `1` to about `6.06s` at concurrency `4`, while P95 end-to-end latency increased from about `2.87s` to about `10.75s`. This makes the serving path visible in a way the offline scripts cannot.
5. Optional vLLM serving backend
   In the current vLLM run, throughput increased from about `52.3 tok/s` at concurrency `1` to about `208.4 tok/s` at concurrency `4`, while P95 TTFT was about `0.074s` at concurrency `2`. This highlights the difference between a teaching engine and a production-style serving backend.
6. Scheduler simulation
   `shortest_prompt_first` reduced P95 response time from about `113.47s` under FIFO to about `108.55s`, illustrating how short-job-aware scheduling can improve tail behavior at the cost of fairness concerns for longer requests.

As you run the new mini serving engine module, you should expect it to sit between the pure offline baseline and the optional vLLM backend:

- richer than offline scripts because it includes a live queue, scheduler, worker, and HTTP API
- simpler than vLLM because TTFT is approximate and batching is request-level micro-batching rather than token-level continuous batching
- valuable for interviews because it demonstrates that you understand the end-to-end serving path, not just one-shot `generate()` calls

## Result Interpretation Template

You can use the following structure when writing up results:

1. Output length ablation
   Longer decode lengths increased end-to-end latency because decode runs token by token.
2. Input length ablation
   Longer prompts increased prefill cost and usually raised peak GPU memory due to larger activations and KV cache usage.
3. Concurrency ablation
   Higher offered load improved overall GPU utilization or sustained throughput, but queueing increased P95 latency.
4. Mini serving engine
   A queue plus scheduler plus worker makes request lifecycle visible. Compare FIFO and length-aware policies using queue wait, TTFT, TPOT, and P95 end-to-end latency.
5. Optional vLLM streaming benchmark
   TTFT highlights prefill plus scheduling delay, while TPOT highlights streaming decode efficiency. Comparing Transformers baseline and vLLM server behavior helps separate single-process generation cost from serving-engine effects.
6. Scheduler simulation
   Short-request-aware policies reduced tail latency for short jobs, but may hurt fairness for long jobs compared with FIFO.

## Example Workflow

```bash
bash scripts/run_output_len_ablation.sh
bash scripts/run_input_len_ablation.sh
bash scripts/run_concurrency_ablation.sh
bash scripts/run_mini_server.sh
bash scripts/run_mini_client_benchmark.sh
bash scripts/run_vllm_benchmark.sh
bash scripts/run_scheduler_sim.sh
python src/analyze_results.py
```

## Suggested GitHub Demo Flow

For a public-facing repository demo, the strongest sequence is:

1. Run the offline baselines to show prefill and decode scaling.
2. Run the mini serving engine to show your own queue, scheduler, worker, and metric path.
3. Run the optional vLLM benchmark to show what a production-style backend looks like on the same GPU.
4. Generate plots and commit the resulting `reports/` artifacts.

That sequence makes the repo tell a clear story:

- offline intuition
- custom serving lifecycle ownership
- industrial serving comparison

## Notes on Implementation

- `src/model_runner.py`
  wraps a Hugging Face causal LM and records latency, token counts, and peak GPU memory
- `src/benchmark_offline.py`
  runs the offline ablation sweeps for input length and output length
- `src/benchmark_concurrency.py`
  simulates a serving queue with concurrent request submission and a single GPU worker
- `src/request_scheduler.py`
  defines the request object and queue selection policies for the mini serving engine
- `src/mini_server.py`
  runs a live HTTP mini serving engine with a background worker and approximate TTFT tracking
- `src/mini_client_benchmark.py`
  stress-tests the mini serving engine, records queue wait, TTFT, TPOT, and end-to-end latency, and tags runs with scheduler and batch-size metadata
- `src/vllm_client_benchmark.py`
  sends real streaming requests to an OpenAI-compatible backend and records TTFT, TPOT, and end-to-end latency
- `src/scheduler_sim.py`
  compares simple dispatch policies using a service-time approximation
- `src/analyze_results.py`
  turns CSV outputs into figures and a short report

## Limitations

- This is a single-card small-model benchmark, not a production serving cluster.
- The Transformers backend here does not provide continuous batching like vLLM.
- The mini serving engine uses approximate TTFT and request-level micro-batching; it is meant for learning and experimentation rather than production deployment.
- The vLLM backend is optional and depends on hardware and CUDA compatibility; on older GPUs it may be less stable than the Transformers baseline.
- The scheduler simulation is not a real inference-engine scheduler.
- Peak allocated memory from PyTorch is useful, but it is still an approximation of full runtime memory behavior.

## Future Work

- Upgrade the mini serving engine from request-level micro-batching to step-level decode batching.
- Compare Transformers baseline against vLLM on the same GPU.
- Add prefix caching or context caching benchmarks.
- Investigate speculative decoding.
- Extend to multi-GPU tensor parallel or pipeline parallel experiments.

## Resume-Friendly Project Description

You can describe this project on a resume like this:

> Built a single-GPU LLM serving benchmark and scheduling playground using PyTorch, Hugging Face Transformers, a custom mini serving engine, and an optional vLLM/OpenAI-compatible backend on an RTX 2080 Ti; measured latency, TTFT, TPOT, throughput, GPU memory, prompt-length scaling, decode-length scaling, queueing effects, and scheduling trade-offs to analyze prefill/decode behavior and tail-latency bottlenecks in autoregressive inference.

## What This Project Demonstrates

From an interview perspective, the value comes from combining three layers:

- the offline scripts show that you understand inference performance dimensions
- the mini serving engine shows that you can structure a request path with queueing, scheduling, workers, and metrics
- the optional vLLM backend shows that you understand how a production-style serving engine differs from a teaching implementation

That combination is stronger than having only one layer by itself.

## Recommended Command Set

If you want the smallest useful run first:

```bash
python src/benchmark_offline.py --mode output_len --repeats 1
python src/benchmark_offline.py --mode input_len --repeats 1
python src/benchmark_concurrency.py --concurrency 1 2 --num-requests 8
python src/mini_server.py --scheduler fifo --max-batch-size 2
python src/mini_client_benchmark.py --concurrency 1 2 --num-requests 8
python src/vllm_client_benchmark.py --concurrency 1 2 --num-requests 8
python src/scheduler_sim.py --num-requests 32
python src/analyze_results.py
```
