from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from request_scheduler import Request, Scheduler

ROOT_DIR = Path(__file__).resolve().parents[1]


class MiniServingEngine:
    """
    Teaching-oriented mini LLM serving engine.

    This intentionally models the serving path as:
    request -> scheduler queue -> background worker -> response

    It does not implement token-level continuous batching, paged KV cache, or
    prefix caching. The goal is to make queueing, scheduling, approximate TTFT,
    and service lifecycle visible without pulling in heavyweight infrastructure.
    """

    def __init__(
        self,
        model_name: str,
        dtype: str,
        device: str,
        scheduler_policy: str,
        max_batch_size: int,
        length_bucket_threshold: int,
        batch_wait_timeout_ms: float,
    ) -> None:
        self.model_name = model_name
        self.dtype = dtype
        self.device = device
        self.max_batch_size = max_batch_size
        self.scheduler = Scheduler(
            policy=scheduler_policy,
            length_bucket_threshold=length_bucket_threshold,
            batch_wait_timeout_sec=batch_wait_timeout_ms / 1000.0,
        )
        self.runner = None
        self.executor: concurrent.futures.ThreadPoolExecutor | None = None
        self.worker_task: asyncio.Task | None = None

    async def startup(self) -> None:
        try:
            from model_runner import ModelRunner
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "mini_server.py could not import ModelRunner. Please run from the "
                "project root and install project dependencies."
            ) from exc

        self.runner = ModelRunner(
            model_name=self.model_name,
            dtype=self.dtype,
            device=self.device,
        )
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.worker_task = asyncio.create_task(self._worker_loop())

    async def shutdown(self) -> None:
        if self.worker_task is not None:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass

        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)

    async def submit_request(self, prompt: str, max_new_tokens: int) -> Request:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer.")

        req = Request(
            request_id=str(uuid.uuid4()),
            prompt=prompt,
            prompt_words=len(prompt.split()),
            max_new_tokens=max_new_tokens,
            arrival_time=time.perf_counter(),
        )
        await self.scheduler.add_request(req)
        await req.completion_event.wait()

        if req.error:
            raise RuntimeError(req.error)
        return req

    async def _worker_loop(self) -> None:
        assert self.executor is not None
        while True:
            batch = await self.scheduler.get_next_batch(self.max_batch_size)
            for req in batch:
                await self._process_request(req)

    async def _process_request(self, req: Request) -> None:
        assert self.runner is not None
        assert self.executor is not None

        req.start_time = time.perf_counter()
        loop = asyncio.get_running_loop()

        try:
            metrics = await loop.run_in_executor(
                self.executor,
                self.runner.generate_with_approx_ttft,
                req.prompt,
                req.max_new_tokens,
                True,
            )
            req.first_token_time = req.start_time + float(metrics["ttft_sec"])
            req.end_time = time.perf_counter()
            req.generated_text = str(metrics.get("generated_text", ""))
            req.input_tokens = int(metrics["input_tokens"])
            req.output_tokens = int(metrics["output_tokens"])
            req.peak_memory_mb = float(metrics["peak_memory_mb"])
        except Exception as exc:
            req.end_time = time.perf_counter()
            req.error = (
                "Mini serving worker failed while generating output. "
                f"Original error: {exc}"
            )
        finally:
            await self.scheduler.mark_finished(req)
            req.completion_event.set()

    def build_response(self, req: Request) -> dict[str, Any]:
        if req.start_time is None or req.end_time is None:
            raise RuntimeError(
                f"Request {req.request_id} does not have complete timing information."
            )

        first_token_time = req.first_token_time or req.end_time
        queue_wait_sec = req.start_time - req.arrival_time
        ttft_sec = first_token_time - req.start_time
        e2e_latency_sec = req.end_time - req.arrival_time
        service_time_sec = req.end_time - req.start_time
        decode_tokens_after_first = max(req.output_tokens - 1, 0)
        tpot_sec = (
            max(service_time_sec - ttft_sec, 0.0) / decode_tokens_after_first
            if decode_tokens_after_first > 0
            else 0.0
        )
        tokens_per_second = (
            req.output_tokens / service_time_sec if service_time_sec > 0 else 0.0
        )

        return {
            "request_id": req.request_id,
            "text": req.generated_text,
            "metrics": {
                "queue_wait_sec": queue_wait_sec,
                "ttft_sec": ttft_sec,
                "tpot_sec": tpot_sec,
                "e2e_latency_sec": e2e_latency_sec,
                "input_tokens": req.input_tokens,
                "output_tokens": req.output_tokens,
                "tokens_per_second": tokens_per_second,
                "peak_memory_mb": req.peak_memory_mb,
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a teaching-oriented mini LLM serving engine with queueing and scheduling."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model name to load once at server startup.",
    )
    parser.add_argument("--dtype", default="float16", help="Model dtype.")
    parser.add_argument("--device", default="cuda", help="Execution device.")
    parser.add_argument(
        "--scheduler",
        choices=["fifo", "shortest_prompt_first", "length_bucket"],
        default="fifo",
        help="Request scheduler policy.",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4,
        help="Maximum number of queued requests drained together into one micro-batch.",
    )
    parser.add_argument(
        "--length-bucket-threshold",
        type=int,
        default=256,
        help="Prompt-word threshold separating short and long buckets.",
    )
    parser.add_argument(
        "--batch-wait-timeout-ms",
        type=float,
        default=10.0,
        help="Small collection window used to form a micro-batch.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server host.")
    parser.add_argument("--port", type=int, default=8000, help="Server port.")
    return parser.parse_args()


def create_app(args: argparse.Namespace):
    try:
        from fastapi import FastAPI, HTTPException
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "mini_server.py requires fastapi. Please run `pip install -r requirements.txt`."
        ) from exc

    engine = MiniServingEngine(
        model_name=args.model,
        dtype=args.dtype,
        device=args.device,
        scheduler_policy=args.scheduler,
        max_batch_size=args.max_batch_size,
        length_bucket_threshold=args.length_bucket_threshold,
        batch_wait_timeout_ms=args.batch_wait_timeout_ms,
    )

    @asynccontextmanager
    async def lifespan(app):
        del app
        await engine.startup()
        try:
            yield
        finally:
            await engine.shutdown()

    app = FastAPI(title="Mini LLM Serving Engine", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "scheduler": args.scheduler,
            "max_batch_size": args.max_batch_size,
            "batch_wait_timeout_ms": args.batch_wait_timeout_ms,
            "model": args.model,
        }

    @app.post("/generate")
    async def generate(payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt", ""))
        max_new_tokens = int(payload.get("max_new_tokens", 64))

        try:
            req = await engine.submit_request(prompt, max_new_tokens)
            return engine.build_response(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def main(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "mini_server.py requires uvicorn. Please run `pip install -r requirements.txt`."
        ) from exc

    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    try:
        main(parse_args())
    except Exception as exc:
        raise SystemExit(f"mini_server.py failed: {exc}")
