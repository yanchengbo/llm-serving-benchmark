from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal


RequestStatus = Literal["waiting", "running", "finished"]


@dataclass
class Request:
    request_id: str
    prompt: str
    prompt_words: int
    max_new_tokens: int
    arrival_time: float
    priority: int = 0
    status: RequestStatus = "waiting"
    start_time: float | None = None
    first_token_time: float | None = None
    end_time: float | None = None
    generated_text: str = ""
    output_tokens: int = 0
    input_tokens: int = 0
    peak_memory_mb: float = 0.0
    error: str | None = None
    completion_event: asyncio.Event = field(
        default_factory=asyncio.Event,
        repr=False,
        compare=False,
    )


class Scheduler:
    def __init__(
        self,
        policy: str = "fifo",
        length_bucket_threshold: int = 256,
        batch_wait_timeout_sec: float = 0.01,
    ) -> None:
        if policy not in {"fifo", "shortest_prompt_first", "length_bucket"}:
            raise ValueError(
                "Unsupported scheduler policy. Choose from fifo, "
                "shortest_prompt_first, or length_bucket."
            )

        self.policy = policy
        self.length_bucket_threshold = length_bucket_threshold
        self.batch_wait_timeout_sec = max(batch_wait_timeout_sec, 0.0)
        self._waiting: list[Request] = []
        self._condition = asyncio.Condition()

    async def add_request(self, req: Request) -> None:
        async with self._condition:
            self._waiting.append(req)
            self._condition.notify_all()

    async def get_next_batch(self, max_batch_size: int) -> list[Request]:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer.")

        async with self._condition:
            while not self._waiting:
                await self._condition.wait()

            if max_batch_size > 1 and self.batch_wait_timeout_sec > 0:
                deadline = asyncio.get_running_loop().time() + self.batch_wait_timeout_sec
                while len(self._waiting) < max_batch_size:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        break
                    try:
                        await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break

            batch = self._select_requests(max_batch_size)
            for req in batch:
                self._waiting.remove(req)
                req.status = "running"
            return batch

    async def mark_finished(self, req: Request) -> None:
        req.status = "finished"
        async with self._condition:
            self._condition.notify_all()

    def _select_requests(self, max_batch_size: int) -> list[Request]:
        if self.policy == "fifo":
            ordered = sorted(
                self._waiting,
                key=lambda req: (req.arrival_time, req.priority, req.request_id),
            )
            return ordered[:max_batch_size]

        if self.policy == "shortest_prompt_first":
            ordered = sorted(
                self._waiting,
                key=lambda req: (
                    req.prompt_words,
                    req.max_new_tokens,
                    req.arrival_time,
                    req.request_id,
                ),
            )
            return ordered[:max_batch_size]

        oldest = min(self._waiting, key=lambda req: (req.arrival_time, req.request_id))
        target_bucket = self._bucket_id(oldest.prompt_words)
        same_bucket = [
            req
            for req in self._waiting
            if self._bucket_id(req.prompt_words) == target_bucket
        ]
        same_bucket.sort(key=lambda req: (req.arrival_time, req.request_id))
        if len(same_bucket) >= max_batch_size:
            return same_bucket[:max_batch_size]

        remaining = [
            req
            for req in sorted(
                self._waiting,
                key=lambda req: (
                    self._bucket_id(req.prompt_words),
                    req.arrival_time,
                    req.request_id,
                ),
            )
            if req not in same_bucket
        ]
        return (same_bucket + remaining)[:max_batch_size]

    def _bucket_id(self, prompt_words: int) -> int:
        return 0 if prompt_words <= self.length_bucket_threshold else 1
