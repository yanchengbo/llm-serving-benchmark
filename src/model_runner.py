from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import get_peak_memory_mb, reset_gpu_memory_stats


class ModelRunner:
    def __init__(
        self,
        model_name: str,
        dtype: str = "float16",
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.torch_dtype = self._resolve_dtype(dtype, device)

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but torch.cuda.is_available() is False."
            )

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model '{model_name}' on device '{device}': {exc}"
            ) from exc

    @staticmethod
    def _resolve_dtype(dtype: str, device: str) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = dtype.lower()
        if key not in mapping:
            raise ValueError(
                f"Unsupported dtype '{dtype}'. Choose from float16, bfloat16, float32."
            )
        if device != "cuda" and mapping[key] != torch.float32:
            return torch.float32
        return mapping[key]

    def generate_once(
        self,
        prompt: str,
        max_new_tokens: int,
        return_text: bool = False,
    ) -> dict[str, Any]:
        try:
            encoded = self.tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            input_tokens = int(encoded["input_ids"].shape[1])

            if self.device == "cuda":
                reset_gpu_memory_stats()
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            with torch.no_grad():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
        except RuntimeError as exc:
            raise RuntimeError(
                "Generation failed. Try reducing prompt length or max_new_tokens. "
                f"Original error: {exc}"
            ) from exc

        output_tokens = int(generated.shape[1] - input_tokens)
        latency_sec = end_time - start_time
        tokens_per_second = output_tokens / latency_sec if latency_sec > 0 else 0.0

        result: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_sec": latency_sec,
            "tokens_per_second": tokens_per_second,
            "peak_memory_mb": get_peak_memory_mb(),
        }

        if return_text:
            completion_ids = generated[0, input_tokens:]
            result["generated_text"] = self.tokenizer.decode(
                completion_ids, skip_special_tokens=True
            )

        return result

    def generate_with_approx_ttft(
        self,
        prompt: str,
        max_new_tokens: int,
        return_text: bool = False,
    ) -> dict[str, Any]:
        """
        Approximate TTFT by generating one token first, then continuing generation.

        This is intentionally a teaching-oriented approximation for a mini serving
        engine. It does not preserve KV cache across the two generate() calls the
        way a production serving stack would.
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer.")

        try:
            encoded = self.tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            input_tokens = int(encoded["input_ids"].shape[1])

            if self.device == "cuda":
                reset_gpu_memory_stats()
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            with torch.no_grad():
                first_step = self.model.generate(
                    **encoded,
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
            first_token_time = time.perf_counter()

            generated = first_step
            first_output_tokens = int(first_step.shape[1] - input_tokens)

            if max_new_tokens > 1 and first_output_tokens > 0:
                continuation_inputs = {
                    "input_ids": first_step,
                    "attention_mask": torch.ones_like(first_step, device=self.device),
                }
                with torch.no_grad():
                    generated = self.model.generate(
                        **continuation_inputs,
                        max_new_tokens=max_new_tokens - 1,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

            if self.device == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
        except RuntimeError as exc:
            raise RuntimeError(
                "Approximate TTFT generation failed. Try reducing prompt length or "
                f"max_new_tokens. Original error: {exc}"
            ) from exc

        output_tokens = int(generated.shape[1] - input_tokens)
        ttft_sec = first_token_time - start_time
        e2e_latency_sec = end_time - start_time
        decode_tokens_after_first = max(output_tokens - 1, 0)
        decode_span_sec = max(e2e_latency_sec - ttft_sec, 0.0)
        tpot_sec = (
            decode_span_sec / decode_tokens_after_first
            if decode_tokens_after_first > 0
            else 0.0
        )
        tokens_per_second = (
            output_tokens / e2e_latency_sec if e2e_latency_sec > 0 else 0.0
        )

        result: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "ttft_sec": ttft_sec,
            "tpot_sec": tpot_sec,
            "e2e_latency_sec": e2e_latency_sec,
            "tokens_per_second": tokens_per_second,
            "peak_memory_mb": get_peak_memory_mb(),
        }

        if return_text:
            completion_ids = generated[0, input_tokens:]
            result["generated_text"] = self.tokenizer.decode(
                completion_ids, skip_special_tokens=True
            )

        return result
