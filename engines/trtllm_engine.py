"""engines.trtllm_engine — TensorRT-LLM backend (CLOUD-ONLY: needs a Hopper/Ada GPU + tensorrt_llm).

Implements the same Engine seam as HF/vLLM, using the TensorRT-LLM high-level ``LLM`` API (which compiles
an optimized engine per (GPU, model, precision) and serves it with in-flight batching + FP8). Heavy import
is lazy; this module imports nothing TRT at load time, so the repo stays importable on the 6 GB box.

NOT runnable on this study's RTX 3060 (Ampere sm86): TensorRT-LLM's FP8 path targets Hopper(sm90)/Ada(sm89).
Run on the P7 cloud box per docs/p7-cloud-runbook.md. The bench/ metrics + report layer are reused
unchanged, so a TRT-LLM run produces the same report.json shape as every other phase.
"""
from __future__ import annotations

import time

from engines.base import GenOutput, GenParams, RequestTiming


class TRTLLMEngine:
    name = "tensorrt-llm"

    def __init__(self, model_id: str, *, quantization: str | None = "fp8",
                 max_batch_size: int = 16, max_seq_len: int = 2048) -> None:
        from tensorrt_llm import LLM  # noqa: lazy — cloud only
        from tensorrt_llm.llmapi import QuantConfig
        self.model_id = model_id
        quant = QuantConfig(quant_algo=quantization.upper()) if quantization else None
        # TensorRT-LLM builds/loads a compiled engine for this (GPU, model, precision).
        self.llm = LLM(model=model_id, quant_config=quant,
                       max_batch_size=max_batch_size, max_seq_len=max_seq_len)
        self.tok = self.llm.tokenizer

    def _batched(self, prompts: list[str], params: GenParams):
        from tensorrt_llm import SamplingParams
        sp = SamplingParams(temperature=params.temperature, top_p=params.top_p,
                            max_tokens=params.max_new_tokens, seed=params.seed)
        chat = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                                             tokenize=False, add_generation_prompt=True)
                for p in prompts]
        t0 = time.perf_counter()
        results = self.llm.generate(chat, sp)
        wall = time.perf_counter() - t0
        outs: list[GenOutput] = []
        for r in results:
            comp = r.outputs[0]
            n_out = len(comp.token_ids)
            # TRT-LLM exposes per-request timing via r.metrics where available; fall back to even split.
            e2e = getattr(getattr(r, "metrics", None), "e2e_latency", None) or (wall / len(results))
            ttft = getattr(getattr(r, "metrics", None), "time_to_first_token", None)
            outs.append(GenOutput(text=comp.text, timing=RequestTiming(
                prompt_tokens=len(r.prompt_token_ids), output_tokens=n_out, e2e_s=e2e, ttft_s=ttft)))
        return outs, wall

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        return self._batched(prompts, params)[0]

    def run_workload(self, prompts, params, concurrency):
        return self._batched(prompts, params)   # (outputs, wall); concurrency = max_batch_size at build
