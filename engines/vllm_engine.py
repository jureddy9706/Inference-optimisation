"""engines.vllm_engine — vLLM backend (PagedAttention KV cache + continuous batching).

Concurrency for vLLM is a SERVER property: `max_num_seqs` caps how many requests run in one continuous
batch. `run_workload` submits the whole workload in one `generate()` call and lets the scheduler batch up
to `max_num_seqs` in flight — then reads each request's true TTFT / E2E from vLLM's `RequestMetrics`
(first_token_time, finished_time). System throughput = total output tokens / wall.

P0 runs sensible defaults; P1 sweeps max_num_seqs / gpu_memory_utilization / max_num_batched_tokens /
prefix caching. Heavy imports are lazy so importing this module never pulls vLLM.
"""
from __future__ import annotations

import time

from engines.base import GenOutput, GenParams, RequestTiming


class VLLMEngine:
    name = "vllm"

    def __init__(self, model_id: str, gpu_memory_utilization: float = 0.85,
                 max_num_seqs: int = 256, max_num_batched_tokens: int | None = None,
                 enable_prefix_caching: bool = False, quantization: str | None = None,
                 max_model_len: int | None = None, system_prompt: str | None = None,
                 **extra_llm_kwargs) -> None:
        from vllm import LLM
        self.model_id = model_id
        self.max_num_seqs = max_num_seqs
        self.system_prompt = system_prompt   # shared prefix → exercises automatic prefix caching
        kwargs = dict(model=model_id, dtype="float16",
                      gpu_memory_utilization=gpu_memory_utilization,
                      max_num_seqs=max_num_seqs, enforce_eager=False,
                      enable_prefix_caching=enable_prefix_caching)
        if max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        if quantization is not None:
            kwargs["quantization"] = quantization
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        kwargs.update(extra_llm_kwargs)      # passthrough for e.g. speculative_model, num_speculative_tokens
        self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()

    def kv_cache_tokens(self) -> int | None:
        """KV-cache capacity in tokens (num_gpu_blocks × block_size) vLLM allocated after loading
        weights. Smaller weights (quantization) → bigger KV pool → higher max concurrency. Best-effort
        across vLLM versions."""
        try:
            cc = self.llm.llm_engine.cache_config
            return int(cc.num_gpu_blocks) * int(cc.block_size)
        except Exception:
            return None

    def _batched(self, prompts: list[str], params: GenParams):
        from vllm import SamplingParams

        def _msgs(p: str) -> list[dict]:
            m = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
            return m + [{"role": "user", "content": p}]

        chat = [self.tok.apply_chat_template(_msgs(p), tokenize=False, add_generation_prompt=True)
                for p in prompts]
        sp = SamplingParams(temperature=params.temperature, top_p=params.top_p,
                            max_tokens=params.max_new_tokens, seed=params.seed)
        t0 = time.perf_counter()
        results = self.llm.generate(chat, sp)
        wall = time.perf_counter() - t0
        outs: list[GenOutput] = []
        for r in results:
            comp = r.outputs[0]
            m = r.metrics
            ttft = None
            if m is not None and m.first_token_time is not None and m.arrival_time is not None:
                ttft = m.first_token_time - m.arrival_time
            if m is not None and m.finished_time is not None and m.arrival_time is not None:
                e2e = m.finished_time - m.arrival_time
            else:
                e2e = wall  # fallback
            outs.append(GenOutput(text=comp.text, timing=RequestTiming(
                prompt_tokens=len(r.prompt_token_ids), output_tokens=len(comp.token_ids),
                e2e_s=e2e, ttft_s=ttft)))
        return outs, wall

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        return self._batched(prompts, params)[0]

    def run_workload(self, prompts, params, concurrency):
        # concurrency is governed by max_num_seqs (set at construction); we submit the whole workload
        # and let the continuous batcher run up to that many in flight.
        return self._batched(prompts, params)   # (outputs, wall)
