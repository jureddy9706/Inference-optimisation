"""engines.fake_engine — deterministic, GPU-free Engine for unit-testing bench/ (loadgen, metrics)."""
from __future__ import annotations

import time

from bench.loadgen import threaded_workload
from engines.base import Engine, GenOutput, GenParams, RequestTiming


class FakeEngine:
    """Sleeps `sec_per_token` per output token so loadgen/metrics see realistic-shaped timings."""

    name = "fake"

    def __init__(self, sec_per_token: float = 0.001, prompt_tokens: int = 4) -> None:
        self.sec_per_token = sec_per_token
        self.prompt_tokens = prompt_tokens

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        outs: list[GenOutput] = []
        for _ in prompts:
            t0 = time.perf_counter()
            time.sleep(self.sec_per_token)              # "first token"
            ttft = time.perf_counter() - t0
            time.sleep(self.sec_per_token * (params.max_new_tokens - 1))  # remaining tokens
            e2e = time.perf_counter() - t0
            outs.append(GenOutput(
                text="x " * params.max_new_tokens,
                timing=RequestTiming(prompt_tokens=self.prompt_tokens,
                                     output_tokens=params.max_new_tokens,
                                     e2e_s=e2e, ttft_s=ttft),
            ))
        return outs

    def run_workload(self, prompts, params, concurrency):
        return threaded_workload(self, prompts, params, concurrency)


_ = Engine  # keep the import meaningful for readers
