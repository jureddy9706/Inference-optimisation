"""engines.base — the swappable serving backend seam (Protocol) + production timing dataclasses.

Every backend (HF, vLLM, TensorRT-LLM) implements `Engine`. Two entry points:
  - `generate(prompts, params)`        → sequential, used for quality scoring + smoke tests
  - `run_workload(prompts, params, c)` → the BENCHMARK path: submit the workload at concurrency `c` and
                                          return per-request timings + wall time. HF threads it (no
                                          batching); vLLM uses native continuous batching.

`RequestTiming` carries the full production metric set per request: TTFT, TPOT (time-per-output-token),
and E2E latency. TPOT is derived as (E2E - TTFT) / (output_tokens - 1) — the standard definition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class GenParams:
    """Decode params held IDENTICAL across an A/B so only the engine/optimization varies."""
    max_new_tokens: int = 512
    temperature: float = 0.0   # greedy by default → reproducible
    top_p: float = 1.0
    seed: int = 0


@dataclass
class RequestTiming:
    """Per-request production metrics. ttft_s/tpot_s are None when an engine can't measure them."""
    prompt_tokens: int
    output_tokens: int
    e2e_s: float                  # end-to-end latency (request → last token)
    ttft_s: float | None = None   # time to first token (prefill)
    tpot_s: float | None = None   # time per output token (decode); derived if not given

    def __post_init__(self) -> None:
        if self.tpot_s is None and self.ttft_s is not None and self.output_tokens > 1:
            self.tpot_s = (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)

    @property
    def tokens_per_sec(self) -> float:
        return self.output_tokens / self.e2e_s if self.e2e_s > 0 else 0.0


@dataclass
class GenOutput:
    text: str
    timing: RequestTiming


@runtime_checkable
class Engine(Protocol):
    """A serving backend. `name` labels reports."""

    name: str

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        """Sequential generation (quality scoring + smoke tests)."""
        ...

    def run_workload(self, prompts: list[str], params: GenParams,
                     concurrency: int) -> tuple[list["GenOutput"], float]:
        """Benchmark path: run the workload at `concurrency` in flight; return (outputs, wall_s).

        Returns full GenOutputs (text + timing) so perf metrics AND quality are scored from ONE
        generation pass (no separate re-gen)."""
        ...
