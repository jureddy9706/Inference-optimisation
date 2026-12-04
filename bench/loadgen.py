"""bench.loadgen — closed-loop load generation for engines WITHOUT native batching (HF, Fake).

`threaded_workload` keeps `concurrency` requests in flight via a thread pool, each calling
engine.generate on a single prompt, and records per-request timings + total wall time. Engines WITH
native continuous batching (vLLM) implement their own `run_workload` instead (submit all → read the
scheduler's per-request metrics). Both return the same `(list[RequestTiming], wall_s)` shape.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from engines.base import GenOutput, GenParams


def threaded_workload(engine, prompts: list[str], params: GenParams,
                      concurrency: int) -> tuple[list[GenOutput], float]:
    def _one(prompt: str) -> GenOutput:
        return engine.generate([prompt], params)[0]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outs = list(pool.map(_one, prompts))
    wall = time.perf_counter() - t0
    return outs, wall
