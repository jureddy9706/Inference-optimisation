"""bench.metrics — pure aggregation of RequestTiming → BenchSummary. No GPU, fully unit-tested.

Reports the production metric set: throughput (tok/s, req/s) + a Dist {mean,p50,p95,p99} for each of
E2E latency, TTFT, and TPOT. (Definitions per NVIDIA / Anyscale / BentoML inference-benchmark guides.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engines.base import RequestTiming


@dataclass(frozen=True)
class Dist:
    mean: float
    p50: float
    p95: float
    p99: float


def _dist(values: list[float]) -> Dist | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    a = np.array(vals, dtype=float)
    return Dist(
        mean=float(a.mean()),
        p50=float(np.percentile(a, 50, method="linear")),
        p95=float(np.percentile(a, 95, method="linear")),
        p99=float(np.percentile(a, 99, method="linear")),
    )


@dataclass(frozen=True)
class BenchSummary:
    n_requests: int
    total_output_tokens: int
    wall_time_s: float
    throughput_tok_s: float          # system output throughput = total output tokens / wall
    throughput_req_s: float
    e2e_s: Dist | None               # end-to-end latency distribution
    ttft_s: Dist | None              # time-to-first-token distribution
    tpot_s: Dist | None              # time-per-output-token (inter-token latency) distribution


def aggregate(timings: list[RequestTiming], wall_time_s: float) -> BenchSummary:
    """`wall_time_s` is the total elapsed for the whole load → true SYSTEM throughput under concurrency
    (NOT the sum of per-request latencies)."""
    if not timings:
        return BenchSummary(0, 0, wall_time_s, 0.0, 0.0, None, None, None)
    total_out = sum(t.output_tokens for t in timings)
    return BenchSummary(
        n_requests=len(timings),
        total_output_tokens=total_out,
        wall_time_s=wall_time_s,
        throughput_tok_s=total_out / wall_time_s if wall_time_s > 0 else 0.0,
        throughput_req_s=len(timings) / wall_time_s if wall_time_s > 0 else 0.0,
        e2e_s=_dist([t.e2e_s for t in timings]),
        ttft_s=_dist([t.ttft_s for t in timings]),
        tpot_s=_dist([t.tpot_s for t in timings]),
    )
