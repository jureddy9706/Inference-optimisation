"""bench.sizing — GPU capacity-planning math (pure, GPU-free, unit-tested).

Grounded in the inference mental model: decode is memory-bandwidth-bound, so per-GPU decode throughput
scales ~linearly with HBM bandwidth; concurrency is capped by the KV-cache budget = (VRAM − weights −
overhead) / (KV_per_token × context). These functions turn a MEASURED anchor point (e.g. the RTX 3060
result) into projections for other GPUs and a #GPUs-for-target-QPS answer.

All projections are first-order approximations (bandwidth scaling, ignoring kernel/arch differences); the
honest use is "order-of-magnitude capacity planning, validated at one real point" — see ADR-0008.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

GB = 1024 ** 3


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_gb: float
    hbm_bandwidth_gb_s: float   # the decode-throughput driver
    usd_per_hour: float         # representative cloud rate


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, elem_bytes: int = 2) -> int:
    """KV cache bytes per token = 2 (K and V) × layers × kv_heads × head_dim × elem_bytes."""
    return 2 * num_layers * num_kv_heads * head_dim * elem_bytes


def max_concurrent_seqs(vram_gb: float, weight_gb: float, kv_bytes_per_tok: int, context_len: int,
                        overhead_gb: float = 1.0) -> int:
    """How many concurrent sequences' KV caches fit = KV budget / (KV per token × context)."""
    kv_budget_bytes = max(0.0, (vram_gb - weight_gb - overhead_gb)) * GB
    per_seq = kv_bytes_per_tok * context_len
    return int(kv_budget_bytes // per_seq) if per_seq > 0 else 0


def scale_throughput(measured_tok_s: float, measured_bw_gb_s: float, target_bw_gb_s: float) -> float:
    """Project decode throughput to another GPU by HBM-bandwidth ratio (decode is bandwidth-bound)."""
    return measured_tok_s * (target_bw_gb_s / measured_bw_gb_s)


def gpus_for_qps(target_qps: float, tokens_per_request: int, per_gpu_tok_s: float) -> int:
    """#GPUs to serve target_qps, where each request emits tokens_per_request output tokens."""
    per_gpu_qps = per_gpu_tok_s / tokens_per_request if tokens_per_request > 0 else 0.0
    return math.ceil(target_qps / per_gpu_qps) if per_gpu_qps > 0 else 0


def cost_per_million_tokens(usd_per_hour: float, tok_s: float) -> float:
    """$/1M output tokens = ($/hr ÷ 3600) ÷ tok_s × 1e6."""
    return (usd_per_hour / 3600.0) / tok_s * 1e6 if tok_s > 0 else float("inf")
