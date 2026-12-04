# ADR-0010 — Architecture as an optimization lever: Liquid LFM2 hybrid vs transformer (+ honest gating)

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** cross-arch follow-up · **Evidence:** [`results/cross_arch/RESULTS.md`](../../results/cross_arch/RESULTS.md)

## Context
P0–P7 optimize the *serving* of transformer models. The user asked to add a Liquid LFM2 model — a hybrid
(gated-conv + attention) architecture — to test whether the model architecture itself is an optimization
lever. LFM2.5-1.2B-Thinking vs DeepSeek-R1-Distill-Qwen-1.5B.

## Findings (from real configs, reproducible without a GPU)
| | DeepSeek (transformer) | LFM2.5 (Liquid hybrid) |
|---|---|---|
| attention layers | 28 / 28 | **6 / 16** (10 conv) |
| KV bytes / token | 28,672 | **12,288** |
| max concurrency @4k (6 GB) | 36 | **85** |

- **LFM2 = 2.33× less KV/token → 2.36× more concurrency at equal VRAM**, widening with context length
  because conv state is O(1) while attention KV is O(seq_len).

## Decision
1. **Treat model architecture as a first-class, stackable inference-optimization lever.** A hybrid
   conv/attention model delivers ~2.3× KV-cache efficiency before any quantization/batching — orthogonal to
   and combinable with every P0–P7 technique. For memory-bound / long-context / on-device serving, the
   architecture choice can dominate.
2. **Report the architectural analysis (config-derived, exact) separately from a live serving benchmark**
   (which we could not run here — see gating).

## Gating (the honest hardware limit, recorded)
- LFM2 needs vLLM ≥ 0.22 + transformers ≥ 5 → torch built for **CUDA 13.0** → GPU driver **≥ 580**. This
  box's driver is **566.07 / CUDA 12.7**; no torch build satisfies both LFM2's floor and the driver's
  ceiling. LFM2 therefore cannot serve on this GPU (errors: "NVIDIA driver too old (12070)").
- **Same category as P7's FP8 gate** — a hardware fact, surfaced, not faked. The live throughput/TTFT
  comparison is deferred to a driver-≥580 box (any recent cloud GPU); `scripts/run_cross_arch.py` is ready.

## What we deliberately did NOT do
- Did not present a fabricated LFM2 GPU throughput/latency number — only the config-derived KV analysis
  (exact) and Liquid's *published* GSM8K (labeled as published, not re-measured).
- Did not upgrade the box's GPU driver (not possible from inside WSL2) or contort the main study's pinned
  stack — kept LFM2 in an isolated `.venv-liquid`.
