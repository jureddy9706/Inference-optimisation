# ADR-0006 — Speculative decoding: NOT for a small target on a small GPU (measured regression)

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P4 · **Evidence:** [`results/p4_speculative/RESULTS.md`](../../results/p4_speculative/RESULTS.md)

## Context
Speculative decoding is advertised as a lossless 2–3× decode speedup. P4 tested whether it helps the
single-stream (concurrency=1) latency case on our 1.5B target on the 6 GB card (vLLM 0.6.6), comparing
n-gram and a 0.5B draft model against no-speculation.

## Measured (our workload, our GPU)
| Config | TPOT p50 | vs baseline | quality |
|---|---:|---:|---:|
| baseline | 25.5 ms | 1.00× | 0.50 |
| n-gram | 72.0 ms | 0.35× (slower) | 0.50 |
| draft 0.5B | 61.9 ms | 0.41× (slower) | 0.50 |

Speculation was **lossless but 2.4–2.8× SLOWER**.

## Decision
1. **Do not use speculative decoding for this model on this hardware/runtime.** It is a net regression.
   The right single-stream latency lever here is **INT4 quantization (P2)**, which lowered TPOT.
2. **Spec-decode is a large-target technique.** Its fixed proposer+verify overhead only pays off when the
   target forward pass is expensive (7B+), the proposer has high acceptance, and the runtime is mature.
   None hold for a 1.5B target / 6 GB / vLLM 0.6.6.

## When this decision reverses
- **Large target (7B/70B):** draft is relatively free → the 2–3× returns. **Tested in P7** (cloud, 7B+,
  Hopper/Ada, mature runtime).
- **High-acceptance proposer:** EAGLE-3 (~80% acceptance) instead of n-gram (≈0 on novel math tokens) or a
  weak 0.5B draft.
- **Mature spec-decode runtime:** vLLM V1 or TensorRT-LLM (avoids the 0.6.x eager-fallback overhead).

## What we deliberately did NOT do
- Did not hide the regression or quietly drop the phase — the negative result, correctly explained, is the
  deliverable and demonstrates the judgment not to cargo-cult a benchmarked technique.
- Did not upgrade vLLM mid-study to chase a better spec-decode path (would perturb every prior phase's
  numbers); deferred the fair spec-decode test to the P7 cloud box where the target is large enough to
  matter.
