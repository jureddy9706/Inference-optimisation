# ADR-0007 — Recommended agentic serving config: stacked optimizations meet the SLO

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P5 · **Evidence:** [`results/p5_agentic_slo/RESULTS.md`](../../results/p5_agentic_slo/RESULTS.md)

## Context
P0–P2 found the individual winners (vLLM, continuous batching, INT4, prefix caching). P5 asks the
deployment question: stacked together on a realistic agentic workload (shared system prompt + distinct
tasks, 24 concurrent), do they meet a p95 ≤ 30 s SLO — and by how much do they beat a naive default?

## Measured (our workload, our GPU) — FAIR, equal-concurrency comparison
Both configs at `max_num_seqs=16` (the most fp16 fits on 6 GB); only the optimizations differ.
| Config | Throughput | E2E p95 | 30 s SLO | GSM8K |
|---|---:|---:|:--:|---:|
| naive (fp16, prefix off) | 673.8 tok/s | 13.5 s | MEETS | 0.50 |
| optimized (INT4-AWQ + prefix) | 1131.7 tok/s | 8.5 s | MEETS | 0.458 |

> **Fairness correction (honesty).** The first version of this phase compared optimized (c16) against a
> `max_num_seqs=4` "naive" baseline and reported 13.5× + an SLO miss→meet. vLLM does **not** default to 4,
> so that was a strawman that inflated the multiple. Re-run at equal concurrency, the honest optimization
> gain is **1.7×** and both configs meet the SLO. The dominant, defensible jump is upstream — P0's 13.7×
> (vLLM vs naive HF), which is conservative since HF never batches.

## Decision
1. **Default agentic serving recipe = INT4-AWQ + automatic prefix caching** (atop vLLM). At equal
   concurrency it delivers **1.7× throughput / 40% lower $/token / lower p95** at quality within noise —
   the incremental tuning win on top of the 13.7× that vLLM itself buys over naive HF.
2. **Tune to the SLO, then maximise throughput under it.** Both configs meet the 30 s SLO here; the
   optimized one does so with more margin and headroom (INT4's freed KV) for heavier load.

## When this decision reverses
- **Quality-critical + the INT4 cost matters:** if a large held-out eval shows the AWQ drop is real (not
   noise), use INT8/w8a8 (smaller speedup, near-lossless) — re-measure the SLO margin.
- **Sustained arrival rate > service rate:** the closed-loop 24-request burst here is under capacity; under
   a real Poisson load above service rate, `max_num_seqs` must be backed off to hold the p95 SLO (the
   throughput↔latency tradeoff from ADR-0003). P6 sizes for the arrival rate.
- **Very long shared prefixes / long context:** prefix caching's win grows, but KV pressure rises — may
   need KV quantization (FP8/INT8 KV) or GQA, pushing toward the P7 cloud options.

## What we deliberately did NOT do
- Did not include speculative decoding (P4 showed it regresses this small target) — judgment over
  checklist.
- Did not claim the quality drop is zero — flagged the 0.50→0.458 as one-problem noise + the known INT4
  cost, to be confirmed on a larger eval.
- Did not model multi-GPU capacity here — that is P6, built on these measured per-GPU numbers.
