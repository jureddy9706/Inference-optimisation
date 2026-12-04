# ADR-0003 — Continuous batching + KV cache as the first-line throughput lever

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P1 · **Evidence:** [`results/p1_batching/RESULTS.md`](../../results/p1_batching/RESULTS.md)

## Context
After P0 established vLLM gives 13.7× throughput over HF out of the box, P1 asked: *how far does tuning
the batcher/KV cache go, and what's the cost?* We swept `max_num_seqs` ∈ {1,2,4,8,16} on a fixed 24-request
burst, and toggled automatic prefix caching on a shared-system-prompt (agentic/RAG) workload — all on the
6 GB card with `DeepSeek-R1-Distill-Qwen-1.5B`.

## Options & measured numbers (our workload, our GPU)
| Lever | Setting | Throughput | TTFT p50 | Quality |
|---|---|---:|---:|---:|
| batch width | max_num_seqs=1 | 71.7 tok/s | 57.0 s | 0.67 |
| batch width | max_num_seqs=8 | 277.9 tok/s | 10.1 s | 0.67 |
| batch width | **max_num_seqs=16** | **414.9 tok/s** | **0.32 s** | 0.67 |
| prefix cache | off → **on** | 290 → **327 tok/s** | 3847 → **3084 ms** | lossless |

## Decision
1. **Default serving config: vLLM with the widest `max_num_seqs` the KV cache allows, plus automatic
   prefix caching on.** For this model on 6 GB that is `max_num_seqs=16` → ~415 tok/s (5.8× over batch-1)
   at flat quality. Batching is the first lever to pull — it is free of quality cost and dominates every
   other technique in $/token.
2. **Treat KV cache as the concurrency budget, not an afterthought.** Max batch is set by
   `(VRAM − weights − overhead) / KV_per_seq`, so the way to raise the ceiling is to shrink weights
   (quantization, P2) or KV (FP8/INT8 KV, GQA), not to raise `max_num_seqs` past what fits.
3. **Use prefix caching whenever requests share a prefix** (system prompt, few-shot, chat history,
   retrieved context). It is lossless and pure upside for agentic/RAG workloads.

## When this decision reverses
- **Offered load exceeds capacity.** Our sweep improved TTFT *and* throughput because the 24-request burst
  was under capacity — bigger batches drained the queue. Past the KV ceiling (or under a sustained arrival
  rate > service rate), widening the batch trades **rising per-request latency** for throughput; then
  `max_num_seqs` must be tuned to the p95-latency SLO, not maxed. P5 measures this regime.
- **Tight TTFT SLO, low concurrency.** If a single-user, latency-critical path needs minimal TTFT, a
  smaller batch + chunked-prefill tuning beats a wide batch; speculative decoding (P4) is the better lever
  for single-stream decode speed.
- **Long outputs.** Prefix caching's benefit shrinks as decode length grows (decode dominates wall time);
  its value is highest for short-output, long-shared-prefix workloads.

## What we deliberately did NOT do
- Did not push `max_num_seqs` past 16 — beyond the KV ceiling vLLM preempts/recomputes, which *lowers*
  effective throughput; the honest move is to free KV first (P2), then re-sweep.
- Did not tune `max_num_batched_tokens`/chunked-prefill knobs in isolation here — they trade TTFT↔ITL and
  belong with the SLO-driven P5 work where there's an SLO to tune against.
- Did not report prefix caching as a quality result — it is lossless by construction; evaluating it on
  accuracy would be measuring the token cap, not the cache.
