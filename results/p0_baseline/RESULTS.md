# P0 — Baseline Results: HF Transformers vs vLLM

**Setup (stamped in every report.json):** `DeepSeek-R1-Distill-Qwen-1.5B` (reasoning) · RTX 3060 Laptop
6 GB (Ampere sm86) · fp16 · WSL2 · concurrency 4 · n=8 GSM8K prompts · max_new_tokens 768 ·
greedy (temp 0) · vLLM `max_model_len=4096`, `gpu_memory_utilization=0.80`. Date: 2026-06-11.

## Measured numbers

| Metric | HF Transformers | vLLM | Δ |
|---|---|---|---|
| **Throughput** (system, tok/s) | 13.7 | **187.7** | **13.7×** |
| **TPOT** / inter-token latency, p50 | 314 ms | **15 ms** | **20.9× faster decode** |
| **E2E latency** p50 | 109.6 s | 8.0 s | 13.7× |
| **E2E latency** p95 | 145.8 s | 15.6 s | 9.3× |
| **TTFT** p50 | **249 ms** | 1394 ms | HF lower (see below) |
| **TTFT** p95 | 327 ms | 6308 ms | HF lower (see below) |
| **Quality** (GSM8K exact-match) | 0.75 | 0.75 | **identical (lossless)** |

Raw: [`report_hf.json`](DeepSeek-R1-Distill-Qwen-1.5B/report_hf.json) ·
[`report_vllm.json`](DeepSeek-R1-Distill-Qwen-1.5B/report_vllm.json) ·
chart: [`baseline.png`](DeepSeek-R1-Distill-Qwen-1.5B/baseline.png)

## Interpretation (the decisions a staff engineer reads off this)

1. **13.7× system throughput, lossless.** vLLM's continuous batching + PagedAttention KV cache turn the
   same 6 GB card and the same model into 13.7× the tokens/sec at **identical** GSM8K accuracy (0.75).
   This is the single biggest, cheapest win — *before* touching quantization or any lossy technique. It
   validates the optimization-order discipline in the research doc (§2: batch first).

2. **20.9× faster decode (TPOT 314 ms → 15 ms).** Decode is memory-bandwidth-bound; HF re-reads weights
   per token for each of 4 contending requests, while vLLM amortizes weight reads across the batch. TPOT
   is the metric that governs streaming UX (tokens/sec a single user sees) — and it's where the gap is
   largest.

3. **The TTFT inversion is real and instructive — not a bug.** HF shows *lower* TTFT (249 ms vs 1394 ms).
   Cause: all 8 requests are submitted at once but vLLM runs only `max_num_seqs=4` in flight, so 4
   requests **queue**, and their TTFT (first_token_time − arrival_time) includes queue wait. HF starts
   every request's first token immediately (then decodes glacially). **The tradeoff:** vLLM exchanges
   first-token latency under load for an order-of-magnitude more throughput and decode speed. A
   latency-critical, low-concurrency path might tune `max_num_seqs` differently — exactly the knob P1
   sweeps.
   - *Measurement caveat (honest):* TTFT here is under a thundering-herd submit-all, not a controlled
     arrival rate. Proper Poisson-arrival TTFT-under-SLO is P5's job (and ADR-0001's "when it flips").

## What this sets up
- **P1** sweeps the vLLM knobs (`max_num_seqs`, `gpu_memory_utilization`, `max_num_batched_tokens`,
  prefix caching, chunked prefill) to map the throughput↔TTFT↔concurrency surface — and to push the
  187.7 tok/s higher and bring the queued-TTFT down.
- The harness (one generation pass → perf + quality, provenance-stamped) is now proven on real hardware
  and reused by every later phase.
