# ADR-0004 — INT4 weight quantization (AWQ / GPTQ) as the throughput + KV-headroom lever

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P2 · **Evidence:** [`results/p2_quantization/RESULTS.md`](../../results/p2_quantization/RESULTS.md)

## Context
P1 showed the KV cache is the concurrency ceiling on 6 GB. Quantization attacks that ceiling by shrinking
weights. P2 measured the same reasoning model at fp16 / AWQ-int4 / GPTQ-w4a16, fixed everything but
precision, and added the KV-headroom metric so the serving payoff is visible, not just "smaller file."

## Options & measured numbers (our workload, our GPU)
| Precision | Throughput | TPOT p50 | KV tokens | GSM8K (n=16) |
|---|---:|---:|---:|---:|
| fp16 | 439 tok/s | 15.7 ms | 42,880 | 0.562 |
| **AWQ-int4** | 815 tok/s (1.86×) | 9.0 ms | 113,280 (2.6×) | 0.562 (=fp16) |
| **GPTQ-w4a16** | 827 tok/s (1.88×) | 7.3 ms | 112,208 (2.6×) | 0.688 (+2/16, noise) |

## Decision
1. **Default to AWQ-int4 for serving.** It doubled throughput and the KV/concurrency budget at quality
   identical to fp16 on our eval, matching the research consensus ("AWQ at 4-bit is the safe serving
   default"). GPTQ-w4a16 is an equally-good alternative here (same speed/KV); pick it when chasing the last
   accuracy point on a per-model basis.
2. **Report the KV-headroom (2.6×), not just throughput.** It is the metric that predicts behaviour on a
   saturated server (more in-flight requests / longer context), where the gain exceeds the 1.9× seen at
   concurrency 8.
3. **Treat the quality verdict as provisional until a large held-out eval.** 4-bit looked lossless at
   n=16, but the decision to ship quantized requires confirming on 200–500 problems (the GPTQ +2/16 is
   noise — quantization cannot add capability).

## When this decision reverses
- **Accuracy-critical workload + measurable regression on the large eval.** If the 200–500-problem eval
  shows a real drop, step up to **INT8/w8a8** (near-lossless, smaller speedup) or **FP8** — but FP8 needs
  **Hopper/Ada**, so on this Ampere card it is a P7 (cloud) option, not local.
- **Single-stream latency, not throughput, is the goal.** Quantization helps decode, but **speculative
  decoding (P4)** is the bigger lever for one user's tokens/sec; combine them.
- **KV cache (not weights) is the dominant consumer** — at very long context / very high concurrency,
  quantize the **KV cache** (FP8/INT8 KV) and/or use GQA, not just the weights.

## What we deliberately did NOT do
- Did not hand-roll the quantization for P2 — used vetted pre-quantized checkpoints (AWQ casperhansen,
  GPTQ-w4a16 neuralmagic/llm-compressor) so the comparison reflects the algorithms, not my calibration
  set. (Self-quantization with llm-compressor is a documented follow-up; AutoAWQ is archived as of 2025.)
- Did not claim a quality *improvement* from GPTQ — flagged it as small-sample noise.
- Did not re-sweep concurrency at INT4 to cash in the freed KV — noted as available headroom; the SLO-
  driven re-sweep belongs in P5.
