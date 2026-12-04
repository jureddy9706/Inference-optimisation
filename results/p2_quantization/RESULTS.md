# P2 — Quantization Results: fp16 vs INT4 (AWQ vs GPTQ-w4a16)

**Setup:** same reasoning model at three precisions · RTX 3060 6 GB · vLLM (Marlin INT4 kernels on
Ampere) · `gpu_mem_util=0.80`, `max_model_len=2048`, `max_num_seqs=8` · n=16 GSM8K · `max_new_tokens=512`
· greedy. Only the precision varies. Checkpoints: fp16 `deepseek-ai/…-1.5B`, AWQ
`casperhansen/…-awq`, GPTQ `neuralmagic/…-quantized.w4a16`. Raw: [`quant.json`](quant.json).

| Precision | Throughput | Δ vs fp16 | TPOT p50 | KV cache (tokens) | KV ×fp16 | GSM8K |
|---|---:|---:|---:|---:|---:|---:|
| **fp16** | 439.0 tok/s | 1.00× | 15.7 ms | 42,880 | 1.0× | 0.562 |
| **AWQ-int4** | 814.9 tok/s | **1.86×** | 9.0 ms | 113,280 | **2.6×** | 0.562 |
| **GPTQ-w4a16** | 826.6 tok/s | **1.88×** | 7.3 ms | 112,208 | **2.6×** | 0.688 |

## Interpretation

1. **INT4 buys ~1.9× throughput and ~2× faster decode (TPOT 15.7 → 7–9 ms)**, at fixed concurrency, from
   smaller weights → less HBM traffic per token + faster Marlin INT4 matmuls.

2. **The headline serving metric is the 2.6× KV-cache headroom.** At fp16, weights eat the budget and only
   42.9k KV tokens remain; INT4 frees that to 113k. This is the P1 carry-forward proven: *quantization's
   real payoff isn't only "smaller" — it's a 2.6× larger concurrency budget* (more in-flight requests /
   longer context on the same 6 GB). On a saturated server that converts to far more than the 1.9× seen
   here at concurrency 8.

3. **Quality is effectively lossless at 4-bit.** AWQ is identical to fp16 (0.562 = 0.562). GPTQ reads
   +0.125 (2 of 16 problems), which is **sample noise, not a real gain** — quantization removes
   information, it cannot add capability; on n=16 two borderline CoTs flipped favorably. The honest claim
   is "4-bit ≈ fp16 within the noise of a 16-problem set." A production decision would confirm on a
   200–500-problem held-out set (the rigor bar from the research doc) before shipping.
   - *Note on absolute numbers:* fp16's 0.562 here is lower than P0's 0.75 / P1's 0.67 only because each
     phase scores a different GSM8K subset (n=8 / 24 / 16) at a different token cap — absolute scores are
     not comparable across phases; **within P2 (identical subset + settings) the three are directly
     comparable**, which is the point.

## Decision carried forward
- **AWQ is the safe 4-bit serving default** (consistent, lossless here); GPTQ-w4a16 matched it on speed and
  KV. Either ~doubles throughput and the concurrency budget for free quality.
- INT4 + `max_num_seqs=16` + prefix caching is now the best local config; the freed KV makes higher
  concurrency feasible (re-sweepable). **P4 (speculative decoding)** targets the remaining decode latency
  for the single-stream case; **P3 (distillation)** targets the same goal from the model-size side.
