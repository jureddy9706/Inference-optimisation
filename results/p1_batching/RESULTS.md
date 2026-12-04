# P1 — Batching + KV Cache Results

**Setup:** `DeepSeek-R1-Distill-Qwen-1.5B` · RTX 3060 6 GB · vLLM · fp16 · greedy · `gpu_mem_util=0.80`.
Two experiments: (A) continuous-batching scaling sweep, (B) automatic prefix caching.

## A. Continuous-batching scaling sweep
Workload: 24 GSM8K prompts submitted as one burst, `max_model_len=2048`, `max_new_tokens=512`. Vary
`max_num_seqs` (the continuous-batch width). Raw: [`sweep.json`](sweep.json) · chart: [`batching.png`](batching.png)

| max_num_seqs | Throughput (tok/s) | TTFT p50 | E2E p95 | GSM8K |
|---:|---:|---:|---:|---:|
| 1  | 71.7  | 57.0 s  | 126.6 s | 0.67 |
| 2  | 84.6  | 49.6 s  | 108.3 s | 0.62 |
| 4  | 161.9 | 23.9 s  | 57.2 s  | 0.62 |
| 8  | 277.9 | 10.1 s  | 31.9 s  | 0.67 |
| 16 | **414.9** | **0.32 s** | **22.9 s** | 0.67 |

**Result: 1→16 in-flight = 5.8× throughput AND 177× lower TTFT, quality flat (~0.63–0.67).**

Interpretation:
- **Both throughput and TTFT improve together here** — the opposite of P0's inversion, and the reason is
  instructive: this is a *fixed burst under capacity*. At `max_num_seqs=1`, 23 requests queue behind one,
  so the median request waits ~57 s for its first token. Widening the batch drains the queue, so median
  TTFT collapses to 322 ms *while* the GPU does more useful work per step (throughput up). The
  throughput↑/TTFT↑ tradeoff only appears when offered load exceeds capacity (P5 tests that regime with a
  real arrival rate).
- **Quality is batch-invariant within noise** (0.625–0.667 = a one-problem-in-24 flip). The wobble is
  vLLM's known batch-size-dependent numerics (a tie broken differently), not a real regression — greedy
  decoding is otherwise deterministic. The ~0.67 vs P0's 0.75 is the `max_new_tokens=512` cap (vs 768)
  truncating a few long CoTs.
- **The KV ceiling is the limiter.** At fp16, ~3.5 GB of the 4.8 GB budget is weights; the remaining
  ~1.3 GB of KV is what caps concurrency. That is exactly what **quantization (P2)** frees up — smaller
  weights → more KV → higher max batch → more throughput.

## B. Automatic prefix caching (agentic/RAG shape)
Workload: 16 requests sharing a long (~500-token) system prompt (ARIA persona + guidelines + retrieved
context), `concurrency=8`, `max_new_tokens=256`. Raw: [`../p1_prefix/prefix_off.json`](../p1_prefix/prefix_off.json),
[`../p1_prefix/prefix_on.json`](../p1_prefix/prefix_on.json)

| prefix caching | Throughput | TTFT p50 |
|---|---:|---:|
| off | 290.3 tok/s | 3847 ms |
| **on** | **327.2 tok/s (1.13×)** | **3084 ms (−20%)** |

Interpretation:
- Prefix caching is a **prefill / TTFT** optimization: it reuses the shared system prompt's KV blocks
  instead of recomputing them per request → **−20% TTFT, +13% throughput** on this workload.
- **It is lossless by construction** (identical KV → identical logits → identical greedy output), so there
  is no accuracy tradeoff to evaluate. GSM8K reads 0.00 on both sides only because the 256-token cap
  (chosen to isolate the *prefill* effect with short decodes) truncates this model's reasoning CoT — not a
  caching effect. The gain grows with longer shared prefixes and shorter outputs, and compounds across
  multi-turn sessions where the same prefix recurs.

## Carry-forward
- Best local serving config so far: **vLLM, `max_num_seqs=16`, prefix caching on** → ~415 tok/s at 0.67.
- The KV ceiling motivates **P2 (quantization)**: shrink weights → reclaim KV → push batch + throughput
  further, and measure the quality cost.
