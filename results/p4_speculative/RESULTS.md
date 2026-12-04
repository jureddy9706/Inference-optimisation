# P4 — Speculative Decoding Results (when a famous technique is the WRONG tool)

**Setup:** single-stream (concurrency=1) decode-latency test on `Qwen2.5-1.5B-Instruct`, RTX 3060 6 GB,
vLLM 0.6.6, n=20 GSM8K, greedy. Three proposers: none (baseline), n-gram (`[ngram]`, k=5), draft model
(`Qwen2.5-0.5B-Instruct`, k=5). Raw: [`speculative.json`](speculative.json).

| Config | TPOT p50 | vs baseline | E2E p50 | GSM8K |
|---|---:|---:|---:|---:|
| **baseline** | 25.5 ms | 1.00× | 83.7 s | 0.50 |
| n-gram | 72.0 ms | **0.35× (2.8× slower)** | 203.6 s | 0.50 |
| draft 0.5B | 61.9 ms | **0.41× (2.4× slower)** | 186.9 s | 0.50 |

## Finding: speculative decoding REGRESSED decode by ~2.5× here — lossless but slower

Quality is identical (0.50 everywhere — speculation is provably lossless), but TPOT got **2.4–2.8× worse**.
The published "2–3× faster" did not materialise; on this setup speculation is the wrong tool. Three
compounding reasons, all expected:

1. **The target is small.** Speculative decoding amortises a *fixed* per-step overhead (run the proposer,
   then verify K tokens) against the cost of the target's forward pass. A 1.5B target's forward pass is
   already cheap, so the overhead dominates instead of being hidden. Spec-decode's gains scale with target
   size — it is a **large-model** technique (70B-class, where the draft is relatively free).
2. **Low acceptance on novel math tokens.** N-gram speculation proposes tokens copied from the prompt;
   GSM8K answers are *new* arithmetic, so almost nothing matches → near-zero acceptance, pure overhead.
   A 0.5B draft for a 1.5B target is too weak/too close in cost → low acceptance, little win.
3. **Immature runtime path.** vLLM 0.6.x's spec-decode disables some fast paths (eager fallback), adding
   overhead a 2026-era engine (EAGLE-3, vLLM V1) would not.

## Why this is a valuable result
A junior move is to bolt on speculative decoding because the blog says "2–3×" and ship the 2.5×
*regression*. The staff move is to **measure and recognise the technique is mis-applied here**: spec-decode
pays off only when **target is large AND draft acceptance is high AND the runtime is mature**. On a 1.5B
target / 6 GB / vLLM 0.6.6, none hold.

## When it flips (and where we test that)
- **Large target (7B+):** the draft becomes relatively free and the win returns — tested properly in
  **P7 (cloud)** with a 7B+ target and EAGLE/draft on a Hopper/Ada box.
- **High-acceptance proposer:** EAGLE-3 (feature-level draft, ~80% acceptance) instead of n-gram/weak
  draft.
- **Mature runtime:** vLLM V1 / TensorRT-LLM spec-decode (P7).

For *this* model on *this* hardware, the right single-stream latency lever is **INT4 quantization (P2)** —
which actually lowered TPOT — not speculation.
