# P5 — Agentic E2E @ SLO: the optimizations compound (fair, equal-concurrency comparison)

**Setup:** ARIA-style agentic workload — 24 concurrent requests, each = a long shared system prompt
(agent persona + guidelines + context) + a distinct GSM8K task. `DeepSeek-R1-Distill-Qwen-1.5B`, RTX 3060
6 GB, vLLM, greedy, `max_new_tokens=512`. **Concurrency held EQUAL** (`max_num_seqs=16` — the most fp16
fits on 6 GB; vLLM's nominal default of 256 OOMs the fp16 KV here). The only differences are the two
legitimate optimizations:
- **naive** — fp16, prefix caching **off** (vLLM's default for those two knobs)
- **optimized** — INT4-AWQ + prefix caching **on**

SLO: p95 end-to-end ≤ 30 s. Raw: [`agentic_slo.json`](agentic_slo.json).

| Config (both `max_num_seqs=16`) | Throughput | E2E p95 | GSM8K | 30 s SLO |
|---|---:|---:|---:|:--:|
| naive (fp16, prefix off) | 673.8 tok/s | 13.5 s | 0.50 | ✅ meets |
| **optimized** (INT4-AWQ + prefix) | **1131.7 tok/s** | **8.5 s** | 0.458 | ✅ meets |
| **gain** | **1.68×** | 1.6× lower | within noise | — |

## Interpretation (honest framing)

1. **Stacking INT4-AWQ + prefix caching at equal concurrency = 1.7× throughput → 40% lower $/token**, at
   quality within noise (0.50→0.458 = one problem at n=24, plus the known small INT4 cost). This is the
   *incremental* tuning win on top of already using vLLM.

2. **The big win is upstream: using a real serving engine at all.** P0's **13.7× (vLLM vs naive HF
   Transformers)** is the dominant, defensible jump — and it is *conservative*, because HF has no
   continuous batching, so its deficit widens with concurrency. The honest end-to-end story is therefore
   "13.7× from vLLM, then ~1.7× more from INT4 + prefix caching," not a single inflated multiple.

3. **Fairness note (important).** An earlier version of this phase compared the optimized config (c16) to a
   `max_num_seqs=4` "naive" baseline and reported 13.5× / an SLO miss→meet. That was a **strawman** — vLLM
   does not default to 4 — and it inflated the multiple. Corrected here to equal concurrency; both configs
   now meet the SLO, and the honest optimization multiple is 1.7×. (Recorded in ADR-0007.)

4. **INT4 has a further advantage not captured at equal concurrency:** its 2.6× KV headroom (P2) lets it
   run *more* concurrent requests than fp16 can fit. Under a heavier load than fp16's KV ceiling allows,
   the optimized config's lead widens beyond 1.7× — but stating that requires measuring at that higher
   concurrency, which fp16 cannot reach on 6 GB (a P7-cloud comparison).

## Carry-forward
Recommended local serving recipe: **INT4-AWQ + prefix caching** (1.7× over fp16 at equal concurrency,
40% cheaper, lower p95, preserved quality) on top of vLLM (13.7× over naive HF). P6 sizes it across GPUs;
P7 takes it to FP8/TensorRT-LLM on a 7B target where the bigger wins live.
