# Cross-Architecture — Liquid LFM2 (hybrid) vs DeepSeek (transformer)

**Question:** the whole study uses transformer models; does a *different architecture* change the
inference-optimization calculus? The Liquid **LFM2** family replaces most attention layers with gated
short-convolution layers. We compare `LFM2.5-1.2B-Thinking` (hybrid) against `DeepSeek-R1-Distill-Qwen-1.5B`
(full transformer) — both small reasoning models.

## KV-cache efficiency (computed from the real model configs — reproducible, no GPU)
[`cross_arch_kv.json`](cross_arch_kv.json) · script: [`../../scripts/analyze_cross_arch.py`](../../scripts/analyze_cross_arch.py)

| Model | Layers | KV/token | Max concurrency @4k ctx (6 GB) |
|---|---|---:|---:|
| DeepSeek-1.5B (transformer) | **28 attention** | 28,672 B | 36 |
| LFM2.5-1.2B (Liquid hybrid) | **6 attention + 10 conv** | 12,288 B | 85 |

**LFM2 uses 2.33× less KV/token → 2.36× more concurrency at equal VRAM.** Why: only the 6 attention layers
maintain a per-token KV cache; the 10 conv layers carry a small **fixed-size** state. Crucially that state
is **O(1) in sequence length**, whereas attention KV grows **O(seq_len)** — so LFM2's memory advantage
*widens* with longer context (the regime where transformer KV cache dominates and becomes the bottleneck,
per the research doc). This is the architectural reason Liquid markets LFM2 for on-device / long-context.

## Quality
- LFM2.5-1.2B-Thinking: **GSM8K 85.6** (Liquid's published figure; *not* re-measured here — see gating
  below). It matches/exceeds Qwen3-1.7B in thinking mode at ~0.9 GB.
- DeepSeek-R1-Distill-Qwen-1.5B: measured 0.68 on our n=100 GSM8K test (P3). *(Absolute scores aren't
  directly comparable — different prompts/subset — but both are genuine small reasoning models.)*

## Honest gating: the live GPU serving comparison is driver-blocked on this box
LFM2 needs **vLLM ≥ 0.22 + transformers ≥ 5**, which ship **torch built for CUDA 13.0** (`torch 2.11+cu130`)
and require GPU driver **≥ 580 (CUDA 13)**. This machine's driver is **566.07 = CUDA 12.7**, and *no* torch
build satisfies both "new enough for LFM2" and "old enough for driver 12.7." So LFM2 **loads its config and
runs on CPU, but cannot serve on this GPU** — the engine errors with *"NVIDIA driver too old (found 12070)."*
This is the same class of hardware gate as P7 (FP8 needs Hopper/Ada): real, surfaced plainly, not worked
around. **To measure live throughput/TTFT/TPOT for LFM2 vs DeepSeek on the same engine, run on a box with
driver ≥ 580** (any recent cloud GPU) — `scripts/run_cross_arch.py` is written and ready for that.

## Takeaway
A staff-level point the all-transformer study would otherwise miss: **architecture is itself an
inference-optimization lever.** A hybrid conv/attention model gets ~2.3× the KV-cache efficiency (more at
long context) *for free*, before any quantization or batching — orthogonal to, and stackable with, every
technique in P0–P7.
