# P6 — GPU Sizing & Capacity Planning

**Approach:** turn the *measured* RTX 3060 result into a capacity model — not a guess. Decode is
memory-bandwidth-bound, so per-GPU throughput is projected by HBM-bandwidth ratio; concurrency is the
KV-cache budget `(VRAM − weights − overhead) / (KV_per_token × context)`. Math lives in
[`bench/sizing.py`](../../bench/sizing.py) (6 unit tests). Anchor: P5 optimized = **1113.9 tok/s** on the
3060 (336 GB/s) with INT4-AWQ. Raw: [`sizing.json`](sizing.json).

| GPU | VRAM | HBM BW | Proj. throughput | Max concurrency @2k ctx | GPUs for 50 QPS | $/1M tok |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 (anchor, measured) | 6 GB | 336 GB/s | **1,114** | ~55 (measured KV) | — | — |
| L40S | 48 GB | 864 GB/s | ~2,864 | 841 | 9 | $0.10 |
| A100-80 | 80 GB | 2039 GB/s | ~6,760 | 1,426 | 4 | $0.07 |
| H100-80 | 80 GB | 3350 GB/s | ~11,106 | 1,426 | 3 | $0.08 |

*(50 QPS target, 512 output tokens/request, DeepSeek-R1-Distill-Qwen-1.5B INT4, 2k context.)*

## Validation (self-consistency against the measured anchor)
- **KV capacity:** the model's full-VRAM KV estimate for the 3060 is ~150k tokens; vLLM measured **113,280**
  at `gpu_mem_util=0.80` — and 113k/150k ≈ 0.76 ≈ the 0.80 budget minus overhead. The KV math reproduces
  the measured number. ✓
- **Throughput sanity:** the H100 projection (~11k tok/s) lands on the research doc's independently-reported
  "TensorRT-LLM 10,000+ tok/s on H100" figure — the bandwidth scaling is in the right ballpark. ✓

## How to read this (and its honest limits)
- **Concurrency is VRAM-bound, throughput is bandwidth-bound** — note A100 and H100 share the same max
  concurrency (both 80 GB) but H100 does ~1.6× the throughput (more HBM bandwidth). That is the right
  mental model for choosing a GPU: pick VRAM for *how many* requests, bandwidth for *how fast*.
- **The projections are first-order (bandwidth-scaled) and almost certainly UNDERESTIMATE the H100/A100**,
  because they ignore FP8 tensor cores and extra compute headroom that decode-bandwidth scaling can't see.
  That gap is exactly what **P7 measures** on a real Hopper/Ada box (FP8 + TensorRT-LLM) — the one
  empirical validation point this model is missing.
- Sizing starts from the **SLO** (P5) and the **arrival rate**; the closed-loop anchor is a per-GPU
  ceiling, so add headroom for bursty Poisson load before committing a fleet size.

## Deliverable
A reusable, unit-tested sizing calculator (`bench/sizing.py` + `scripts/run_sizing.py`) that converts a
single measured datapoint into a fleet-sizing and $/token answer across GPU types — the artifact a
Solutions Architect produces for a capacity/cost question.
