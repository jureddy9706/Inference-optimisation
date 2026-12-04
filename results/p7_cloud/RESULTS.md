# P7 — Cloud Appendix Results (FP8 · TensorRT-LLM · 7B)

> **STATUS: code complete · numbers PENDING a cloud run.** FP8 / TensorRT-LLM need a Hopper/Ada GPU; the
> study's RTX 3060 is Ampere and cannot run them. Execute [`../../docs/p7-cloud-runbook.md`](../../docs/p7-cloud-runbook.md)
> on a rented L40S/A100/H100 (~$3–15, 1–3 h) to fill the table below with measured numbers. **No number
> here is fabricated — the rows are labeled hypotheses from the research doc until the run replaces them.**

## Planned comparison — 7B target (`Qwen2.5-7B-Instruct`), to be measured
| Config | Throughput | TPOT | Quality | Status |
|---|---|---|---|---|
| vLLM fp16 | _measure_ | _measure_ | _measure_ | pending |
| vLLM **FP8** | _measure_ | _measure_ | _measure_ | pending |
| vLLM INT4-AWQ | _measure_ | _measure_ | _measure_ | pending |
| **TensorRT-LLM FP8** | _measure_ | _measure_ | _measure_ | pending |

**Hypotheses to confirm (from the research doc, NOT measured here):**
- FP8 ≈ near-BF16 quality at ~½ memory / ~2× throughput on a 7B (FP8 shines at ≥7B).
- TensorRT-LLM-FP8 ~**20–40%** higher throughput / lower latency than vLLM-FP8 after engine compilation.
- On an H100, TensorRT-LLM-FP8 reaches **10,000+ tok/s** (the figure the P6 sizing model projected ~11k).

## Speculative-decoding redemption (the P4 follow-up)
P4 found spec-decode *regressed* on the 1.5B target (small target → overhead dominates). On a **7B target**
with a 1.5B draft (or EAGLE-3), it should **win** (2–3× TPOT). To be measured here — this is the controlled
test of "spec-decode is a large-target technique."

## Sizing-model correction
Plug the measured 7B FP8 throughput back into [`../../bench/sizing.py`](../../bench/sizing.py) to replace
P6's bandwidth-only projection (which underestimates FP8/compute) with a real anchor.

## What is already complete (code, on the proven harness)
- [`engines/trtllm_engine.py`](../../engines/trtllm_engine.py) — TensorRT-LLM backend on the same Engine seam.
- [`scripts/run_cloud_benchmark.py`](../../scripts/run_cloud_benchmark.py) — fp16/FP8/AWQ/TRT-LLM on the 7B,
  reusing the identical bench/metrics/report layer (so results are directly comparable to P0–P6).
- The runbook (provision → install → run → collect → terminate).
