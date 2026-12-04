# ADR-0009 — Cloud appendix (FP8 / TensorRT-LLM / Triton): code + runbook, numbers deferred honestly

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P7 · **Evidence:** [`results/p7_cloud/RESULTS.md`](../../results/p7_cloud/RESULTS.md) + [`docs/p7-cloud-runbook.md`](../p7-cloud-runbook.md)

## Context
FP8, TensorRT-LLM at scale, and a 7B target are real parts of the production inference surface (and the
NVIDIA stack), but FP8 requires Hopper(sm90)/Ada(sm89) tensor cores. The study's RTX 3060 is Ampere(sm86):
it physically cannot execute FP8 or a competitive TensorRT-LLM build. The honest options were (a) skip
these, (b) fabricate/borrow numbers, or (c) ship runnable code + a runbook and label the numbers pending.

## Decision
1. **Deliver P7 as complete, runnable code on the proven harness + a step-by-step runbook**, with the
   numbers explicitly **PENDING a cloud run** — never presented as measured. `engines/trtllm_engine.py`
   implements the same `Engine` seam; `scripts/run_cloud_benchmark.py` reuses the identical
   bench/metrics/report layer, so a cloud run drops straight into the P0–P6 comparison.
2. **Scope P7 to what only a Hopper/Ada box can show:** FP8 vs INT4 vs fp16 on a 7B; vLLM-FP8 vs
   TensorRT-LLM-FP8; the speculative-decoding *redemption* on a large target; and the one empirical point
   that corrects the P6 sizing model.
3. **State hypotheses (from the research doc) separately from results**, so the reader never confuses a
   projected figure (TRT-LLM ~20–40% over vLLM; ~10k tok/s on H100) with a measured one.

## When this reverses
- The moment the runbook is executed on a rented GPU, the PENDING rows become measured numbers and this
  appendix becomes a normal results phase; the sizing model gets re-anchored on the real 7B datapoint.

## What we deliberately did NOT do
- Did not claim any FP8 / TensorRT-LLM number as measured on hardware that cannot produce it — the single
  most important honesty line in the whole study (an interviewer will probe "you said FP8 on a 3060?").
- Did not upgrade/contort the local stack to fake FP8 — the gap is a hardware fact, surfaced plainly.
- Did not build the full Triton tensorrtllm_backend deployment in-repo (it's a serving wrapper around the
  same engine) — the runbook points to NVIDIA's backend; the in-process TRT-LLM API is the equivalent
  measured path.
