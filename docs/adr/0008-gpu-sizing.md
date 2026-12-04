# ADR-0008 — GPU sizing from a measured anchor (bandwidth-scaled, KV-bounded)

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P6 · **Evidence:** [`results/p6_sizing/RESULTS.md`](../../results/p6_sizing/RESULTS.md)

## Context
Capacity questions ("how many GPUs for N QPS at our SLO, and what's the $/token?") are core Solutions-
Architect work. The choices: (a) guess from vendor TOPS, (b) full load-test on every GPU (expensive), or
(c) a first-order model anchored on ONE real measurement and validated. We took (c).

## Decision
1. **Model decode throughput as bandwidth-linear and concurrency as KV-bounded**, anchored on the measured
   3060 number (1114 tok/s, INT4-AWQ). Projections: L40S ~2.9k, A100 ~6.8k, H100 ~11k tok/s; 3–9 GPUs for
   50 QPS; ~$0.07–0.10 / 1M tokens.
2. **Choose GPU by two axes:** VRAM for concurrency (how many requests), HBM bandwidth for throughput (how
   fast). A100 vs H100 have equal concurrency (both 80 GB) but H100 ~1.6× throughput.
3. **Always validate the model at one real point** before trusting a fleet size. The KV math reproduced the
   measured 3060 KV capacity (113k tokens at 0.80 util); the H100 throughput projection matched an
   independent published H100 figure.

## When this decision reverses / its known error
- **The model underestimates A100/H100** — bandwidth scaling ignores FP8 tensor cores and compute
  headroom. Treat projections as a *lower bound* for the big GPUs. **P7** measures the real Hopper/Ada
  number (FP8 + TensorRT-LLM) to correct the model.
- **Bursty arrival (Poisson) above service rate:** the anchor is a closed-loop ceiling. Size to the SLO
  under the real arrival process with headroom, not to peak closed-loop throughput.
- **Different model/architecture:** re-derive `KV_per_token` (GQA heads, layers) — it dominates concurrency.

## What we deliberately did NOT do
- Did not present projections as measurements — every non-3060 row is a labeled first-order estimate, and
  the one empirical validation point (cloud GPU) is explicitly deferred to P7.
- Did not model multi-node / tensor-parallel splitting of a model too big for one GPU (not needed for a
  1.5B; it's a documented extension).
