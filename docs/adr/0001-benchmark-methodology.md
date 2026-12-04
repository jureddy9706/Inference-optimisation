# ADR-0001 — Benchmark methodology: baseline-relative, quality-anchored, provenance-stamped

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P0

## Context
This study compares inference-optimization techniques whose vendors all advertise large speedups
("3.1× throughput", "2–3× with speculative decoding") measured on *their* hardware, *their* model, and
often *without* a quality number. Reused uncritically, those figures are not evidence — they are
marketing. We are running on a single RTX 3060 (6 GB, Ampere sm86) in WSL2, a very different regime from
the H100/A100 the published numbers assume. We need a measurement discipline that produces claims an
NVIDIA Solutions-Architect interviewer cannot puncture.

## Decision
Every result in this repo obeys four rules, enforced in code (`bench/report.py::write_report` requires
both a speed summary and a quality dict):

1. **Baseline-relative.** A number is meaningless alone; we always report `optimized vs baseline` on the
   *same workload* and quote the delta (× or %), not the absolute.
2. **Quality-anchored.** No speed number is ever reported without a quality number (GSM8K exact-match)
   from the same run. A 3× speedup that drops accuracy 10 points is a regression, not a win.
3. **Provenance-stamped.** Every `report.json` carries a `HonestyStamp {gpu, model, precision, engine,
   n_runs, date}`. A number without provenance does not get committed.
4. **Reproducible.** Greedy decode (temperature 0), fixed seeds, identical decode params across an A/B,
   warmup runs discarded, ≥3 measured runs, percentiles (p50/p95/p99) not single points.

## Consequences
- Our headline numbers will be *smaller* than vendor numbers (small model, small GPU) — and far more
  defensible, because each is reproducible from a committed script + report.
- The quality anchor catches the failure mode that kills naive optimization work: trading accuracy for
  speed without noticing.

## When this decision reverses
- If we ever serve real traffic, **wall-clock under a Poisson arrival process** (not closed-loop
  concurrency) becomes the honest load model, and tail latency under bursty load matters more than mean
  throughput. The closed-loop loadgen here is correct for *comparing techniques*, not for *capacity SLA*.
- For generative/agentic quality, exact-match GSM8K is a proxy; a real deployment would add an
  LLM-judge rubric and task-specific evals (deferred — see the research doc's eval taxonomy).

## What we deliberately did NOT do
- No reuse of vendor benchmark numbers as our own results.
- No micro-optimizing the harness itself (YAGNI) — the GPU dominates wall time; harness overhead is in
  the noise and we measure it once (P0) rather than continuously.
