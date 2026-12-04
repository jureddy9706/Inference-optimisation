# ADR-0002 — Anchor model selection + the production metric taxonomy

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P0 (supersedes the 0.5B harness-validation anchor)

## Context
The first harness-validation run used `Qwen2.5-0.5B-Instruct`. It proved the pipeline end-to-end but is
too weak to make the *quality* axis meaningful (GSM8K exact-match ≈ 0.10 — i.e. the model, not the
optimization, dominates the quality signal). A serving-optimization study needs a model that (a) has
real **reasoning** behaviour so the speed/quality tradeoff is interesting and the TTFT-vs-decode story is
visible (long CoT), (b) **fits 6 GB**, and (c) is **served by the actual stack** (vLLM/TensorRT-LLM) —
an unsupported architecture would break the entire serving study.

## Options considered (6 GB, Ampere sm86)
| Model | Reasoning | Fits 6 GB | Served by current vLLM (0.6.6)? | Notes |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | no | yes (huge margin) | yes | harness validation only — too weak |
| **DeepSeek-R1-Distill-Qwen-1.5B** | **yes** | yes (~3 GB fp16 + capped KV) | **yes** (standard Qwen2 arch) | also a *distillation artifact* → ties P3 |
| Qwen3-1.7B / 4B (thinking) | yes | 1.7B yes / 4B needs 4-bit | yes | strong alternative |
| **LFM2.5-1.2B-Thinking** (Liquid) | **yes** (GSM8K 85.6) | yes (~0.9 GB) | **needs newer vLLM** (hybrid arch, day-zero on 2026 vLLM) | cross-architecture comparison |

## Decision
1. **Primary anchor: `DeepSeek-R1-Distill-Qwen-1.5B`.** Reasoning-capable, standard Qwen2 architecture so
   the installed vLLM serves it today, and it is *itself the output of a distillation pipeline* — which
   makes it a natural subject for the P3 distillation phase and the P2 quantization phase.
2. **Second anchor (cross-architecture): `LFM2.5-1.2B-Thinking`.** A Liquid hybrid (conv+attention) model
   that matches Qwen3-1.7B in thinking mode at ~0.9 GB. Adds a transformer-vs-liquid efficiency
   comparison. Risk: its architecture needs a newer vLLM than 0.6.6 — handled in "When it flips".
3. **KV cache must be capped** (`max_model_len=4096`): these reasoning models declare a 128k native
   context; vLLM pre-allocates KV for the full context and would OOM on 6 GB. 4096 fits prompt + ~1k CoT.

## The production metric taxonomy (enforced in `bench/metrics.py`)
Every run reports, per the NVIDIA / Anyscale / BentoML benchmarking guides:
- **Throughput** — system output tok/s and req/s (total tokens ÷ wall, under concurrency).
- **TTFT** — time to first token (prefill responsiveness).
- **TPOT / ITL** — time per output token = (E2E − TTFT)/(output_tokens − 1) (decode speed).
- **E2E latency** — request → last token.
- Each latency metric as a **distribution {mean, p50, p95, p99}**, not a single number.
- Plus the **quality anchor** (GSM8K exact-match) on the same run — speed is never reported alone.

## Consequences
- Quality numbers become meaningful (a 1.5B reasoning model solves a real fraction of GSM8K), so the
  P2/P3/P4 "did the optimization hurt accuracy?" question has signal.
- Runs are slower (reasoning emits long CoT); we use modest `n` and cap `max_new_tokens`.

## When this decision reverses
- **LFM2.5 on vLLM:** if the installed vLLM lacks the LFM2 architecture, we either bump vLLM to a version
  that includes it (preferred) or serve LFM2.5 via HF/transformers for the quality + HF-metrics columns
  and **explicitly label its vLLM support as version-gated** — never silently claim a vLLM number we
  didn't produce.
- If 6 GB proves too tight for a 1.5B reasoning model at useful concurrency, drop to Qwen3-1.7B or run
  the heavier configs in the P7 cloud appendix.

## What we deliberately did NOT do
- No 7B+ model locally (needs 4-bit just to load, leaving no KV room at useful context) — deferred to P7.
- No synthetic "tokens/sec" reported without TTFT/TPOT/quality alongside — the single-number trap.
