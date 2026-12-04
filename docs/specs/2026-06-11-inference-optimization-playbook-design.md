# Inference Optimization Playbook — Design & Spec (2026-06-11)

> **What this is.** A production-grade, **measured** study of LLM inference optimization: serving,
> batching, KV cache, quantization, distillation, speculative decoding, compiled runtimes, and GPU
> capacity sizing — built as a phased playbook where **every optimization is a delta vs a baseline with
> its quality tradeoff attached**. Resume framing: **personal/independent research project**.
> **Companion research + algorithm notes:** [`../research/inference-optimization-production-research-2026-06-11.md`](../research/inference-optimization-production-research-2026-06-11.md).
> **Workflow:** brainstorm (done) → this spec → `plan.md` → build phase-by-phase → live-validate → merge.

---

## 1. Goal & success criteria

**Goal.** Take a small LLM serving stack and drive measurable, defensible improvements across the full
optimization surface — so each result is a resume bullet and an interview answer backed by a number.

**Success = every claim is:**
1. **Reproducible** — a script produces a `report.json` + a chart; re-running reproduces it (within noise).
2. **Honest** — every number stamps **{GPU, model, precision, sample size, date}**; speed is **never**
   reported without the **quality** number on the same workload.
3. **A delta** — baseline → optimized, with % change and the tradeoff (VRAM / quality / latency).
4. **Decision-linked** — ties back to the research doc's decision logic ("we chose AWQ because …").

**Non-goals (YAGNI).** Not a training platform; not a general serving framework; not multi-node
distributed serving (sizing is *analysis + one validation point*). No FP8/TensorRT-LLM locally (cloud P7).

---

## 2. Architecture

```mermaid
flowchart TB
    subgraph HARNESS["bench/ — the measurement harness (the reusable core)"]
      LOADGEN["load generator\n(concurrency, arrival rate, warmup, N runs)"]
      METRICS["metrics collector\nthroughput · TTFT · ITL · p50/p95/p99 · VRAM · cost/1M"]
      QUALITY["quality harness\n(reuse GSM8K + held-out eval)"]
      REPORT["report writer → report.json + charts"]
    end
    subgraph ENGINES["engines/ — swappable serving backends (one seam)"]
      HF["HF Transformers (baseline)"]
      VLLMENG["vLLM (PagedAttention, batching, quant, spec-decode)"]
      TRTENG["TensorRT-LLM + Triton (cloud, P7)"]
    end
    subgraph WORKLOADS["workloads/"]
      MICRO["micro: fixed prompts (clean A/B)"]
      AGENTIC["agentic e2e: ARIA-style concurrent agent calls\n(shared system prompt → prefix caching)"]
    end
    WORKLOADS --> LOADGEN --> ENGINES --> METRICS --> QUALITY --> REPORT
    REPORT --> RESULTS["results/<phase>/ — committed reports + charts\n(the resume evidence)"]
```

**Design seams (testable in isolation):**
- `engines/` — every backend implements one `Engine` protocol (`generate(prompts, params) -> outputs +
  timings`). Swapping HF↔vLLM↔TRT changes one line. Mirrors ARIA's injectable-seam pattern.
- `bench/` — load-gen + metrics + report are independent units; unit-tested with a fake engine (no GPU).
- `workloads/` — micro vs agentic are data, not code paths.
- **Honesty stamp** is a shared dataclass written into every `report.json`.

---

## 3. Metrics (the vocabulary, defined once)

| Metric | Definition | Phase emphasis |
|---|---|---|
| **Throughput** | output tokens/sec (and req/sec) at a concurrency level | all |
| **TTFT** | time to first token (prefill latency) | P1 (batching), P7 |
| **ITL** | inter-token latency (decode step time) | P4 (spec-decode), P2 |
| **p50/p95/p99** | latency percentiles under load | all (SLO phases P5/P6) |
| **VRAM** | peak GPU memory used | P2 (quant), P6 (sizing) |
| **Quality** | GSM8K accuracy / held-out score on the *same* workload | P2/P3/P4 (every lossy change) |
| **Cost/1M tokens** | derived: GPU $/hr ÷ measured throughput | P5/P6 (the business number) |

Rigor: **warmup runs discarded**, ≥3 measured runs, report median + p95, fixed seeds, identical decode
params across A/B, batch/concurrency swept not single-point.

---

## 4. Anchor models & workloads

- **Models (Qwen2.5 family — continuity with the ARIA flywheel):** `Qwen2.5-0.5B-Instruct` (local
  primary), `Qwen2.5-1.5B-Instruct` (local teacher / spec-decode target), `Qwen2.5-7B-Instruct` (cloud P7).
- **Quality task:** reuse the existing **GSM8K** harness from ARIA's flywheel so every speed gain is
  plotted against a real accuracy number.
- **Agentic workload (P5):** replay ARIA-style concurrent agent calls with a shared long system prompt
  (exercises prefix caching) at a target SLO.

---

## 5. The phases (each = report + chart + resume bullet)

| Phase | Build | Earns (measured) | Local/Cloud |
|---|---|---|---|
| **P0 Harness + baseline** | `bench/` + `engines/HF` + `engines/vLLM`; baseline throughput/latency | harness, vLLM, tok/s, TTFT, percentiles | Local |
| **P1 Batching + KV cache** | continuous-vs-static curves; sweep `max_num_seqs`/`gpu_mem_util`/`max_num_batched_tokens`; prefix caching + chunked prefill; KV memory accounting | **continuous batching, KV cache, PagedAttention, prefix caching** | Local |
| **P2 Quantization** | FP16 vs INT4 **AWQ** vs INT4 **GPTQ**: VRAM/throughput/GSM8K tradeoff curve | **quantization (AWQ/GPTQ/INT4)** | Local |
| **P3 Distillation** | logit-based distill 1.5B→0.5B on a task; quality-retention vs latency/cost | **knowledge distillation (logit/KL)** | Local |
| **P4 Speculative decoding** | n-gram (zero-VRAM) + draft-model; speedup + **acceptance rate** | **speculative decoding** | Local (draft maybe cloud) |
| **P5 Agentic e2e + SLO** | serve ARIA workload under concurrency; optimize to a p95 SLO; cost/throughput win | agentic serving, **SLO**, cost/1M, ties to ARIA | Local |
| **P6 GPU sizing** | KV-math + roofline sizing calculator; #GPUs for target QPS@SLO across L40S/A100/H100; validate 1 point | **GPU cluster sizing, capacity planning** | Local + 1 cloud point |
| **P7 Cloud appendix** | rent L40S/A100: **FP8**, **TensorRT-LLM** engine + **Triton** serve, 7B model; vLLM-vs-TRT head-to-head | **FP8, TensorRT-LLM, Triton** | Cloud |

Each phase: spec the EARS-style requirement → build behind the `Engine`/`bench` seams → **run live on the
GPU** → write `results/<phase>/report.json` + chart → one-line resume bullet derived from the real delta.

---

## 6. Repo layout

```
inference-optimization-mastery/
  README.md                       # opens on the architecture diagram + headline results table
  docs/
    research/  inference-optimization-production-research-2026-06-11.md   # algorithm notes (done)
    specs/     2026-06-11-inference-optimization-playbook-design.md       # this file
    plan.md                       # implementation plan (next step)
  bench/        loadgen.py  metrics.py  report.py  quality.py
  engines/      base.py  hf_engine.py  vllm_engine.py  trtllm_engine.py
  workloads/    micro.py  agentic.py
  results/      p0_baseline/ ... p7_cloud/        # committed reports + charts (resume evidence)
  scripts/      run_phase.py  sizing_calc.py
  tests/        test_bench.py  test_engines.py     # GPU-free unit tests (fake engine)
  requirements.txt / pyproject.toml
```

---

## 7. Risks & mitigations

| Risk | Mitigation |
|---|---|
| 6 GB OOM on bigger configs | small models (0.5B/1.5B); `gpu_mem_util` guard; push 7B/FP8/multi-GPU to cloud P7 |
| WSL2 GPU quirks (vLLM/TRT build) | pin known-good versions; TRT-LLM done on a clean rented box, not WSL2 |
| Speculative draft+target won't fit 6 GB | n-gram path is the zero-VRAM baseline; quantize draft; else cloud |
| Numbers not reproducible / noisy | warmup + ≥3 runs + percentiles + fixed seeds; commit raw `report.json` |
| Over-claiming (the resume risk) | honesty stamp on every report; quality always reported with speed; cloud results labeled |
| Scope creep | phases are independent; ship/showcase after each; stop when satisfied |

---

## 8. Definition of done (per phase & overall)

**Per phase:** EARS requirement met · runs live on real GPU · `report.json` + chart committed · GPU-free
unit tests green · a defensible resume bullet written from the measured delta.

**Overall:** README headline table of measured improvements · research doc cross-links each result to its
decision logic · resume bullets + interview notes assembled · honest local-vs-cloud labeling throughout.
