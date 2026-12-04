# Inference Optimization — Production Research, Decision Logic & Algorithm Notes (2026-06-11)

> **Purpose.** Pin the **production-quality techniques + libraries** for LLM inference optimization
> (serving · batching · KV cache · quantization · distillation · speculative decoding · compiled
> runtimes · capacity sizing), with the **decision logic** ("which condition → which algorithm") and
> **per-algorithm explanations** that double as **interview-ready notes**. Companion to the design spec
> [`2026-06-11-inference-optimization-playbook-design.md`](../specs/2026-06-11-inference-optimization-playbook-design.md).
> **Method:** plain inline research (6 live searches, cited in §10) — never from memory.
> **Hardware reality (the constraint that shapes everything):** RTX 3060 Laptop, **6 GB VRAM**, compute
> capability **8.6 (Ampere)**, torch 2.4.1/CUDA 12.1, WSL2 → see the feasibility map (§9).

---

## 1. The mental model: where the time and memory actually go

LLM inference is **two phases with opposite bottlenecks** — every optimization targets one or both:

```mermaid
flowchart LR
    subgraph PREFILL["PREFILL (process the prompt)"]
      P1["all prompt tokens in ONE forward pass\nlarge matmuls → COMPUTE-bound\n(GPU FLOPs saturated)"]
    end
    subgraph DECODE["DECODE (generate tokens, one at a time)"]
      D1["1 token per forward pass\nre-reads ALL weights + KV each step\n→ MEMORY-BANDWIDTH-bound\n(GPU idle waiting on HBM)"]
    end
    PREFILL -->|"first token (TTFT)"| DECODE
    DECODE -->|"each next token (ITL)"| DECODE
```

| Phase | Bottleneck | Metric it drives | What helps |
|---|---|---|---|
| **Prefill** | Compute (FLOPs) | **TTFT** (time-to-first-token) | chunked prefill, prefix caching, bigger batch |
| **Decode** | Memory bandwidth | **ITL** (inter-token latency), throughput | quantization, **batching** (amortize weight reads), KV-cache mgmt, speculative decoding |

> **The single most important fact:** decode is memory-bandwidth-bound, so the GPU is *idle* most of
> the time generating one token. **Batching fills that idle time** — which is why continuous batching
> (not quantization) is usually the biggest single throughput win. ([Anyscale: 23× aggregate throughput
> from continuous batching](https://docs.anyscale.com/llm/serving/parameter-tuning))

---

## 2. The optimization decision tree (the heart — *which technique, when*)

```mermaid
flowchart TB
    START["Inference too slow / too expensive"] --> Q1{"What's the symptom?"}

    Q1 -->|"low throughput,\nGPU underutilized"| BATCH["▶ Continuous batching FIRST\n(raise max_num_seqs, gpu_mem_util)\nbiggest win, zero quality cost"]
    Q1 -->|"OOM / can't fit model\nor enough concurrency"| MEM{"weights or KV the problem?"}
    Q1 -->|"high TTFT\n(long prompts)"| PREFILL["▶ chunked prefill + prefix caching\n(shared system prompts / chat history)"]
    Q1 -->|"high ITL\n(token-by-token too slow)"| ITL{"latency-critical, low concurrency?"}

    MEM -->|"weights"| WQ["▶ Weight quantization\nINT4 AWQ (default) / GPTQ\nFP8 if Hopper/Ada"]
    MEM -->|"KV cache\n(long context / high concurrency)"| KVQ["▶ KV-cache quant (FP8 KV)\n+ GQA model + PagedAttention"]

    ITL -->|"yes"| SPEC["▶ Speculative decoding\n(draft model / n-gram / EAGLE)\n2-3× speedup, same output"]
    ITL -->|"no (throughput matters more)"| BATCH

    START --> Q2{"Narrow, high-volume task?\nbig model overkill?"}
    Q2 -->|"yes"| DIST["▶ Knowledge distillation\nteacher → small student\n~90% cost cut for the task"]

    START --> Q3{"committed to NVIDIA GPUs,\nneed the last 20-40%?"}
    Q3 -->|"yes, will pay compile cost"| TRT["▶ TensorRT-LLM (+Triton)\ncompiled engine, FP8, in-flight batching"]
    Q3 -->|"no, want fast iteration"| VLLM["▶ vLLM (PagedAttention, default)"]

    BATCH & WQ & KVQ & PREFILL & SPEC & DIST & TRT & VLLM --> COMPOUND["Techniques COMPOUND:\nstack them → 60-80% total cost cut\n(measure each delta + quality tradeoff)"]
```

**The discipline (mirrors the fine-tune decision gate):** *measure the baseline first, change one thing,
re-measure, keep the quality number attached.* Most "we need TensorRT-LLM" is actually "we never tuned
`max_num_seqs`." Optimize in **cheapest-first order**: batching → KV/prefix → quantization → spec-decode
→ compiled runtime → distillation.

---

## 3. Serving & scheduling — continuous batching, PagedAttention, prefix caching

### 3.1 Static vs dynamic vs **continuous** batching

```mermaid
flowchart TB
    subgraph STATIC["Static batching (naive)"]
      S["batch of N starts together\n→ ALL wait for the SLOWEST to finish\n→ GPU idles as sequences complete"]
    end
    subgraph CONT["Continuous (in-flight) batching"]
      C["per-ITERATION scheduling:\na finished sequence EXITS the batch,\na queued request ENTERS immediately\n→ GPU stays saturated"]
    end
    STATIC -->|"2-24× throughput"| CONT
```

Continuous batching schedules **at every decode iteration**, not per-request — the instant one sequence
emits EOS, its slot is handed to a waiting request. This is why throughput jumps 2–24× over static
batching ([vLLM PagedAttention enables up to 24× higher serving throughput](https://docs.vllm.ai/en/stable/configuration/optimization/)).

### 3.2 PagedAttention — the KV cache as virtual memory

The KV cache is the per-request memory of all past key/value vectors (so decode doesn't recompute
attention). Naively it needs one **contiguous** block per request sized to *max* length → massive
fragmentation and waste. **PagedAttention** allocates KV in small fixed **pages** on demand (like OS
virtual memory), eliminating fragmentation and lifting memory utilization **2–4×** — which directly buys
more concurrent requests. ([vLLM design: prefix caching & paged KV](https://docs.vllm.ai/en/stable/design/prefix_caching/))

### 3.3 Automatic Prefix Caching (APC) & chunked prefill

- **APC:** when requests **share a prefix** (a system prompt, few-shot examples, chat history), vLLM
  caches that prefix's KV blocks and **reuses** them instead of recomputing — **400%+ utilization** on
  standardized prompts ([vLLM APC](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)).
  *This is huge for agentic/RAG workloads* — every agent call repeats the same long system prompt.
- **Chunked prefill:** splits a long prompt's prefill into chunks interleaved with ongoing decodes, so
  one big prompt doesn't stall everyone's token stream — **prioritizes decode, trades TTFT for ITL**
  stability. Default-on in vLLM V1.

### 3.4 The four knobs that matter (vLLM)

| Knob | Default (V1) | Raise it to… | Cost |
|---|---|---|---|
| `gpu_memory_utilization` | 0.90 | give KV cache more room → more concurrency (→0.95) | OOM risk |
| `max_num_seqs` | 1024 | more sequences/batch → throughput (2048/4096) | more KV/activation memory |
| `max_num_batched_tokens` | — | **>8192** → throughput & TTFT; **small (2048)** → better ITL | TTFT↔ITL tradeoff |
| `enable_prefix_caching` | on | reuse shared prefixes | none for shared-prefix workloads |

Sources: [vLLM Optimization & Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/),
[Red Hat: practical vLLM tuning](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning).

---

## 4. Quantization — the algorithms and *when to pick which*

Quantization stores weights (and optionally KV/activations) in fewer bits → less memory + less HBM
traffic (→ faster decode). The art is **which weights to protect** so quality holds.

```mermaid
flowchart TB
    Q{"Quantization need?"} --> WHERE{"quantize what?"}
    WHERE -->|"weights"| BITS{"how many bits / which method?"}
    WHERE -->|"KV cache"| FP8KV["FP8 KV cache — halves KV memory\n(needs Hopper/Ada for FP8 compute;\nINT8 KV on Ampere)"]
    BITS -->|"8-bit, zero-effort"| BNB8["bitsandbytes INT8\nplug-and-play, no calibration,\nJIT dequant (slower kernels)"]
    BITS -->|"4-bit, SERVING default"| AWQ["AWQ (activation-aware)\nprotect ~1% salient weights\nby activation magnitude\n→ fastest 4-bit, tight 1.3-1.8pt drop"]
    BITS -->|"4-bit, squeeze last %"| GPTQ["GPTQ (Hessian/OBQ)\n2nd-order error compensation\nper weight → sometimes higher\nper-model peak accuracy"]
    BITS -->|"4-bit for TRAINING"| NF4["NF4 (QLoRA, bitsandbytes)\n4-bit base + LoRA adapter\n(this is what ARIA's flywheel uses)"]
```

### 4.1 The algorithms (interview explanation)

- **bitsandbytes (LLM.int8 / NF4):** load-time PTQ, **no calibration set**. Decomposes outlier features
  to keep INT8 accuracy; NF4 is a 4-bit "normal-float" datatype tuned for normally-distributed weights.
  JIT-dequantizes during the matmul → simplest, but slower kernels than true integer math. **Use for:
  fine-tuning (QLoRA) — the only option that trains.**
- **GPTQ:** post-training, layer-by-layer. Uses **approximate second-order info (the Hessian of the
  loss)** to decide which rounding errors matter, then **compensates each weight's error across the row**
  before quantizing the next (OBQ-style). Needs a small calibration dataset; slower to produce. **Use
  for: squeezing the last 1–2 points of accuracy; pairs with Marlin kernels for speed.**
- **AWQ (Activation-aware Weight Quantization):** observes **activations** on a calibration set to find
  the **~1% "salient" weights** (those multiplying large activations) and scales to protect them; the
  rest go to 4-bit. **Faster at runtime than GPTQ, tighter/consistent quality drop. → the safe 4-bit
  serving default.**
- **FP8:** 8-bit floating point (E4M3/E5M2). Near-BF16 quality at ~half memory/bandwidth, but **requires
  Hopper (sm90) or Ada (sm89)** tensor cores — **NOT available on Ampere sm86** (so it's a cloud-only
  technique for us).

### 4.2 Decision table (from live benchmarks)

| Method | Bits | Calibration | Runtime speed | Quality drop (4-bit, 70B-class) | When |
|---|---|---|---|---|---|
| bitsandbytes | 8/4 | none | slowest (JIT) | low @8-bit | quick start; **fine-tuning** |
| GPTQ | 4 | small set | fast (+Marlin) | within **~1.9 pt** MMLU-Pro | last-% accuracy, per-model peak |
| AWQ | 4 | small set | **fastest 4-bit** (~3.1× vs FP16, −75% VRAM) | within **~1.6 pt**, consistent | **serving default** |
| FP8 | 8 | none/scale | fast | near-BF16 | **Hopper/Ada only** |

> Rule (from [Microsoft DS guide](https://medium.com/data-science-at-microsoft/a-practical-guide-to-int4-quantization-for-slms-gptq-vs-awq-olive-and-real-world-results-2f63d6963d1d)
> & [Spheron AWQ guide](https://www.spheron.network/blog/awq-quantization-guide-llm-deployment/)):
> **"AWQ at 4-bit is the safest default for serving; benchmark GPTQ when chasing the last few percent."**

---

## 5. Speculative decoding — 2–3× faster, *same output distribution*

**Why it works:** decode is memory-bound, so a single forward pass has spare compute. A cheap **draft**
proposes K tokens; the expensive **target verifies all K in ONE parallel pass** and accepts the longest
correct prefix. Verified tokens are *exactly* what the target would have produced → **lossless**.

```mermaid
flowchart TB
    X["context"] --> DRAFT["draft proposes K tokens y1..yK\n(cheap: small model / n-gram / extra heads)"]
    DRAFT --> VERIFY["target runs ONE parallel pass over y1..yK\n→ gets its own prob for each position"]
    VERIFY --> ACC["accept/reject per token (rejection sampling):\naccept y_i while target agrees;\non first reject, resample that token & stop"]
    ACC -->|"acceptance ~70-80% → fewer target passes"| X
    ACC -.->|"target verifies in parallel → output\nIDENTICAL to plain decoding"| VERIFY
```

| Draft method | What the draft is | Pros / cons |
|---|---|---|
| **Draft model** | a small separate model (e.g. 0.5B for a 7B target) | high acceptance; needs VRAM for 2 models |
| **N-gram / lookahead** | cached n-grams from the generation so far | zero extra model; great for repetitive/RAG text |
| **Medusa** | extra decoding **heads** + tree attention | no separate model; trains heads |
| **EAGLE / EAGLE-3** | feature-level autoregressive draft head | **~80% acceptance**, state-of-the-art speedup |

Sources: [Introl: speculative decoding 2–3×](https://introl.com/blog/speculative-decoding-llm-inference-speedup-guide-2025),
[PremAI 2026](https://blog.premai.io/speculative-decoding-2-3x-faster-llm-inference-2026/). **Key metric:
acceptance rate** — higher = fewer expensive target passes = more speedup. On 6 GB, draft+target both fit
only if small/quantized (a P4 risk; n-gram is the zero-VRAM fallback).

---

## 6. Knowledge distillation — make a small model do the big model's job

**Goal:** transfer a teacher's capability to a smaller **student** → 90% cost cut for a *narrow* task,
at lower latency. Three families, increasing fidelity:

```mermaid
flowchart TB
    subgraph A["Response-based (hard-label / SFT-on-teacher-outputs)"]
      A1["teacher GENERATES answers → student SFTs on them\nsimplest; black-box teacher OK"]
    end
    subgraph B["Logit-based (soft labels)"]
      B1["match student dist to teacher dist per token\nloss = KL(P_teacher ‖ P_student)\nricher signal than hard labels"]
    end
    subgraph C["On-policy (MiniLLM / GKD)"]
      C1["student samples ITS OWN trajectory;\nteacher scores each token (reverse-KL)\n→ fixes train/inference mismatch"]
    end
    A1 -->|"more faithful"| B1 -->|"fixes exposure bias"| C1
```

### 6.1 The objectives (interview explanation)

- **Forward KL** `KL(P_teacher ‖ P_student)` — "cover everything the teacher does"; student spreads mass,
  can be **mode-covering** (hedgy).
- **Reverse KL** `KL(P_student ‖ P_teacher)` — "only say what you're sure the teacher would" →
  **mode-seeking**, sharper; **MiniLLM** showed reverse-KL better captures generative tasks
  ([MiniLLM, arXiv:2306.08543](https://arxiv.org/abs/2306.08543)).
- **On-policy distillation:** the student trains on **its own sampled outputs** with per-token teacher
  guidance — eliminates the exposure bias of training only on teacher text it would never generate. The
  current frontier ([Thinking Machines: On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/),
  [Survey, arXiv:2604.00626](https://arxiv.org/html/2604.00626v1)).

**ARIA tie-in:** our flywheel already does **response-based SFT** on curated good trajectories — that
*is* the simplest distillation. The new project adds **logit-based** distillation (a distinct, higher-
fidelity technique) and measures the quality-retention vs latency/cost win.

---

## 7. Compiled runtimes — vLLM vs TensorRT-LLM vs Triton

```mermaid
flowchart LR
    REQ["request"] --> TRITON["Triton Inference Server\n(serving layer: batching, routing,\nmulti-model, metrics)"]
    TRITON --> ENGINE{"backend engine"}
    ENGINE -->|"fast iteration, Python,\nPagedAttention"| VLLM["vLLM"]
    ENGINE -->|"compiled CUDA engine,\nkernel fusion, FP8,\nin-flight batching"| TRT["TensorRT-LLM\n(NVIDIA, GPU-specific build)"]
```

| | vLLM | TensorRT-LLM |
|---|---|---|
| Setup | minimal, runs anywhere | **compile an engine per GPU/model/precision** |
| Throughput | strong (PagedAttention, chunked prefill, spec-decode, FP8) | **~20–40% higher after compilation** |
| Latency (70B FP8, H100) | ~85–95 tok/s @b8, p95 ~450ms | **~110–130 tok/s, p95 ~350ms** |
| FP8 | yes (Hopper/Ada) | yes + FP8 attention |
| Best for | fast iteration, portability | **committed NVIDIA stack, last 20–40%, served behind Triton** |

Sources: [MarkTechPost deep comparison](https://www.marktechpost.com/2025/11/19/vllm-vs-tensorrt-llm-vs-hf-tgi-vs-lmdeploy-a-deep-technical-comparison-for-production-llm-inference/),
[Spheron H100 benchmarks](https://www.spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks/),
[GMI Cloud runtime decision](https://www.gmicloud.ai/en/blog/vllm-vs-tensorrt-llm-vs-triton).
**Takeaway for the SA role:** *vLLM to ship fast; TensorRT-LLM + Triton when you've committed to NVIDIA
and need the last 20–40% — and you accept a per-(GPU,model,precision) compile step.*

---

## 8. Capacity planning — the KV-cache math behind GPU sizing

**Total inference VRAM** = weights + KV cache + activations + overhead + fragmentation buffer.

```
KV_cache_bytes = 2 (K and V) × num_layers × seq_len × num_kv_heads × head_dim × elem_bytes × batch
                 (head_dim = hidden / num_attn_heads ; elem_bytes = 2 for FP16, 1 for FP8/INT8 KV)
```

Rules of thumb (cited): **~2.6 GB per 1K tokens per concurrent request for a 70B model**; size total VRAM
as **weights × 1.3–1.5** (moderate) to **×1.5–2** (high-concurrency/long-context). **GQA** (grouped-query
attention) shrinks `num_kv_heads` → big KV savings; **FP8/INT8 KV** halves `elem_bytes`.

```mermaid
flowchart TB
    SLO["Target: QPS @ p95 latency SLO,\ncontext length L, model M"] --> MEASURE["measure on 1 GPU:\ntok/s per request, max concurrency\nbefore p95 breaches SLO"]
    MEASURE --> KVMATH["KV math: max concurrent reqs\n= (VRAM − weights − overhead) / KV_per_req(L)"]
    KVMATH --> EXTRAP["extrapolate to A100/L40S/H100\nby VRAM + bandwidth ratio"]
    EXTRAP --> NGPU["#GPUs = ceil(target_QPS / per_GPU_QPS)\n+ headroom for peak"]
    NGPU --> VALIDATE["validate ONE point on a rented GPU\n(don't trust pure math)"]
```

Sources: [KV cache memory calc](https://mbrenndoerfer.com/writing/kv-cache-memory-calculation-llm-inference-gpu),
[BentoML GPU memory](https://www.bentoml.com/blog/what-is-gpu-memory-and-why-it-matters-for-llm-inference),
[Spheron GPU memory for LLMs](https://www.spheron.network/blog/gpu-memory-requirements-llm/).

---

## 9. Hardware feasibility map — what runs on the RTX 3060 (6 GB, sm86) vs cloud

| Technique | Local 6 GB (sm86)? | Notes |
|---|---|---|
| vLLM baseline + continuous batching | ✅ | 0.5B/1.5B models fit; real throughput curves |
| KV cache / PagedAttention sweeps | ✅ | the knobs in §3.4 are all measurable |
| Prefix caching, chunked prefill | ✅ | shines on the agentic/RAG workload |
| INT4 **AWQ / GPTQ** | ✅ | Ampere supported; quality-vs-speed curve |
| INT8 KV cache | ✅ | FP8 KV needs Hopper/Ada |
| Knowledge distillation (logit-based) | ✅ | 1.5B teacher → 0.5B student, small task |
| Speculative decoding | ⚠️ | n-gram ✅ zero-VRAM; **draft-model** tight on 6 GB (quantize or cloud) |
| **FP8** | ❌ | **needs Hopper(sm90)/Ada(sm89)** → cloud (P7) |
| **TensorRT-LLM** engine + **Triton** | ⚠️→cloud | builds on Ampere but tight; do it cleanly on a rented L40S/A100 (P7) |
| 7–8B model, **multi-GPU** sizing | ❌→cloud | rent for the validation point (P7) |

**Conclusion:** P0–P6 produce **real measured numbers locally**; P7 rents an L40S/A100 for a few hours to
add FP8, TensorRT-LLM/Triton, a 7B model, and the multi-GPU sizing validation point. Every report stamps
**which GPU produced which number** (honesty guardrail).

---

## 10. Sources (live, 2026-06-11)
- vLLM tuning & memory: [Optimization & Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) · [Conserving Memory](https://docs.vllm.ai/en/latest/configuration/conserving_memory/) · [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) · [Anyscale parameter tuning](https://docs.anyscale.com/llm/serving/parameter-tuning) · [Red Hat vLLM tuning](https://developers.redhat.com/articles/2026/03/03/practical-strategies-vllm-performance-tuning)
- Quantization: [Rohan Paul: GPTQ/AWQ/bnb/HQQ](https://www.rohan-paul.com/p/quantization-methods-for-large-language) · [Microsoft DS: INT4 GPTQ vs AWQ](https://medium.com/data-science-at-microsoft/a-practical-guide-to-int4-quantization-for-slms-gptq-vs-awq-olive-and-real-world-results-2f63d6963d1d) · [Spheron AWQ guide](https://www.spheron.network/blog/awq-quantization-guide-llm-deployment/) · [Accuracy-Performance Trade-Offs, arXiv:2411.02355](https://arxiv.org/pdf/2411.02355) · [VRLA: INT4/INT8/FP8/AWQ/GPTQ](https://vrlatech.com/llm-quantization-explained-int4-int8-fp8-awq-and-gptq-in-2026/)
- Speculative decoding: [Introl guide](https://introl.com/blog/speculative-decoding-llm-inference-speedup-guide-2025) · [PremAI 2026](https://blog.premai.io/speculative-decoding-2-3x-faster-llm-inference-2026/) · [AussieAI types](https://www.aussieai.com/research/speculative-decoding)
- Distillation: [MiniLLM, arXiv:2306.08543](https://arxiv.org/abs/2306.08543) · [On-Policy Distillation survey, arXiv:2604.00626](https://arxiv.org/html/2604.00626v1) · [Thinking Machines blog](https://thinkingmachines.ai/blog/on-policy-distillation/) · [awesome-on-policy-distillation](https://github.com/chrisliu298/awesome-on-policy-distillation)
- Runtimes: [MarkTechPost vLLM/TRT-LLM/TGI/LMDeploy](https://www.marktechpost.com/2025/11/19/vllm-vs-tensorrt-llm-vs-hf-tgi-vs-lmdeploy-a-deep-technical-comparison-for-production-llm-inference/) · [Spheron H100 benchmarks](https://www.spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks/) · [GMI Cloud](https://www.gmicloud.ai/en/blog/vllm-vs-tensorrt-llm-vs-triton) · [Introl TensorRT-LLM](https://introl.com/blog/tensorrt-llm-optimization-nvidia-inference-stack-guide)
- Capacity/KV math: [KV cache memory calc](https://mbrenndoerfer.com/writing/kv-cache-memory-calculation-llm-inference-gpu) · [BentoML GPU memory](https://www.bentoml.com/blog/what-is-gpu-memory-and-why-it-matters-for-llm-inference) · [Spheron GPU memory](https://www.spheron.network/blog/gpu-memory-requirements-llm/)
