# P7 — Cloud Appendix Runbook (FP8 · TensorRT-LLM · Triton · 7B target)

> **Why cloud:** FP8 needs Hopper(sm90)/Ada(sm89) tensor cores — the study's RTX 3060 is Ampere(sm86) and
> physically cannot. This runbook reproduces the study's harness on a rented GPU to measure the three
> things the laptop can't. **Status: code complete, numbers PENDING a cloud run.** Est. cost **~$3–15**
> (1–3 h on an L40S/A100), one sitting.

## What P7 measures (the gaps from P0–P6)
1. **FP8** vs INT4-AWQ vs fp16 on a real **7B** target (vLLM `quantization="fp8"`).
2. **vLLM-FP8 vs TensorRT-LLM-FP8** head-to-head (the compiled-runtime gap — research doc: ~20–40%).
3. **Speculative-decoding redemption** — P4 showed it *loses* on a 1.5B target; on a 7B target with a 1.5B
   draft (or EAGLE-3) it should *win*. Re-run `run_speculative.py` with the 7B target.
4. The **one empirical point** that corrects the P6 sizing model's bandwidth-only projection.

## 1. Provision (any of these)
- **Lambda / RunPod / Vast.ai**: an **L40S 48 GB** (cheapest Ada, FP8-capable) or **A100 80 GB** /
  **H100 80 GB**. Pick the Ubuntu 22.04 + CUDA 12.4 image.
- SSH in. Confirm the GPU: `nvidia-smi --query-gpu=name,compute_cap --format=csv` → expect `8.9` (Ada) or
  `9.0` (Hopper).

## 2. Install
```bash
git clone <this repo> && cd inference-optimization-mastery
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -e ".[dev]"                 # torch, vllm, transformers, datasets, matplotlib
uv pip install tensorrt_llm                 # TensorRT-LLM (Hopper/Ada wheel); see NVIDIA install matrix
export NVIDIA_API_KEY=...                    # only if a NIM judge is wired (not required for GSM8K)
.venv/bin/pytest -q                          # 20 GPU-free unit tests must pass first
```

## 3. Run (reuses the exact P0–P6 harness)
```bash
# 3a. vLLM precisions on the 7B target (fp16 vs FP8 vs INT4-AWQ)
python scripts/run_cloud_benchmark.py --gpu A100-80 --n 40 --concurrency 16 \
       --only vllm-fp16
python scripts/run_cloud_benchmark.py --gpu A100-80 --only vllm-fp8
python scripts/run_cloud_benchmark.py --gpu A100-80 --only vllm-awq

# 3b. TensorRT-LLM FP8 (compiles an engine for this GPU+model+precision, then serves it)
python scripts/run_cloud_benchmark.py --gpu A100-80 --only trtllm-fp8

# 3c. Speculative-decoding redemption on the 7B target (edit TARGET in run_speculative.py to the 7B,
#     DRAFT to Qwen2.5-1.5B-Instruct, or wire EAGLE-3), then:
python scripts/run_speculative.py --n 20

# 3d. (optional) Triton serving: serve the TensorRT-LLM engine behind Triton and curl the OpenAI endpoint
#     — see NVIDIA's tensorrtllm_backend; the TRTLLMEngine here drives the in-process LLM API equivalently.
```

## 4. Collect
```bash
cat results/p7_cloud/cloud.json            # the comparison table
# commit results/p7_cloud/*.json + a filled results/p7_cloud/RESULTS.md, then `terminate` the cloud box
```

## 5. Update RESULTS
Replace `results/p7_cloud/RESULTS.md`'s PENDING rows with the measured numbers and the verdict:
- Did FP8 ≈ fp16 quality at ~2× throughput? (expected on a 7B)
- TensorRT-LLM-FP8 vs vLLM-FP8 throughput/latency delta (expected ~20–40% in TRT's favour).
- Did speculative decoding finally WIN on the 7B target (TPOT speedup + acceptance rate)?
- Plug the measured 7B throughput back into `bench/sizing.py` to correct the P6 projection.

## Honesty
Every report.json is stamped with the real GPU. Until this runbook is executed, P7 is **code + plan**, and
the README/RESULTS say exactly that — no projected number is presented as measured.
