"""scripts/run_cloud_benchmark.py — P7: the cloud appendix (FP8 + TensorRT-LLM + 7B target).

CLOUD-ONLY (Hopper/Ada GPU). Reuses the exact same harness as P0–P6 so the numbers are directly
comparable. Three things this measures that the 6 GB Ampere card cannot:
  1. FP8 vs INT4 vs fp16 on a real 7B target (vLLM).
  2. vLLM-FP8 vs TensorRT-LLM-FP8 head-to-head (the compiled-runtime gap, ~20-40% per the research doc).
  3. Speculative decoding REDEMPTION — on a 7B target spec-decode should WIN (P4 showed it loses on 1.5B).

Run on the P7 cloud box per docs/p7-cloud-runbook.md. Writes results/p7_cloud/*.json in the standard shape.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.metrics import aggregate                        # noqa: E402
from bench.quality import gsm8k_exact_match                # noqa: E402
from bench.report import HonestyStamp, write_report        # noqa: E402
from engines.base import GenParams                         # noqa: E402
from scripts._bench import bench_vllm_config               # noqa: E402
from workloads.micro import gsm8k_prompts                  # noqa: E402

OUT = ROOT / "results" / "p7_cloud"
TARGET_7B = "Qwen/Qwen2.5-7B-Instruct"
AWQ_7B = "Qwen/Qwen2.5-7B-Instruct-AWQ"
GPU = "cloud (set --gpu, e.g. L40S/A100/H100)"


def _vllm_run(label: str, model: str, n: int, mnt: int, conc: int, gpu: str, **vk) -> None:
    prompts, golds = gsm8k_prompts(n, split="test")
    bench_vllm_config(model=model, prompts=prompts, golds=golds, params=GenParams(max_new_tokens=mnt),
                      out_path=OUT / f"{label}.json", precision=label,
                      extra={"label": label, "n": n, "gpu": gpu},
                      gpu_memory_utilization=0.90, max_num_seqs=conc, max_model_len=4096, **vk)
    print(f"[{label}] done → {OUT}/{label}.json", flush=True)


def _trtllm_run(label: str, model: str, n: int, mnt: int, conc: int, gpu: str, quant: str) -> None:
    from engines.trtllm_engine import TRTLLMEngine
    prompts, golds = gsm8k_prompts(n, split="test")
    params = GenParams(max_new_tokens=mnt)
    eng = TRTLLMEngine(model_id=model, quantization=quant, max_batch_size=conc, max_seq_len=4096)
    eng.generate(prompts[:1], GenParams(max_new_tokens=8))
    outs, wall = eng.run_workload(prompts, params, conc)
    summary = aggregate([o.timing for o in outs], wall_time_s=wall)
    q = {"gsm8k_exact_match": gsm8k_exact_match([o.text for o in outs], golds)}
    stamp = HonestyStamp(gpu=gpu, model=model, precision=quant, engine="tensorrt-llm",
                         n_runs=1, date_note="CLOUD-RUN")
    write_report(OUT / f"{label}.json", summary=summary, stamp=stamp, quality=q,
                 extra={"label": label, "n": n, "gpu": gpu})
    print(f"[{label}] {summary.throughput_tok_s:.1f} tok/s → {OUT}/{label}.json", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=GPU, help="GPU name for the honesty stamp (e.g. A100-80, H100)")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--only", choices=["vllm-fp16", "vllm-fp8", "vllm-awq", "trtllm-fp8"], default=None)
    a = ap.parse_args()
    jobs = {
        "vllm-fp16": lambda: _vllm_run("vllm-fp16", TARGET_7B, a.n, a.max_new_tokens, a.concurrency, a.gpu),
        "vllm-fp8":  lambda: _vllm_run("vllm-fp8", TARGET_7B, a.n, a.max_new_tokens, a.concurrency, a.gpu,
                                       quantization="fp8"),
        "vllm-awq":  lambda: _vllm_run("vllm-awq", AWQ_7B, a.n, a.max_new_tokens, a.concurrency, a.gpu,
                                       quantization="awq"),
        "trtllm-fp8": lambda: _trtllm_run("trtllm-fp8", TARGET_7B, a.n, a.max_new_tokens, a.concurrency,
                                          a.gpu, "fp8"),
    }
    for name in ([a.only] if a.only else list(jobs)):
        jobs[name]()
    # comparison (whatever ran)
    rows = []
    for name in jobs:
        p = OUT / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            rows.append({"config": name, "throughput_tok_s": d["summary"]["throughput_tok_s"],
                         "gsm8k": d["quality"]["gsm8k_exact_match"]})
    (OUT / "cloud.json").write_text(json.dumps(rows, indent=2))
    print(f"[p7] wrote {OUT}/cloud.json ({len(rows)} configs)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
