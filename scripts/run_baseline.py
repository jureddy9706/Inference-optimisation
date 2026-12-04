"""scripts/run_baseline.py — P0 deliverable: HF vs vLLM baseline on a small REASONING model.

Anchor: DeepSeek-R1-Distill-Qwen-1.5B (reasoning, standard Qwen2 arch → served by current vLLM, and
itself a distillation artifact). Each engine runs in its OWN process (``--engine hf|vllm``) so VRAM is
fully reclaimed between engines on the 6 GB card. Reports the full production metric set (throughput,
E2E, TTFT, TPOT) + GSM8K quality. Numbers written the instant they're produced.

vLLM ``max_model_len`` is capped (4096) so the KV cache fits 6 GB — the model's native 128k context would
otherwise make vLLM's KV pre-allocation OOM.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.metrics import aggregate                      # noqa: E402
from bench.quality import gsm8k_exact_match              # noqa: E402
from bench.report import HonestyStamp, render_chart, write_report  # noqa: E402
from engines.base import GenParams                       # noqa: E402
from workloads.micro import gsm8k_prompts                # noqa: E402

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


def _out_dir(model: str) -> Path:
    slug = model.split("/")[-1]
    return ROOT / "results" / "p0_baseline" / slug


def _make_engine(name: str, model: str, concurrency: int):
    if name == "hf":
        from engines.hf_engine import HFEngine
        return HFEngine(model)
    if name == "vllm":
        from engines.vllm_engine import VLLMEngine
        return VLLMEngine(model_id=model, gpu_memory_utilization=0.80,
                          max_num_seqs=concurrency, max_model_len=4096)
    raise ValueError(name)


def _run_one(name, model, n, max_new_tokens, concurrency):
    prompts, golds = gsm8k_prompts(n)
    params = GenParams(max_new_tokens=max_new_tokens)
    eng = _make_engine(name, model, concurrency)
    eng.generate(prompts[:1], GenParams(max_new_tokens=8))    # fast warmup (compile/cache; discarded)
    outs, wall = eng.run_workload(prompts, params, concurrency)
    summary = aggregate([o.timing for o in outs], wall_time_s=wall)
    q = {"gsm8k_exact_match": gsm8k_exact_match([o.text for o in outs], golds)}  # same pass
    stamp = HonestyStamp(gpu="RTX 3060 Laptop 6GB", model=model, precision="fp16",
                         engine=eng.name, n_runs=1, date_note=str(date.today()))
    write_report(_out_dir(model) / f"report_{name}.json", summary=summary, stamp=stamp,
                 quality=q, extra={"concurrency": concurrency, "max_new_tokens": max_new_tokens, "n": n})
    ttft = summary.ttft_s.p50 if summary.ttft_s else float("nan")
    tpot = summary.tpot_s.p50 if summary.tpot_s else float("nan")
    print(f"[{name}] {summary.throughput_tok_s:.1f} tok/s | E2E p95 {summary.e2e_s.p95:.2f}s | "
          f"TTFT p50 {ttft*1000:.0f}ms | TPOT p50 {tpot*1000:.0f}ms | gsm8k {q['gsm8k_exact_match']:.2f}",
          flush=True)


def _orchestrate(model, n, max_new_tokens, concurrency):
    out = _out_dir(model)
    for name in ("hf", "vllm"):
        subprocess.run([sys.executable, __file__, "--engine", name, "--model", model, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens), "--concurrency", str(concurrency)],
                       check=True)
    labels, tps, p95s = [], [], []
    for name in ("hf", "vllm"):
        data = json.loads((out / f"report_{name}.json").read_text())
        labels.append(name); tps.append(data["summary"]["throughput_tok_s"])
        p95s.append(data["summary"]["e2e_s"]["p95"])
    render_chart(out / "baseline.png", labels=labels, throughputs=tps, p95s=p95s,
                 title=f"P0 baseline — {model.split('/')[-1]} @ c{concurrency} (RTX 3060)")
    speedup = tps[1] / tps[0] if tps[0] > 0 else float("nan")
    print(f"[p0] vLLM {tps[1]:.1f} vs HF {tps[0]:.1f} tok/s  →  {speedup:.1f}x   (chart: {out}/baseline.png)",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["all", "hf", "vllm"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    if args.engine == "all":
        _orchestrate(args.model, args.n, args.max_new_tokens, args.concurrency)
    else:
        _run_one(args.engine, args.model, args.n, args.max_new_tokens, args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
