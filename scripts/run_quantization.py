"""scripts/run_quantization.py — P2: INT4 quantization tradeoff (fp16 vs AWQ vs GPTQ-w4a16).

Compares the same reasoning model at three precisions on the same workload: throughput, latency (TTFT/
TPOT/E2E), GSM8K quality, AND the KV-cache headroom each config frees (smaller weights → bigger KV pool →
higher max concurrency — the real serving payoff of quantization). Pre-quantized checkpoints (Marlin
kernels on Ampere); each config in its own process. Held at fixed concurrency + max_model_len so only the
precision varies.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engines.base import GenParams                          # noqa: E402
from scripts._bench import bench_vllm_config                # noqa: E402
from workloads.micro import gsm8k_prompts                   # noqa: E402

OUT = ROOT / "results" / "p2_quantization"

# (label, model_id, quantization-kwarg-or-None). None → vLLM auto-detects from the checkpoint config.
CONFIGS = {
    "fp16": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", None),
    "awq":  ("casperhansen/deepseek-r1-distill-qwen-1.5b-awq", "awq"),
    "gptq": ("neuralmagic/DeepSeek-R1-Distill-Qwen-1.5B-quantized.w4a16", None),  # compressed-tensors
}


def _run_one(label: str, n: int, max_new_tokens: int, concurrency: int) -> None:
    model, quant = CONFIGS[label]
    prompts, golds = gsm8k_prompts(n)
    params = GenParams(max_new_tokens=max_new_tokens)
    vk = dict(gpu_memory_utilization=0.80, max_num_seqs=concurrency, max_model_len=2048)
    if quant is not None:
        vk["quantization"] = quant
    summary, q = bench_vllm_config(
        model=model, prompts=prompts, golds=golds, params=params,
        out_path=OUT / f"{label}.json", precision=("int4-" + label if label != "fp16" else "fp16"),
        extra={"label": label, "n": n, "max_new_tokens": max_new_tokens, "concurrency": concurrency}, **vk)
    kv = None
    try:
        kv = json.loads((OUT / f"{label}.json").read_text())["extra"]["kv_cache_tokens"]
    except Exception:
        pass
    print(f"[{label:>4}] {summary.throughput_tok_s:6.1f} tok/s | TPOT p50 "
          f"{(summary.tpot_s.p50*1000 if summary.tpot_s else 0):5.1f}ms | KV {kv} tok | "
          f"gsm8k {q['gsm8k_exact_match']:.3f}", flush=True)


def _orchestrate(n: int, max_new_tokens: int, concurrency: int) -> None:
    for label in CONFIGS:
        subprocess.run([sys.executable, __file__, "--config", label, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens), "--concurrency", str(concurrency)],
                       check=True)
    rows = []
    for label in CONFIGS:
        d = json.loads((OUT / f"{label}.json").read_text())
        rows.append({"label": label, "throughput_tok_s": d["summary"]["throughput_tok_s"],
                     "tpot_p50_ms": (d["summary"]["tpot_s"]["p50"] * 1000) if d["summary"]["tpot_s"] else None,
                     "kv_cache_tokens": d["extra"].get("kv_cache_tokens"),
                     "gsm8k": d["quality"]["gsm8k_exact_match"]})
    (OUT / "quant.json").write_text(json.dumps(rows, indent=2))
    fp16 = next(r for r in rows if r["label"] == "fp16")
    for r in rows:
        if r["label"] != "fp16" and fp16["kv_cache_tokens"] and r["kv_cache_tokens"]:
            kvx = r["kv_cache_tokens"] / fp16["kv_cache_tokens"]
            dq = r["gsm8k"] - fp16["gsm8k"]
            print(f"[p2] {r['label']}: KV ×{kvx:.1f} vs fp16 | throughput "
                  f"{r['throughput_tok_s']/fp16['throughput_tok_s']:.2f}× | GSM8K Δ{dq:+.3f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default=None)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.config is None:
        _orchestrate(args.n, args.max_new_tokens, args.concurrency)
    else:
        _run_one(args.config, args.n, args.max_new_tokens, args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
