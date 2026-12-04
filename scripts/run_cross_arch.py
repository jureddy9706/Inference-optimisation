"""scripts/run_cross_arch.py — Cross-architecture: Liquid LFM2.5 (hybrid) vs DeepSeek (transformer).

Runs both reasoning models through the SAME harness at matched settings and compares throughput, latency
(TTFT/TPOT/E2E), quality, and — the headline — **KV-cache capacity**. LFM2's hybrid design (≈30 gated-conv
layers + only ≈10 attention layers of 40) should need far less KV cache per token than DeepSeek's full
attention → much higher max concurrency / lower memory at equal VRAM. This is the architectural-efficiency
story the rest of the study (all transformers) can't show.

MUST run in the isolated `.venv-liquid` (latest vLLM + transformers>=5 for LFM2 support); the main study's
pinned vLLM 0.6.6 does not have the LFM2 architecture. Each model in its own process.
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

OUT = ROOT / "results" / "cross_arch"
MODELS = {
    "deepseek-transformer": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "lfm2.5-liquid": "LiquidAI/LFM2.5-1.2B-Thinking",
}


def _run_one(label: str, n: int, max_new_tokens: int, concurrency: int) -> None:
    prompts, golds = gsm8k_prompts(n)
    summary, q = bench_vllm_config(
        model=MODELS[label], prompts=prompts, golds=golds,
        params=GenParams(max_new_tokens=max_new_tokens), out_path=OUT / f"{label}.json",
        precision="fp16", extra={"label": label, "n": n},
        gpu_memory_utilization=0.80, max_num_seqs=concurrency, max_model_len=2048)
    kv = json.loads((OUT / f"{label}.json").read_text())["extra"].get("kv_cache_tokens")
    print(f"[{label:>20}] {summary.throughput_tok_s:6.1f} tok/s | TPOT p50 "
          f"{(summary.tpot_s.p50*1000 if summary.tpot_s else 0):5.1f}ms | KV {kv} tok | "
          f"gsm8k {q['gsm8k_exact_match']:.3f}", flush=True)


def _orchestrate(n: int, max_new_tokens: int, concurrency: int) -> None:
    for label in MODELS:
        subprocess.run([sys.executable, __file__, "--config", label, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens), "--concurrency", str(concurrency)],
                       check=True)
    rows = []
    for label in MODELS:
        d = json.loads((OUT / f"{label}.json").read_text())
        rows.append({"label": label, "throughput_tok_s": d["summary"]["throughput_tok_s"],
                     "tpot_p50_ms": (d["summary"]["tpot_s"]["p50"] * 1000) if d["summary"]["tpot_s"] else None,
                     "kv_cache_tokens": d["extra"].get("kv_cache_tokens"),
                     "gsm8k": d["quality"]["gsm8k_exact_match"]})
    (OUT / "cross_arch.json").write_text(json.dumps(rows, indent=2))
    ds = next(r for r in rows if r["label"] == "deepseek-transformer")
    lf = next(r for r in rows if r["label"] == "lfm2.5-liquid")
    if ds["kv_cache_tokens"] and lf["kv_cache_tokens"]:
        print(f"[cross-arch] LFM2.5 KV ×{lf['kv_cache_tokens']/ds['kv_cache_tokens']:.1f} vs DeepSeek | "
              f"throughput ×{lf['throughput_tok_s']/ds['throughput_tok_s']:.2f} | "
              f"gsm8k {lf['gsm8k']:.2f} vs {ds['gsm8k']:.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(MODELS), default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    if a.config is None:
        _orchestrate(a.n, a.max_new_tokens, a.concurrency)
    else:
        _run_one(a.config, a.n, a.max_new_tokens, a.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
