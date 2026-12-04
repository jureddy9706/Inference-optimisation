"""scripts/run_speculative.py — P4: speculative decoding (single-stream decode speedup).

Speculative decoding accelerates DECODE for the low-concurrency / single-user case: a cheap proposer
(n-gram from the prompt, or a small draft model) proposes K tokens, the target verifies them in ONE
parallel pass and accepts the longest correct prefix — lossless (same output distribution). It helps TPOT/
E2E at concurrency=1; it does NOT help a saturated batch (GPU already busy). So we measure at
**concurrency=1** and compare TPOT/E2E vs a no-speculation baseline. Configs:
  - baseline : no speculation
  - ngram    : speculative_model="[ngram]" (zero extra VRAM; great for math/repetitive text)
  - draft    : a 0.5B draft model proposing for the 1.5B target
Each config in its own process.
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

OUT = ROOT / "results" / "p4_speculative"
TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"


def _vllm_kwargs(mode: str) -> dict:
    base = dict(gpu_memory_utilization=0.85, max_num_seqs=1, max_model_len=2048)
    if mode == "baseline":
        return base
    if mode == "ngram":
        return {**base, "speculative_model": "[ngram]", "num_speculative_tokens": 5,
                "ngram_prompt_lookup_max": 4}
    if mode == "draft":
        return {**base, "speculative_model": DRAFT, "num_speculative_tokens": 5}
    raise ValueError(mode)


def _run_one(mode: str, n: int, max_new_tokens: int) -> None:
    prompts, golds = gsm8k_prompts(n, split="test")
    summary, q = bench_vllm_config(
        model=TARGET, prompts=prompts, golds=golds, params=GenParams(max_new_tokens=max_new_tokens),
        out_path=OUT / f"{mode}.json", precision="fp16",
        extra={"mode": mode, "n": n, "max_new_tokens": max_new_tokens, "concurrency": 1},
        **_vllm_kwargs(mode))
    tpot = summary.tpot_s.p50 * 1000 if summary.tpot_s else float("nan")
    print(f"[{mode:>8}] TPOT p50 {tpot:5.1f}ms | E2E p50 {summary.e2e_s.p50:5.1f}s | "
          f"{summary.throughput_tok_s:5.1f} tok/s | gsm8k {q['gsm8k_exact_match']:.3f}", flush=True)


def _orchestrate(n: int, max_new_tokens: int) -> None:
    for mode in ("baseline", "ngram", "draft"):
        subprocess.run([sys.executable, __file__, "--mode", mode, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens)], check=True)
    d = {m: json.loads((OUT / f"{m}.json").read_text()) for m in ("baseline", "ngram", "draft")}
    base_tpot = d["baseline"]["summary"]["tpot_s"]["p50"]
    rows = []
    for m in ("baseline", "ngram", "draft"):
        tp = d[m]["summary"]["tpot_s"]["p50"]
        rows.append({"mode": m, "tpot_p50_ms": tp * 1000, "tpot_speedup": base_tpot / tp,
                     "e2e_p50_s": d[m]["summary"]["e2e_s"]["p50"],
                     "gsm8k": d[m]["quality"]["gsm8k_exact_match"]})
    (OUT / "speculative.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        if r["mode"] != "baseline":
            print(f"[p4] {r['mode']}: TPOT {r['tpot_p50_ms']:.1f}ms = {r['tpot_speedup']:.2f}× faster decode "
                  f"| gsm8k {r['gsm8k']:.3f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "ngram", "draft"], default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()
    if args.mode is None:
        _orchestrate(args.n, args.max_new_tokens)
    else:
        _run_one(args.mode, args.n, args.max_new_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
