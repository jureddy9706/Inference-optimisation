"""scripts/run_distillation.py — P3 stage 3: eval base vs distilled vs teacher.

Measures GSM8K quality AND serving cost (throughput / TPOT / E2E) for: the base 0.5B student, the
distilled 0.5B student, and the 1.5B teacher — on the same held-out GSM8K *test* set. The story: how much
of the teacher's quality the distilled student recovers, at the 0.5B's latency/throughput. Each model in
its own process.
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

OUT = ROOT / "results" / "p3_distillation"
MERGED = ROOT / "models" / "distilled-qwen0.5b"
CONFIGS = {
    "base-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "distilled-0.5b": str(MERGED),
    "teacher-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}


def _run_one(label: str, n: int, max_new_tokens: int, concurrency: int) -> None:
    model = CONFIGS[label]
    prompts, golds = gsm8k_prompts(n, split="test")
    summary, q = bench_vllm_config(
        model=model, prompts=prompts, golds=golds, params=GenParams(max_new_tokens=max_new_tokens),
        out_path=OUT / f"{label}.json", precision="fp16",
        extra={"label": label, "n": n, "max_new_tokens": max_new_tokens, "concurrency": concurrency},
        gpu_memory_utilization=0.80, max_num_seqs=concurrency, max_model_len=2048)
    print(f"[{label:>14}] gsm8k {q['gsm8k_exact_match']:.3f} | {summary.throughput_tok_s:6.1f} tok/s | "
          f"TPOT p50 {(summary.tpot_s.p50*1000 if summary.tpot_s else 0):5.1f}ms", flush=True)


def _orchestrate(n: int, max_new_tokens: int, concurrency: int) -> None:
    for label in CONFIGS:
        subprocess.run([sys.executable, __file__, "--config", label, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens), "--concurrency", str(concurrency)],
                       check=True)
    r = {label: json.loads((OUT / f"{label}.json").read_text()) for label in CONFIGS}
    base = r["base-0.5b"]["quality"]["gsm8k_exact_match"]
    dist = r["distilled-0.5b"]["quality"]["gsm8k_exact_match"]
    teach = r["teacher-1.5b"]["quality"]["gsm8k_exact_match"]
    gap = teach - base
    recovery = (dist - base) / gap if gap > 0 else float("nan")
    tput_dist = r["distilled-0.5b"]["summary"]["throughput_tok_s"]
    tput_teach = r["teacher-1.5b"]["summary"]["throughput_tok_s"]
    rows = [{"label": k, "gsm8k": r[k]["quality"]["gsm8k_exact_match"],
             "throughput_tok_s": r[k]["summary"]["throughput_tok_s"]} for k in CONFIGS]
    (OUT / "distill.json").write_text(json.dumps(
        {"rows": rows, "recovery_frac": recovery, "base": base, "distilled": dist, "teacher": teach,
         "student_throughput_x_teacher": tput_dist / tput_teach if tput_teach else None}, indent=2))
    print(f"[p3] base {base:.3f} → distilled {dist:.3f} (teacher {teach:.3f}) | "
          f"recovered {recovery*100:.0f}% of the gap | student {tput_dist/tput_teach:.2f}× teacher throughput",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default=None)
    ap.add_argument("--n", type=int, default=60)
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
