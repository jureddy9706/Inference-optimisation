"""scripts/run_batching_sweep.py — P1: the continuous-batching scaling curve.

Sweeps vLLM ``max_num_seqs`` ∈ {1,2,4,8,16} on the same workload and measures how throughput, TTFT, and
TPOT move as more requests run in one continuous batch — exposing the throughput↑ / TTFT↑ tradeoff and the
KV-cache ceiling. Each config runs in its OWN process (clean VRAM on the 6 GB card). Default ``--all``
orchestrates the sweep, then renders the curve + writes RESULTS.

max_model_len=2048 (prompt + 512 output fits) so more sequences' KV caches coexist → the batch can
actually grow before hitting the KV ceiling.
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

OUT = ROOT / "results" / "p1_batching"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SWEEP = [1, 2, 4, 8, 16]


def _run_one(max_num_seqs: int, n: int, max_new_tokens: int) -> None:
    prompts, golds = gsm8k_prompts(n)
    params = GenParams(max_new_tokens=max_new_tokens)
    summary, q = bench_vllm_config(
        model=MODEL, prompts=prompts, golds=golds, params=params,
        out_path=OUT / f"seq_{max_num_seqs}.json",
        extra={"max_num_seqs": max_num_seqs, "n": n, "max_new_tokens": max_new_tokens},
        gpu_memory_utilization=0.80, max_num_seqs=max_num_seqs, max_model_len=2048)
    ttft = summary.ttft_s.p50 * 1000 if summary.ttft_s else float("nan")
    print(f"[seq={max_num_seqs:>2}] {summary.throughput_tok_s:6.1f} tok/s | "
          f"TTFT p50 {ttft:6.0f}ms | E2E p95 {summary.e2e_s.p95:6.1f}s | gsm8k {q['gsm8k_exact_match']:.2f}",
          flush=True)


def _orchestrate(n: int, max_new_tokens: int) -> None:
    for c in SWEEP:
        subprocess.run([sys.executable, __file__, "--max-num-seqs", str(c),
                        "--n", str(n), "--max-new-tokens", str(max_new_tokens)], check=True)
    rows = []
    for c in SWEEP:
        d = json.loads((OUT / f"seq_{c}.json").read_text())
        rows.append({"max_num_seqs": c, "throughput_tok_s": d["summary"]["throughput_tok_s"],
                     "ttft_p50_ms": (d["summary"]["ttft_s"]["p50"] * 1000) if d["summary"]["ttft_s"] else None,
                     "e2e_p95_s": d["summary"]["e2e_s"]["p95"],
                     "gsm8k": d["quality"]["gsm8k_exact_match"]})
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=2))
    _render(rows)
    base, peak = rows[0]["throughput_tok_s"], max(r["throughput_tok_s"] for r in rows)
    print(f"[p1] throughput {base:.1f} → {peak:.1f} tok/s ({peak/base:.1f}× from batching)  chart: {OUT}/batching.png",
          flush=True)


def _render(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["max_num_seqs"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(xs, [r["throughput_tok_s"] for r in rows], "o-", color="tab:blue", label="throughput (tok/s)")
    ax1.set_xlabel("max_num_seqs (continuous-batch size)"); ax1.set_ylabel("throughput (tok/s)", color="tab:blue")
    ax1.set_xscale("log", base=2); ax1.set_xticks(xs); ax1.set_xticklabels(xs)
    ax2 = ax1.twinx()
    ax2.plot(xs, [r["ttft_p50_ms"] for r in rows], "s--", color="tab:orange", label="TTFT p50 (ms)")
    ax2.set_ylabel("TTFT p50 (ms)", color="tab:orange")
    ax1.set_title(f"P1 — continuous-batching scaling ({MODEL.split('/')[-1]}, RTX 3060)")
    fig.tight_layout(); (OUT).mkdir(parents=True, exist_ok=True); fig.savefig(OUT / "batching.png", dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()
    if args.max_num_seqs is None:
        _orchestrate(args.n, args.max_new_tokens)
    else:
        _run_one(args.max_num_seqs, args.n, args.max_new_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
