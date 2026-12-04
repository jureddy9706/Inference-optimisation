"""scripts/run_prefix_caching.py — P1: automatic prefix caching on an agentic/RAG-shaped workload.

Many agent/RAG requests share a long system prompt (persona + guidelines + retrieved context). vLLM's
automatic prefix caching reuses that prefix's KV blocks instead of recomputing prefill for every request.
This measures TTFT + throughput with caching OFF vs ON, holding everything else fixed — the win that
matters most for the ARIA-style workload in P5. Each config runs in its own process (clean VRAM).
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

OUT = ROOT / "results" / "p1_prefix"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

# A long, realistic shared system prompt (agent persona + guidelines + retrieved context) — the prefix
# that every request repeats and that prefix caching can reuse.
LONG_SYSTEM = (
    "You are ARIA, a meticulous research-and-reasoning assistant operating inside a governed, "
    "multi-tenant production platform. Follow these standing operating guidelines on every turn:\n"
    "1. Decompose the problem before solving; state assumptions explicitly.\n"
    "2. Show your step-by-step reasoning, then give a final answer on its own line.\n"
    "3. Never fabricate citations or numbers; if unsure, say so.\n"
    "4. Respect tenant isolation, cost budgets, and policy constraints at all times.\n"
    "5. Prefer verifiable arithmetic; double-check each step.\n"
    "Retrieved context for this session (treat as authoritative background):\n"
    "- The fiscal year ends in March. All monetary values are in USD unless noted.\n"
    "- Grade-school math problems use whole-number quantities and simple rates.\n"
    "- When a problem mentions 'half as many', compute exactly one half of the prior quantity.\n"
    "- Always end your response with a line of the form 'Answer: <number>'.\n"
    "Adhere strictly to the above; it applies to the user's question that follows.\n"
) * 2  # doubled to make the shared prefix clearly long (~500+ tokens)


def _run_one(mode: str, n: int, max_new_tokens: int, concurrency: int) -> None:
    prompts, golds = gsm8k_prompts(n)
    params = GenParams(max_new_tokens=max_new_tokens)
    summary, q = bench_vllm_config(
        model=MODEL, prompts=prompts, golds=golds, params=params,
        out_path=OUT / f"prefix_{mode}.json",
        extra={"prefix_caching": mode == "on", "n": n, "max_new_tokens": max_new_tokens,
               "concurrency": concurrency},
        gpu_memory_utilization=0.80, max_num_seqs=concurrency, max_model_len=4096,
        enable_prefix_caching=(mode == "on"), system_prompt=LONG_SYSTEM)
    ttft = summary.ttft_s.p50 * 1000 if summary.ttft_s else float("nan")
    print(f"[prefix={mode:>3}] {summary.throughput_tok_s:6.1f} tok/s | TTFT p50 {ttft:6.0f}ms | "
          f"E2E p95 {summary.e2e_s.p95:6.1f}s | gsm8k {q['gsm8k_exact_match']:.2f}", flush=True)


def _orchestrate(n: int, max_new_tokens: int, concurrency: int) -> None:
    for mode in ("off", "on"):
        subprocess.run([sys.executable, __file__, "--mode", mode, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens), "--concurrency", str(concurrency)],
                       check=True)
    off = json.loads((OUT / "prefix_off.json").read_text())
    on = json.loads((OUT / "prefix_on.json").read_text())
    t_off, t_on = off["summary"]["throughput_tok_s"], on["summary"]["throughput_tok_s"]
    ttft_off = off["summary"]["ttft_s"]["p50"] * 1000
    ttft_on = on["summary"]["ttft_s"]["p50"] * 1000
    print(f"[p1-prefix] throughput {t_off:.1f} → {t_on:.1f} tok/s ({t_on/t_off:.2f}×) | "
          f"TTFT p50 {ttft_off:.0f} → {ttft_on:.0f} ms", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["off", "on"], default=None)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.mode is None:
        _orchestrate(args.n, args.max_new_tokens, args.concurrency)
    else:
        _run_one(args.mode, args.n, args.max_new_tokens, args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
