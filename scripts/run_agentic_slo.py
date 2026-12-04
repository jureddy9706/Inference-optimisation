"""scripts/run_agentic_slo.py — P5: the stacked production config on an agentic workload, at an SLO.

Combines the proven winners from P1+P2 into one "optimized" serving config and compares it to a naive
untuned default on an ARIA-style agentic workload (every request shares a long system prompt + a distinct
task — the agent/RAG shape). Reports throughput, p95 latency, quality, and the relative $/token (cost ∝
1/throughput on fixed hardware), and checks a p95-E2E SLO.

  naive     : fp16, no prefix caching, max_num_seqs=4   (a typical untuned default)
  optimized : INT4-AWQ + automatic prefix caching + max_num_seqs=16   (P2 + P1 stacked)

Each config in its own process. This is where the study's wins compound on a realistic workload.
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

OUT = ROOT / "results" / "p5_agentic_slo"
FP16 = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
AWQ = "casperhansen/deepseek-r1-distill-qwen-1.5b-awq"
SLO_E2E_P95_S = 30.0   # service-level objective: 95% of agent calls finish within 30 s

ARIA_SYSTEM = (
    "You are ARIA, a meticulous reasoning agent in a governed multi-tenant platform. Standing guidelines:\n"
    "1. Decompose before solving; state assumptions.\n2. Show step-by-step reasoning, then a final line.\n"
    "3. Never fabricate numbers; verify each arithmetic step.\n4. Respect tenant isolation and budgets.\n"
    "Session context (authoritative): values are USD; 'half as many' = exactly one half; always end with "
    "a line 'Answer: <number>'.\nApply the above to the user's question.\n"
) * 2


def _cfg(mode: str) -> dict:
    # FAIR comparison: concurrency held EQUAL (max_num_seqs=16, the most fp16 fits on 6 GB — vLLM's real
    # default of 256 OOMs the fp16 KV here). The ONLY differences are the legitimate optimizations:
    # fp16→INT4-AWQ and prefix-caching off→on. (An earlier version used c4 vs c16, a strawman that inflated
    # the multiple — fixed; see ADR-0007. Note: INT4 ALSO frees KV to allow higher concurrency than fp16,
    # a further advantage not captured at this equal-concurrency operating point.)
    common = dict(gpu_memory_utilization=0.85, max_num_seqs=16, max_model_len=2048,
                  system_prompt=ARIA_SYSTEM)
    if mode == "naive":      # fp16, prefix caching off (vLLM's default)
        return dict(model=FP16, enable_prefix_caching=False, **common)
    if mode == "optimized":  # the two real optimizations, same concurrency
        return dict(model=AWQ, quantization="awq", enable_prefix_caching=True, **common)
    raise ValueError(mode)


def _run_one(mode: str, n: int, max_new_tokens: int) -> None:
    cfg = _cfg(mode)
    model = cfg.pop("model")
    prompts, golds = gsm8k_prompts(n, split="test")
    summary, q = bench_vllm_config(
        model=model, prompts=prompts, golds=golds, params=GenParams(max_new_tokens=max_new_tokens),
        out_path=OUT / f"{mode}.json", precision=("int4-awq" if mode == "optimized" else "fp16"),
        extra={"mode": mode, "n": n, "slo_e2e_p95_s": SLO_E2E_P95_S}, **cfg)
    meets = "MEETS" if summary.e2e_s.p95 <= SLO_E2E_P95_S else "MISSES"
    print(f"[{mode:>9}] {summary.throughput_tok_s:6.1f} tok/s | E2E p95 {summary.e2e_s.p95:5.1f}s "
          f"({meets} {SLO_E2E_P95_S:.0f}s SLO) | gsm8k {q['gsm8k_exact_match']:.3f}", flush=True)


def _orchestrate(n: int, max_new_tokens: int) -> None:
    for mode in ("naive", "optimized"):
        subprocess.run([sys.executable, __file__, "--mode", mode, "--n", str(n),
                        "--max-new-tokens", str(max_new_tokens)], check=True)
    nai = json.loads((OUT / "naive.json").read_text())
    opt = json.loads((OUT / "optimized.json").read_text())
    t_nai, t_opt = nai["summary"]["throughput_tok_s"], opt["summary"]["throughput_tok_s"]
    (OUT / "agentic_slo.json").write_text(json.dumps(
        {"naive": nai["summary"], "optimized": opt["summary"],
         "throughput_x": t_opt / t_nai, "cost_per_token_x": t_nai / t_opt,
         "slo_e2e_p95_s": SLO_E2E_P95_S,
         "quality": {"naive": nai["quality"], "optimized": opt["quality"]}}, indent=2))
    print(f"[p5] optimized vs naive: {t_opt/t_nai:.1f}× throughput → {(1-t_nai/t_opt)*100:.0f}% lower "
          f"$/token | E2E p95 {nai['summary']['e2e_s']['p95']:.1f}s → {opt['summary']['e2e_s']['p95']:.1f}s "
          f"| quality {nai['quality']['gsm8k_exact_match']:.2f}→{opt['quality']['gsm8k_exact_match']:.2f}",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "optimized"], default=None)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()
    if args.mode is None:
        _orchestrate(args.n, args.max_new_tokens)
    else:
        _run_one(args.mode, args.n, args.max_new_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
