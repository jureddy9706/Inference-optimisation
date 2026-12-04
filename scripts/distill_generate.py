"""scripts/distill_generate.py — P3 stage 1: teacher generates VERIFIED CoT distillation data.

Sequence-level knowledge distillation (SeqKD — the method that produced the DeepSeek-R1-Distill models
themselves): a strong teacher (Qwen2.5-1.5B-Instruct) solves GSM8K *train* problems; we keep only the
solutions where the teacher's final answer is CORRECT (quality firewall), and save (prompt, completion)
pairs for the student to imitate. vLLM batches the generation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.quality import extract_final_number             # noqa: E402
from engines.base import GenParams                         # noqa: E402
from workloads.micro import gsm8k_prompts                  # noqa: E402

TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = ROOT / "data" / "distill_train.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    from engines.vllm_engine import VLLMEngine
    prompts, golds = gsm8k_prompts(args.n, split="train")
    eng = VLLMEngine(model_id=TEACHER, gpu_memory_utilization=0.80, max_num_seqs=16, max_model_len=2048)
    outs = eng.generate(prompts, GenParams(max_new_tokens=args.max_new_tokens))

    kept = []
    for p, o, g in zip(prompts, outs, golds):
        if extract_final_number(o.text) == g:
            kept.append({"prompt_raw": p, "completion": o.text.strip()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in kept))
    print(f"[distill-gen] teacher={TEACHER} solved {len(kept)}/{args.n} correctly "
          f"({100*len(kept)/args.n:.0f}%) → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
