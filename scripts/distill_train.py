"""scripts/distill_train.py — P3 stage 2: QLoRA-SFT the student on the teacher's verified CoT.

4-bit (NF4) Qwen2.5-0.5B-Instruct + a LoRA adapter, SFT (prompt-completion, loss on completion only) on
the teacher data, then MERGE the adapter into an fp16 standalone model so vLLM can serve it normally for
the P3 eval. Mirrors the ARIA flywheel trainer; uses TRL SFTTrainer + PEFT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = ROOT / "data" / "distill_train.jsonl"
ADAPTER = ROOT / "adapters" / "distill-qwen0.5b"
MERGED = ROOT / "models" / "distilled-qwen0.5b"
# attention-only LoRA: gentle (preserves the student's native instruct/answer calibration). All-linear +
# more data caused catastrophic forgetting (GSM8K 0.40→0.27) — see ADR-0005.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(STUDENT)

    def to_prompt(raw: str) -> str:
        return tok.apply_chat_template([{"role": "user", "content": raw}],
                                       tokenize=False, add_generation_prompt=True)

    ds = Dataset.from_list([{"prompt": to_prompt(r["prompt_raw"]),
                             "completion": r["completion"] + tok.eos_token} for r in rows])
    print(f"[distill-train] {len(ds)} examples; student={STUDENT}", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, target_modules=LORA_TARGETS, lora_alpha=32,
                                             lora_dropout=0.05, task_type="CAUSAL_LM"))

    cfg = SFTConfig(output_dir=str(ADAPTER), per_device_train_batch_size=2, gradient_accumulation_steps=4,
                    max_steps=args.max_steps, learning_rate=2e-4, logging_steps=10,
                    max_seq_length=args.max_seq_len, lr_scheduler_type="cosine", warmup_ratio=0.03,
                    save_strategy="no", report_to=[])
    SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok).train()
    model.save_pretrained(str(ADAPTER)); tok.save_pretrained(str(ADAPTER))
    print(f"[distill-train] adapter → {ADAPTER}", flush=True)

    # MERGE: reload fp16 base + adapter → merge → save standalone (so vLLM serves it like any model).
    import gc
    from peft import PeftModel
    del model
    gc.collect(); torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, str(ADAPTER)).merge_and_unload()
    MERGED.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED)); tok.save_pretrained(str(MERGED))
    print(f"[distill-train] merged fp16 student → {MERGED}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
