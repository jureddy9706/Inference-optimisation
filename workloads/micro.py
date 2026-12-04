"""workloads.micro — fixed prompt sets. `gsm8k_prompts` loads real held-out math for the quality anchor."""
from __future__ import annotations

FIXED_PROMPTS = [
    "Explain what a KV cache is in one sentence.",
    "Summarize why batching speeds up LLM inference.",
    "List three benefits of quantization.",
    "What is time-to-first-token?",
]


GSM8K_INSTRUCTION = "Solve the problem. End with 'Answer: <number>'.\n\n"


def gsm8k_prompts(n: int, split: str = "test", offset: int = 0) -> tuple[list[str], list[str]]:
    """Return (prompts, gold_answers) from GSM8K. `split` test|train; `offset` to disjoint train/eval.
    Lazy import so unit tests don't need datasets."""
    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split=split).select(range(offset, offset + n))
    prompts, golds = [], []
    for row in ds:
        prompts.append(GSM8K_INSTRUCTION + row["question"])
        golds.append(row["answer"].split("####")[-1].strip().replace(",", ""))
    return prompts, golds
