"""bench.quality — the quality anchor (GSM8K exact-match). Speed is never reported without this."""
from __future__ import annotations

import re


def extract_final_number(text: str) -> str | None:
    """Last integer in the text (commas stripped). Mirrors ARIA's flywheel GSM8K scorer."""
    nums = re.findall(r"-?\d[\d,]*", text)
    if not nums:
        return None
    return nums[-1].replace(",", "")


def gsm8k_exact_match(preds: list[str], golds: list[str]) -> float:
    if not preds:
        return 0.0
    hits = sum(1 for p, g in zip(preds, golds)
               if extract_final_number(p) == g.replace(",", ""))
    return hits / len(preds)
