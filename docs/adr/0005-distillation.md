# ADR-0005 — Distillation: do NOT promote the distilled student; the win is cost, gate is mandatory

**Status:** accepted · **Date:** 2026-06-11 · **Phase:** P3 · **Evidence:** [`results/p3_distillation/RESULTS.md`](../../results/p3_distillation/RESULTS.md)

## Context
P2 attacked model size from the precision axis (quantization). P3 attacks it from the parameter-count
axis: distill a 1.5B teacher into a 0.5B student (SeqKD — verified teacher CoT → QLoRA-SFT → merge → eval).
The question: does the distilled 0.5B reach useful quality at the 0.5B's serving cost?

## What we measured (our workload, our GPU)
| Model | GSM8K (n=100) | Throughput |
|---|---:|---:|
| teacher 1.5B | 0.68 | 466 tok/s |
| base student 0.5B | 0.40 | 1039 tok/s |
| distilled student 0.5B | **0.27** | 987 tok/s |

Diagnosed cause: the student adopted the teacher's CoT *format* (clean `\boxed{}` answers) but, lacking
capacity, lost *reasoning accuracy* on hard problems — teacher–student **capacity-gap** forgetting.
Result reproduced across LoRA configs (rank-16 attn-only, rank-32 all-linear).

## Decision
1. **Do NOT promote the distilled student.** The held-out eval-gate blocks it (0.27 < 0.40 base) — exactly
   what the gate is for. Shipping it would have silently regressed quality by 13 points while *looking*
   healthier (lower train loss, prettier outputs).
2. **The defensible value of 1.5B→0.5B here is serving cost** — 2.1× throughput, ~⅓ memory, lower latency
   — not accuracy. Distillation is quality-preservation-under-compression; for this capacity-bound student
   on this task it did not preserve quality.
3. **Mandatory rule: never serve a fine-tuned/distilled model without a held-out eval-gate.** Training
   metrics and eyeballed outputs are not evidence of quality.

## When this decision reverses (distillation *would* pay off)
- **Smaller teacher–student gap** (1.5B→1B, or a multi-step / intermediate-teacher curriculum). The 3×
  gap here is past the point where imitation helps a small student.
- **On-policy distillation** (GKD/MiniLLM) — student trains on its own rollouts with teacher scoring —
  fixes the offline-SeqKD exposure/style mismatch that caused the regression.
- **Logit/KL distillation** for a richer signal than hard CoT imitation.
- Confirm any of the above on a **200–500-problem** held-out set, not n=100.

## What we deliberately did NOT do
- Did not ship the regressed model, and did not tune hyperparameters until a lucky positive appeared
  (a tiny-data run gave +0.017 — within noise; we report it as noise, not a win).
- Did not claim distillation "worked" — the honest finding (capacity-gap regression, caught by the gate)
  is the deliverable. It is the same eval-discipline lesson as ADR-0001, now demonstrated on a real
  regression.
- Did not implement on-policy / logit KD (heavier; documented + deferred).
