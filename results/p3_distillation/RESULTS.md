# P3 — Knowledge Distillation Results (the eval-gate earns its keep)

**Setup:** Sequence-level knowledge distillation (SeqKD — the method that made the DeepSeek-R1-Distill
models). Teacher `Qwen2.5-1.5B-Instruct` → student `Qwen2.5-0.5B-Instruct`. Pipeline (all built here):
1. **Generate** — teacher solves GSM8K *train*; keep only **correct** solutions (correctness firewall):
   **1194/1500 (80%)** kept. 2. **Train** — QLoRA-SFT the student on (prompt → teacher CoT), merge to a
   standalone fp16 model. 3. **Eval-gate** — score base vs distilled vs teacher on held-out GSM8K *test*.
RTX 3060 6 GB · vLLM · n=100 · greedy. Raw: [`distill.json`](distill.json), per-model `*.json`.

| Model | GSM8K (n=100) | Throughput | vs teacher |
|---|---:|---:|---:|
| teacher Qwen2.5-1.5B | 0.68 | 466 tok/s | 1.0× |
| base student Qwen2.5-0.5B | 0.40 | 1039 tok/s | — |
| **distilled student 0.5B** | **0.27** | 987 tok/s | **2.1× throughput** |

## The finding: distillation REGRESSED quality — and the gate caught it

The distilled student scored **0.27, below the 0.40 base** (consistent across LoRA configs: rank-16
attn-only and rank-32 all-linear both landed ~0.27; a tiny-data run nudged +0.017, within noise).

**Why — diagnosed, not guessed.** Sampling the distilled model shows it produces *clean, teacher-style*
CoT ending in `\boxed{N}` and solves the easy problems correctly. It learned the teacher's **format and
style**. But on harder problems it makes more reasoning errors than the base model. This is the textbook
**teacher–student capacity-gap** failure: a 0.5B lacks the capacity to *use* a 1.5B's reasoning traces, so
imitating them trades its own native problem-solving for style it can't back up — net accuracy drops
(a mild catastrophic-forgetting effect).

## Why this is a *good* result for the study

1. **The eval-gate did its job.** Naive "fine-tune on teacher outputs" *looked* fine (loss went down, the
   outputs are prettier) and would have **shipped a −13-point regression silently**. Only the held-out
   gate caught it. This is the exact discipline from ADR-0001 — and mirrors a production flywheel that
   blocks a bad adapter. *Never serve a fine-tuned/distilled model without a held-out eval-gate.*
2. **The reliable win of 1.5B→0.5B is inference cost, not accuracy:** **2.1× throughput**, ~⅓ the memory,
   lower latency (TPOT 7 ms). Distillation is a *quality-preservation-under-compression* problem, not a
   free accuracy boost — and here the student's quality ceiling is below the teacher regardless.

## When distillation would actually help (the conditions, for the ADR)
- **Smaller capacity gap** (e.g., 1.5B→1B, or an intermediate teacher) — the gap here (1.5B→0.5B, 3×) is
  large enough to hurt.
- **On-policy distillation** (GKD / MiniLLM: student samples its own trajectories, teacher scores them)
  rather than offline SeqKD — fixes the exposure-bias / style-mismatch this run hit.
- **Logit-based KD** (KL on teacher distribution) for a richer signal than hard CoT imitation.
- A **larger held-out eval** (200–500) to make the verdict tight (n=100 here is directional).

These are documented in the research doc and deferred (heavier / would need the cloud box).
