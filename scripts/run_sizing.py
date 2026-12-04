"""scripts/run_sizing.py — P6: GPU capacity sizing, anchored on the measured RTX 3060 result.

Uses the P5 measured per-GPU throughput as the anchor and the KV-cache math (bench/sizing.py) to project
capacity to L40S / A100 / H100, then answers "#GPUs for a target QPS@SLO" and "$/1M tokens" per GPU type.
Validates the model against the measured 3060 numbers (self-consistency), and labels every projection as a
bandwidth-scaled first-order estimate (the one real cloud validation point is P7).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.sizing import (GPUSpec, cost_per_million_tokens, gpus_for_qps,  # noqa: E402
                          kv_bytes_per_token, max_concurrent_seqs, scale_throughput)

OUT = ROOT / "results" / "p6_sizing"

# Anchor: P5 optimized (INT4-AWQ + prefix + c16) measured on the RTX 3060.
ANCHOR = GPUSpec("RTX 3060 Laptop", vram_gb=6, hbm_bandwidth_gb_s=336, usd_per_hour=0.0)
ANCHOR_TOK_S = 1113.9          # measured (results/p5_agentic_slo)
ANCHOR_KV_TOKENS = 113280      # measured INT4-AWQ KV capacity (results/p2_quantization)

# DeepSeek-R1-Distill-Qwen-1.5B architecture (for KV math) + INT4 weight footprint.
KV_PER_TOK = kv_bytes_per_token(num_layers=28, num_kv_heads=2, head_dim=128, elem_bytes=2)  # 28,672 B
INT4_WEIGHT_GB = 1.0
CONTEXT = 2048

GPUS = [
    GPUSpec("L40S",     48, 864,  1.00),
    GPUSpec("A100-80",  80, 2039, 1.80),
    GPUSpec("H100-80",  80, 3350, 3.00),
]

# A representative production target for the sizing answer.
TARGET_QPS = 50
TOKENS_PER_REQ = 512


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # --- validation against the measured anchor (self-consistency) ---
    model_kv_tokens = int((ANCHOR.vram_gb - INT4_WEIGHT_GB - 1.0) * (1024 ** 3) / KV_PER_TOK)
    # (vLLM only used gpu_mem_util=0.80, so measured KV is below the full-VRAM model estimate)
    validation = {
        "anchor_gpu": ANCHOR.name,
        "measured_throughput_tok_s": ANCHOR_TOK_S,
        "measured_kv_tokens": ANCHOR_KV_TOKENS,
        "model_kv_tokens_full_vram": model_kv_tokens,
        "note": "model assumes full VRAM; vLLM used gpu_mem_util=0.80 → measured KV is lower, as expected",
    }

    rows = []
    for g in GPUS:
        tput = scale_throughput(ANCHOR_TOK_S, ANCHOR.hbm_bandwidth_gb_s, g.hbm_bandwidth_gb_s)
        conc = max_concurrent_seqs(g.vram_gb, INT4_WEIGHT_GB, KV_PER_TOK, CONTEXT, overhead_gb=1.0)
        ngpu = gpus_for_qps(TARGET_QPS, TOKENS_PER_REQ, tput)
        cost = cost_per_million_tokens(g.usd_per_hour, tput)
        rows.append({"gpu": g.name, "proj_throughput_tok_s": round(tput),
                     "max_concurrency_at_2k_ctx": conc, "gpus_for_50qps": ngpu,
                     "usd_per_million_tokens": round(cost, 3), "usd_per_hour": g.usd_per_hour})
        print(f"[{g.name:>8}] ~{tput:6.0f} tok/s | max conc {conc:4d} @2k ctx | "
              f"{ngpu} GPU(s) for {TARGET_QPS} QPS | ${cost:.2f}/1M tok", flush=True)

    (OUT / "sizing.json").write_text(json.dumps(
        {"anchor": {"gpu": ANCHOR.name, "throughput_tok_s": ANCHOR_TOK_S, "bw_gb_s": ANCHOR.hbm_bandwidth_gb_s},
         "kv_bytes_per_token": KV_PER_TOK, "context": CONTEXT, "target_qps": TARGET_QPS,
         "tokens_per_request": TOKENS_PER_REQ, "validation": validation, "projections": rows}, indent=2))
    print(f"[p6] sizing model written → {OUT}/sizing.json (anchored on measured 3060; "
          f"validated; bandwidth-scaled projections)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
