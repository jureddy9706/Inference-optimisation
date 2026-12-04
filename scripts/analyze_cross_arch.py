"""scripts/analyze_cross_arch.py — Cross-architecture KV-efficiency analysis (Liquid hybrid vs transformer).

Computes, from the real model configs (no GPU needed), WHY the Liquid LFM2 hybrid is memory-efficient: it
replaces most attention layers with gated-conv layers, so only a few layers carry a KV cache (and conv
state is O(1) in sequence length, vs attention KV which is O(seq_len)). This quantifies the concurrency /
long-context advantage of the architecture — the part of the cross-arch comparison that does NOT depend on
a GPU run (the live serving comparison is driver-gated on this box — see ADR-0010).

Run with the `.venv-liquid` python (transformers>=5 knows the `lfm2` architecture).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.sizing import kv_bytes_per_token, max_concurrent_seqs   # noqa: E402

OUT = ROOT / "results" / "cross_arch"
MODELS = {
    "DeepSeek-R1-Distill-Qwen-1.5B (transformer)": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "LFM2.5-1.2B-Thinking (Liquid hybrid)": "LiquidAI/LFM2.5-1.2B-Thinking",
}
VRAM_GB, WEIGHT_GB, CONTEXT = 6.0, 1.0, 4096   # equal serving budget; INT4-ish weights; long-ish context


def _analyze(mid: str) -> dict:
    from transformers import AutoConfig
    d = AutoConfig.from_pretrained(mid).to_dict()
    layer_types = d.get("layer_types") or ["full_attention"] * d["num_hidden_layers"]
    n_attn = sum(1 for t in layer_types if "attention" in t)
    n_conv = len(layer_types) - n_attn
    head_dim = d.get("head_dim") or (d["hidden_size"] // d["num_attention_heads"])
    kv_tok = kv_bytes_per_token(n_attn, d["num_key_value_heads"], head_dim, elem_bytes=2)
    conc = max_concurrent_seqs(VRAM_GB, WEIGHT_GB, kv_tok, CONTEXT, overhead_gb=1.0)
    return {"total_layers": len(layer_types), "attention_layers": n_attn, "conv_layers": n_conv,
            "num_kv_heads": d["num_key_value_heads"], "head_dim": head_dim,
            "kv_bytes_per_token": kv_tok, "max_concurrency_at_4k_ctx": conc}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {name: _analyze(mid) for name, mid in MODELS.items()}
    (OUT / "cross_arch_kv.json").write_text(json.dumps(res, indent=2))
    ds = res["DeepSeek-R1-Distill-Qwen-1.5B (transformer)"]
    lf = res["LFM2.5-1.2B-Thinking (Liquid hybrid)"]
    for name, r in res.items():
        print(f"[{name}]", flush=True)
        print(f"    layers: {r['attention_layers']} attention + {r['conv_layers']} conv = {r['total_layers']}"
              f" | KV/token: {r['kv_bytes_per_token']:,} B | max conc @4k: {r['max_concurrency_at_4k_ctx']}",
              flush=True)
    print(f"[cross-arch] LFM2 hybrid uses {ds['kv_bytes_per_token']/lf['kv_bytes_per_token']:.2f}× LESS "
          f"KV/token → {lf['max_concurrency_at_4k_ctx']/ds['max_concurrency_at_4k_ctx']:.2f}× more "
          f"concurrency at equal VRAM (and the gap widens with context: conv state is O(1), attention KV "
          f"is O(seq_len)).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
