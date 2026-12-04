"""scripts/_bench.py — reusable single-config GPU benchmark (used by P1–P6 sweep scripts).

Runs ONE vLLM configuration in this process (so each config gets clean VRAM when called as a
subprocess), scoring perf + quality from one generation pass, and writes a stamped report.json.
Keeping it here (not in bench/) preserves bench/ as the GPU-free, unit-tested core.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.metrics import BenchSummary, aggregate          # noqa: E402
from bench.quality import gsm8k_exact_match                # noqa: E402
from bench.report import HonestyStamp, write_report        # noqa: E402
from engines.base import GenParams                         # noqa: E402


def bench_vllm_config(*, model: str, prompts: list[str], golds: list[str], params: GenParams,
                      out_path: Path, extra: dict, precision: str | None = None,
                      **vllm_kwargs) -> tuple[BenchSummary, dict]:
    from engines.vllm_engine import VLLMEngine
    eng = VLLMEngine(model_id=model, **vllm_kwargs)
    kv_tokens = eng.kv_cache_tokens()                          # KV headroom (proves quantization value)
    eng.generate(prompts[:1], GenParams(max_new_tokens=8))     # fast warmup (compile/cache; discarded)
    concurrency = vllm_kwargs.get("max_num_seqs", 256)
    outs, wall = eng.run_workload(prompts, params, concurrency)
    summary = aggregate([o.timing for o in outs], wall_time_s=wall)
    q = {"gsm8k_exact_match": gsm8k_exact_match([o.text for o in outs], golds)}
    prec = precision or vllm_kwargs.get("quantization") or "fp16"
    stamp = HonestyStamp(gpu="RTX 3060 Laptop 6GB", model=model, precision=prec,
                         engine="vllm", n_runs=1, date_note=str(date.today()))
    write_report(out_path, summary=summary, stamp=stamp, quality=q,
                 extra={**extra, "kv_cache_tokens": kv_tokens})
    return summary, q
