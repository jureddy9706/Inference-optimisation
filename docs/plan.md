# P0 — Measurement Harness + Baseline · Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended)
> or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.
> **Spec:** [`specs/2026-06-11-inference-optimization-playbook-design.md`](specs/2026-06-11-inference-optimization-playbook-design.md) ·
> **Research:** [`research/inference-optimization-production-research-2026-06-11.md`](research/inference-optimization-production-research-2026-06-11.md)

**Goal:** Build the reusable benchmark harness (`bench/` + `engines/` + `workloads/`) and produce the
first **baseline** report — HF Transformers vs vLLM on `Qwen2.5-0.5B-Instruct` — with real throughput /
latency / quality numbers committed to `results/p0_baseline/`.

**Architecture:** A swappable `Engine` protocol; GPU-free pure-Python units (`metrics`, `loadgen`,
`report`) unit-tested against a deterministic `FakeEngine`; GPU engines (`HFEngine`, `VLLMEngine`)
smoke-validated live. A run script ties a workload → loadgen → engine → metrics → report.

**Tech Stack:** Python 3.12, PyTorch (CUDA 12.1), HF Transformers, vLLM, datasets (GSM8K), matplotlib,
pytest. Hardware: RTX 3060 Laptop 6 GB (Ampere sm86), WSL2.

**Scope note:** P0 establishes the *perf* harness + a *minimal* quality anchor (GSM8K exact-match). Full
quality dimensions, quantization, distillation, spec-decode etc. are later phases with their own plans.

---

## File Structure (P0)

| File | Responsibility |
|---|---|
| `pyproject.toml` | deps + pytest config (new isolated venv, not ARIA's) |
| `engines/base.py` | `GenParams`, `RequestTiming`, `GenOutput`, `Engine` Protocol |
| `engines/fake_engine.py` | deterministic GPU-free test double |
| `engines/hf_engine.py` | HF Transformers baseline engine (live) |
| `engines/vllm_engine.py` | vLLM engine (live) |
| `bench/metrics.py` | pure aggregation: throughput, p50/p95/p99, TTFT (the keystone testable unit) |
| `bench/loadgen.py` | concurrency-driven load generator → `list[RequestTiming]` |
| `bench/report.py` | `HonestyStamp` + `write_report` (json) + `render_chart` |
| `bench/quality.py` | GSM8K exact-match scorer (the quality anchor) |
| `workloads/micro.py` | fixed prompt set + GSM8K prompt loader |
| `scripts/run_baseline.py` | orchestrate the P0 baseline run → `results/p0_baseline/` |
| `tests/test_metrics.py` `tests/test_loadgen.py` `tests/test_report.py` `tests/test_quality.py` | GPU-free unit tests |

---

## Task 1: Project scaffold

**Files:**
- Create: `inference-optimization-mastery/pyproject.toml`
- Create: `inference-optimization-mastery/README.md`
- Create: `inference-optimization-mastery/.gitignore`
- Create empty package markers: `engines/__init__.py`, `bench/__init__.py`, `workloads/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "inference-optimization-mastery"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "torch==2.4.1",
    "transformers>=4.44,<4.50",
    "vllm>=0.6.2,<0.7",          # pinned for torch 2.4/cu121 + Ampere; verify import in Task 8
    "datasets>=2.20",
    "matplotlib>=3.8",
    "numpy>=1.26",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
.venv/
__pycache__/
*.pyc
models/
adapters/
*.png.tmp
```

- [ ] **Step 3: Write `README.md` stub** (headline results table filled in as phases land)

```markdown
# Inference Optimization Mastery

Production-grade, **measured** study of LLM inference optimization — serving, batching, KV cache,
quantization, distillation, speculative decoding, compiled runtimes, and GPU capacity sizing.
Every result is a delta vs a baseline with its quality tradeoff attached. See
[`docs/specs/`](docs/specs) and [`docs/research/`](docs/research).

## Headline results (measured)
| Phase | Optimization | Result | GPU |
|---|---|---|---|
| P0 | baseline (HF vs vLLM) | _pending_ | RTX 3060 6GB |
```

- [ ] **Step 4: Create empty `__init__.py` files**

Run: `touch engines/__init__.py bench/__init__.py workloads/__init__.py tests/__init__.py`

- [ ] **Step 5: Create the venv and install dev deps (CPU bits only for now)**

Run (from `inference-optimization-mastery/`):
```bash
python3.12 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install pytest numpy matplotlib datasets
```
Expected: installs succeed (torch/vllm installed later in Task 8 to avoid a long build before unit tests).

- [ ] **Step 6: Commit**

```bash
git add inference-optimization-mastery/
git commit -m "chore(infopt): scaffold inference-optimization-mastery module"
```

---

## Task 2: Engine protocol + dataclasses

**Files:**
- Create: `engines/base.py`
- Test: `tests/test_base.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_base.py
from engines.base import GenParams, RequestTiming, GenOutput

def test_genparams_defaults():
    p = GenParams(max_new_tokens=64)
    assert p.max_new_tokens == 64
    assert p.temperature == 0.0  # deterministic by default for reproducible A/B

def test_request_timing_tokens_per_sec():
    t = RequestTiming(prompt_tokens=10, output_tokens=20, ttft_s=0.1, latency_s=2.0)
    assert t.output_tokens == 20
    assert round(t.tokens_per_sec, 2) == 10.0  # 20 tokens / 2.0 s

def test_gen_output_carries_text_and_timing():
    t = RequestTiming(prompt_tokens=5, output_tokens=3, ttft_s=0.05, latency_s=0.3)
    o = GenOutput(text="hi there", timing=t)
    assert o.text == "hi there"
    assert o.timing.output_tokens == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_base.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engines.base'`

- [ ] **Step 3: Write `engines/base.py`**

```python
"""engines.base — the swappable serving backend seam (Protocol) + timing dataclasses.

Every backend (HF, vLLM, TensorRT-LLM) implements `Engine`, so swapping the runtime changes one line.
Timings are the raw material the bench/ layer aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class GenParams:
    """Decode params held IDENTICAL across an A/B so only the engine/optimization varies."""
    max_new_tokens: int = 128
    temperature: float = 0.0   # greedy by default → reproducible
    top_p: float = 1.0
    seed: int = 0


@dataclass
class RequestTiming:
    """Per-request measurement. ttft_s is None when an engine can't stream first-token time."""
    prompt_tokens: int
    output_tokens: int
    latency_s: float
    ttft_s: float | None = None

    @property
    def tokens_per_sec(self) -> float:
        return self.output_tokens / self.latency_s if self.latency_s > 0 else 0.0


@dataclass
class GenOutput:
    text: str
    timing: RequestTiming


@runtime_checkable
class Engine(Protocol):
    """A serving backend. `name` labels reports; `generate` runs a batch and returns outputs+timings."""

    name: str

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_base.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add engines/base.py tests/test_base.py
git commit -m "feat(infopt): Engine protocol + timing dataclasses"
```

---

## Task 3: FakeEngine (deterministic test double)

**Files:**
- Create: `engines/fake_engine.py`
- Test: `tests/test_fake_engine.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_fake_engine.py
import time
from engines.base import GenParams
from engines.fake_engine import FakeEngine

def test_fake_engine_is_an_engine():
    from engines.base import Engine
    assert isinstance(FakeEngine(), Engine)

def test_fake_engine_emits_requested_tokens_and_sleeps():
    eng = FakeEngine(sec_per_token=0.001, prompt_tokens=4)
    t0 = time.perf_counter()
    outs = eng.generate(["hello", "world"], GenParams(max_new_tokens=10))
    elapsed = time.perf_counter() - t0
    assert len(outs) == 2
    assert outs[0].timing.output_tokens == 10
    assert outs[0].timing.prompt_tokens == 4
    assert outs[0].timing.ttft_s is not None
    assert elapsed >= 0.01  # 10 tokens * 0.001 s (per request, but batched ~ one wave)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_fake_engine.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engines.fake_engine'`

- [ ] **Step 3: Write `engines/fake_engine.py`**

```python
"""engines.fake_engine — deterministic, GPU-free Engine for unit-testing bench/ (loadgen, metrics)."""
from __future__ import annotations

import time

from engines.base import Engine, GenOutput, GenParams, RequestTiming


class FakeEngine:
    """Sleeps `sec_per_token` per output token so loadgen/metrics see realistic-shaped timings."""

    name = "fake"

    def __init__(self, sec_per_token: float = 0.001, prompt_tokens: int = 4) -> None:
        self.sec_per_token = sec_per_token
        self.prompt_tokens = prompt_tokens

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        outs: list[GenOutput] = []
        for _ in prompts:
            t0 = time.perf_counter()
            time.sleep(self.sec_per_token)              # "first token"
            ttft = time.perf_counter() - t0
            time.sleep(self.sec_per_token * (params.max_new_tokens - 1))  # remaining tokens
            latency = time.perf_counter() - t0
            outs.append(GenOutput(
                text="x " * params.max_new_tokens,
                timing=RequestTiming(prompt_tokens=self.prompt_tokens,
                                     output_tokens=params.max_new_tokens,
                                     latency_s=latency, ttft_s=ttft),
            ))
        return outs


_ = Engine  # keep the import meaningful for readers
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_fake_engine.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add engines/fake_engine.py tests/test_fake_engine.py
git commit -m "feat(infopt): deterministic FakeEngine test double"
```

---

## Task 4: metrics.py — the aggregation keystone

**Files:**
- Create: `bench/metrics.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
from engines.base import RequestTiming
from bench.metrics import aggregate, BenchSummary

def _timings():
    # 4 requests, 100 out tokens each, latencies 1,2,3,4 s
    return [RequestTiming(prompt_tokens=10, output_tokens=100, latency_s=l, ttft_s=0.1 * i)
            for i, l in enumerate([1.0, 2.0, 3.0, 4.0], start=1)]

def test_aggregate_throughput_and_percentiles():
    s = aggregate(_timings(), wall_time_s=4.0)
    assert isinstance(s, BenchSummary)
    assert s.n_requests == 4
    assert s.total_output_tokens == 400
    assert round(s.throughput_tok_s, 1) == 100.0     # 400 tokens / 4.0 s wall
    assert s.p50_latency_s == 2.5                     # median of 1,2,3,4
    assert s.p95_latency_s >= 3.0
    assert s.p99_latency_s <= 4.0
    assert round(s.mean_ttft_s, 3) == 0.25            # mean of .1,.2,.3,.4

def test_aggregate_empty_is_safe():
    s = aggregate([], wall_time_s=1.0)
    assert s.n_requests == 0
    assert s.throughput_tok_s == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bench.metrics'`

- [ ] **Step 3: Write `bench/metrics.py`**

```python
"""bench.metrics — pure aggregation of RequestTiming → BenchSummary. No GPU, fully unit-tested."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engines.base import RequestTiming


@dataclass(frozen=True)
class BenchSummary:
    n_requests: int
    total_output_tokens: int
    wall_time_s: float
    throughput_tok_s: float
    throughput_req_s: float
    p50_latency_s: float
    p95_latency_s: float
    p99_latency_s: float
    mean_ttft_s: float | None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values), q, method="linear"))


def aggregate(timings: list[RequestTiming], wall_time_s: float) -> BenchSummary:
    """Aggregate per-request timings. `wall_time_s` is the total elapsed for the whole load (for
    true system throughput under concurrency — NOT the sum of per-request latencies)."""
    if not timings:
        return BenchSummary(0, 0, wall_time_s, 0.0, 0.0, 0.0, 0.0, 0.0, None)
    latencies = [t.latency_s for t in timings]
    total_out = sum(t.output_tokens for t in timings)
    ttfts = [t.ttft_s for t in timings if t.ttft_s is not None]
    return BenchSummary(
        n_requests=len(timings),
        total_output_tokens=total_out,
        wall_time_s=wall_time_s,
        throughput_tok_s=total_out / wall_time_s if wall_time_s > 0 else 0.0,
        throughput_req_s=len(timings) / wall_time_s if wall_time_s > 0 else 0.0,
        p50_latency_s=_pct(latencies, 50),
        p95_latency_s=_pct(latencies, 95),
        p99_latency_s=_pct(latencies, 99),
        mean_ttft_s=(sum(ttfts) / len(ttfts)) if ttfts else None,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_metrics.py -v`
Expected: PASS (2 passed). Note: `p50 == 2.5` confirms `numpy.percentile` linear interp on [1,2,3,4].

- [ ] **Step 5: Commit**

```bash
git add bench/metrics.py tests/test_metrics.py
git commit -m "feat(infopt): metrics aggregation (throughput + p50/p95/p99 + TTFT)"
```

---

## Task 5: loadgen.py — concurrency-driven load generator

**Files:**
- Create: `bench/loadgen.py`
- Test: `tests/test_loadgen.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_loadgen.py
import time
from engines.base import GenParams
from engines.fake_engine import FakeEngine
from bench.loadgen import run_load

def test_run_load_returns_timing_per_request_and_wall_time():
    eng = FakeEngine(sec_per_token=0.002, prompt_tokens=3)
    timings, wall = run_load(eng, prompts=["a", "b", "c", "d"],
                             params=GenParams(max_new_tokens=5), concurrency=2)
    assert len(timings) == 4
    assert all(t.output_tokens == 5 for t in timings)
    assert wall > 0

def test_concurrency_is_faster_than_serial():
    eng = FakeEngine(sec_per_token=0.005, prompt_tokens=3)
    prompts = ["x"] * 8
    _, wall_serial = run_load(eng, prompts, GenParams(max_new_tokens=5), concurrency=1)
    _, wall_par = run_load(eng, prompts, GenParams(max_new_tokens=5), concurrency=4)
    assert wall_par < wall_serial  # parallel dispatch overlaps the per-request sleeps
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_loadgen.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bench.loadgen'`

- [ ] **Step 3: Write `bench/loadgen.py`**

```python
"""bench.loadgen — drive an Engine at a target concurrency and collect per-request timings + wall time.

Concurrency model: a thread pool of size `concurrency`, each worker calling engine.generate on a
SINGLE prompt (so the loadgen measures system behavior under N concurrent requests). The engine itself
may internally batch — that's exactly what we want to measure across engines.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from engines.base import Engine, GenParams, RequestTiming


def run_load(engine: Engine, prompts: list[str], params: GenParams,
             concurrency: int) -> tuple[list[RequestTiming], float]:
    timings: list[RequestTiming] = []

    def _one(prompt: str) -> RequestTiming:
        return engine.generate([prompt], params)[0].timing

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for timing in pool.map(_one, prompts):
            timings.append(timing)
    wall = time.perf_counter() - t0
    return timings, wall
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_loadgen.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add bench/loadgen.py tests/test_loadgen.py
git commit -m "feat(infopt): concurrency load generator"
```

---

## Task 6: report.py — honesty stamp + json + chart

**Files:**
- Create: `bench/report.py`
- Test: `tests/test_report.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_report.py
import json
from pathlib import Path
from bench.metrics import BenchSummary
from bench.report import HonestyStamp, write_report

def _summary():
    return BenchSummary(4, 400, 4.0, 100.0, 1.0, 2.5, 3.8, 3.96, 0.25)

def test_write_report_emits_json_with_stamp(tmp_path: Path):
    stamp = HonestyStamp(gpu="RTX 3060 6GB", model="Qwen2.5-0.5B", precision="fp16",
                         engine="vllm", n_runs=3, date_note="2026-06-11")
    out = tmp_path / "report.json"
    write_report(out, summary=_summary(), stamp=stamp,
                 quality={"gsm8k_exact_match": 0.42}, extra={"concurrency": 4})
    data = json.loads(out.read_text())
    assert data["stamp"]["gpu"] == "RTX 3060 6GB"
    assert data["summary"]["throughput_tok_s"] == 100.0
    assert data["quality"]["gsm8k_exact_match"] == 0.42
    assert data["extra"]["concurrency"] == 4
    # honesty guardrail: a report MUST carry both speed AND quality
    assert "summary" in data and "quality" in data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bench.report'`

- [ ] **Step 3: Write `bench/report.py`**

```python
"""bench.report — the HonestyStamp + report.json writer + a chart renderer.

Guardrail: every report carries the stamp (WHAT ran WHERE) and BOTH a speed summary and a quality dict,
so a number can never be shown without its provenance and its quality tradeoff.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from bench.metrics import BenchSummary


@dataclass(frozen=True)
class HonestyStamp:
    gpu: str
    model: str
    precision: str
    engine: str
    n_runs: int
    date_note: str   # passed in (not auto-now) so reports are deterministic/reproducible


def write_report(path: Path, *, summary: BenchSummary, stamp: HonestyStamp,
                 quality: dict, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stamp": asdict(stamp),
        "summary": asdict(summary),
        "quality": quality,
        "extra": extra or {},
    }
    path.write_text(json.dumps(payload, indent=2))


def render_chart(path: Path, *, labels: list[str], throughputs: list[float],
                 p95s: list[float], title: str) -> None:
    """A grouped bar chart: throughput vs p95 latency across labeled configs. Import matplotlib lazily."""
    import matplotlib
    matplotlib.use("Agg")  # headless / WSL2
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = range(len(labels))
    ax1.bar([i - 0.2 for i in x], throughputs, width=0.4, label="throughput (tok/s)")
    ax1.set_ylabel("throughput (tok/s)")
    ax2 = ax1.twinx()
    ax2.bar([i + 0.2 for i in x], p95s, width=0.4, color="orange", label="p95 latency (s)")
    ax2.set_ylabel("p95 latency (s)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_report.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add bench/report.py tests/test_report.py
git commit -m "feat(infopt): report writer with honesty stamp + chart"
```

---

## Task 7: quality.py + micro workload — the GSM8K anchor

**Files:**
- Create: `bench/quality.py`
- Create: `workloads/micro.py`
- Test: `tests/test_quality.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_quality.py
from bench.quality import extract_final_number, gsm8k_exact_match

def test_extract_final_number_handles_answer_marker():
    assert extract_final_number("...so the total is Answer: 42") == "42"
    assert extract_final_number("The result is 1,234 dollars") == "1234"
    assert extract_final_number("no digits here") is None

def test_gsm8k_exact_match_scores_fraction_correct():
    preds = ["Answer: 18", "Answer: 7", "nonsense"]
    golds = ["18", "8", "5"]
    assert gsm8k_exact_match(preds, golds) == 1 / 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_quality.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'bench.quality'`

- [ ] **Step 3: Write `bench/quality.py`**

```python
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
```

- [ ] **Step 4: Write `workloads/micro.py`** (no separate unit test — exercised live in Task 10)

```python
"""workloads.micro — fixed prompt sets. `gsm8k_prompts` loads real held-out math for the quality anchor."""
from __future__ import annotations

FIXED_PROMPTS = [
    "Explain what a KV cache is in one sentence.",
    "Summarize why batching speeds up LLM inference.",
    "List three benefits of quantization.",
    "What is time-to-first-token?",
]


def gsm8k_prompts(n: int) -> tuple[list[str], list[str]]:
    """Return (prompts, gold_answers) from GSM8K test. Lazy import so unit tests don't need datasets."""
    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split="test").select(range(n))
    prompts, golds = [], []
    for row in ds:
        prompts.append("Solve the problem. End with 'Answer: <number>'.\n\n" + row["question"])
        golds.append(row["answer"].split("####")[-1].strip().replace(",", ""))
    return prompts, golds
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_quality.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Run the FULL unit suite (all GPU-free units green before touching the GPU)**

Run: `.venv/bin/pytest -v`
Expected: PASS (all tasks 2–7 tests pass)

- [ ] **Step 7: Commit**

```bash
git add bench/quality.py workloads/micro.py tests/test_quality.py
git commit -m "feat(infopt): GSM8K quality anchor + micro workload"
```

---

## Task 8: HFEngine (live, GPU) — install heavy deps + smoke validate

**Files:**
- Create: `engines/hf_engine.py`

- [ ] **Step 1: Install the heavy stack (one-time; long)**

Run (from `inference-optimization-mastery/`):
```bash
.venv/bin/pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install "transformers>=4.44,<4.50"
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `cuda True NVIDIA GeForce RTX 3060 Laptop GPU`

- [ ] **Step 2: Write `engines/hf_engine.py`**

```python
"""engines.hf_engine — the HF Transformers baseline (no PagedAttention, no continuous batching).

This is the deliberately-unoptimized reference every later engine is measured against. Streaming is used
to capture a true TTFT. Models load in fp16 pinned to cuda (fail-loud on OOM, no silent CPU offload).
"""
from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from engines.base import GenOutput, GenParams, RequestTiming


class HFEngine:
    name = "hf-transformers"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16).to("cuda")
        self.model.eval()

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        import threading
        outs: list[GenOutput] = []
        for prompt in prompts:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            inputs = self.tok(text, return_tensors="pt").to("cuda")
            n_prompt = inputs["input_ids"].shape[1]
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
            kwargs = dict(**inputs, max_new_tokens=params.max_new_tokens, do_sample=False,
                          pad_token_id=self.tok.eos_token_id, streamer=streamer)
            t0 = time.perf_counter()
            thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
            thread.start()
            pieces, ttft = [], None
            for piece in streamer:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                pieces.append(piece)
            thread.join()
            latency = time.perf_counter() - t0
            out_text = "".join(pieces)
            n_out = len(self.tok(out_text)["input_ids"])
            outs.append(GenOutput(text=out_text, timing=RequestTiming(
                prompt_tokens=n_prompt, output_tokens=n_out, latency_s=latency, ttft_s=ttft)))
        return outs
```

- [ ] **Step 3: Smoke-validate live on the GPU**

Run:
```bash
.venv/bin/python -c "
from engines.hf_engine import HFEngine
from engines.base import GenParams
e = HFEngine()
o = e.generate(['What is 2+2? End with Answer: <number>'], GenParams(max_new_tokens=40))[0]
print('TEXT:', o.text[:120]); print('TIMING:', o.timing, 'tok/s', round(o.timing.tokens_per_sec,1))
"
```
Expected: prints generated text, a non-None `ttft_s`, `output_tokens > 0`, a plausible tok/s.

- [ ] **Step 4: Commit**

```bash
git add engines/hf_engine.py pyproject.toml
git commit -m "feat(infopt): HF Transformers baseline engine (live-validated)"
```

---

## Task 9: VLLMEngine (live, GPU)

**Files:**
- Create: `engines/vllm_engine.py`

- [ ] **Step 1: Install vLLM and verify import on this box**

Run:
```bash
.venv/bin/pip install "vllm>=0.6.2,<0.7"
.venv/bin/python -c "import vllm; print('vllm', vllm.__version__)"
```
Expected: prints a vLLM version. If the install fails on torch/CUDA mismatch, pin the vLLM version whose
wheel targets torch 2.4/cu121 (check the vLLM release notes) — record the working pin in `pyproject.toml`.

- [ ] **Step 2: Write `engines/vllm_engine.py`**

```python
"""engines.vllm_engine — vLLM backend (PagedAttention KV cache + continuous batching by default).

P0 uses vLLM at its defaults so the baseline shows vLLM-vs-HF as-is; P1 will SWEEP the knobs
(max_num_seqs, gpu_memory_utilization, max_num_batched_tokens, prefix caching). TTFT here is the
end-to-end single-request latency proxy (P1 switches to the streaming/metrics API for true TTFT).
"""
from __future__ import annotations

import time

from engines.base import GenOutput, GenParams, RequestTiming


class VLLMEngine:
    name = "vllm"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
                 gpu_memory_utilization: float = 0.85, max_num_seqs: int = 256) -> None:
        from vllm import LLM
        self.model_id = model_id
        # 0.85 (not 0.90) leaves headroom on the 6 GB card for the OS/WSL display allocation.
        self.llm = LLM(model=model_id, dtype="float16",
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_num_seqs=max_num_seqs, enforce_eager=False)
        self.tok = self.llm.get_tokenizer()

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
        from vllm import SamplingParams
        chat = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                                             tokenize=False, add_generation_prompt=True)
                for p in prompts]
        sp = SamplingParams(temperature=params.temperature, top_p=params.top_p,
                            max_tokens=params.max_new_tokens, seed=params.seed)
        t0 = time.perf_counter()
        results = self.llm.generate(chat, sp)
        latency = time.perf_counter() - t0
        outs: list[GenOutput] = []
        for r in results:
            comp = r.outputs[0]
            outs.append(GenOutput(text=comp.text, timing=RequestTiming(
                prompt_tokens=len(r.prompt_token_ids), output_tokens=len(comp.token_ids),
                latency_s=latency / len(results), ttft_s=None)))  # per-request TTFT comes in P1
        return outs
```

- [ ] **Step 3: Smoke-validate live**

Run:
```bash
.venv/bin/python -c "
from engines.vllm_engine import VLLMEngine
from engines.base import GenParams
e = VLLMEngine()
o = e.generate(['What is 2+2? End with Answer: <number>'], GenParams(max_new_tokens=40))[0]
print('TEXT:', o.text[:120]); print('TIMING:', o.timing, 'tok/s', round(o.timing.tokens_per_sec,1))
"
```
Expected: generated text + plausible tok/s (vLLM typically faster than HF even at batch 1). If OOM,
lower `gpu_memory_utilization` to 0.80.

- [ ] **Step 4: Commit**

```bash
git add engines/vllm_engine.py
git commit -m "feat(infopt): vLLM engine at defaults (live-validated)"
```

---

## Task 10: run_baseline.py — produce the P0 baseline report (live)

**Files:**
- Create: `scripts/run_baseline.py`

- [ ] **Step 1: Write `scripts/run_baseline.py`**

```python
"""scripts/run_baseline.py — P0 deliverable: HF vs vLLM baseline on Qwen2.5-0.5B.

Runs each engine over the SAME GSM8K prompts at concurrency=1 and a small concurrency to show vLLM's
batching edge, scores quality, and writes results/p0_baseline/{report_*.json, baseline.png}. Numbers
are written the instant they're produced (a mid-run cutoff still leaves partial evidence on disk).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.loadgen import run_load                       # noqa: E402
from bench.metrics import aggregate                      # noqa: E402
from bench.quality import gsm8k_exact_match              # noqa: E402
from bench.report import HonestyStamp, render_chart, write_report  # noqa: E402
from engines.base import GenParams                       # noqa: E402
from workloads.micro import gsm8k_prompts                # noqa: E402

OUT = ROOT / "results" / "p0_baseline"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _run(engine, prompts, golds, params, concurrency, label):
    # warmup (discarded)
    engine.generate(prompts[:2], params)
    timings, wall = run_load(engine, prompts, params, concurrency)
    summary = aggregate(timings, wall_time_s=wall)
    # quality: re-generate deterministically for scoring (greedy)
    preds = [o.text for o in engine.generate(prompts, params)]
    q = {"gsm8k_exact_match": gsm8k_exact_match(preds, golds)}
    stamp = HonestyStamp(gpu="RTX 3060 Laptop 6GB", model=MODEL, precision="fp16",
                         engine=engine.name, n_runs=1, date_note=str(date.today()))
    write_report(OUT / f"report_{label}.json", summary=summary, stamp=stamp,
                 quality=q, extra={"concurrency": concurrency})
    print(f"[{label}] {summary.throughput_tok_s:.1f} tok/s | p95 {summary.p95_latency_s:.2f}s | "
          f"gsm8k {q['gsm8k_exact_match']:.2f}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    prompts, golds = gsm8k_prompts(args.n)
    params = GenParams(max_new_tokens=args.max_new_tokens)

    from engines.hf_engine import HFEngine
    from engines.vllm_engine import VLLMEngine

    labels, tps, p95s = [], [], []
    for make, label in [(HFEngine, "hf"), (VLLMEngine, "vllm")]:
        eng = make(MODEL) if make is HFEngine else make(model_id=MODEL)
        s = _run(eng, prompts, golds, params, args.concurrency, label)
        labels.append(label); tps.append(s.throughput_tok_s); p95s.append(s.p95_latency_s)
        del eng
        import gc, torch; gc.collect(); torch.cuda.empty_cache()

    render_chart(OUT / "baseline.png", labels=labels, throughputs=tps, p95s=p95s,
                 title=f"P0 baseline — {MODEL} @ concurrency {args.concurrency} (RTX 3060)")
    print(f"[p0] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run the baseline live (the P0 deliverable)**

Run: `.venv/bin/python scripts/run_baseline.py --n 20 --concurrency 4`
Expected: prints `[hf] … tok/s …` and `[vllm] … tok/s …` (vLLM throughput > HF at concurrency 4), and
writes `results/p0_baseline/report_hf.json`, `report_vllm.json`, `baseline.png`. If 6 GB OOMs with both
models, the script frees each engine before the next (already handled); if still tight, run with `--n 10`.

- [ ] **Step 3: Update the README headline table with the real numbers**

Edit `README.md` P0 row to the measured `vLLM tok/s vs HF tok/s @ concurrency 4`, e.g.
`| P0 | baseline (HF vs vLLM) | vLLM <X> tok/s vs HF <Y> tok/s (<Zx>) @ c4, GSM8K <q> | RTX 3060 6GB |`.

- [ ] **Step 4: Commit the harness + first evidence**

```bash
git add scripts/run_baseline.py results/p0_baseline/ README.md
git commit -m "feat(infopt): P0 baseline run — HF vs vLLM on Qwen2.5-0.5B (measured)"
```

---

## Self-Review (done at write time)

- **Spec coverage:** P0 implements spec §2 architecture (bench/engines/workloads seams), §3 metrics
  (throughput/TTFT/p50/p95/p99/quality), §4 anchor model+GSM8K, §5 row P0, §6 layout, §8 DoD
  (live run + unit tests + report + honesty stamp). ✅
- **Placeholder scan:** every code step has complete code; no TODO/TBD. ✅
- **Type consistency:** `GenParams`/`RequestTiming`/`GenOutput`/`Engine` defined in Task 2 and used
  consistently in Tasks 3/5/8/9; `BenchSummary` defined Task 4 used in Task 6/10; `HonestyStamp` fields
  match between Task 6 def and Task 10 use. ✅
- **Honesty guardrail enforced in code:** `write_report` requires both `summary` and `quality`. ✅

## Next phases (separate plans, written after P0 lands)
P1 batching/KV sweeps · P2 quantization · P3 distillation · P4 spec-decode · P5 agentic e2e+SLO ·
P6 GPU sizing · P7 cloud (FP8/TensorRT-LLM/Triton). Each follows this same TDD + live-validate + report shape.
