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
