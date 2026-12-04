import json
from pathlib import Path

from bench.metrics import BenchSummary, Dist
from bench.report import HonestyStamp, write_report


def _summary():
    return BenchSummary(
        n_requests=4, total_output_tokens=400, wall_time_s=4.0,
        throughput_tok_s=100.0, throughput_req_s=1.0,
        e2e_s=Dist(2.5, 2.5, 3.8, 3.96), ttft_s=Dist(0.25, 0.25, 0.38, 0.39),
        tpot_s=Dist(0.02, 0.02, 0.03, 0.03))


def test_write_report_emits_json_with_stamp_and_full_metrics(tmp_path: Path):
    stamp = HonestyStamp(gpu="RTX 3060 6GB", model="DeepSeek-R1-Distill-Qwen-1.5B", precision="fp16",
                         engine="vllm", n_runs=3, date_note="2026-06-11")
    out = tmp_path / "report.json"
    write_report(out, summary=_summary(), stamp=stamp,
                 quality={"gsm8k_exact_match": 0.55}, extra={"concurrency": 4})
    data = json.loads(out.read_text())
    assert data["stamp"]["gpu"] == "RTX 3060 6GB"
    assert data["summary"]["throughput_tok_s"] == 100.0
    assert data["summary"]["ttft_s"]["p95"] == 0.38     # nested Dist serialized
    assert data["summary"]["tpot_s"]["mean"] == 0.02
    assert data["quality"]["gsm8k_exact_match"] == 0.55
    # honesty guardrail: a report MUST carry both speed AND quality
    assert "summary" in data and "quality" in data
