from engines.base import RequestTiming
from bench.metrics import aggregate, BenchSummary, Dist


def _timings():
    # 4 requests, 100 out tokens each, e2e 1,2,3,4 s, ttft .1,.2,.3,.4
    return [RequestTiming(prompt_tokens=10, output_tokens=100, e2e_s=e, ttft_s=0.1 * i)
            for i, e in enumerate([1.0, 2.0, 3.0, 4.0], start=1)]


def test_aggregate_throughput_and_distributions():
    s = aggregate(_timings(), wall_time_s=4.0)
    assert isinstance(s, BenchSummary)
    assert s.n_requests == 4
    assert s.total_output_tokens == 400
    assert round(s.throughput_tok_s, 1) == 100.0     # 400 tokens / 4.0 s wall
    assert round(s.throughput_req_s, 2) == 1.0
    assert isinstance(s.e2e_s, Dist)
    assert s.e2e_s.p50 == 2.5                          # median of 1,2,3,4
    assert s.e2e_s.p95 >= 3.0
    assert round(s.ttft_s.mean, 3) == 0.25             # mean of .1,.2,.3,.4
    assert s.tpot_s is not None                         # derived per request, then aggregated


def test_aggregate_empty_is_safe():
    s = aggregate([], wall_time_s=1.0)
    assert s.n_requests == 0
    assert s.throughput_tok_s == 0.0
    assert s.e2e_s is None
