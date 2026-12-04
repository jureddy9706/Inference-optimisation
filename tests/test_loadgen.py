from engines.base import GenParams
from engines.fake_engine import FakeEngine
from bench.loadgen import threaded_workload


def test_threaded_workload_returns_outputs_and_wall_time():
    eng = FakeEngine(sec_per_token=0.002, prompt_tokens=3)
    outs, wall = threaded_workload(eng, prompts=["a", "b", "c", "d"],
                                   params=GenParams(max_new_tokens=5), concurrency=2)
    assert len(outs) == 4
    assert all(o.timing.output_tokens == 5 for o in outs)
    assert all(o.timing.ttft_s is not None for o in outs)
    assert all(isinstance(o.text, str) for o in outs)
    assert wall > 0


def test_concurrency_is_faster_than_serial():
    eng = FakeEngine(sec_per_token=0.005, prompt_tokens=3)
    prompts = ["x"] * 8
    _, wall_serial = threaded_workload(eng, prompts, GenParams(max_new_tokens=5), concurrency=1)
    _, wall_par = threaded_workload(eng, prompts, GenParams(max_new_tokens=5), concurrency=4)
    assert wall_par < wall_serial  # parallel dispatch overlaps the per-request sleeps


def test_fake_engine_run_workload_delegates():
    eng = FakeEngine(sec_per_token=0.001)
    timings, wall = eng.run_workload(["a", "b"], GenParams(max_new_tokens=3), concurrency=2)
    assert len(timings) == 2 and wall > 0
