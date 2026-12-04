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
    assert outs[0].timing.tpot_s is not None           # derived
    assert elapsed >= 0.01  # 10 tokens * 0.001 s, two requests
