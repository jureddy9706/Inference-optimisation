from engines.base import GenParams, RequestTiming, GenOutput


def test_genparams_defaults():
    p = GenParams(max_new_tokens=64)
    assert p.max_new_tokens == 64
    assert p.temperature == 0.0  # deterministic by default for reproducible A/B


def test_request_timing_tokens_per_sec_and_derived_tpot():
    # e2e 2.0s, ttft 0.2s, 21 output tokens → tpot = (2.0-0.2)/(21-1) = 0.09
    t = RequestTiming(prompt_tokens=10, output_tokens=21, e2e_s=2.0, ttft_s=0.2)
    assert round(t.tokens_per_sec, 2) == 10.5          # 21 / 2.0
    assert round(t.tpot_s, 3) == 0.09                  # derived in __post_init__


def test_request_timing_tpot_none_when_single_token():
    t = RequestTiming(prompt_tokens=5, output_tokens=1, e2e_s=0.3, ttft_s=0.3)
    assert t.tpot_s is None


def test_gen_output_carries_text_and_timing():
    t = RequestTiming(prompt_tokens=5, output_tokens=3, e2e_s=0.3, ttft_s=0.05)
    o = GenOutput(text="hi there", timing=t)
    assert o.text == "hi there"
    assert o.timing.output_tokens == 3
