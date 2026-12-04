from bench.sizing import (GPUSpec, cost_per_million_tokens, gpus_for_qps, kv_bytes_per_token,
                          max_concurrent_seqs, scale_throughput)


def test_kv_bytes_per_token_matches_formula():
    # DeepSeek-R1-Distill-Qwen-1.5B: 28 layers, 2 KV heads (GQA), head_dim 128, fp16
    assert kv_bytes_per_token(28, 2, 128, 2) == 2 * 28 * 2 * 128 * 2  # 28,672 bytes/token


def test_max_concurrent_seqs_uses_kv_budget():
    # 48 GB GPU, 1 GB weights (INT4), 1 GB overhead → 46 GB KV; 28672 B/tok × 2048 ctx ≈ 0.0547 GB/seq
    n = max_concurrent_seqs(vram_gb=48, weight_gb=1.0, kv_bytes_per_tok=28672, context_len=2048,
                            overhead_gb=1.0)
    assert n > 700 and n < 900  # ~840


def test_scale_throughput_is_bandwidth_linear():
    # 3060 (360 GB/s) measured 1100 tok/s → A100 (2039 GB/s) ≈ 1100 × (2039/360)
    out = scale_throughput(1100.0, 360.0, 2039.0)
    assert round(out) == round(1100.0 * 2039.0 / 360.0)


def test_gpus_for_qps_rounds_up():
    # 10 req/s target, 512 tokens/req, a GPU doing 1024 tok/s → 2 req/s per GPU → ceil(10/2)=5
    assert gpus_for_qps(target_qps=10, tokens_per_request=512, per_gpu_tok_s=1024) == 5


def test_cost_per_million_tokens():
    # $1/hr at 1000 tok/s → (1/3600)/1000*1e6 ≈ $0.2778 / 1M tokens
    assert round(cost_per_million_tokens(1.0, 1000.0), 4) == round((1 / 3600) / 1000 * 1e6, 4)


def test_gpuspec_is_a_dataclass():
    g = GPUSpec("L40S", 48, 864, 1.0)
    assert g.name == "L40S" and g.vram_gb == 48
