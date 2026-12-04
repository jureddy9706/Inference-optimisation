"""engines.hf_engine — the HF Transformers baseline (no PagedAttention, no continuous batching).

The deliberately-unoptimized reference every later engine is measured against. Streaming captures a true
TTFT; E2E is the full wall; TPOT is derived (base.RequestTiming). fp16 pinned to cuda (fail-loud on OOM,
no silent CPU offload). Concurrency is simulated by the loadgen's thread pool — HF has no batcher, so
concurrent requests contend on the GPU (which is exactly the baseline we want to expose).
"""
from __future__ import annotations

import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from bench.loadgen import threaded_workload
from engines.base import GenOutput, GenParams, RequestTiming


class HFEngine:
    name = "hf-transformers"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16).to("cuda")
        self.model.eval()

    def generate(self, prompts: list[str], params: GenParams) -> list[GenOutput]:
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
            e2e = time.perf_counter() - t0
            out_text = "".join(pieces)
            n_out = len(self.tok(out_text)["input_ids"])
            outs.append(GenOutput(text=out_text, timing=RequestTiming(
                prompt_tokens=n_prompt, output_tokens=n_out, e2e_s=e2e, ttft_s=ttft)))
        return outs

    def run_workload(self, prompts, params, concurrency):
        return threaded_workload(self, prompts, params, concurrency)
