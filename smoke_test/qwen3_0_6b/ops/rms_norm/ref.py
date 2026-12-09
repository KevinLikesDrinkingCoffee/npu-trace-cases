#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Upstream excerpts: vLLM contributors; Qwen team, Alibaba Group and HuggingFace Inc.
# See smoke_test/qwen3_0_6b/upstream/SOURCES.json for pinned sources and hashes.
# This file is standalone: python ref.py --phase decode --small --device cuda
from __future__ import annotations
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F

CASE = {'name': 'rms_norm',
 'function': 'rms_norm',
 'axes': None,
 'description': 'Input/post-attention RMSNorm; FP32 reduction, BF16 output, '
                'epsilon=1e-6.',
 'phases': ['prefill', 'decode'],
 'dtype': 'bf16',
 'fixture_prefill_tokens': 16,
 'fixture_decode_tokens': 1,
 'fixture_decode_past': 16}

def rms_native(self, hidden_states: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * hidden_states.to(input_dtype)

def rms_norm(x, weight, eps=1e-6):
    return rms_native(SimpleNamespace(weight=weight, variance_epsilon=eps), x)

def run(**inputs):
    return rms_norm(**inputs)

"""CLI copied into each standalone operator file by build_cases.py."""


def fixture(case, phase="prefill", small=False, device="cpu"):
    torch.manual_seed(610)
    b, t, past = 1, (7 if small else 16) if phase == "prefill" else 1, 0 if phase == "prefill" else 16
    h, inter, hq, hk, d, vocab = (64, 192, 4, 2, 16, 257) if small else (1024, 3072, 16, 8, 128, 151936)
    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16) * .1
    x = rand(b, t, h)
    fn = case["function"]
    if fn == "linear":
        dims = {"H": h, "I": inter, "Q": hq*d, "KV": hk*d, "V": vocab}
        k, n = (dims[a] for a in case["axes"])
        return dict(x=rand(b, t, k), weight=rand(n, k))
    if fn == "embedding":
        return dict(token_ids=torch.randint(vocab, (b, t), device=device), weight=rand(vocab, h))
    if fn == "rms_norm":
        width = d if case["name"] == "qk_norm" else h
        xx = rand(b, hq, t, d) if width == d else x
        return dict(x=xx, weight=torch.ones(width, device=device, dtype=torch.bfloat16), eps=1e-6)
    if fn == "reshape_heads":
        return dict(x=rand(b, t, hq*d), heads=hq, head_dim=d)
    if fn == "merge_heads":
        return dict(x=rand(b, hq, t, d))
    positions = torch.arange(past, past+t, device=device)
    if fn == "rope_table":
        return dict(positions=positions, head_dim=d, theta=1000000.)
    if fn == "rope":
        return dict(x=rand(b, hq, t, d), cos=rand(t, d//2), sin=rand(t, d//2))
    if fn == "kv_append":
        return dict(k_cache=rand(b, hk, 64, d), v_cache=rand(b, hk, 64, d),
                    key=rand(b, hk, t, d), value=rand(b, hk, t, d), start=past)
    if fn == "gqa_expand":
        return dict(x=rand(b, hk, past+t, d), repeats=hq//hk)
    if fn == "qk_matmul":
        return dict(query=rand(b, hq, t, d), key=rand(b, hq, past+t, d))
    if fn == "scale_mask_softmax":
        return dict(scores=rand(b, hq, t, past+t), positions=positions, head_dim=d)
    if fn == "pv_matmul":
        p = torch.softmax(rand(b, hq, t, past+t).float(), -1).bfloat16()
        return dict(probabilities=p, value=rand(b, hq, past+t, d))
    if fn == "residual_add":
        return dict(x=x, residual=rand(b, t, h))
    if fn == "silu_mul":
        return dict(gate=rand(b, t, inter), up=rand(b, t, inter))
    if fn == "greedy_argmax":
        return dict(logits=rand(b, vocab))
    raise ValueError(fn)


def cpu_copy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(cpu_copy(v) for v in x)
    return x


def main():
    parser = argparse.ArgumentParser(description=CASE["description"])
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        inputs = fixture(CASE, args.phase, args.small, args.device)
        saved_inputs = cpu_copy(inputs) if args.save else None
        outputs = run(**inputs)
        tensors = outputs if isinstance(outputs, tuple) else (outputs,)
        for value in tensors:
            assert value.dtype in (torch.bfloat16, torch.int64)
            assert torch.isfinite(value.float()).all()
            print(tuple(value.shape), value.dtype, value.device)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(case=CASE, phase=args.phase, small=args.small,
                            inputs=saved_inputs, outputs=cpu_copy(outputs)), args.save)
    print("OK")


if __name__ == "__main__":
    main()
