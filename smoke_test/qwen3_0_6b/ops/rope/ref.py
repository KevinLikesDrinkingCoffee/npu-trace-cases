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

CASE = {'name': 'rope',
 'function': 'rope',
 'axes': None,
 'description': 'NeoX half rotation on normalized Q/K; BF16 intermediate '
                'rounding.',
 'phases': ['prefill', 'decode'],
 'dtype': 'bf16',
 'fixture_prefill_tokens': 16,
 'fixture_decode_tokens': 1,
 'fixture_decode_past': 16}

def rotary_native(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool = True,
    enable_fp32_compute: bool = False,
) -> torch.Tensor:
    """Args:
    x: [batch_size (optional), seq_len, num_heads, head_size]
    cos: [seq_len, head_size // 2]
    sin: [seq_len, head_size // 2]
    is_neox_style: Whether to use the Neox-style or GPT-J-style.
    enable_fp32_compute: Temporarily convert x, cos, sin to FP32 dtype
                         for higher accuracy.

    """
    origin_dtype = x.dtype
    if enable_fp32_compute:
        x = x.float()

    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)

    if is_neox_style:
        x1, x2 = torch.chunk(x, 2, dim=-1)
    else:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]

    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin

    if is_neox_style:
        output = torch.cat((o1, o2), dim=-1)
    else:
        output = torch.stack((o1, o2), dim=-1).flatten(-2)

    if enable_fp32_compute:
        output = output.to(origin_dtype)
    return output

def rope(x, cos, sin):
    # Native vLLM NeoX half rotation; BF16 arithmetic matches HF eager path.
    return rotary_native(x.transpose(1, 2), cos, sin, True, False).transpose(1, 2)

def run(**inputs):
    return rope(**inputs)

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
