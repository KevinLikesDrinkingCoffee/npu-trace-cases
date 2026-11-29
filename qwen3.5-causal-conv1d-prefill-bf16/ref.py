#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 (vLLM excerpts identified below)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (upstream excerpts)
"""Standalone qwen3.5-causal-conv1d-prefill-bf16.

Run: python ref.py --small [--device cuda] [--save golden.pt]
The operator body is below; its required math/quantization helpers and CLI follow.
Copy this file anywhere: only PyTorch/NumPy and the Python standard library are needed.
Upstream source URLs accompany the retained reference function bodies.
Local edits take effect in both this CLI and verify_all.py; rebuilding with
tools/inline_refs.py or tools/build_catalog.py replaces those edits.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import torch
import torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
SCHEMA = 2


# ---- Case metadata ----

CASE = {'schema_version': 2,
 'name': 'qwen3.5-causal-conv1d-prefill-bf16',
 'seed': 2025,
 'operator': 'convolution',
 'model_family': 'qwen3.5',
 'stage': 'prefill',
 'precision': ['bf16', 'fp32'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'batch': 1, 'channels': 8192, 'tokens': 2048},
            'small': {'batch': 2, 'channels': 32, 'tokens': 11}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'causal_conv1d_ref': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mamba/test_causal_conv1d.py#L32-L70'},
            'model_config': {'model': 'Qwen/Qwen3.5-35B-A3B',
                             'revision': '2508b2437e382c605eb0fc52b83f5545960f6b4a',
                             'url': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json',
                             'sha256': '5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted depthwise causal convolution reference including input and output '
                          'state.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'}}


# ---- Operator body: edit this implementation for this case ----

def convolution(case, sh):
    x, w = rand(sh["batch"], sh["channels"], sh["tokens"]), rand(sh["channels"], 4, scale=.2)
    state = rand(sh["batch"], sh["channels"], 3)
    out, final = causal_conv1d_ref(x, w, initial_states=state, return_final_states=True)
    return {"x": x, "weight": w, "initial_state": state}, {"y": out, "final_state": final}, {}



def execute(case, shape):

    return convolution(case, shape)


# ---- Required math and quantization helpers ----


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mamba/test_causal_conv1d.py#L32-L70

def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = "silu",
):
    """x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    initial_states: (batch, dim, width - 1)
    final_states_out: (batch, dim, width - 1)

    out: (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(
            dtype_in
        )  # (batch, dim, width - 1)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


# Local source template: _support/operators.py:rand

def rand(*shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape) * scale).to(dtype)


# ---- Standalone execution / golden comparison ----

def fingerprint(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def implementation_fingerprint(case=None):
    """Hash this executable file, including local edits to its operator body."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def estimated_bytes(case, s):
    op = case["operator"]
    if op == "linear":
        return 40 * (s["m"] * s["k"] + s["n"] * s["k"] + s["m"] * s["n"])
    if op == "dense_ffn":
        return 40 * (3 * s["hidden"] * s["intermediate"] +
                     s["tokens"] * (s["hidden"] + 3 * s["intermediate"]))
    if op == "moe":
        return 40 * (s["experts"] + 1) * 3 * s["hidden"] * s["intermediate"]
    if op == "paged_attention":
        return 32 * s["batch"] * s["q_heads"] * (s["kv"] * s["head_dim"] + s["query"] * s["kv"])
    if op == "sparse_attention":
        return 24 * (s["tokens"] * s["topk"] * s["head_dim"] + s["tokens"] * s["heads"] * s["topk"])
    if op == "gdn":
        return 32 * s["batch"] * s["value_heads"] * (s["key_dim"] * s["value_dim"] + s["tokens"] * (2 * s["key_dim"] + s["value_dim"]))
    return max(64 << 20, 32 * sum(v for v in s.values() if isinstance(v, int)))


def _check_tensors(values, namespace):
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{namespace} must be a nonempty tensor mapping")
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{namespace}.{name} is not a tensor")
        if value.dtype == torch.float16:
            raise AssertionError(f"FP16 is excluded: {namespace}.{name}")
        if value.is_floating_point() and not torch.isfinite(value.float()).all():
            raise AssertionError(f"nonfinite tensor: {namespace}.{name}")


def run_case(case, profile="small", seed=None, max_memory_gib=2.0, device="cpu"):
    shape = case["shapes"][profile]
    estimate = estimated_bytes(case, shape)
    if estimate > max_memory_gib * (1 << 30):
        raise MemoryError(f"estimated {estimate / (1 << 30):.2f} GiB exceeds --max-memory-gib={max_memory_gib}; use small or increase explicitly")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("supported devices are cpu and cuda[:index]")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select a CUDA-enabled PyTorch environment or use --device cpu")
        device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    seed = case["seed"] if seed is None else seed
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(os.environ.get("NPU_CASE_THREADS", "2"))))
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    start = time.perf_counter()
    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
        with torch.inference_mode(), torch.device(device):
            inputs, outputs, metrics = execute(case, shape)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
    _check_tensors(inputs, "inputs")
    _check_tensors(outputs, "outputs")
    for namespace, values in (("inputs", inputs), ("outputs", outputs)):
        for name, value in values.items():
            if value.device != device:
                raise AssertionError(f"{namespace}.{name} is on {value.device}, expected {device}")
    return {"schema_version": SCHEMA, "case_name": case["name"], "case_fingerprint": fingerprint(case),
            "implementation_fingerprint": implementation_fingerprint(case), "profile": profile,
            "shape": shape, "seed": seed, "upstream_commit": case["source"]["commit"],
            "torch_version": str(torch.__version__), "device": str(device),
            "inputs": inputs, "outputs": outputs, "metrics": metrics, "seconds": elapsed}


def save_bundle(bundle, path):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    portable = dict(bundle)
    for namespace in ("inputs", "outputs"):
        portable[namespace] = {k: v.detach().cpu() for k, v in bundle[namespace].items()}
    torch.save(portable, tmp)
    tmp.replace(path)


def compare_outputs(actual, expected, tolerance):
    if set(actual) != set(expected):
        raise AssertionError(f"output keys differ: actual={sorted(actual)} expected={sorted(expected)}")
    max_abs = 0.0
    for name, value in actual.items():
        ref = expected[name]
        if not isinstance(ref, torch.Tensor) or value.shape != ref.shape or value.dtype != ref.dtype:
            raise AssertionError(f"{name}: shape/dtype mismatch")
        value, ref = value.detach().cpu(), ref.detach().cpu()
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            if not torch.equal(value.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)):
                raise AssertionError(f"{name}: FP8 storage bytes differ")
        elif value.is_floating_point():
            torch.testing.assert_close(value.float(), ref.float(), atol=tolerance["atol"],
                                       rtol=tolerance["rtol"], equal_nan=False, msg=lambda msg: f"{name}: {msg}")
            if value.numel():
                max_abs = max(max_abs, float((value.float() - ref.float()).abs().max()))
        elif not torch.equal(value, ref):
            raise AssertionError(f"{name}: integer/packed/boolean output mismatch")
    return max_abs


def compare_bundle(bundle, path, case):
    ref = torch.load(Path(path).expanduser().resolve(), map_location="cpu", weights_only=True)
    for key in ("schema_version", "case_name", "case_fingerprint", "implementation_fingerprint",
                "profile", "shape", "seed", "upstream_commit", "device"):
        if ref.get(key) != bundle[key]:
            raise AssertionError(f"golden {key} mismatch; regenerate for this implementation")
    if set(ref.get("inputs", {})) != set(bundle["inputs"]):
        raise AssertionError("golden input keys differ")
    for key, value in bundle["inputs"].items():
        old = ref["inputs"][key]
        value = value.detach().cpu()
        if value.dtype != old.dtype or value.shape != old.shape:
            raise AssertionError(f"golden input shape/dtype differs: {key}")
        # Flatten before byte view also supports scalar scale tensors.
        if not torch.equal(value.contiguous().reshape(-1).view(torch.uint8), old.contiguous().reshape(-1).view(torch.uint8)):
            raise AssertionError(f"golden input differs: {key}")
    return compare_outputs(bundle["outputs"], ref["outputs"], case["tolerance"])


def main(case):
    ap = argparse.ArgumentParser(description=case["name"])
    ap.add_argument("--meta", action="store_true")
    profile = ap.add_mutually_exclusive_group()
    profile.add_argument("--small", action="store_true", help="default: CPU smoke shapes")
    profile.add_argument("--full", action="store_true", help="model-dimensional shapes; memory-guarded")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda[:index]")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--max-memory-gib", type=float, default=2.)
    args = ap.parse_args()
    if args.meta:
        print(json.dumps(case, indent=2, ensure_ascii=False))
        return
    bundle = run_case(case, "default" if args.full else "small", args.seed, args.max_memory_gib, args.device)
    for name, value in bundle["outputs"].items():
        print(f"[{name}] shape={tuple(value.shape)} dtype={value.dtype} device={value.device}")
    if args.compare:
        print(f"compare PASS max_abs_diff={compare_bundle(bundle, args.compare, case):.6g}")
    if args.save:
        save_bundle(bundle, args.save)
        print(f"saved inputs + outputs -> {args.save}")
    print(json.dumps(bundle["metrics"], ensure_ascii=False))
    print("OK")



if __name__ == '__main__':
    main(CASE)
