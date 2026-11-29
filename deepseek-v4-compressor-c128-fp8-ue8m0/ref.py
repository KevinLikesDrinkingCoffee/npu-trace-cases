#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 (vLLM excerpts identified below)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (upstream excerpts)
"""Standalone deepseek-v4-compressor-c128-fp8-ue8m0.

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
 'name': 'deepseek-v4-compressor-c128-fp8-ue8m0',
 'seed': 2037,
 'operator': 'compressor',
 'model_family': 'deepseek-v4',
 'stage': 'primitive',
 'precision': ['fp8-e4m3', 'ue8m0', 'bf16', 'fp32'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'compress_ratio': 128, 'tokens': 32}, 'small': {'compress_ratio': 128, 'tokens': 3}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'_run_compress_eager': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L256-L336',
                                    '_run_save_partial_states_eager': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L205-L221',
                                    '_apply_gptj_rope': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L71-L76',
                                    'make_cos_sin_cache': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py#L50-L62'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted compression/state-store functions; real head_dim=512 and NoPE/RoPE '
                          'byte layout. RoPE cache is supplied as an input using upstream test cache, not '
                          'full model YaRN preprocessing.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'}}


# ---- Operator body: edit this implementation for this case ----

def compressor(case, sh):
    ratio, t = sh["compress_ratio"], sh["tokens"]
    coff = 2 if ratio == 4 else 1
    width, window = coff * 512, coff * ratio
    slots = (t + 1) * ratio
    kv, scores = rand(slots, width, dtype=torch.float32), rand(slots, width, dtype=torch.float32)
    ape = rand(ratio, width, scale=.1, dtype=torch.float32)
    state = torch.zeros(1, slots, width * 2)
    _run_save_partial_states_eager(state, kv, scores, ape, torch.arange(slots), torch.arange(slots), ratio)
    positions = (torch.arange(t) + 1) * ratio - 1
    gather = positions[:, None] - torch.arange(window - 1, -1, -1)[None]
    gather = gather.clamp_min(-1)
    mapping = torch.arange(t)
    weight = rand(512, scale=.02, dtype=torch.float32) + 1
    # This operator consumes a caller-supplied RoPE cache. The fixture follows the
    # upstream kernel test, not the complete model's YaRN cache builder.
    cache = make_cos_sin_cache(slots, 64, torch.float32, str(state.device))
    out = _make_cache(1, t)
    inputs = {"state_cache": state.clone(), "gather_slots": gather, "positions": positions,
              "kv_slot_mapping": mapping, "rms_weight": weight, "cos_sin_cache": cache}
    _run_compress_eager(state, gather, positions, mapping, weight, 1e-6, cache, out, t, ratio)
    return inputs, {"packed_kv_cache": out}, {}



def execute(case, shape):

    return compressor(case, shape)


# ---- Required math and quantization helpers ----


# Local source template: _support/vendor.py:HEAD_DIM

HEAD_DIM = 512


# Local source template: _support/vendor.py:ROPE_DIM

ROPE_DIM = 64


# Local source template: _support/vendor.py:NOPE_DIM

NOPE_DIM = 448


# Local source template: _support/vendor.py:QUANT_BLOCK

QUANT_BLOCK = 64


# Local source template: _support/vendor.py:SCALE_BYTES_PER_TOKEN

SCALE_BYTES_PER_TOKEN = 8


# Local source template: _support/vendor.py:TOKEN_DATA_BYTES

TOKEN_DATA_BYTES = 576


# Local source template: _support/vendor.py:FP8_MAX

FP8_MAX = 448.0


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L71-L76

def _apply_gptj_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L79-L81

def _make_cache(num_blocks: int, block_size: int) -> torch.Tensor:
    block_bytes = block_size * TOKEN_DATA_BYTES + block_size * SCALE_BYTES_PER_TOKEN
    return torch.zeros(num_blocks, block_bytes, dtype=torch.uint8)


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L205-L221

def _run_save_partial_states_eager(
    state_cache, kv, score, ape, positions, slot_mapping, compress_ratio
):
    """Reference: state_cache[block_idx, pos_in_block, :W] = kv;
    state_cache[..., W:] = score + ape[position % compress_ratio]; skip
    slot < 0. Mutates state_cache in place, matching the op's contract."""
    state_width = kv.shape[-1]
    block_size = state_cache.shape[1]
    valid = slot_mapping >= 0
    idx = valid.nonzero(as_tuple=True)[0]
    slots = slot_mapping[idx]
    block_idx = slots // block_size
    pos_in_block = slots % block_size

    state_cache[block_idx, pos_in_block, :state_width] = kv[idx]
    ape_row = ape[positions[idx] % compress_ratio]
    state_cache[block_idx, pos_in_block, state_width:] = score[idx] + ape_row


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L256-L336

def _run_compress_eager(
    state_cache,
    gather_slots,
    positions,
    kv_slot_mapping,
    rms_norm_weight,
    rms_norm_eps,
    cos_sin_cache,
    kv_cache,
    kv_cache_block_size,
    compress_ratio,
):
    """Reference for the per-channel-softmax-pooling + RMSNorm + NoPE-UE8M0
    quant + GPT-J RoPE math writing the main (head_dim=512) fp8_ds_mla
    layout."""
    num_tokens, window = gather_slots.shape
    state_width = state_cache.shape[-1] // 2
    state_block_size = state_cache.shape[1]
    num_quant_blocks = NOPE_DIM // QUANT_BLOCK

    w_idx = torch.arange(window)
    head_offset = torch.where(w_idx >= compress_ratio, HEAD_DIM, 0)

    for t in range(num_tokens):
        position = int(positions[t])
        if (position + 1) % compress_ratio != 0:
            continue
        kv_slot = int(kv_slot_mapping[t])
        if kv_slot < 0:
            continue

        slots = gather_slots[t]
        valid_w = slots >= 0
        safe_slots = slots.clamp(min=0)
        block_idx = safe_slots // state_block_size
        pos_in_block = safe_slots % state_block_size

        rows = state_cache[block_idx, pos_in_block]  # [window, 2*state_width]
        col = head_offset.unsqueeze(-1) + torch.arange(HEAD_DIM)
        kv_vals = torch.gather(rows, 1, col)
        score_col = state_width + col
        score_vals = torch.gather(rows, 1, score_col)
        score_vals = torch.where(
            valid_w.unsqueeze(-1), score_vals, torch.full_like(score_vals, -torch.inf)
        )

        weights = torch.softmax(score_vals, dim=0)
        compressed = (kv_vals * weights).sum(dim=0)  # [HEAD_DIM]

        variance = compressed.pow(2).mean()
        normed = compressed * torch.rsqrt(variance + rms_norm_eps) * rms_norm_weight

        quant_input = normed.to(torch.bfloat16).to(torch.float32)

        compressed_pos = (position // compress_ratio) * compress_ratio
        cos = cos_sin_cache[compressed_pos, : ROPE_DIM // 2]
        sin = cos_sin_cache[compressed_pos, ROPE_DIM // 2 :]
        rotated_rope = _apply_gptj_rope(normed[NOPE_DIM:].clone(), cos, sin)

        nope_vals = quant_input[:NOPE_DIM].view(num_quant_blocks, QUANT_BLOCK)
        absmax = nope_vals.abs().amax(dim=-1).clamp(min=1e-4)
        exponent = torch.ceil(torch.log2(absmax / FP8_MAX))
        inv_scale = torch.exp2(-exponent)
        scaled = (nope_vals * inv_scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
        nope_fp8_bytes = scaled.to(torch.float8_e4m3fn).reshape(-1).view(torch.uint8)
        scale_bytes = (exponent + 127.0).clamp(0, 255).to(torch.uint8)
        rope_bf16_bytes = rotated_rope.to(torch.bfloat16).contiguous().view(torch.uint8)

        block_idx_kv = kv_slot // kv_cache_block_size
        pos_in_block_kv = kv_slot % kv_cache_block_size
        token_off = pos_in_block_kv * TOKEN_DATA_BYTES
        kv_cache[block_idx_kv, token_off : token_off + NOPE_DIM] = nope_fp8_bytes
        kv_cache[block_idx_kv, token_off + NOPE_DIM : token_off + TOKEN_DATA_BYTES] = (
            rope_bf16_bytes
        )
        scale_off = (
            kv_cache_block_size * TOKEN_DATA_BYTES
            + pos_in_block_kv * SCALE_BYTES_PER_TOKEN
        )
        kv_cache[block_idx_kv, scale_off : scale_off + num_quant_blocks] = scale_bytes
        kv_cache[block_idx_kv, scale_off + num_quant_blocks] = 0


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py#L50-L62

def make_cos_sin_cache(max_pos: int, rope_dim: int, dtype, device):
    """Build a cos||sin cache matching DeepseekV4ScalingRotaryEmbedding layout.
    cos_sin_cache[pos, :rope_dim/2] = cos(theta), [rope_dim/2:] = sin(theta).
    """
    base = 10000.0
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)  # [max_pos, rope_dim/2]
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)  # [max_pos, rope_dim]
    return cache.to(dtype)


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
