#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 (vLLM excerpts identified below)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (upstream excerpts)
"""Standalone deepseek-v4-sparse-mqa-fp8-ue8m0-kv.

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
 'name': 'deepseek-v4-sparse-mqa-fp8-ue8m0-kv',
 'seed': 2034,
 'operator': 'sparse_attention',
 'model_family': 'deepseek-v4',
 'stage': 'prefill+decode',
 'precision': ['bf16', 'fp32', 'fp8-e4m3', 'ue8m0'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'tokens': 32, 'heads': 64, 'head_dim': 512, 'kv': 16384, 'topk': 640},
            'small': {'tokens': 5, 'heads': 4, 'head_dim': 128, 'kv': 67, 'topk': 17}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'reference_mla_sparse_prefill': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L27-L78',
                                    '_merge_two_lse': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L14-L23'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted sparse MQA reference with caller-supplied indices and attention '
                          'sink; compression and top-k selection are separate cases. No full-model '
                          'equivalence claim.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'kv_quantization': 'fp8-e4m3'}


# ---- Operator body: edit this implementation for this case ----

def sparse_attention(case, sh):
    t, h, d, kvlen, topk = (sh[k] for k in ("tokens", "heads", "head_dim", "kv", "topk"))
    q, kv = rand(t, h, d), rand(kvlen, 1, d)
    indices = torch.stack([torch.randperm(kvlen)[:topk] for _ in range(t)])[:, None].to(torch.int32)
    indices[0, 0, -1] = -1
    sink = rand(h, scale=.1, dtype=torch.float32)
    inputs = {"query": q, "kv": kv, "indices": indices, "attention_sink": sink}
    kf = kv.float()
    if case.get("kv_quantization"):
        # V4 main cache: 448 NoPE FP8 lanes + 64 BF16 rotary lanes, not V3's 576-D latent cache.
        nope = d - 64
        qt = quantize(kv[:, 0, :nope].contiguous(), "fp8-e4m3", 64, "ue8m0")
        add_storage(inputs, "kv.nope.", qt.storage)
        kf = torch.cat([qt.dequantize(), kv[:, 0, nope:].float()], -1)[:, None]
    y, _, _, _ = reference_mla_sparse_prefill(q, kf, indices, d ** -.5, d, attn_sink=sink)
    return inputs, {"y": y.bfloat16()}, {}



def execute(case, shape):

    return sparse_attention(case, shape)


# ---- Required math and quantization helpers ----


# Local source template: _support/vendor.py:FLOAT4_E2M1_MAX_RECIPROCAL

FLOAT4_E2M1_MAX_RECIPROCAL = 1.0 / 6.0


# Local source template: _support/vendor.py:kE2M1ToFloat

kE2M1ToFloat = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L767-L774

def get_reciprocal(x):
    if isinstance(x, torch.Tensor):
        # torch.where yields operation not permitted when stream is capturing.
        return 1.0 / (x + (x == 0) * 1e8)
    elif isinstance(x, (float, int)):
        return 0.0 if x == 0 else 1.0 / x
    else:
        raise TypeError("Input must be a float, int, or a torch.Tensor.")


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L777-L788

def cast_to_fp4(x):
    sign = torch.sign(x)
    x = torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L791-L805

def ref_nvfp4_quant(x, global_scale, block_size):
    assert global_scale.dtype == torch.float32
    assert x.ndim == 2
    m, n = x.shape
    x = torch.reshape(x, (m, n // block_size, block_size))
    vec_max = torch.max(torch.abs(x), dim=-1, keepdim=True)[0].to(torch.float32)
    scale = global_scale * (vec_max * FLOAT4_E2M1_MAX_RECIPROCAL)
    scale = torch.clamp(scale, max=448, min=-448)
    scale = scale.to(torch.float8_e4m3fn).to(torch.float32)
    output_scale = get_reciprocal(scale * get_reciprocal(global_scale))

    scaled_x = x.to(torch.float32) * output_scale
    clipped_x = torch.clamp(scaled_x, -6.0, 6.0).reshape(m, n)
    # both outputs are float32
    return cast_to_fp4(clipped_x), scale.squeeze(-1)


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quantization/nvfp4_utils.py#L70-L91

def break_fp4_bytes(a, dtype):
    assert a.dtype == torch.uint8
    m, n = a.shape

    # Vectorized nibble processing
    a_flat = a.flatten()
    high = (a_flat & 0xF0) >> 4  # Upper nibbles
    low = a_flat & 0x0F  # Lower nibbles

    # Combine nibbles for batch processing
    combined = torch.stack((low, high), dim=1).flatten()

    # Vectorized sign and magnitude extraction
    signs = (combined & 0x08).to(torch.bool)  # Sign bits
    abs_vals = (combined & 0x07).to(torch.long)  # Magnitude indices

    # Device-aware lookup and sign application
    kE2M1 = kE2M1ToFloat.to(device=a.device)
    values = kE2M1[abs_vals] * torch.where(signs, -1.0, 1.0)

    # Reshape to final form
    return values.reshape(m, n * 2).to(dtype=dtype)


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L165-L195

def native_per_token_group_quant_int8(
    x, group_size, eps=1e-10, dtype=torch.int8, *, round_to_nearest=True
):
    """Function to perform per-token-group quantization on an input tensor
    `x` using native torch.

    It converts the tensor values into int8 values and returns the
    quantized tensor along with the scaling factor used for quantization.
    Per-token quantization rounds to nearest; block quantization truncates.
    """
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` must be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    iinfo = torch.iinfo(dtype)
    int8_min = iinfo.min
    int8_max = iinfo.max

    x_ = x.reshape(x.numel() // group_size, group_size)
    # Use float32 for scale calculation for stability
    amax = x_.abs().max(dim=-1, keepdim=True)[0].clamp(min=eps).to(torch.float32)
    x_s = amax / int8_max
    x_q = x_.to(torch.float32) / x_s
    if round_to_nearest:
        x_q = x_q.round()
    x_q = x_q.clamp(min=int8_min, max=int8_max).to(dtype)
    x_q = x_q.reshape(x.shape)
    x_s = x_s.reshape(x.shape[:-1] + (x.shape[-1] // group_size,))

    return x_q, x_s


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L14-L23

def _merge_two_lse(
    lse0: torch.Tensor, lse1: torch.Tensor | None, s_q: int, h_q: int
) -> torch.Tensor:
    if lse1 is None:
        return lse0
    else:
        return torch.logsumexp(
            torch.stack([lse0.view(s_q, h_q), lse1.broadcast_to(s_q, h_q)], dim=0),
            dim=0,
        )


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L27-L78

def reference_mla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns:
    - o: [s_q, h_q, dv]
    - o_fp32: [s_q, h_q, dv]
    - max_logits: [s_q, h_q]
    - lse: [s_q, h_q]

    """
    s_q, h_q, d_qk = q.shape
    s_kv, _, _ = kv.shape
    _, _, topk = indices.shape

    indices = indices.clone().squeeze(1)
    if topk_length is not None:
        mask = torch.arange(topk, device=topk_length.device).unsqueeze(0).broadcast_to(
            s_q, topk
        ) >= topk_length.unsqueeze(1)  # [s_q, topk]
        indices[mask] = -1
    invalid_mask = (indices < 0) | (indices >= s_kv)  # [s_q, topk]
    indices[invalid_mask] = 0

    q = q.float()
    gathered_kv = (
        kv.index_select(dim=0, index=indices.flatten()).reshape(s_q, topk, d_qk).float()
    )  # [s_q, topk, d_qk]
    P = q @ gathered_kv.transpose(1, 2)  # [s_q, h_q, topk]
    P *= sm_scale
    P[invalid_mask.unsqueeze(1).broadcast_to(P.shape)] = float("-inf")

    orig_lse = torch.logsumexp(P, dim=-1)  # [s_q, h_q]
    max_logits = P.max(dim=-1).values  # [s_q, h_q]

    lse_for_o = _merge_two_lse(orig_lse, attn_sink, s_q, h_q)
    if not torch.is_inference_mode_enabled():
        lse_for_o = lse_for_o.clone()
    lse_for_o[lse_for_o == float("-inf")] = float(
        "+inf"
    )  # So that corresponding O will be 0
    s_for_o = torch.exp(P - lse_for_o.unsqueeze(-1))
    out = s_for_o @ gathered_kv[..., :d_v]  # [s_q, h_q, dv]

    lonely_q_mask = orig_lse == float("-inf")  # [s_q, h_q]
    orig_lse[lonely_q_mask] = float("+inf")
    return (out.to(kv.dtype), out, max_logits, orig_lse)


# Local source template: _support/lowp.py:Quantized

@dataclass
class Quantized:
    values: torch.Tensor        # decoded FP4 levels, or actual FP8/INT8 values
    scales: torch.Tensor        # dequantization multipliers, [rows, groups]
    group: int
    logical_k: int
    storage: dict[str, torch.Tensor]

    def dequantize(self):
        return (self.values.float() * self.scales.repeat_interleave(self.group, -1))[..., :self.logical_k]


# Local source template: _support/lowp.py:pack_e2m1

def pack_e2m1(levels):
    """Linear low-nibble-first layout used by vLLM break_fp4_bytes."""
    if levels.shape[-1] % 2:
        raise ValueError("packing needs an even physical K")
    table = kE2M1ToFloat.to(levels.device)
    magnitude = (levels.abs()[..., None] == table).to(torch.int32).argmax(-1)
    if not torch.equal(table[magnitude], levels.abs()):
        raise ValueError("input is not an E2M1 level")
    code = magnitude.to(torch.uint8) | (torch.signbit(levels).to(torch.uint8) << 3)
    return code[..., 0::2] | (code[..., 1::2] << 4)


# Local source template: _support/lowp.py:_mx_scale

def _mx_scale(xg):
    """Torch translation of vLLM mxfp4_utils._compute_quant_and_scale.

    Preserve upstream max-bit rounding, rather than substituting ceil(log2(amax/6)).
    The latter is a different MXFP4 quantization policy.
    """
    amax = xg.abs().amax(-1).float().contiguous()
    rounded_bits = (amax.view(torch.int32).to(torch.int64) + 0x200000) & 0x7F800000
    rounded = rounded_bits.to(torch.int32).view(torch.float32)
    safe = torch.where(rounded == 0, torch.full_like(rounded, 2.0 ** -126), rounded)
    exponent = (torch.floor(torch.log2(safe)) - 2).clamp(-127, 127)
    return torch.exp2(exponent), (exponent + 127).to(torch.uint8)


# Local source template: _support/lowp.py:quantize

def quantize(x, fmt, group=None, scale_mode="float32"):
    """Quantize a finite 2D tensor; pad K with zeros and export logical K.

    E5M2 and MXFP8 are explicitly NPU design variants. E4M3/group FP8 follows
    tests/kernels/quant_utils.py:native_per_token_group_quant_fp8, with an
    explicit dtype and scale policy instead of importing runtime platform state.
    """
    if x.ndim != 2 or not torch.isfinite(x.float()).all():
        raise ValueError("quantize requires a finite 2D tensor")
    rows, k = x.shape
    if fmt in ("bf16", "fp32"):
        values = x.to(torch.bfloat16 if fmt == "bf16" else torch.float32)
        return Quantized(values, torch.ones(rows, 1), k, k, {"values": values})
    group = (16 if fmt == "nvfp4" else 32) if group is None else group
    if fmt == "nvfp4" and group != 16:
        raise ValueError("NVFP4 group must be 16")
    if fmt in ("mxfp4", "mxfp8") and group != 32:
        raise ValueError("MX group must be 32")
    xp = F.pad(x.float(), (0, (-k) % group)).contiguous()
    xg = xp.reshape(rows, -1, group)
    if fmt == "nvfp4":
        amax = xp.abs().max()
        global_scale = torch.where(amax > 0, 2688.0 / amax.clamp_min(1e-30), torch.ones_like(amax))
        levels, sf = ref_nvfp4_quant(xp, global_scale.float(), 16)
        packed = pack_e2m1(levels)
        scales = sf / global_scale
        storage = {"packed": packed, "block_scale_e4m3": sf.to(torch.float8_e4m3fn),
                   "global_multiplier": global_scale}
        return Quantized(break_fp4_bytes(packed, torch.float32), scales, group, k, storage)
    if fmt == "mxfp4":
        scales, codes = _mx_scale(xg)
        levels = cast_to_fp4((xg / scales[..., None]).clamp(-6, 6)).reshape_as(xp)
        packed = pack_e2m1(levels)
        return Quantized(break_fp4_bytes(packed, torch.float32), scales, group, k,
                         {"packed": packed, "scale_ue8m0": codes})
    if fmt == "int8":
        values, scales = native_per_token_group_quant_int8(xp, group)
        return Quantized(values, scales, group, k, {"values": values, "scales": scales})
    dtype = {"fp8-e4m3": torch.float8_e4m3fn, "fp8-e5m2": torch.float8_e5m2,
             "mxfp8": torch.float8_e4m3fn}[fmt]
    limit = torch.finfo(dtype).max
    scales = xg.abs().amax(-1).clamp_min(1e-10) / limit
    storage = {}
    if fmt == "mxfp8" or scale_mode == "ue8m0":
        exponent = torch.ceil(torch.log2(scales)).clamp(-127, 127)
        scales = torch.exp2(exponent)
        storage["scale_ue8m0"] = (exponent + 127).to(torch.uint8)
    else:
        storage["scales"] = scales
    values = (xg / scales[..., None]).clamp(-limit, limit).to(dtype).reshape_as(xp)
    storage["values"] = values
    return Quantized(values, scales, group, k, storage)


# Local source template: _support/operators.py:rand

def rand(*shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape) * scale).to(dtype)


# Local source template: _support/operators.py:add_storage

def add_storage(inputs, prefix, storage):
    inputs.update({prefix + key: value for key, value in storage.items()})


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
