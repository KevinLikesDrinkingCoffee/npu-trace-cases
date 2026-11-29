#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 (vLLM excerpts identified below)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (upstream excerpts)
"""Standalone deepseek-v4-moe-nvfp4.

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
 'name': 'deepseek-v4-moe-nvfp4',
 'seed': 2018,
 'operator': 'moe',
 'model_family': 'deepseek-v4',
 'stage': 'prefill+decode',
 'precision': ['nvfp4', 'nvfp4', 'bf16', 'fp32'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'tokens': 128, 'hidden': 4096, 'intermediate': 2048, 'experts': 256, 'topk': 6},
            'small': {'tokens': 9, 'hidden': 256, 'intermediate': 128, 'experts': 8, 'topk': 6}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'torch_topk': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_fused_topk.py#L19-L45',
                                    '_torch_topk_softplus_sqrt': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_topk_softplus_sqrt.py#L25-L85',
                                    'silu_clamp': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/activation.py#L239-L243',
                                    'native_w8a8_block_matmul': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L92-L140',
                                    'ref_nvfp4_quant': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L791-L805',
                                    'cast_to_fp4': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L777-L788',
                                    'break_fp4_bytes': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quantization/nvfp4_utils.py#L70-L91'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'vLLM routing and clamped activation; local expert gather/scatter fixture; three '
                          'GEMMs, second activation requantization, explicit shared expert; excludes decoder '
                          'residual.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'quantization': {'activation': 'nvfp4',
                  'weight': 'nvfp4',
                  'activation_group': 16,
                  'weight_group': 16,
                  'weight_block': 0,
                  'scale_mode': 'float32'},
 'shared_quantization': {'activation': 'fp8-e4m3',
                         'weight': 'fp8-e4m3',
                         'activation_group': 128,
                         'weight_group': 128,
                         'weight_block': 128,
                         'scale_mode': 'ue8m0'}}


# ---- Operator body: edit this implementation for this case ----

def moe(case, sh):
    t, h, inter, experts = (sh[k] for k in ("tokens", "hidden", "intermediate", "experts"))
    inputs, routing_out, _ = routing(case, sh)
    weights, ids = routing_out["weights"], routing_out["expert_ids"].long()
    x = rand(t, h)
    wgu = rand(experts, 2 * inter, h, scale=h ** -.5)
    wd = rand(experts, h, inter, scale=inter ** -.5)
    sgu = rand(2 * inter, h, scale=h ** -.5)
    sd = rand(h, inter, scale=inter ** -.5)
    inputs.update(x=x, expert_gate_up=wgu, expert_down=wd, shared_gate_up=sgu, shared_down=sd)
    is_ds = case["model_family"] == "deepseek-v4"

    def ffn(xe, gu, down, spec, prefix):
        gu_out, q1 = mm(xe, gu, spec)
        gu_out = gu_out.to(torch.bfloat16).float()
        if is_ds:
            activated = silu_clamp(SimpleNamespace(swiglu_limit=10., alpha=1., beta=0.), gu_out)
        else:
            gate, up = gu_out.chunk(2, -1)
            activated = F.silu(gate) * up
        # The second GEMM activation is explicitly requantized as well.
        fe, q2 = mm(activated.to(torch.bfloat16), down, spec)
        add_storage(inputs, prefix + "gate_up.", q1)
        add_storage(inputs, prefix + "down.", q2)
        return fe.to(torch.bfloat16).float()

    y = torch.zeros(t, h)
    for e in ids.unique().tolist():
        rows, slots = (ids == e).nonzero(as_tuple=True)
        fe = ffn(x[rows], wgu[e], wd[e], case["quantization"], f"expert{e}.")
        y.index_add_(0, rows, fe * weights[rows, slots, None])
    shared = ffn(x, sgu, sd, case.get("shared_quantization", case["quantization"]), "shared.")
    if not is_ds:
        gate_weight = rand(1, h, scale=h ** -.5, dtype=torch.float32)
        inputs["shared_expert_gate"] = gate_weight
        shared *= torch.sigmoid(x.float() @ gate_weight.T)
    # Residual addition belongs to the decoder/mHC, not to the MoE operator.
    return inputs, {**routing_out, "routed": y, "shared": shared, "y": (y + shared).bfloat16()}, {}



def execute(case, shape):

    return moe(case, shape)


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


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L92-L140

def native_w8a8_block_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype,
    compute_type: torch.dtype = torch.float32,
) -> torch.Tensor:
    """This function performs matrix multiplication with block-wise
    quantization using native torch.
    It is agnostic to the input data type and can be used for both int8 and
    fp8 data types.

    It takes two input tensors `A` and `B` (int8) with scales `As` and
    `Bs` (float32).
    The output is returned in the specified `output_dtype`.
    """
    A = A.to(compute_type)
    B = B.to(compute_type)
    assert A.shape[-1] == B.shape[-1]
    assert B.ndim == 2 and B.is_contiguous() and Bs.ndim == 2
    assert len(block_size) == 2
    block_n, block_k = block_size[0], block_size[1]
    assert (A.shape[-1] + block_k - 1) // block_k == As.shape[-1]
    assert A.shape[:-1] == As.shape[:-1]

    M = A.numel() // A.shape[-1]
    N, K = B.shape
    origin_C_shape = A.shape[:-1] + (N,)
    A = A.reshape(M, A.shape[-1])
    As = As.reshape(M, As.shape[-1])
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k
    assert n_tiles == Bs.shape[0], f"{n_tiles} == {Bs.shape[0]}"
    assert k_tiles == Bs.shape[1], f"{k_tiles} == {Bs.shape[1]}"

    # Accumulate one K tile at a time, as the block-scaled kernels do: one
    # matmul over the dequantized operands would sum in a different order.
    Bs = Bs.repeat_interleave(block_n, dim=0)[:N]
    C = torch.zeros((M, N), dtype=compute_type, device=A.device)
    for i in range(k_tiles):
        k = slice(i * block_k, min((i + 1) * block_k, K))
        tile = torch.matmul(A[:, k], B[:, k].t())
        tile *= As[:, i : i + 1] * Bs[:, i]
        C += tile

    C = C.reshape(origin_C_shape).to(output_dtype)
    return C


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


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_fused_topk.py#L19-L45

def torch_topk(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    e_score_correction_bias: torch.Tensor = None,
    scoring_func: str = "softmax",
):
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output.float(), dim=-1)
    else:
        assert scoring_func == "sigmoid"
        scores = torch.sigmoid(gating_output.float())

    if e_score_correction_bias is not None:
        num_experts = gating_output.shape[-1]
        scores_for_choice = scores.view(
            -1, num_experts
        ) + e_score_correction_bias.unsqueeze(0)
        _, topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1)
        topk_weights = scores.gather(1, topk_ids)
    else:
        topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    return topk_weights, topk_ids


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_topk_softplus_sqrt.py#L25-L85

def _torch_topk_softplus_sqrt(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    e_score_correction_bias: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
):
    scores = F.softplus(gating_output.float()).sqrt()
    original_scores = scores

    if hash_indices_table is not None:
        assert input_ids is not None
        if bias_vl is None or image_sentinel_lo == 0:
            topk_ids = hash_indices_table[input_ids.long()]
        else:
            image_mask = (input_ids.long() >= image_sentinel_lo) & (
                input_ids.long() < image_sentinel_lo + 5
            )
            topk_ids = hash_indices_table[input_ids.long()]
            vl_ids = (scores + bias_vl).topk(topk, dim=-1).indices
            topk_ids = torch.where(
                image_mask.unsqueeze(-1), vl_ids.to(topk_ids.dtype), topk_ids
            )
    else:
        if bias_vl is not None and image_sentinel_lo > 0:
            # Image tokens carry five consecutive in-vocab sentinel ids
            # starting at image_sentinel_lo and select experts with bias_vl
            # instead of the regular bias.
            assert input_ids is not None
            assert e_score_correction_bias is not None
            image_mask = (
                (input_ids.long() >= image_sentinel_lo)
                & (input_ids.long() < image_sentinel_lo + 5)
            ).unsqueeze(-1)
            row_bias = torch.where(
                image_mask,
                bias_vl.unsqueeze(0),
                e_score_correction_bias.unsqueeze(0),
            )
            scores_for_choice = scores + row_bias
        elif e_score_correction_bias is not None:
            scores_for_choice = scores + e_score_correction_bias.unsqueeze(0)
        else:
            scores_for_choice = scores
        # Match the fused kernel's deterministic tie-break: lower expert ids
        # win when scores are equal. torch.topk does not guarantee which tied
        # index it selects at the k-th boundary.
        topk_ids = torch.argsort(
            scores_for_choice, dim=-1, descending=True, stable=True
        )[:, :topk]

    topk_weights = original_scores.gather(1, topk_ids.long())
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


# Upstream: https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/activation.py#L239-L243

def silu_clamp(self, x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    gate = torch.clamp(x[..., :d], max=self.swiglu_limit)
    up = torch.clamp(x[..., d:], min=-self.swiglu_limit, max=self.swiglu_limit)
    return gate * torch.sigmoid(self.alpha * gate) * (up + self.beta)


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


# Local source template: _support/lowp.py:quantize_block_weight

def quantize_block_weight(w, block=128, scale_mode="ue8m0"):
    """Actual two-dimensional [block, block] FP8 weight scaling."""
    n, k = w.shape
    pn, pk = (-n) % block, (-k) % block
    wp = F.pad(w.float(), (0, pk, 0, pn))
    tiles = wp.reshape((n + pn) // block, block, (k + pk) // block, block)
    scales = tiles.abs().amax((1, 3)).clamp_min(1e-10) / 448.0
    storage = {}
    if scale_mode == "ue8m0":
        exponent = torch.ceil(torch.log2(scales)).clamp(-127, 127)
        scales = torch.exp2(exponent)
        storage["scale_ue8m0"] = (exponent + 127).to(torch.uint8)
    else:
        storage["scales"] = scales
    expanded = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)
    values = (wp / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)[:n, :k].contiguous()
    storage["values"] = values
    return values, scales, storage


# Local source template: _support/lowp.py:scaled_mm

def scaled_mm(x, w, activation, weight, *, activation_group=None, weight_group=None,
              scale_mode="float32", weight_block=0):
    """Block-dot -> FP32 scale -> ascending-K FP32 accumulation, from vLLM.

    This is a specified reference order, not a claim of bit identity with all
    accelerator GEMMs. Packed bytes/scales remain available for a DUT adapter.
    """
    aq = quantize(x, activation, activation_group, scale_mode)
    if weight_block:
        wv, ws, wstorage = quantize_block_weight(w, weight_block, scale_mode)
        out = native_w8a8_block_matmul(aq.values[:, :x.shape[-1]], wv,
                                        aq.scales, ws, [weight_block, weight_block], torch.float32)
    else:
        wq = quantize(w, weight, weight_group, scale_mode)
        # Different quantization granularities share the finest accumulation tile.
        group = min(aq.group, wq.group)
        if aq.group % group or wq.group % group:
            raise ValueError("incompatible activation/weight groups")
        k = x.shape[-1]
        ag = aq.scales.repeat_interleave(aq.group // group, -1)[:, :(k + group - 1) // group]
        wg = wq.scales.repeat_interleave(wq.group // group, -1)[:, :(k + group - 1) // group]
        out = native_w8a8_block_matmul(aq.values[:, :k], wq.values[:, :k].contiguous(),
                                        ag, wg, [1, group], torch.float32)
        wstorage = wq.storage
    storage = {"activation." + key: val for key, val in aq.storage.items()}
    storage.update({"weight." + key: val for key, val in wstorage.items()})
    return out, storage


# Local source template: _support/operators.py:rand

def rand(*shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape) * scale).to(dtype)


# Local source template: _support/operators.py:add_storage

def add_storage(inputs, prefix, storage):
    inputs.update({prefix + key: value for key, value in storage.items()})


# Local source template: _support/operators.py:mm

def mm(x, w, spec):
    return scaled_mm(x, w, spec["activation"], spec["weight"],
                     activation_group=spec.get("activation_group"),
                     weight_group=spec.get("weight_group"),
                     scale_mode=spec.get("scale_mode", "float32"),
                     weight_block=spec.get("weight_block", 0))


# Local source template: _support/operators.py:routing

def routing(case, sh):
    logits = rand(sh["tokens"], sh["experts"], dtype=torch.float32)
    inputs = {"logits": logits}
    if case["model_family"] == "deepseek-v4":
        bias = rand(sh["experts"], scale=.1, dtype=torch.float32)
        inputs["correction_bias"] = bias
        extra = {}
        if case.get("hash_routing"):
            table = torch.stack([torch.randperm(sh["experts"])[:sh["topk"]] for _ in range(64)])
            ids = torch.randint(0, 64, (sh["tokens"],))
            inputs.update(input_ids=ids, hash_table=table)
            extra = dict(input_ids=ids, hash_indices_table=table)
        weights, ids = _torch_topk_softplus_sqrt(logits, sh["topk"], True, 1.5, bias, **extra)
        target_sum = 1.5
    else:
        weights, ids = torch_topk(logits, sh["topk"], True)
        target_sum = 1.0
    torch.testing.assert_close(weights.sum(-1), torch.full((sh["tokens"],), target_sum))
    return inputs, {"weights": weights, "expert_ids": ids}, {}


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
