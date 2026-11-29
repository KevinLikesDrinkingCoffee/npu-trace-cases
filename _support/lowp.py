"""Portable low-precision storage adapters around pinned vLLM references.

FP4 is E2M1 sign/magnitude, NOT an INT4 cast. NVFP4 uses groups of 16,
E4M3 block scales and a tensor-global multiplier. MXFP4 uses groups of 32
and UE8M0 scales. See upstream/SOURCES.json for the extracted math.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from . import vendor as V


@dataclass
class Quantized:
    values: torch.Tensor        # decoded FP4 levels, or actual FP8/INT8 values
    scales: torch.Tensor        # dequantization multipliers, [rows, groups]
    group: int
    logical_k: int
    storage: dict[str, torch.Tensor]

    def dequantize(self):
        return (self.values.float() * self.scales.repeat_interleave(self.group, -1))[..., :self.logical_k]


def pack_e2m1(levels):
    """Linear low-nibble-first layout used by vLLM break_fp4_bytes."""
    if levels.shape[-1] % 2:
        raise ValueError("packing needs an even physical K")
    table = V.kE2M1ToFloat.to(levels.device)
    magnitude = (levels.abs()[..., None] == table).to(torch.int32).argmax(-1)
    if not torch.equal(table[magnitude], levels.abs()):
        raise ValueError("input is not an E2M1 level")
    code = magnitude.to(torch.uint8) | (torch.signbit(levels).to(torch.uint8) << 3)
    return code[..., 0::2] | (code[..., 1::2] << 4)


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
        levels, sf = V.ref_nvfp4_quant(xp, global_scale.float(), 16)
        packed = pack_e2m1(levels)
        scales = sf / global_scale
        storage = {"packed": packed, "block_scale_e4m3": sf.to(torch.float8_e4m3fn),
                   "global_multiplier": global_scale}
        return Quantized(V.break_fp4_bytes(packed, torch.float32), scales, group, k, storage)
    if fmt == "mxfp4":
        scales, codes = _mx_scale(xg)
        levels = V.cast_to_fp4((xg / scales[..., None]).clamp(-6, 6)).reshape_as(xp)
        packed = pack_e2m1(levels)
        return Quantized(V.break_fp4_bytes(packed, torch.float32), scales, group, k,
                         {"packed": packed, "scale_ue8m0": codes})
    if fmt == "int8":
        values, scales = V.native_per_token_group_quant_int8(xp, group)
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


def scaled_mm(x, w, activation, weight, *, activation_group=None, weight_group=None,
              scale_mode="float32", weight_block=0):
    """Block-dot -> FP32 scale -> ascending-K FP32 accumulation, from vLLM.

    This is a specified reference order, not a claim of bit identity with all
    accelerator GEMMs. Packed bytes/scales remain available for a DUT adapter.
    """
    aq = quantize(x, activation, activation_group, scale_mode)
    if weight_block:
        wv, ws, wstorage = quantize_block_weight(w, weight_block, scale_mode)
        out = V.native_w8a8_block_matmul(aq.values[:, :x.shape[-1]], wv,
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
        out = V.native_w8a8_block_matmul(aq.values[:, :k], wq.values[:, :k].contiguous(),
                                        ag, wg, [1, group], torch.float32)
        wstorage = wq.storage
    storage = {"activation." + key: val for key, val in aq.storage.items()}
    storage.update({"weight." + key: val for key, val in wstorage.items()})
    return out, storage
