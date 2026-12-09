"""Readable operator templates; materialized into each ops/*/ref.py."""
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from ._vendor import rms_native, silu_native, rotary_native


def embedding(token_ids, weight):
    return F.embedding(token_ids, weight)


def linear(x, weight):
    """Bias-free BF16 GEMM; weights use [N,K] checkpoint layout."""
    return F.linear(x, weight)


def rms_norm(x, weight, eps=1e-6):
    return rms_native(SimpleNamespace(weight=weight, variance_epsilon=eps), x)


def reshape_heads(x, heads, head_dim):
    return x.reshape(x.shape[0], x.shape[1], heads, head_dim).transpose(1, 2)


def merge_heads(x):
    return x.transpose(1, 2).contiguous().flatten(2)


def rope_table(positions, head_dim=128, theta=1000000.):
    # Default (unscaled) Qwen3 RoPE. Position arithmetic/trig is FP32.
    inv = 1. / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    angles = positions.float()[:, None] * inv[None, :]
    return angles.cos().bfloat16(), angles.sin().bfloat16()


def rope(x, cos, sin):
    # Native vLLM NeoX half rotation; BF16 arithmetic matches HF eager path.
    return rotary_native(x.transpose(1, 2), cos, sin, True, False).transpose(1, 2)


def kv_append(k_cache, v_cache, key, value, start):
    """In-place contiguous cache update. Cache layout [B,Hkv,capacity,D]."""
    end = start + key.shape[2]
    if start < 0 or end > k_cache.shape[2]:
        raise ValueError("KV cache capacity exceeded or negative start")
    if key.shape != value.shape or k_cache.shape != v_cache.shape:
        raise ValueError("K/V shapes must match")
    if key.shape[:2] + key.shape[3:] != k_cache.shape[:2] + k_cache.shape[3:]:
        raise ValueError("KV cache batch/head/dim mismatch")
    if any(t.dtype != torch.bfloat16 for t in (k_cache, v_cache, key, value)):
        raise ValueError("KV cache and incoming K/V must be BF16")
    k_cache[:, :, start:end].copy_(key)
    v_cache[:, :, start:end].copy_(value)
    return k_cache[:, :, :end], v_cache[:, :, :end]


def gqa_expand(x, repeats=2):
    # Q heads 0,1 share KV head 0; heads 2,3 share KV head 1, etc.
    return x.repeat_interleave(repeats, dim=1)


def qk_matmul(query, key):
    return torch.matmul(query, key.transpose(-1, -2))


def scale_mask_softmax(scores, positions, head_dim=128):
    scaled = scores * head_dim ** -.5
    keys = torch.arange(scores.shape[-1], device=scores.device)
    mask = keys[None, :] > positions[:, None]
    scaled = scaled.masked_fill(mask[None, None], torch.finfo(scores.dtype).min)
    return torch.softmax(scaled, dim=-1, dtype=torch.float32).to(scores.dtype)


def pv_matmul(probabilities, value):
    return torch.matmul(probabilities, value)


def residual_add(x, residual):
    return x + residual


def silu_mul(gate, up):
    return silu_native(torch.cat((gate, up), dim=-1))


def greedy_argmax(logits):
    """Deterministic greedy policy; PyTorch chooses the first index on ties."""
    return logits.argmax(dim=-1)
