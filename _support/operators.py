"""Case fixtures and adapters. Math is primarily in the pinned vendor module.

Local code supplies shapes, synthetic inputs, packed storage, and independent
checks. Model names describe operator boundaries, not end-to-end model parity.
"""
from types import SimpleNamespace
import math
import torch
import torch.nn.functional as F
from . import vendor as V
from .lowp import quantize, scaled_mm


def rand(*shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape) * scale).to(dtype)


def add_storage(inputs, prefix, storage):
    inputs.update({prefix + key: value for key, value in storage.items()})


def mm(x, w, spec):
    return scaled_mm(x, w, spec["activation"], spec["weight"],
                     activation_group=spec.get("activation_group"),
                     weight_group=spec.get("weight_group"),
                     scale_mode=spec.get("scale_mode", "float32"),
                     weight_block=spec.get("weight_block", 0))


def linear(case, sh):
    dtype = torch.float32 if case.get("input_dtype") == "fp32" else torch.bfloat16
    x = rand(sh["m"], sh["k"], dtype=dtype)
    w = rand(sh["n"], sh["k"], scale=sh["k"] ** -0.5, dtype=dtype)
    y, storage = mm(x, w, case["quantization"])
    inputs, outputs = {"x": x, "weight": w}, {"y": y}
    add_storage(inputs, "quant.", storage)
    if case.get("projection") == "qkv_gate":
        hq, hk, d = sh["q_heads"], sh["kv_heads"], sh["head_dim"]
        qg, k, v = y.split([2 * hq * d, hk * d, hk * d], dim=-1)
        q, gate = qg.reshape(sh["m"], hq, 2 * d).chunk(2, -1)
        outputs.update(q=q, gate=gate, k=k.reshape(sh["m"], hk, d), v=v.reshape(sh["m"], hk, d))
    return inputs, outputs, {}


def dense_ffn(case, sh):
    """Qwen3.5 dense MLP: fused gate/up -> native SiLU*up -> down.

    TP=1, bias=False. Model topology is mined from Qwen3MoeMLP (the class
    reused by the dense decoder, despite its name). BF16 boundaries follow
    the unfused native activation path; this is not a fused-kernel bit oracle.
    Both GEMMs quantize their own activation and export physical storage.
    """
    m, h, inter = (sh[k] for k in ("tokens", "hidden", "intermediate"))
    x = rand(m, h)
    wgu = rand(2 * inter, h, scale=h ** -.5)
    wd = rand(h, inter, scale=inter ** -.5)
    inputs = {"x": x, "gate_up_weight": wgu, "down_weight": wd}
    gate_up, q1 = mm(x, wgu, case["quantization"])
    gate_up = gate_up.to(torch.bfloat16)
    activated = V.silu_and_mul(gate_up)
    y, q2 = mm(activated, wd, case["quantization"])
    add_storage(inputs, "gate_up.quant.", q1)
    add_storage(inputs, "down.quant.", q2)
    return inputs, {"gate_up": gate_up, "activated": activated,
                    "y": y.to(torch.bfloat16)}, {}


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
        weights, ids = V._torch_topk_softplus_sqrt(logits, sh["topk"], True, 1.5, bias, **extra)
        target_sum = 1.5
    else:
        weights, ids = V.torch_topk(logits, sh["topk"], True)
        target_sum = 1.0
    torch.testing.assert_close(weights.sum(-1), torch.full((sh["tokens"],), target_sum))
    return inputs, {"weights": weights, "expert_ids": ids}, {}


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
            activated = V.silu_clamp(SimpleNamespace(swiglu_limit=10., alpha=1., beta=0.), gu_out)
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


def gdn(case, sh):
    b, t, hk, hv, dk, dv = (sh[k] for k in ("batch", "tokens", "key_heads", "value_heads", "key_dim", "value_dim"))
    lengths = [t] * b if t == 1 else [max(1, t - (i % 3)) for i in range(b)]
    total = sum(lengths)
    q, k, v = rand(1, total, hk, dk), rand(1, total, hk, dk), rand(1, total, hv, dv)
    inputs = {"query": q, "key": k, "value": v}
    if case.get("input_quantization"):
        for name in ("query", "key", "value"):
            src = inputs[name]
            qt = quantize(src.reshape(-1, src.shape[-1]), case["input_quantization"], 32)
            inputs[name] = qt.dequantize().reshape_as(src).bfloat16()
            add_storage(inputs, name + ".quant.", qt.storage)
    a, b_gate = rand(total, hv), rand(total, hv)
    a_log, bias = rand(hv, scale=.2, dtype=torch.float32), rand(hv, scale=.1, dtype=torch.float32)
    state = rand(b, hv, dv, dk, scale=.03, dtype=torch.float32)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    inputs.update(a=a, b=b_gate, A_log=a_log, dt_bias=bias, initial_state=state, cu_seqlens=cu)
    out, final = V.ref_gated_delta_rule(inputs["query"], inputs["key"], inputs["value"],
                                       a, b_gate, a_log, bias, state.clone(), cu, True)
    return inputs, {"y": out, "final_state": final}, {}


def convolution(case, sh):
    x, w = rand(sh["batch"], sh["channels"], sh["tokens"]), rand(sh["channels"], 4, scale=.2)
    state = rand(sh["batch"], sh["channels"], 3)
    out, final = V.causal_conv1d_ref(x, w, initial_states=state, return_final_states=True)
    return {"x": x, "weight": w, "initial_state": state}, {"y": out, "final_state": final}, {}


def online_attention(q, k, v, query_positions, block=64, window=None):
    """Correct online softmax, independently checked against vLLM eager.

    q/k/v: [heads, tokens, dim]; both old and new contributions are rescaled
    relative to max(old_max, block_max). Completely masked tiles are no-ops.
    """
    heads, length, _ = q.shape
    out = torch.zeros(heads, length, v.shape[-1])
    for q0 in range(0, length, 64):
        qq = q[:, q0:q0 + 64].float()
        rows = query_positions[q0:q0 + 64]
        m = torch.full((heads, qq.shape[1], 1), -torch.inf)
        norm = torch.zeros_like(m)
        acc = torch.zeros(heads, qq.shape[1], v.shape[-1])
        for k0 in range(0, k.shape[1], block):
            kk, vv = k[:, k0:k0 + block].float(), v[:, k0:k0 + block].float()
            cols = torch.arange(k0, k0 + kk.shape[1])
            valid = cols[None, :] <= rows[:, None]
            if window is not None:
                valid &= cols[None, :] > rows[:, None] - window
            score = (qq @ kk.transpose(-1, -2)) * q.shape[-1] ** -.5
            score = score.masked_fill(~valid[None], -torch.inf)
            new_max = torch.maximum(m, score.amax(-1, keepdim=True))
            safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
            alpha = torch.exp(m - safe_max)
            prob = torch.exp(score - safe_max)
            acc = acc * alpha + prob @ vv
            norm = norm * alpha + prob.sum(-1, keepdim=True)
            m = new_max
        out[:, q0:q0 + qq.shape[1]] = acc / norm.clamp_min(torch.finfo(torch.float32).tiny)
    return out


def paged_attention(case, sh):
    b, qlen, kvlen, hq, hk, d, page = (sh[k] for k in ("batch", "query", "kv", "q_heads", "kv_heads", "head_dim", "page"))
    lengths = [max(qlen, kvlen - i * 3) for i in range(b)]
    per_seq = math.ceil(kvlen / page)
    table = torch.randperm(b * per_seq).reshape(b, per_seq)
    # Token-major pages match the pinned vLLM reference layout.
    kc, vc = rand(b * per_seq, page, hk, d), rand(b * per_seq, page, hk, d)
    q = rand(b * qlen, hq, d)
    inputs = {"query": q, "key_cache": kc, "value_cache": vc, "block_table": table,
              "query_lens": torch.full((b,), qlen, dtype=torch.int32), "kv_lens": torch.tensor(lengths)}
    kf, vf = kc.float(), vc.float()
    if case.get("kv_quantization"):
        for name in ("key_cache", "value_cache"):
            src = inputs[name]
            qt = quantize(src.reshape(-1, d), case["kv_quantization"], 32)
            add_storage(inputs, name + ".quant.", qt.storage)
            deq = qt.dequantize().reshape_as(src)
            if name == "key_cache":
                kf = deq
            else:
                vf = deq
    # FP32 operands explicitly select the reference's FP32 arithmetic path.
    expected = V.ref_paged_attn(q.float().clone(), kf, vf, [qlen] * b, lengths, table,
                                d ** -.5, sliding_window=case.get("window"))
    pieces = []
    for i, length in enumerate(lengths):
        kval = kf[table[i]].reshape(-1, hk, d)[:length].repeat_interleave(hq // hk, 1)
        vval = vf[table[i]].reshape(-1, hk, d)[:length].repeat_interleave(hq // hk, 1)
        actual = online_attention(q[i * qlen:(i + 1) * qlen].transpose(0, 1),
                                  kval.transpose(0, 1), vval.transpose(0, 1),
                                  length - qlen + torch.arange(qlen), sh["block"], case.get("window"))
        pieces.append(actual.transpose(0, 1))
    actual = torch.cat(pieces)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    if case.get("output_gate"):
        gate = rand(*actual.shape)
        inputs["gate"] = gate
        actual *= gate.float().sigmoid()
    return inputs, {"y": actual.bfloat16()}, {"online_vs_vllm_max_abs": float((torch.cat(pieces) - expected).abs().max())}


def cache_io(case, sh):
    b, hk, d, page = (sh[k] for k in ("batch", "kv_heads", "head_dim", "page"))
    lengths = torch.tensor([page - 1 + i for i in range(b)], dtype=torch.int64)
    nb = 4
    table = torch.randperm(b * nb).reshape(b, nb)
    kc, vc = rand(b * nb, page, hk, d), rand(b * nb, page, hk, d)
    new_k, new_v = rand(b, hk, d), rand(b, hk, d)
    inputs = {"key_cache": kc.clone(), "value_cache": vc.clone(), "block_table": table,
              "lengths": lengths.clone(), "new_key": new_k, "new_value": new_v}
    for i, length in enumerate(lengths.tolist()):
        physical = table[i, length // page]
        kc[physical, length % page] = new_k[i]
        vc[physical, length % page] = new_v[i]
    lengths += 1
    capacity = nb * page
    # Input cache layout is already [page, token, head, dim]; no head/token reshape ambiguity.
    gathered_k = kc[table].reshape(b, capacity, hk, d)
    gathered_v = vc[table].reshape(b, capacity, hk, d)
    valid = torch.arange(capacity)[None] < lengths[:, None]
    gathered_k = gathered_k * valid[..., None, None]
    gathered_v = gathered_v * valid[..., None, None]
    for i, length in enumerate(lengths.tolist()):
        torch.testing.assert_close(gathered_k[i, length - 1], new_k[i], rtol=0, atol=0)
        torch.testing.assert_close(gathered_v[i, length - 1], new_v[i], rtol=0, atol=0)
    outputs = {"key_cache": kc, "value_cache": vc, "lengths": lengths,
               "gathered_key": gathered_k, "gathered_value": gathered_v, "valid": valid}
    return inputs, outputs, {}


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
    y, _, _, _ = V.reference_mla_sparse_prefill(q, kf, indices, d ** -.5, d, attn_sink=sink)
    return inputs, {"y": y.bfloat16()}, {}


def indexer(case, sh):
    b, h, d, length, topk = (sh[k] for k in ("batch", "heads", "head_dim", "kv", "topk"))
    q = quantize(rand(b * h, d), "fp8-e4m3", d)
    keys, scales = [], []
    weight = rand(b, h, dtype=torch.float32) * q.scales.reshape(b, h)
    inputs = {"query_fp8": q.values.reshape(b, h, d), "effective_weight": weight}
    lengths = []
    for i in range(b):
        ln = length - i
        qt = quantize(rand(ln, d), "fp8-e4m3", d)
        keys.append(qt.values)
        scales.append(qt.scales[:, 0])
        inputs[f"keys_{i}"] = qt.values
        inputs[f"key_scales_{i}"] = qt.scales[:, 0]
        lengths.append(ln)
    scores = V._reference_paged_mqa_logits(inputs["query_fp8"], weight, keys, scales, length)
    valid = torch.arange(length)[None] < torch.tensor(lengths)[:, None]
    ids = scores.masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)[:, :topk]
    inputs["lengths"] = torch.tensor(lengths)
    return inputs, {"scores": scores, "valid": valid, "topk_ids": ids}, {}


def compressor(case, sh):
    ratio, t = sh["compress_ratio"], sh["tokens"]
    coff = 2 if ratio == 4 else 1
    width, window = coff * 512, coff * ratio
    slots = (t + 1) * ratio
    kv, scores = rand(slots, width, dtype=torch.float32), rand(slots, width, dtype=torch.float32)
    ape = rand(ratio, width, scale=.1, dtype=torch.float32)
    state = torch.zeros(1, slots, width * 2)
    V._run_save_partial_states_eager(state, kv, scores, ape, torch.arange(slots), torch.arange(slots), ratio)
    positions = (torch.arange(t) + 1) * ratio - 1
    gather = positions[:, None] - torch.arange(window - 1, -1, -1)[None]
    gather = gather.clamp_min(-1)
    mapping = torch.arange(t)
    weight = rand(512, scale=.02, dtype=torch.float32) + 1
    # This operator consumes a caller-supplied RoPE cache. The fixture follows the
    # upstream kernel test, not the complete model's YaRN cache builder.
    cache = V.make_cos_sin_cache(slots, 64, torch.float32, str(state.device))
    out = V._make_cache(1, t)
    inputs = {"state_cache": state.clone(), "gather_slots": gather, "positions": positions,
              "kv_slot_mapping": mapping, "rms_weight": weight, "cos_sin_cache": cache}
    V._run_compress_eager(state, gather, positions, mapping, weight, 1e-6, cache, out, t, ratio)
    return inputs, {"packed_kv_cache": out}, {}


def mhc(case, sh):
    t, h, mult = sh["tokens"], sh["hidden"], 4
    residual = rand(t, mult, h)
    fn = rand(2 * mult + mult * mult, mult * h, scale=(mult * h) ** -.5, dtype=torch.float32)
    scales, base = torch.tensor([.1, .1, .1]), rand(24, scale=.1, dtype=torch.float32)
    post, mixing, layer_input = V.mhc_pre_ref(residual, fn, scales, base, 1e-6, 1e-6, 1e-6, 2., 20)
    inputs = {"residual": residual, "fn": fn, "hc_scale": scales, "hc_base": base}
    if case.get("mhc_stage") == "post":
        x = rand(t, h)
        inputs.update(x=x, post_mix=post, residual_mix=mixing)
        outputs = {"y": V.mhc_post_ref(x, residual, post, mixing)}
    else:
        outputs = {"post_mix": post, "residual_mix": mixing, "layer_input": layer_input}
    return inputs, outputs, {}


def normalization(case, sh):
    x = rand(sh["tokens"], sh["hidden"])
    raw_weight = rand(sh["hidden"], scale=.02, dtype=torch.float32)
    weight = raw_weight + 1.
    z = rand(*x.shape) if case.get("gated") else None
    inputs = {"x": x, "weight" if case.get("gated") else "weight_delta": weight if case.get("gated") else raw_weight}
    if z is not None:
        inputs["z"] = z
    out = V.rms_norm_gated(x, z, weight, 1e-6, torch.bfloat16, norm_before_gate=True)
    return inputs, {"y": out}, {}


def mrope(case, sh):
    t, hq, hk, d = (sh[k] for k in ("tokens", "q_heads", "kv_heads", "head_dim"))
    rotary = 64
    positions = torch.arange(t).repeat(3, 1)
    # Second half emulates image/video tokens with nonzero temporal positions.
    positions[0, t // 2:] = 3
    positions[1, t // 2:] = torch.arange(t - t // 2) // 4
    positions[2, t // 2:] = torch.arange(t - t // 2) % 4
    freq = 1. / (10000000. ** (torch.arange(0, rotary, 2).float() / rotary))
    angles = positions[..., None].float() * freq
    cos = V.apply_interleaved_rope(angles.cos(), [11, 11, 10])[:, None]
    sin = V.apply_interleaved_rope(angles.sin(), [11, 11, 10])[:, None]
    q, k = rand(t, hq, d), rand(t, hk, d)

    def apply(x):
        a, b = x[..., :rotary].float().chunk(2, -1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., rotary:].float()], -1).bfloat16()

    return {"query": q, "key": k, "positions_thw": positions}, {"query_rotated": apply(q), "key_rotated": apply(k)}, {}


def quant_primitive(case, sh):
    fmt = case["format"]
    x = rand(sh["rows"], sh["cols"], dtype=torch.float32)
    # Deterministic zero and tie-containing rows; non-divisible K exercises padding.
    x[0] = 0
    if sh["rows"] > 1:
        ties = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., -5.])
        x[1, :min(8, sh["cols"])]=ties[:min(8, sh["cols"])]
    qt = quantize(x, fmt, case.get("group"), case.get("scale_mode", "float32"))
    deq = qt.dequantize()
    return {"x": x}, {**qt.storage, "dequantized": deq}, {"max_quantization_error": float((x - deq).abs().max())}


def swiglu(case, sh):
    x = rand(sh["tokens"], sh["intermediate"] * 2, scale=12.)
    y = V.silu_clamp(SimpleNamespace(swiglu_limit=10., alpha=1., beta=0.), x.float()).bfloat16()
    return {"gate_up": x}, {"y": y}, {}


OPERATORS = {fn.__name__: fn for fn in (
    linear, dense_ffn, routing, moe, gdn, convolution, paged_attention, cache_io,
    sparse_attention, indexer, compressor, mhc, normalization, mrope,
    quant_primitive, swiglu)}


def execute(case, shape):
    return OPERATORS[case["operator"]](case, shape)
