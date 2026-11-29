#!/usr/bin/env python3
"""Materialize the reviewed modern-model / low-precision coverage matrix."""
import argparse
import ast
import json
from pathlib import Path
import pprint
import shutil

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d"
REFS = {
    "linear": ["native_w8a8_block_matmul"],
    "dense_ffn": ["silu_and_mul", "native_w8a8_block_matmul"],
    "moe": ["torch_topk", "_torch_topk_softplus_sqrt", "silu_clamp", "native_w8a8_block_matmul"],
    "routing": ["torch_topk", "_torch_topk_softplus_sqrt"],
    "gdn": ["ref_gated_delta_rule", "ref_l2norm", "ref_gdn_gating"],
    "convolution": ["causal_conv1d_ref"],
    "paged_attention": ["ref_paged_attn"],
    "cache_io": ["ref_paged_attn"],
    "sparse_attention": ["reference_mla_sparse_prefill", "_merge_two_lse"],
    "indexer": ["_reference_paged_mqa_logits"],
    "compressor": ["_run_compress_eager", "_run_save_partial_states_eager", "_apply_gptj_rope", "make_cos_sin_cache"],
    "mhc": ["mhc_pre_ref", "mhc_post_ref", "sinkhorn_normalize_ref"],
    "normalization": ["rms_norm_gated"],
    "mrope": ["apply_interleaved_rope"],
    "quant_primitive": ["cast_to_fp4", "ref_nvfp4_quant", "break_fp4_bytes", "native_per_token_group_quant_int8"],
    "swiglu": ["silu_clamp"],
}
ADAPTATIONS = {
    "linear": "Synthetic model-dimensional matrices; vLLM ascending-K block-scaled GEMM; packed scale adapters.",
    "dense_ffn": "Dense Qwen3.5 TP=1 MLP topology mined by executing the pinned vLLM class on meta tensors; extracted native SiluAndMul; local synthetic fixture, BF16 GEMM boundaries, explicit second activation quantization; no bias, routing, shared expert or residual. Unfused native activation rounding, not a fused-kernel bit oracle.",
    "moe": "vLLM routing and clamped activation; local expert gather/scatter fixture; three GEMMs, second activation requantization, explicit shared expert; excludes decoder residual.",
    "routing": "Call extracted vLLM routing function with synthetic logits; no group-router approximation.",
    "gdn": "Call extracted recurrent reference; BF16 Q/K/V, FP32 persistent state; kernel tuning/chunk implementation excluded.",
    "convolution": "Call extracted depthwise causal convolution reference including input and output state.",
    "paged_attention": "Q/K are post-norm/post-RoPE inputs. Random physical page order; local corrected online softmax checked against extracted eager reference; inclusive causal diagonal; optional sigmoid output gate.",
    "cache_io": "Local append/gather fixture using the extracted paged-attention token-major layout, with exact K AND V round-trip checks; physical pages are preallocated, no allocator/free-list simulation.",
    "sparse_attention": "Call extracted sparse MQA reference with caller-supplied indices and attention sink; compression and top-k selection are separate cases. No full-model equivalence claim.",
    "indexer": "Call extracted FP8 paged-MQA score reference; query scale folded into head weight; mask invalid tail before top-k.",
    "compressor": "Call extracted compression/state-store functions; real head_dim=512 and NoPE/RoPE byte layout. RoPE cache is supplied as an input using upstream test cache, not full model YaRN preprocessing.",
    "mhc": "Call extracted vLLM/TileLang pre/post reference; hc_mult=4 and 20 Sinkhorn iterations.",
    "normalization": "Call extracted RMSNormGated; Qwen weight-delta + 1 convention is explicit; GDN gating uses SiLU after normalization.",
    "mrope": "Extracted THW interleave selector plus adapted NeoX half rotation from MRotaryEmbedding.forward_native; 64 rotary dims, [11,11,10] frequency sections; text uses all three position axes.",
    "quant_primitive": "Extracted E2M1/NVFP4/INT8 functions; MX scale bit-rounding translated from vLLM Triton; E5M2 explicit design variant; zero-padding of physical K.",
    "swiglu": "Call extracted SiluAndMulWithClamp with limit=10, alpha=1, beta=0.",
}


def quant(a, w=None, *, block=False, ue=False):
    w = a if w is None else w
    def group(fmt):
        return {"nvfp4": 16, "mxfp4": 32, "mxfp8": 32, "fp8-e4m3": 128,
                "fp8-e5m2": 32, "int8": 32, "bf16": None, "fp32": None}[fmt]
    return dict(activation=a, weight=w, activation_group=group(a), weight_group=group(w),
                weight_block=128 if block else 0, scale_mode="ue8m0" if ue else "float32")


def catalog():
    sources = json.loads((ROOT / "upstream/SOURCES.json").read_text())
    locks = json.loads((ROOT / "upstream/models/LOCK.json").read_text())
    result = []

    def add(name, op, default, small, *, family="generic", stage="primitive", precision=None,
            variant="model_operator", model_key=None, **extra):
        functions = list(REFS[op])
        fmts = str(extra.get("quantization", {})) + str(extra.get("format", ""))
        if "nvfp4" in fmts:
            functions += ["ref_nvfp4_quant", "cast_to_fp4", "break_fp4_bytes"]
        if "mxfp4" in fmts:
            functions += ["cast_to_fp4", "break_fp4_bytes"]
        key = model_key or ("qwen3.5-35b-a3b" if family == "qwen3.5" else "deepseek-v4-flash" if family == "deepseek-v4" else None)
        refs = {f: sources["functions"][f]["url"] for f in dict.fromkeys(functions)}
        item = dict(schema_version=2, name=name, seed=2000 + len(result), operator=op,
                    model_family=family, stage=stage, precision=precision or ["bf16", "fp32"],
                    variant=variant, priority="core", shapes={"default": default, "small": small},
                    shape_policy="default uses pinned model dimensions and representative serving batch/length; small intentionally reduces dimensions, heads and expert count for CPU regression",
                    source={"repository": "https://github.com/vllm-project/vllm", "commit": COMMIT,
                            "reference_functions": refs, "model_config": locks[key] if key else None,
                            "trace_verified": False, "input_origin": "deterministic synthetic fixtures",
                            "adaptation": ADAPTATIONS[op]},
                    tolerance={"atol": 1e-5, "rtol": 1e-5, "integer_and_packed": "exact",
                               "scope": "reference regression; hardware-specific rounding tolerance must be agreed separately"},
                    **extra)
        result.append(item)

    qf8 = quant("fp8-e4m3", block=True)
    df8 = quant("fp8-e4m3", block=True, ue=True)
    dmx = quant("fp8-e4m3", "mxfp4", ue=True)
    for stage, m in [("prefill", 2048), ("decode", 32)]:
        add(f"qwen3.5-35b-a3b-{stage}-qkv-gate-fp8-e4m3", "linear",
            dict(m=m, k=2048, n=9216, q_heads=16, kv_heads=2, head_dim=256),
            dict(m=9, k=128, n=384, q_heads=4, kv_heads=2, head_dim=32),
            family="qwen3.5", stage=stage, precision=["fp8-e4m3", "bf16", "fp32"],
            variant="deployment_precision", quantization=qf8, projection="qkv_gate")
    for fmt in ("nvfp4", "mxfp4"):
        add(f"qwen3.5-35b-a3b-prefill-qkv-gate-{fmt}", "linear",
            dict(m=2048, k=2048, n=9216, q_heads=16, kv_heads=2, head_dim=256),
            dict(m=7, k=128, n=384, q_heads=4, kv_heads=2, head_dim=32),
            family="qwen3.5", stage="prefill", precision=[fmt, "bf16", "fp32"],
            variant="npu_design_variant", quantization=quant(fmt), projection="qkv_gate")
    for label, k, n in [("o-proj", 4096, 2048), ("lm-head", 2048, 248320)]:
        add(f"qwen3.5-35b-a3b-decode-{label}-fp8", "linear", dict(m=32, k=k, n=n),
            dict(m=5, k=128, n=256 if label == "o-proj" else 1024), family="qwen3.5", stage="decode",
            precision=["fp8-e4m3", "bf16", "fp32"], variant="npu_design_variant", quantization=qf8)
    for label, k, n in [("q-lora", 4096, 1024), ("q-up", 1024, 32768)]:
        add(f"deepseek-v4-flash-prefill-{label}-fp8-ue8m0", "linear", dict(m=2048, k=k, n=n),
            dict(m=7, k=256, n=256), family="deepseek-v4", stage="prefill",
            precision=["fp8-e4m3", "ue8m0", "bf16", "fp32"], quantization=df8)
    for label, spec in [("nvfp4-w4a4", quant("nvfp4")), ("mxfp4-w4a4", quant("mxfp4")),
                        ("mxfp4-fp8-w4a8", dmx), ("fp8-e5m2-w8a8", quant("fp8-e5m2")),
                        ("int8-w8a8", quant("int8"))]:
        add(f"linear-{label}-tails", "linear", dict(m=127, k=4096, n=1024), dict(m=7, k=131, n=37),
            precision=[spec["activation"], spec["weight"], "fp32"], variant="npu_design_variant", quantization=spec)
    for family, hidden, inter, topk, specs in [
        ("qwen3.5", 2048, 512, 8, [("bf16", quant("bf16")), ("fp8", qf8), ("nvfp4", quant("nvfp4"))]),
        ("deepseek-v4", 4096, 2048, 6, [("mxfp4-fp8", dmx), ("fp8", df8), ("nvfp4", quant("nvfp4"))])]:
        for label, spec in specs:
            add(f"{family}-moe-{label}", "moe", dict(tokens=128, hidden=hidden, intermediate=inter, experts=256, topk=topk),
                dict(tokens=9, hidden=256, intermediate=128, experts=8, topk=topk), family=family, stage="prefill+decode",
                precision=[spec["activation"], spec["weight"], "bf16", "fp32"], quantization=spec,
                shared_quantization=df8 if family == "deepseek-v4" else spec,
                variant="model_operator" if label in ("bf16", "mxfp4-fp8") else "npu_design_variant")
    for family, label, topk, hash_route in [("qwen3.5", "softmax-top8", 8, False),
                                           ("deepseek-v4", "sqrtsoftplus-top6", 6, False),
                                           ("deepseek-v4", "hash-top6", 6, True)]:
        add(f"{family}-router-{label}-fp32", "routing", dict(tokens=4096, experts=256, topk=topk),
            dict(tokens=13, experts=16, topk=topk), family=family, hash_routing=hash_route, precision=["fp32", "int32"])
    for stage, tokens, fmt in [("prefill", 2048, None), ("decode", 1, None), ("prefill", 2048, "fp8-e4m3")]:
        add(f"qwen3.5-gdn-{stage}-{'fp8-input' if fmt else 'bf16'}-state-fp32", "gdn",
            dict(batch=1 if stage == "prefill" else 32, tokens=tokens, key_heads=16, value_heads=32, key_dim=128, value_dim=128),
            dict(batch=2, tokens=9 if stage == "prefill" else 1, key_heads=2, value_heads=4, key_dim=32, value_dim=32),
            family="qwen3.5", stage=stage, input_quantization=fmt, precision=["bf16", "fp32"] + ([fmt] if fmt else []),
            variant="npu_design_variant" if fmt else "model_operator")
    for stage, tokens in [("prefill", 2048), ("decode", 1)]:
        add(f"qwen3.5-causal-conv1d-{stage}-bf16", "convolution", dict(batch=1, channels=8192, tokens=tokens),
            dict(batch=2, channels=32, tokens=11 if stage == "prefill" else 1), family="qwen3.5", stage=stage)
    for label, q, kv, fmt in [("prefill", 2048, 2048, None), ("chunked-prefill", 128, 4096, None),
                              ("decode-paged", 1, 65536, None), ("decode-paged-fp8-kv", 1, 65536, "fp8-e4m3"),
                              ("spec-verify", 8, 4096, None)]:
        add(f"qwen3.5-gated-attn-{label}-bf16", "paged_attention",
            dict(batch=1 if q > 1 else 32, query=q, kv=kv, q_heads=16, kv_heads=2, head_dim=256, page=16, block=128),
            dict(batch=2, query=17 if q > 8 else q, kv=69 if q != kv else 17, q_heads=4, kv_heads=2, head_dim=32, page=16, block=7),
            family="qwen3.5", stage=label, output_gate=True, kv_quantization=fmt,
            precision=["bf16", "fp32"] + ([fmt] if fmt else []), variant="npu_design_variant" if fmt else "model_operator")
    add("paged-kv-cache-append-gather-bf16", "cache_io", dict(batch=32, kv_heads=2, head_dim=256, page=16),
        dict(batch=4, kv_heads=2, head_dim=32, page=16))
    for fmt in (None, "fp8-e4m3"):
        add(f"deepseek-v4-sparse-mqa-{'fp8-ue8m0-kv' if fmt else 'bf16'}", "sparse_attention",
            dict(tokens=32, heads=64, head_dim=512, kv=16384, topk=640),
            dict(tokens=5, heads=4, head_dim=128, kv=67, topk=17), family="deepseek-v4", stage="prefill+decode",
            kv_quantization=fmt, precision=["bf16", "fp32"] + ([fmt, "ue8m0"] if fmt else []))
    add("deepseek-v4-indexer-fp8-topk", "indexer", dict(batch=32, heads=64, head_dim=128, kv=16384, topk=512),
        dict(batch=3, heads=4, head_dim=128, kv=37, topk=8), family="deepseek-v4", precision=["fp8-e4m3", "fp32", "int64"])
    for ratio in (4, 128):
        add(f"deepseek-v4-compressor-c{ratio}-fp8-ue8m0", "compressor", dict(compress_ratio=ratio, tokens=32),
            dict(compress_ratio=ratio, tokens=3), family="deepseek-v4", precision=["fp8-e4m3", "ue8m0", "bf16", "fp32"])
    for stage in ("pre", "post"):
        add(f"deepseek-v4-mhc-{stage}-bf16", "mhc", dict(tokens=2048, hidden=4096),
            dict(tokens=7, hidden=128), family="deepseek-v4", mhc_stage=stage)
    for label, gated, hidden in [("rmsnorm", False, 2048), ("gated-rmsnorm", True, 128)]:
        add(f"qwen3.5-{label}-bf16", "normalization", dict(tokens=2048, hidden=hidden),
            dict(tokens=13, hidden=128), family="qwen3.5", gated=gated)
    add("qwen3.5-mrope-interleaved-bf16", "mrope", dict(tokens=2048, q_heads=16, kv_heads=2, head_dim=256),
        dict(tokens=17, q_heads=4, kv_heads=2, head_dim=256), family="qwen3.5")
    add("deepseek-v4-swiglu-clamp-bf16", "swiglu", dict(tokens=2048, intermediate=2048),
        dict(tokens=7, intermediate=128), family="deepseek-v4")
    for fmt in ("nvfp4", "mxfp4", "fp8-e4m3", "fp8-e5m2", "mxfp8", "int8"):
        add(f"quant-{fmt}-roundtrip-boundaries", "quant_primitive", dict(rows=128, cols=4096),
            dict(rows=7, cols=131), precision=[fmt, "fp32"], format=fmt,
            group=16 if fmt == "nvfp4" else 32, variant="npu_design_variant")

    # Append to preserve the original cases' seeds. N/K come from actual model
    # construction + meta forward, M from pinned vLLM benchmark scenarios.
    workloads = json.loads((ROOT / "upstream/workloads/dense_ffn.json").read_text())
    specs = [("bf16", quant("bf16")), ("fp8-e4m3", qf8),
             ("mxfp4-fp8-w4a8", dmx), ("nvfp4-w4a4", quant("nvfp4"))]
    reduced = {"qwen3.5-4b": (160, 288), "qwen3.5-9b": (256, 384),
               "qwen3.5-27b": (320, 544)}

    def add_dense(key, label, spec, role, stage, m):
        model = workloads["models"][key]
        h, inter = model["hidden"], model["intermediate"]
        hs, ins = reduced[key]
        ms = 1 if m == 1 else 7
        if role == "ffn":
            op = "dense_ffn"
            default = dict(tokens=m, hidden=h, intermediate=inter)
            small = dict(tokens=ms, hidden=hs, intermediate=ins)
        else:
            op = "linear"
            record = model["runs"][str(m)]["gemms"][0 if role == "gate-up" else 1]
            default = {axis: record[axis] for axis in ("m", "k", "n")}
            small = dict(m=ms, k=hs if role == "gate-up" else ins,
                         n=2 * ins if role == "gate-up" else hs)
        deployment_fp8 = key == "qwen3.5-27b" and label == "fp8-e4m3"
        variant = "model_operator" if label == "bf16" else "deployment_precision" if deployment_fp8 else "npu_design_variant"
        extra = {"precision_model_config": locks["qwen3.5-27b-fp8"]} if deployment_fp8 else {}
        precision = list(dict.fromkeys([spec["activation"], spec["weight"],
                                        *([] if label == "fp32" else ["bf16"]), "fp32"]))
        if spec["scale_mode"] == "ue8m0":
            precision.append("ue8m0")
        add(f"{key}-dense-{stage}-m{m}-{role}-{label}", op, default, small,
            family="qwen3.5", model_key=key, stage=stage, precision=precision,
            variant=variant, quantization=spec,
            input_dtype="fp32" if label == "fp32" else "bf16",
            workload=dict(model_key=key, role=role, tensor_parallel_size=1,
                          evidence="upstream/workloads/dense_ffn.json", evidence_kind=workloads["evidence_kind"],
                          m=m, m_origin=workloads["sources"]["benchmark_m"]["url"],
                          m_scenario=workloads["m_semantics"][str(m)],
                          layer="model.layers.*.mlp", repeated_layers=model["layers"],
                          topology_source=workloads["sources"]["dense_mlp"]["url"]), **extra)

    for key in workloads["models"]:
        for label, spec in specs:
            for role, stage, m in (("gate-up", "decode", 1), ("gate-up", "prefill", 2048),
                                   ("down", "decode", 16), ("down", "prefill", 128),
                                   ("ffn", "decode", 1), ("ffn", "prefill", 128)):
                add_dense(key, label, spec, role, stage, m)
    # Additional precision axes use one real dense model rather than artificial
    # square matrices. All are explicitly design variants, including FP32.
    for label, spec in (("fp32", quant("fp32")), ("fp8-e5m2", quant("fp8-e5m2")),
                        ("int8-w8a8", quant("int8")), ("mxfp8-w8a8", quant("mxfp8", ue=True)),
                        ("mxfp4-w4a4", quant("mxfp4", ue=True))):
        for role in ("gate-up", "down"):
            add_dense("qwen3.5-9b", label, spec, role, "decode", 1)
    return result


def materialize(retire_legacy):
    cases = catalog()
    old, old_fp16 = [], []
    if retire_legacy:
        for path in sorted(ROOT.glob("*/ref.py")):
            tree = ast.parse(path.read_text())
            value = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "CASE" for t in n.targets))
            if value.get("schema_version") != 2:
                old.append(path.parent.name)
                if "torch.float16" in path.read_text():
                    old_fp16.append(path.parent.name)
                # The original directory has been archived before this migration.
                if sorted(p.name for p in path.parent.iterdir()) != ["ref.py"]:
                    raise RuntimeError(f"unexpected files in legacy case: {path.parent}")
                shutil.rmtree(path.parent)
    from inline_refs import materialize as inline_materialize
    inline_materialize(cases)
    (ROOT / "manifest.json").write_text(json.dumps(sorted(cases, key=lambda c: c["name"]), indent=2, ensure_ascii=False) + "\n")
    if old:
        (ROOT / "migration.json").write_text(json.dumps({"retired_cases": old, "retired_fp16_cases": old_fp16, "new_cases": [c["name"] for c in cases],
            "reason": "Replace legacy model/FP16 cases with pinned Qwen3.5, DeepSeek-V4, and low-precision references; archive kept beside this directory"}, indent=2) + "\n")
    print(f"Materialized {len(cases)} cases; retired {len(old)} legacy cases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retire-legacy", action="store_true")
    materialize(ap.parse_args().retire_legacy)
