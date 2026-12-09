#!/usr/bin/env python3
"""Generate standalone smoke references. Rebuilding replaces local ref edits."""
import argparse
import ast
import json
from pathlib import Path
import pprint

ROOT = Path(__file__).resolve().parent
SPECS = [
    ("embedding", "embedding", None, "Token embedding / tied LM-head weight, BF16[V,H]."),
    ("rms_norm", "rms_norm", None, "Input/post-attention RMSNorm; FP32 reduction, BF16 output, epsilon=1e-6."),
    ("q_proj", "linear", ["H", "Q"], "Query projection 1024 -> 2048; no bias."),
    ("k_proj", "linear", ["H", "KV"], "Key projection 1024 -> 1024; no bias."),
    ("v_proj", "linear", ["H", "KV"], "Value projection 1024 -> 1024; no bias."),
    ("reshape_heads", "reshape_heads", None, "[B,T,heads*128] -> [B,heads,T,128]; Q=16, KV=8 heads."),
    ("qk_norm", "rms_norm", None, "Independent learned Q/K RMSNorm over each 128-dim head."),
    ("rope_table", "rope_table", None, "Absolute positions -> BF16 cos/sin; FP32 trig, theta=1e6, full 128 rotary dims."),
    ("rope", "rope", None, "NeoX half rotation on normalized Q/K; BF16 intermediate rounding."),
    ("kv_append", "kv_append", None, "Append post-RoPE K and raw V to BF16 [B,8,capacity,128] cache; return valid prefix."),
    ("gqa_expand", "gqa_expand", None, "Repeat each KV head twice, in adjacent Q-head order."),
    ("qk_matmul", "qk_matmul", None, "Q @ K.T -> BF16 scores [B,16,T,L]."),
    ("scale_mask_softmax", "scale_mask_softmax", None, "Scale by 1/sqrt(128), inclusive absolute-position causal mask; FP32 softmax -> BF16."),
    ("pv_matmul", "pv_matmul", None, "BF16 probabilities @ BF16 V -> [B,16,T,128]."),
    ("merge_heads", "merge_heads", None, "[B,16,T,128] -> [B,T,2048]."),
    ("o_proj", "linear", ["Q", "H"], "Attention output projection 2048 -> 1024; no bias."),
    ("residual_add", "residual_add", None, "BF16 add after attention and after dense FFN."),
    ("gate_proj", "linear", ["H", "I"], "Dense FFN gate projection 1024 -> 3072."),
    ("up_proj", "linear", ["H", "I"], "Dense FFN up projection 1024 -> 3072."),
    ("silu_mul", "silu_mul", None, "Native vLLM SiLU(gate)*up, BF16 activation boundaries."),
    ("down_proj", "linear", ["I", "H"], "Dense FFN down projection 3072 -> 1024."),
    ("final_norm", "rms_norm", None, "Final learned RMSNorm after 28 decoder layers."),
    ("lm_head", "linear", ["H", "V"], "Tied BF16 embedding weight: 1024 -> 151936; generation evaluates last token only."),
    ("greedy_argmax", "greedy_argmax", None, "Last-token logits -> int64 next token; deterministic greedy, first index on ties."),
]


def build(check=False):
    registry = {}
    for filename in ("_vendor.py", "_ops.py"):
        source = (ROOT / filename).read_text()
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                registry[node.name] = "\n".join(source.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    cases = []
    for name, fn, axes, description in SPECS:
        case = dict(name=name, function=fn, axes=axes, description=description,
                    phases=["prefill", "decode"], dtype="bf16", fixture_prefill_tokens=16,
                    fixture_decode_tokens=1, fixture_decode_past=16)
        cases.append(case)
        needed = set()
        def visit(key):
            if key in needed: return
            needed.add(key)
            for node in ast.walk(ast.parse(registry[key])):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in registry:
                    visit(node.id)
        visit(fn)
        header = '''#!/usr/bin/env python3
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

'''
        code = header + "CASE = " + pprint.pformat(case, sort_dicts=False) + "\n\n"
        code += "\n".join(text for key,text in registry.items() if key in needed)
        code += f"\ndef run(**inputs):\n    return {fn}(**inputs)\n\n"
        code += (ROOT / "_fixture.py").read_text()
        code += '\n\nif __name__ == "__main__":\n    main()\n'
        compile(code, name, "exec")
        p = ROOT / "ops" / name / "ref.py"
        if check:
            assert p.read_text() == code, p
        else:
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(code)
    text = json.dumps(cases, indent=2) + "\n"
    if check: assert (ROOT/"manifest.json").read_text() == text
    else: (ROOT/"manifest.json").write_text(text)
    print(f"{len(cases)} operators, {2*len(cases)} phase cases")


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true")
    build(p.parse_args().check)
