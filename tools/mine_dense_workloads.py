#!/usr/bin/env python3
"""Mine dense FFN GEMM shapes by executing pinned vLLM MLP code on meta tensors.

Distributed linear layers are shape-only TP=1 PyTorch adapters. This verifies
construction/dataflow, not serving traces, real weights or kernel performance.
The archived class body is executed verbatim; no vLLM installation is needed.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _support.vendor import silu_and_mul

COMMIT = "3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d"
ARCHIVE = ROOT / "upstream/workloads"
MODELS = ("qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b")
SELECTED_M = (1, 16, 128, 2048)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive_sources(checkout):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if head != COMMIT:
        raise ValueError(f"checkout must be {COMMIT}")
    specs = (
        ("dense_mlp", "vllm/model_executor/models/qwen3_moe.py", "Qwen3MoeMLP"),
        ("dense_decoder", "vllm/model_executor/models/qwen3_5.py", "Qwen3_5DecoderLayer"),
        ("mlp_alias", "vllm/model_executor/models/qwen3_5.py", "Qwen3NextMLP"),
        ("benchmark_m", "benchmarks/kernels/benchmark_fp8_gemm.py", "x_vals"),
    )
    records = {}
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for label, path, symbol in specs:
        data = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=checkout)
        source = data.decode()
        candidates = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef) and node.name == symbol:
                candidates.append(node)
            if isinstance(node, ast.ImportFrom) and any(a.asname == symbol for a in node.names):
                candidates.append(node)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == symbol for t in node.targets):
                candidates.append(node)
            if isinstance(node, ast.keyword) and node.arg == symbol:
                candidates.append(node.value)
        if len(candidates) != 1:
            raise ValueError(f"ambiguous source: {symbol}")
        node = candidates[0]
        excerpt = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno]) + "\n"
        if label == "benchmark_m":
            excerpt = ast.get_source_segment(source, node) + "\n"
        filename = label + ".py.txt"
        (ARCHIVE / filename).write_text(excerpt)
        records[label] = dict(path=path, symbol=symbol, excerpt=filename,
                              source_sha256=sha(data), excerpt_sha256=sha(excerpt.encode()),
                              line_start=node.lineno, line_end=node.end_lineno,
                              url=f"https://github.com/vllm-project/vllm/blob/{COMMIT}/{path}#L{node.lineno}-L{node.end_lineno}")
    (ARCHIVE / "SOURCES.json").write_text(json.dumps(dict(commit=COMMIT, license="Apache-2.0", excerpts=records), indent=2) + "\n")


def mine():
    sources = json.loads((ARCHIVE / "SOURCES.json").read_text())
    snippets = {}
    for key, record in sources["excerpts"].items():
        data = (ARCHIVE / record["excerpt"]).read_bytes()
        if sha(data) != record["excerpt_sha256"]:
            raise ValueError(f"source hash mismatch: {key}")
        snippets[key] = data.decode()
    alias = ast.parse(snippets["mlp_alias"]).body[0]
    assert alias.module == "vllm.model_executor.models.qwen3_moe"
    assert any(a.name == "Qwen3MoeMLP" and a.asname == "Qwen3NextMLP" for a in alias.names)
    decoder = ast.parse(snippets["dense_decoder"])
    dense_branch = next(n for n in ast.walk(decoder) if isinstance(n, ast.If)
                        and ast.unparse(n.test) == "config.model_type == 'qwen3_5_text'")
    call = next(n for n in ast.walk(dense_branch.body[0]) if isinstance(n, ast.Call))
    assert isinstance(call.func, ast.Name) and call.func.id == "Qwen3NextMLP"
    assert {k.arg: ast.unparse(k.value) for k in call.keywords} == {
        "hidden_size": "config.hidden_size", "intermediate_size": "config.intermediate_size",
        "hidden_act": "config.hidden_act", "quant_config": "quant_config", "prefix": "f'{prefix}.mlp'"}
    benchmark_m = ast.literal_eval(snippets["benchmark_m"])
    assert set(SELECTED_M) <= set(benchmark_m)
    calls = []

    class Linear(nn.Module):
        def __init__(self, input_size, output_size, *, prefix, bias, **kwargs):
            super().__init__()
            assert bias is False
            output_size = sum(output_size) if isinstance(output_size, list) else output_size
            self.weight = torch.empty(output_size, input_size, device="meta", dtype=torch.bfloat16)
            self.prefix = prefix

        def forward(self, x):
            y = F.linear(x, self.weight)
            calls.append(dict(layer=self.prefix, x=list(x.shape), weight=list(self.weight.shape),
                              y=list(y.shape), m=x.shape[0], n=self.weight.shape[0], k=self.weight.shape[1]))
            return y, None

    class Activation(nn.Module):
        def forward(self, x):
            return silu_and_mul(x)

    env = dict(torch=torch, nn=nn, F=F, MergedColumnParallelLinear=Linear,
               RowParallelLinear=Linear, SiluAndMul=Activation,
               maybe_fused_act_quant=lambda act, x, linear: act(x))
    exec(compile("from __future__ import annotations\n" + snippets["dense_mlp"],
                 str(ARCHIVE / "dense_mlp.py.txt"), "exec"), env)
    locks = json.loads((ROOT / "upstream/models/LOCK.json").read_text())
    models = {}
    for key in MODELS:
        raw = (ROOT / "upstream/models" / (key + ".json")).read_bytes()
        assert sha(raw) == locks[key]["sha256"]
        cfg = json.loads(raw)["text_config"]
        assert cfg["model_type"] == "qwen3_5_text" and cfg["hidden_act"] == "silu"
        h, inter = cfg["hidden_size"], cfg["intermediate_size"]
        mlp = env["Qwen3MoeMLP"](h, inter, cfg["hidden_act"], disable_tp=True, prefix="model.layers.0.mlp")
        runs = {}
        for m in SELECTED_M:
            calls.clear()
            y = mlp(torch.empty(m, h, device="meta", dtype=torch.bfloat16))
            assert len(calls) == 2 and list(y.shape) == [m, h]
            runs[str(m)] = dict(gemms=list(calls), output=list(y.shape))
        models[key] = dict(config=locks[key], hidden=h, intermediate=inter,
                           layers=cfg["num_hidden_layers"], tensor_parallel_size=1, runs=runs)
    return dict(schema_version=1, evidence_kind="upstream_model_meta_execution",
                production_trace=False, real_weights=False, commit=COMMIT,
                method="Verbatim vLLM dense MLP class; TP=1 shape-only linear adapters; native unfused SiLU; BF16 meta tensors.",
                benchmark_m=benchmark_m, selected_m=list(SELECTED_M),
                m_semantics={"1": "single-token decode", "16": "16-token batched decode",
                             "128": "128-token chunked prefill", "2048": "2048-token prefill"},
                sources=sources["excerpts"], models=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Refresh excerpts from the exact pinned vLLM checkout")
    parser.add_argument("--check", action="store_true", help="Re-mine and compare without modifying the artifact")
    args = parser.parse_args()
    if args.checkout:
        archive_sources(args.checkout)
    result = mine()
    path = ARCHIVE / "dense_ffn.json"
    if args.check:
        assert json.loads(path.read_text()) == result, "Workload evidence is stale"
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(result['models'])} dense models, {len(SELECTED_M)} M scenarios, 24 GEMM shape records verified")
