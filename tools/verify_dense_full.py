#!/usr/bin/env python3
"""Execute a bounded set of real dense-model shapes on CUDA.

This is an execution/finite/schema smoke check, not a DUT comparison or a
performance benchmark. Full-shape bundles are not written to disk.
"""
import argparse
import gc
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _support.runtime import discover, run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-memory-gib", type=float, default=12.)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/dense-full-cuda.json")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        parser.error("This full-shape check requires CUDA PyTorch and a CUDA device")
    names = [f"qwen3.5-4b-dense-{stage}-m{m}-ffn-{fmt}"
             for stage, m in (("decode", 1), ("prefill", 128))
             for fmt in ("bf16", "fp8-e4m3", "mxfp4-fp8-w4a8", "nvfp4-w4a4")]
    names += [f"qwen3.5-{size}-dense-decode-m1-ffn-bf16" for size in ("9b", "27b")]
    names += [f"qwen3.5-4b-dense-prefill-m2048-gate-up-{fmt}" for fmt in ("bf16", "fp8-e4m3")]
    cases = {c["name"]: c for c in discover()}
    rows = []
    for name in names:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(args.device)
        row = dict(name=name, profile="default", shape=cases[name]["shapes"]["default"])
        try:
            bundle = run_case(cases[name], "default", device=args.device, max_memory_gib=args.max_memory_gib)
            shape = row["shape"]
            if cases[name]["operator"] == "linear":
                expected = {"y": ((shape["m"], shape["n"]), torch.float32)}
            else:
                m, h, inter = (shape[k] for k in ("tokens", "hidden", "intermediate"))
                expected = {"gate_up": ((m, 2 * inter), torch.bfloat16),
                            "activated": ((m, inter), torch.bfloat16), "y": ((m, h), torch.bfloat16)}
            assert set(bundle["outputs"]) == set(expected)
            for key, (dimensions, dtype) in expected.items():
                assert tuple(bundle["outputs"][key].shape) == dimensions, key
                assert bundle["outputs"][key].dtype == dtype, key
            row.update(status="PASS", device=bundle["device"], case_fingerprint=bundle["case_fingerprint"],
                       implementation_fingerprint=bundle["implementation_fingerprint"],
                       seconds=bundle["seconds"], peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                       outputs={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in bundle["outputs"].items()})
            del bundle
        except Exception as exc:
            row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(row["status"], name, row.get("error", ""), flush=True)
        gc.collect()
    report = dict(scope="default-shape CUDA execution/finite/schema checks; no DUT comparison, no timing benchmark",
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(args.device), passed=sum(r["status"] == "PASS" for r in rows),
                  total=len(rows), results=rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
