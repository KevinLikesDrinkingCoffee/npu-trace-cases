#!/usr/bin/env python3
"""Run both phases of every operator, or replay exported real-model trace bundles."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import ROOT, Operators, load_module


def move(x,device):
    if isinstance(x,torch.Tensor): return x.to(device)
    if isinstance(x,dict): return {k:move(v,device) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return type(x)(move(v,device) for v in x)
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu");p.add_argument("--small",action="store_true")
    p.add_argument("--trace-dir",type=Path);p.add_argument("--backend",type=Path)
    p.add_argument("--atol",type=float,default=.03125);p.add_argument("--rtol",type=float,default=.02)
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    if args.atol<0 or args.rtol<0: p.error("tolerances must be nonnegative")
    ops=Operators(args.backend,atol=args.atol,rtol=args.rtol);results=[]
    if args.trace_dir:
        index=json.loads((args.trace_dir/"index.json").read_text())
        jobs=index["operators"]
        if not jobs: raise ValueError("empty trace")
    else:
        jobs=[dict(operator=c["name"],phase=phase) for c in json.loads((ROOT/"manifest.json").read_text()) for phase in ("prefill","decode")]
    with torch.inference_mode():
        for row in jobs:
            item=dict(row)
            try:
                if args.trace_dir:
                    b=torch.load(args.trace_dir/row["file"],weights_only=True,map_location="cpu")
                    inputs={k:torch.load(args.trace_dir/v["tensor_file"],weights_only=True,map_location="cpu")
                            if isinstance(v,dict) and "tensor_file" in v else v for k,v in b["inputs"].items()}
                    expected=move(b["outputs"],args.device)
                    inputs=move(inputs,args.device)
                else:
                    module=load_module(ROOT/"ops"/row["operator"]/"ref.py","fixture_"+row["operator"])
                    inputs=module.fixture(module.CASE,row["phase"],args.small,args.device)
                    expected=None
                actual=ops.call(row["operator"],**inputs)
                tensors=actual if isinstance(actual,tuple) else (actual,)
                for tensor in tensors:
                    assert tensor.dtype in (torch.bfloat16,torch.int64)
                    assert torch.isfinite(tensor.float()).all()
                if expected is not None:
                    targets=expected if isinstance(expected,tuple) else (expected,)
                    assert len(tensors)==len(targets)
                    for tensor,target in zip(tensors,targets):
                        relaxed=args.backend is not None and target.is_floating_point()
                        torch.testing.assert_close(tensor,target,atol=args.atol if relaxed else 0,
                                                   rtol=args.rtol if relaxed else 0)
                item.update(status="PASS",outputs=[dict(shape=list(t.shape),dtype=str(t.dtype)) for t in tensors])
            except Exception as exc: item.update(status="FAIL",error=f"{type(exc).__name__}: {exc}")
            results.append(item); print(item["status"],row["operator"],row["phase"],item.get("error",""),flush=True)
    report=dict(device=args.device,small=args.small,torch_version=torch.__version__,
                scope="DUT comparison against references" if args.backend else "same-device exact trace replay" if args.trace_dir else "operator execution/finite/dtype checks",
                passed=sum(r["status"]=="PASS" for r in results),total=len(results),results=results)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(f'{report["passed"]}/{report["total"]} PASS')
    if report["passed"]!=report["total"]: raise SystemExit(1)


if __name__=="__main__":main()
