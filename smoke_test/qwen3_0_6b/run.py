#!/usr/bin/env python3
"""Run real-weight BF16 Qwen3-0.6B prefill + autoregressive decode."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CONFIG, ROOT, Model, Operators, Trace, load_weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, help="Local official BF16 safetensors checkpoint; otherwise fetch pinned revision")
    p.add_argument("--device",default="cpu")
    p.add_argument("--prompt",default="请用一句话介绍你自己。")
    p.add_argument("--raw-prompt",action="store_true",help="Do not apply the official chat template")
    p.add_argument("--max-new-tokens",type=int,default=16)
    p.add_argument("--capacity",type=int,default=512)
    p.add_argument("--trace-dir",type=Path)
    p.add_argument("--trace-layers",default="0",help="Comma-separated decoder layers, or all")
    p.add_argument("--trace-steps",type=int,default=2,help="Prefill is step 0; default includes first decode")
    p.add_argument("--backend",type=Path,help="Python module implementing execute(op_name, **inputs); checked against BF16 reference")
    p.add_argument("--atol",type=float,default=.03125)
    p.add_argument("--rtol",type=float,default=.02)
    p.add_argument("--verify-hf",action="store_true",help="Require exact generated-token agreement with Transformers eager")
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    if args.max_new_tokens<1 or args.trace_steps<1: p.error("token count and trace steps must be positive")
    if args.atol<0 or args.rtol<0: p.error("tolerances must be nonnegative")
    device=torch.device(args.device)
    if device.type not in ("cpu","cuda"): p.error("reference device must be cpu or cuda[:index]")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    lock=json.loads((ROOT/"MODEL_LOCK.json").read_text())
    directory=args.model_dir
    if directory is None:
        from huggingface_hub import snapshot_download
        directory=Path(snapshot_download(lock["model"],revision=lock["revision"],
            allow_patterns=["*.json","*.safetensors","merges.txt","vocab.json"]))
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    if args.raw_prompt:
        ids=tokenizer(args.prompt,return_tensors="pt",add_special_tokens=False)["input_ids"].to(device)
    else:
        ids=tokenizer.apply_chat_template([{"role":"user","content":args.prompt}],tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_tensors="pt").to(device)
    layers=list(range(28)) if args.trace_layers=="all" else [int(x) for x in args.trace_layers.split(",")]
    if any(x<0 or x>=28 for x in layers): p.error("trace layer must be in [0,27]")
    trace=Trace(args.trace_dir,layers,args.trace_steps) if args.trace_dir else None
    ops=Operators(args.backend,trace,args.atol,args.rtol)
    model=Model(load_weights(directory,device),capacity=args.capacity,ops=ops)
    generation=json.loads((directory/"generation_config.json").read_text()) if (directory/"generation_config.json").exists() else {}
    eos=generation.get("eos_token_id",CONFIG["eos_token_id"])
    eos=[eos] if isinstance(eos,int) else eos
    tokens=model.generate(ids,args.max_new_tokens,eos_ids=eos)
    report=dict(model=lock["model"],requested_revision=lock["revision"],checkpoint_source="local_override" if args.model_dir else "pinned_hub_snapshot",
        dtype="bfloat16",torch_version=torch.__version__,device=str(device),prompt=args.prompt,
        input_ids=ids[0].tolist(),generated_ids=tokens,text=tokenizer.decode(tokens,skip_special_tokens=True),
        prompt_tokens=ids.shape[1],decode_steps=max(0,len(tokens)-1),cache_length=model.length,
        eos_ids=eos,stopped_on_eos=tokens[-1] in eos,operator_calls=ops.calls,
        backend="reference" if args.backend is None else args.backend.name,
        scope="B=1, TP=1, no padding, contiguous BF16 KV, greedy, thinking disabled")
    if trace: trace.finish(report)
    if args.verify_hf:
        from transformers import AutoModelForCausalLM
        reference=AutoModelForCausalLM.from_pretrained(directory,local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation="eager",trust_remote_code=False).to(device).eval()
        with torch.inference_mode():
            expected=reference.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=args.max_new_tokens,
                do_sample=False,eos_token_id=eos,pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.,temperature=1.,top_p=1.,top_k=0)
            # Teacher-forced logits on this path locate differences without amplifying token divergence.
            joined=torch.cat((ids,torch.tensor([tokens[:-1]],device=device,dtype=torch.int64)),dim=1)
            ref_logits=reference(joined,use_cache=False).logits[:,ids.shape[1]-1:]
            saved_trace=model.ops.trace;model.ops.trace=None;model.reset()
            ours=model.forward(joined,all_logits=True)[:,ids.shape[1]-1:]
            model.ops.trace=saved_trace
        expected_tokens=expected[0,ids.shape[1]:].tolist()
        report["hf_verification"]=dict(transformers_version=__import__("transformers").__version__,
            attention="eager",expected_generated_ids=expected_tokens,tokens_equal=expected_tokens==tokens,
            teacher_forced_max_abs=float((ours.float()-ref_logits.float()).abs().max()))
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.verify_hf and not report["hf_verification"]["tokens_equal"]:
        raise SystemExit("FAIL: generated token sequence differs from Transformers eager")


if __name__=="__main__":main()
