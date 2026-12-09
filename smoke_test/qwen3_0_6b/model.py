"""Explicit BF16 prefill/decode graph, using the code in ops/*/ref.py.

B=1, TP=1, contiguous KV, unpadded prompt, default unscaled RoPE, greedy decode.
No Transformers model.forward/generate call is used by this implementation.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_copy(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().clone()
    if isinstance(x, dict): return {k: cpu_copy(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return type(x)(cpu_copy(v) for v in x)
    return x


class Trace:
    """Per-op replay bundles; weight tensors are saved once, never mutated."""
    def __init__(self, path, layers=(0,), steps=2):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        if (self.path / "index.json").exists() or any(self.path.glob("*.pt")):
            raise ValueError("Use an empty trace directory to avoid mixing runs")
        self.layers, self.steps = set(layers), steps
        self.rows, self.weights = [], {}

    def enabled(self, step, layer):
        return step < self.steps and (layer is None or layer in self.layers)

    def inputs(self, inputs):
        result = {}
        for key,value in inputs.items():
            if key == "weight":
                identity = (value.data_ptr(), tuple(value.shape))
                if identity not in self.weights:
                    name = f"weight-{len(self.weights):03d}.pt"
                    torch.save(cpu_copy(value), self.path / name)
                    self.weights[identity] = name
                result[key] = {"tensor_file": self.weights[identity]}
            else: result[key] = cpu_copy(value)
        return result

    def write(self, row, inputs, output):
        name = f"op-{len(self.rows):05d}.pt"
        torch.save(dict(**row, inputs=inputs, outputs=cpu_copy(output)), self.path / name)
        self.rows.append(dict(**row, file=name))

    def finish(self, meta):
        (self.path / "index.json").write_text(json.dumps(dict(schema_version=1, meta=meta,
            selected_layers=sorted(self.layers), selected_steps=self.steps, operators=self.rows), indent=2)+"\n")


class Operators:
    def __init__(self, backend=None, trace=None, atol=.03125, rtol=.02):
        self.refs = {p.parent.name: load_module(p, "smoke_"+p.parent.name).run for p in (ROOT / "ops").glob("*/ref.py")}
        self.backend = load_module(Path(backend), "npu_backend") if backend else None
        self.trace, self.atol, self.rtol = trace, atol, rtol
        self.step, self.layer = 0, None
        self.calls = 0

    def call(self, name, **inputs):
        record = self.trace is not None and self.trace.enabled(self.step, self.layer)
        saved = self.trace.inputs(inputs) if record else None  # before in-place KV update
        if self.backend:
            reference_inputs = dict(inputs)
            if name == "kv_append":
                reference_inputs.update(k_cache=inputs["k_cache"].clone(), v_cache=inputs["v_cache"].clone())
            expected = self.refs[name](**reference_inputs)
            result = self.backend.execute(name, **inputs)
            actuals = result if isinstance(result, tuple) else (result,)
            expecteds = expected if isinstance(expected, tuple) else (expected,)
            if len(actuals) != len(expecteds): raise AssertionError(f"{name}: output count mismatch")
            for a,e in zip(actuals,expecteds):
                if not isinstance(a,torch.Tensor) or a.dtype != e.dtype or a.shape != e.shape:
                    raise AssertionError(f"{name}: output shape/dtype mismatch")
                torch.testing.assert_close(a.to(e.device), e, atol=0 if not e.is_floating_point() else self.atol,
                                           rtol=0 if not e.is_floating_point() else self.rtol)
            if name == "kv_append":
                # Cache mutation is part of the operator contract, not just its returned prefix.
                for key in ("k_cache", "v_cache"):
                    torch.testing.assert_close(inputs[key], reference_inputs[key], atol=0, rtol=0)
        else: result = self.refs[name](**inputs)
        self.calls += 1
        if record:
            self.trace.write(dict(step=self.step, phase="prefill" if self.step == 0 else "decode",
                                  layer=self.layer, operator=name), saved, result)
        return result


class Model:
    def __init__(self, weights, config=None, capacity=512, ops=None):
        self.config = dict(CONFIG if config is None else config)
        c = self.config
        if capacity <= 0 or capacity > c["max_position_embeddings"]:
            raise ValueError("capacity must be within configured maximum positions")
        self.weights, self.ops = weights, ops or Operators()
        h,i,d,hq,hk,vocab = (c[k] for k in ("hidden_size","intermediate_size","head_dim","num_attention_heads","num_key_value_heads","vocab_size"))
        if hq % hk: raise ValueError("Q heads must be divisible by KV heads")
        expected = {"model.embed_tokens.weight": (vocab,h), "model.norm.weight": (h,)}
        for layer in range(c["num_hidden_layers"]):
            p=f"model.layers.{layer}."
            for key,shape in {
                "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
                "self_attn.q_proj.weight": (hq*d,h), "self_attn.k_proj.weight": (hk*d,h),
                "self_attn.v_proj.weight": (hk*d,h), "self_attn.o_proj.weight": (h,hq*d),
                "self_attn.q_norm.weight": (d,), "self_attn.k_norm.weight": (d,),
                "mlp.gate_proj.weight": (i,h), "mlp.up_proj.weight": (i,h), "mlp.down_proj.weight": (h,i),
            }.items(): expected[p+key]=shape
        if set(weights)-set(expected)-{"lm_head.weight"}: raise ValueError("unexpected checkpoint tensors")
        for key,shape in expected.items():
            if key not in weights or tuple(weights[key].shape)!=shape or weights[key].dtype!=torch.bfloat16:
                raise ValueError(f"Invalid BF16 weight {key}; expected {shape}")
        if "lm_head.weight" in weights and not torch.equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"]):
            raise ValueError("This model requires tied LM-head / embedding weights")
        self.device=weights["model.embed_tokens.weight"].device
        self.cache=[(torch.zeros(1,hk,capacity,d,device=self.device,dtype=torch.bfloat16),
                     torch.zeros(1,hk,capacity,d,device=self.device,dtype=torch.bfloat16)) for _ in range(c["num_hidden_layers"])]
        self.length, self.capacity = 0, capacity

    def reset(self):
        self.length=0
        for k,v in self.cache: k.zero_();v.zero_()

    @torch.inference_mode()
    def forward(self, ids, all_logits=False):
        c,w,op=self.config,self.weights,self.ops
        if ids.ndim!=2 or ids.shape[0]!=1 or ids.shape[1]<1 or ids.dtype!=torch.int64:
            raise ValueError("input_ids must be nonempty int64 [1,T], without padding")
        if ids.device!=self.device: raise ValueError("token and weight devices differ")
        if ids.min()<0 or ids.max()>=c["vocab_size"]: raise ValueError("token id outside vocabulary")
        end=self.length+ids.shape[1]
        if end>self.capacity: raise ValueError("KV capacity exceeded")
        d,hq,hk=(c[k] for k in ("head_dim","num_attention_heads","num_key_value_heads"))
        op.layer=None
        positions=torch.arange(self.length,end,device=self.device)
        cos,sin=op.call("rope_table",positions=positions,head_dim=d,theta=c["rope_theta"])
        x=op.call("embedding",token_ids=ids,weight=w["model.embed_tokens.weight"])
        for layer in range(c["num_hidden_layers"]):
            op.layer=layer;p=f"model.layers.{layer}.";residual=x
            x=op.call("rms_norm",x=x,weight=w[p+"input_layernorm.weight"],eps=c["rms_norm_eps"])
            q,k,v=[op.call(name+"_proj",x=x,weight=w[p+"self_attn."+name+"_proj.weight"]) for name in ("q","k","v")]
            q,k,v=[op.call("reshape_heads",x=t,heads=heads,head_dim=d) for t,heads in ((q,hq),(k,hk),(v,hk))]
            q=op.call("qk_norm",x=q,weight=w[p+"self_attn.q_norm.weight"],eps=c["rms_norm_eps"])
            k=op.call("qk_norm",x=k,weight=w[p+"self_attn.k_norm.weight"],eps=c["rms_norm_eps"])
            q,k=[op.call("rope",x=t,cos=cos,sin=sin) for t in (q,k)]
            k,v=op.call("kv_append",k_cache=self.cache[layer][0],v_cache=self.cache[layer][1],key=k,value=v,start=self.length)
            k,v=[op.call("gqa_expand",x=t,repeats=hq//hk) for t in (k,v)]
            scores=op.call("qk_matmul",query=q,key=k)
            probs=op.call("scale_mask_softmax",scores=scores,positions=positions,head_dim=d)
            a=op.call("pv_matmul",probabilities=probs,value=v)
            a=op.call("merge_heads",x=a)
            a=op.call("o_proj",x=a,weight=w[p+"self_attn.o_proj.weight"])
            x=op.call("residual_add",x=a,residual=residual);residual=x
            x=op.call("rms_norm",x=x,weight=w[p+"post_attention_layernorm.weight"],eps=c["rms_norm_eps"])
            gate,up=[op.call(name+"_proj",x=x,weight=w[p+"mlp."+name+"_proj.weight"]) for name in ("gate","up")]
            x=op.call("silu_mul",gate=gate,up=up)
            x=op.call("down_proj",x=x,weight=w[p+"mlp.down_proj.weight"])
            x=op.call("residual_add",x=x,residual=residual)
        op.layer=None
        x=op.call("final_norm",x=x,weight=w["model.norm.weight"],eps=c["rms_norm_eps"])
        logits=op.call("lm_head",x=x if all_logits else x[:,-1:],weight=w["model.embed_tokens.weight"])
        if not torch.isfinite(logits.float()).all(): raise FloatingPointError("nonfinite model logits")
        self.length=end
        return logits

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=16, eos_ids=(151645,151643)):
        if max_new_tokens<1: raise ValueError("max_new_tokens must be positive")
        if ids.shape[1]+max_new_tokens-1>self.capacity: raise ValueError("insufficient KV capacity for generation")
        self.reset();generated=[]
        for step in range(max_new_tokens):
            self.ops.step=step
            logits=self.forward(ids if step==0 else token[:,None])
            token=self.ops.call("greedy_argmax",logits=logits[:,-1])
            generated.append(int(token.item()))
            if generated[-1] in eos_ids: break
        return generated


def load_weights(directory, device):
    from safetensors.torch import load_file
    directory=Path(directory)
    cfg=json.loads((directory/"config.json").read_text())
    for key,value in CONFIG.items():
        if key in ("transformers_version",): continue
        if cfg.get(key)!=value: raise ValueError(f"Checkpoint config mismatch: {key}")
    index=directory/"model.safetensors.index.json"
    files=sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    weights={}
    for filename in files:
        if Path(filename).name != filename: raise ValueError("invalid shard filename")
        shard=load_file(str(directory/filename),device=str(device))
        if weights.keys() & shard.keys(): raise ValueError("duplicate checkpoint tensors")
        weights.update(shard)
    return weights
