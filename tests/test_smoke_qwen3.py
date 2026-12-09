"""Smoke graph mathematics, state, standalone code, and optional HF oracle."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from smoke_test.qwen3_0_6b.model import CONFIG, Model, Operators, Trace
SMOKE=ROOT/"smoke_test/qwen3_0_6b"


def tiny():
    cfg=dict(CONFIG,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
             num_attention_heads=4,num_key_value_heads=2,head_dim=16,vocab_size=97,max_position_embeddings=128)
    torch.manual_seed(61)
    weights={"model.embed_tokens.weight":torch.randn(97,32).bfloat16()*.1,"model.norm.weight":torch.ones(32).bfloat16()}
    for layer in range(2):
        p=f"model.layers.{layer}."
        for name,n,k in (("self_attn.q_proj",64,32),("self_attn.k_proj",32,32),("self_attn.v_proj",32,32),
                         ("self_attn.o_proj",32,64),("mlp.gate_proj",64,32),("mlp.up_proj",64,32),("mlp.down_proj",32,64)):
            weights[p+name+".weight"]=(torch.randn(n,k)*.1).bfloat16()
        for name,n in (("input_layernorm",32),("post_attention_layernorm",32),("self_attn.q_norm",16),("self_attn.k_norm",16)):
            weights[p+name+".weight"]=(torch.randn(n)*.1+1).bfloat16()
    return cfg,weights


class SmokeQwen3(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_config_real_head_width_and_tied_weights(self):
        self.assertEqual(CONFIG["num_attention_heads"]*CONFIG["head_dim"],2048)
        self.assertEqual(CONFIG["hidden_size"],1024)
        self.assertTrue(CONFIG["tie_word_embeddings"])
        lock=json.loads((SMOKE/"MODEL_LOCK.json").read_text())
        self.assertEqual(hashlib.sha256((SMOKE/"config.json").read_bytes()).hexdigest(),lock["config_sha256"])

    def test_vendored_functions_preserve_exact_source(self):
        sources=json.loads((SMOKE/"upstream/SOURCES.json").read_text())
        for path in (SMOKE/"ops").glob("*/ref.py"):
            source=path.read_text()
            for n in ast.parse(source).body:
                if isinstance(n,ast.FunctionDef) and n.name in sources:
                    code="\n".join(source.splitlines()[n.lineno-1:n.end_lineno])+"\n"
                    self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),sources[n.name]["executable_sha256"])

    def test_each_operator_standalone_both_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(job):
                path,phase=job;folder=Path(tmp)/(path.parent.name+phase);folder.mkdir()
                script=folder/"ref.py";script.write_bytes(path.read_bytes())
                r=subprocess.run([sys.executable,"-I",str(script),"--small","--phase",phase],cwd=folder,capture_output=True,text=True,timeout=60)
                return path.parent.name,phase,r
            jobs=[(p,phase) for p in (SMOKE/"ops").glob("*/ref.py") for phase in ("prefill","decode")]
            self.assertEqual(len(jobs),48)
            with ThreadPoolExecutor(max_workers=4) as pool:
                for name,phase,r in pool.map(run,jobs):
                    self.assertEqual(r.returncode,0,(name,phase,r.stdout,r.stderr))

    def test_absolute_causal_mask_and_gqa_order(self):
        ops=Operators();s=torch.zeros(1,4,2,5,dtype=torch.bfloat16)
        p=ops.call("scale_mask_softmax",scores=s,positions=torch.tensor([3,4]),head_dim=16)
        self.assertEqual(p[0,0,0,-1],0)
        torch.testing.assert_close(p[0,0,0,:4],torch.full((4,),.25,dtype=torch.bfloat16))
        self.assertTrue((p[0,0,1]>0).all())
        x=torch.tensor([[[[1.]],[[2.]]]],dtype=torch.bfloat16)
        self.assertEqual(ops.call("gqa_expand",x=x,repeats=2).flatten().tolist(),[1,1,2,2])

    def test_prefill_decode_and_chunked_match_full_causal(self):
        c,w=tiny();ids=torch.tensor([[4,9,6,3,2]])
        full=Model(w,c,capacity=16).forward(ids,all_logits=True)
        m=Model(w,c,capacity=16)
        first=m.forward(ids[:,:3],all_logits=True)
        tail=torch.cat([m.forward(ids[:,i:i+1]) for i in (3,4)],dim=1)
        torch.testing.assert_close(torch.cat((first,tail),dim=1),full,atol=.015625,rtol=.02)
        self.assertEqual(m.length,5)
        m.reset();a=m.forward(ids[:,:2],all_logits=True);b=m.forward(ids[:,2:],all_logits=True)
        torch.testing.assert_close(torch.cat((a,b),dim=1),full,atol=.015625,rtol=.02)
        for k,v in m.cache:
            self.assertTrue((k[:,:,5:]==0).all());self.assertTrue((v[:,:,5:]==0).all())
        with self.assertRaises(ValueError): m.forward(torch.ones(1,12,dtype=torch.int64))
        self.assertEqual(m.length,5)

    def test_kv_updates_greedy_eos_and_reset(self):
        c,w=tiny();m=Model(w,c,capacity=16);ids=torch.tensor([[1,2,3]])
        token=int(m.forward(ids).argmax(-1).item())
        result=m.generate(ids,5,eos_ids=[token]);self.assertEqual(result,[token]);self.assertEqual(m.length,3)
        a=m.generate(ids,3,eos_ids=[]);b=m.generate(ids,3,eos_ids=[])
        self.assertEqual(a,b);self.assertEqual(m.length,5)
        self.assertEqual(Operators().call("greedy_argmax",logits=torch.ones(1,5,dtype=torch.bfloat16)).item(),0)

    def test_trace_snapshots_cache_before_mutation(self):
        c,w=tiny()
        with tempfile.TemporaryDirectory() as tmp:
            trace=Trace(tmp,layers=[0],steps=2);m=Model(w,c,capacity=8,ops=Operators(trace=trace))
            m.generate(torch.tensor([[1,2]]),2,eos_ids=[]);trace.finish({"test":True})
            rows=json.loads((Path(tmp)/"index.json").read_text())["operators"]
            caches=[r for r in rows if r["operator"]=="kv_append"]
            self.assertEqual(len(caches),2)
            before=torch.load(Path(tmp)/caches[0]["file"],weights_only=True)
            self.assertTrue((before["inputs"]["k_cache"]==0).all())
            self.assertTrue((before["outputs"][0]!=0).any())
            self.assertEqual(before["outputs"][0].shape[2],2)
            for row in rows:
                b=torch.load(Path(tmp)/row["file"],weights_only=True)
                inp={k:torch.load(Path(tmp)/v["tensor_file"],weights_only=True) if isinstance(v,dict) else v for k,v in b["inputs"].items()}
                actual=Operators().call(row["operator"],**inp)
                torch.testing.assert_close(actual,b["outputs"],atol=0,rtol=0)

    def test_backend_failure_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.py";p.write_text('def execute(op_name, **inputs):\n    return inputs["x"] * 0\n')
            with self.assertRaises(AssertionError):
                Operators(p).call("residual_add",x=torch.ones(1,dtype=torch.bfloat16),residual=torch.ones(1,dtype=torch.bfloat16))

    def test_reference_backend_runs_entire_prefill_decode(self):
        c,w=tiny();ids=torch.tensor([[1,2,3]])
        expected=Model(w,c,capacity=16).generate(ids,3,eos_ids=[])
        ops=Operators(SMOKE/"backend_example.py")
        actual=Model(w,c,capacity=16,ops=ops).generate(ids,3,eos_ids=[])
        self.assertEqual(actual,expected)

    @unittest.skipUnless(importlib.util.find_spec("transformers"),"optional Transformers oracle unavailable")
    def test_tiny_model_matches_transformers_eager(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        c,w=tiny();cfg=Qwen3Config(**c);cfg._attn_implementation="eager"
        hf=Qwen3ForCausalLM(cfg).bfloat16().eval()
        hf.load_state_dict(dict(w,**{"lm_head.weight":w["model.embed_tokens.weight"]}),strict=True)
        ids=torch.tensor([[1,4,5,3]])
        with torch.inference_mode(): expected=hf(ids,use_cache=False).logits
        actual=Model(w,c,capacity=16).forward(ids,all_logits=True)
        torch.testing.assert_close(actual.float(),expected.float(),atol=.015625,rtol=.02)
        self.assertTrue(torch.equal(actual.argmax(-1),expected.argmax(-1)))


if __name__=="__main__": unittest.main(verbosity=2)
