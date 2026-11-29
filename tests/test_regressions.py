"""Numerical/format regressions, independent oracles, and negative golden tests."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _support import vendor as V
from _support.lowp import quantize, pack_e2m1, scaled_mm, quantize_block_weight
from _support.operators import online_attention, execute
from _support.runtime import discover, run_case, save_bundle, compare_bundle, compare_outputs


class NumericalRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cases = {c['name']: c for c in discover()}

    def setUp(self):
        torch.manual_seed(123)

    def test_vendor_excerpts_are_verifiable(self):
        info = json.loads((ROOT / 'upstream/SOURCES.json').read_text())
        src = (ROOT / '_support/vendor.py').read_text()
        functions = {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
        for name, record in info['functions'].items():
            original = (ROOT / 'upstream/excerpts' / (name + '.py.txt')).read_text()
            self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), record['original_excerpt_sha256'])
            fn = functions[name]
            actual = '\n'.join(src.splitlines()[fn.lineno - 1:fn.end_lineno]) + '\n'
            self.assertEqual(hashlib.sha256(actual.encode()).hexdigest(), record['executable_excerpt_sha256'])
        self.assertEqual(len(info['functions']), 31)

    def test_model_config_hashes_and_dimensions(self):
        locks = json.loads((ROOT / 'upstream/models/LOCK.json').read_text())
        for key, meta in locks.items():
            data = (ROOT / 'upstream/models' / (key + '.json')).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), meta['sha256'])
        q = json.loads((ROOT / 'upstream/models/qwen3.5-35b-a3b.json').read_text())['text_config']
        ds = json.loads((ROOT / 'upstream/models/deepseek-v4-flash.json').read_text())
        self.assertEqual(q['head_dim'] * (2*q['num_attention_heads'] + 2*q['num_key_value_heads']), 9216)
        self.assertEqual(ds['head_dim'], 512)
        self.assertEqual(ds['scoring_func'], 'sqrtsoftplus')
        self.assertEqual(ds['expert_dtype'], 'fp4')

    def test_active_catalog_precision_and_manifest(self):
        self.assertEqual(len(self.cases), 132)
        self.assertEqual(sorted(self.cases.values(), key=lambda x: x['name']), json.loads((ROOT / 'manifest.json').read_text()))
        for case in self.cases.values():
            self.assertFalse(any(p in ('fp16', 'float16', 'half') for p in case['precision']))
            self.assertNotIn('llama3', case['name'])
            self.assertNotIn('qwen2', case['name'])
            self.assertTrue(case['source']['reference_functions'])
            self.assertFalse(case['source']['trace_verified'])

    def test_all_fp4_codes_roundtrip_including_signed_zero(self):
        packed = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
        decoded = V.break_fp4_bytes(packed, torch.float32)
        self.assertTrue(torch.equal(pack_e2m1(decoded), packed))
        self.assertTrue(torch.signbit(V.break_fp4_bytes(torch.tensor([[8]], dtype=torch.uint8), torch.float32)[0, 0]))

    def test_fp4_round_to_nearest_even_ties_and_neighbors(self):
        ties = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
        expected = torch.tensor([0., 1., 1., 2., 2., 4., 4.])
        torch.testing.assert_close(V.cast_to_fp4(ties.clone()), expected, rtol=0, atol=0)
        torch.testing.assert_close(V.cast_to_fp4(-ties.clone()), -expected, rtol=0, atol=0)
        low = torch.nextafter(ties, torch.full_like(ties, -torch.inf))
        high = torch.nextafter(ties, torch.full_like(ties, torch.inf))
        torch.testing.assert_close(V.cast_to_fp4(low), torch.tensor([0., .5, 1., 1.5, 2., 3., 4.]), rtol=0, atol=0)
        torch.testing.assert_close(V.cast_to_fp4(high), torch.tensor([.5, 1., 1.5, 2., 3., 4., 6.]), rtol=0, atol=0)

    def test_nvfp4_known_bytes_and_scale(self):
        x = torch.tensor([[0., .5, 1., 1.5, 2., 3., 4., 6.] * 2])
        qt = quantize(x, 'nvfp4')
        self.assertEqual(qt.group, 16)
        self.assertEqual(qt.storage['global_multiplier'].item(), 448.)
        self.assertEqual(qt.storage['block_scale_e4m3'].float().item(), 448.)
        self.assertEqual(qt.storage['packed'].tolist(), [[16, 50, 84, 118] * 2])
        torch.testing.assert_close(qt.dequantize(), x, rtol=0, atol=0)

    def test_mxfp4_scale_policy_is_upstream_bit_rounding(self):
        x = torch.zeros(3, 32)
        x[0, 0], x[1, 0] = 6.99, 7.0
        qt = quantize(x, 'mxfp4')
        self.assertEqual(qt.storage['scale_ue8m0'].flatten().tolist(), [127, 128, 0])
        decoded = V._dequant_ref(qt.storage['packed'], qt.storage['scale_ue8m0']).float()
        torch.testing.assert_close(decoded, qt.dequantize(), rtol=0, atol=0)

    def test_quant_zero_rows_and_nondivisible_tail(self):
        for fmt in ('nvfp4', 'mxfp4', 'fp8-e4m3', 'fp8-e5m2', 'mxfp8', 'int8'):
            with self.subTest(fmt=fmt):
                x = torch.randn(3, 131)
                x[0] = 0
                qt = quantize(x, fmt)
                self.assertEqual(qt.dequantize().shape, x.shape)
                self.assertTrue(torch.isfinite(qt.dequantize()).all())
                self.assertTrue(torch.equal(qt.dequantize()[0], torch.zeros(131)))
                self.assertTrue((qt.values.float()[:, 131:] == 0).all())

    def test_nonfinite_quant_inputs_rejected(self):
        for val in (float('inf'), float('-inf'), float('nan')):
            for fmt in ('nvfp4', 'mxfp4', 'fp8-e4m3', 'fp8-e5m2', 'int8'):
                with self.assertRaises(ValueError):
                    quantize(torch.tensor([[val]]), fmt)

    def test_scaled_mm_against_float64_decoded_storage(self):
        x, w = torch.randn(7, 131), torch.randn(37, 131)
        for act, weight, ga, gw in [('nvfp4','nvfp4',16,16), ('mxfp4','mxfp4',32,32),
                                    ('fp8-e4m3','mxfp4',128,32), ('fp8-e5m2','fp8-e5m2',32,32),
                                    ('int8','int8',32,32)]:
            actual, _ = scaled_mm(x, w, act, weight, activation_group=ga, weight_group=gw)
            aq, wq = quantize(x, act, ga), quantize(w, weight, gw)
            expected = aq.dequantize().double() @ wq.dequantize().double().T
            torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)

    def test_fp8_2d_weight_blocks_and_tails(self):
        x, w = torch.randn(7, 131), torch.randn(137, 131)
        out, _ = scaled_mm(x, w, 'fp8-e4m3', 'fp8-e4m3', activation_group=128, weight_group=128,
                           weight_block=128, scale_mode='ue8m0')
        aq = quantize(x, 'fp8-e4m3', 128, 'ue8m0')
        wq, ws, _ = quantize_block_weight(w, 128, 'ue8m0')
        wd = wq.double() * ws.double().repeat_interleave(128, 0).repeat_interleave(128, 1)[:137, :131]
        expected = aq.dequantize().double() @ wd.T
        torch.testing.assert_close(out.double(), expected, atol=1e-5, rtol=1e-5)

    def test_online_softmax_decreasing_maxima_regression(self):
        q = torch.ones(1, 3, 1)
        k = torch.tensor([3., 2., 1.]).reshape(1, 3, 1)
        v = torch.tensor([0., 0., 1.]).reshape(1, 3, 1)
        expected_last = torch.softmax(torch.tensor([3., 2., 1.]), 0)[2]
        for block in (1, 2, 3):
            out = online_attention(q, k, v, torch.arange(3), block)
            torch.testing.assert_close(out[0, -1, 0], expected_last)

    def test_online_softmax_all_masked_and_self_diagonal(self):
        q, k, v = torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.randn(2, 4, 8)
        out = online_attention(q, k, v, torch.tensor([-1, 0, 2, 3]), 1)
        self.assertTrue(torch.equal(out[:, 0], torch.zeros_like(out[:, 0])))
        torch.testing.assert_close(out[:, 1], v[:, 0])
        one = online_attention(q[:, :1], k[:, :1], v[:, :1], torch.tensor([0]), 1)
        torch.testing.assert_close(one, v[:, :1])

    def test_paged_reference_layout_matches_logical_order(self):
        kc = torch.zeros(3, 2, 2, 1)
        vc = torch.arange(12).reshape(3, 2, 2, 1).float()
        table = torch.tensor([[2, 0, 1]])
        q = torch.zeros(1, 2, 1)
        out = V.ref_paged_attn(q, kc, vc, [1], [5], table, 1.)
        logical = torch.stack([vc[2, 0], vc[2, 1], vc[0, 0], vc[0, 1], vc[1, 0]])
        torch.testing.assert_close(out[0], logical.mean(0))

    def test_router_normalization_and_bias_only_affects_selection(self):
        logits = torch.tensor([[-3., -1., 1., 3.]])
        bias = torch.tensor([100., 100., 0., 0.])
        weights, ids = V._torch_topk_softplus_sqrt(logits, 2, True, 1.5, bias)
        scores = torch.nn.functional.softplus(logits).sqrt().gather(1, ids.long())
        torch.testing.assert_close(weights, 1.5 * scores / scores.sum(-1, keepdim=True))
        torch.testing.assert_close(weights.sum(-1), torch.tensor([1.5]))
        sw, _ = V.torch_topk(logits, 2, True)
        torch.testing.assert_close(sw.sum(-1), torch.ones(1))
        _, ties = V._torch_topk_softplus_sqrt(torch.zeros(1, 8), 3, True, 1.5)
        self.assertEqual(ties.tolist(), [[0, 1, 2]])

    def test_hash_router_uses_provided_table(self):
        table = torch.tensor([[3, 1], [0, 2]])
        weights, ids = V._torch_topk_softplus_sqrt(torch.randn(3, 4), 2, True, 1.5,
                    input_ids=torch.tensor([1, 0, 1]), hash_indices_table=table)
        self.assertTrue(torch.equal(ids.long(), table[[1, 0, 1]]))
        torch.testing.assert_close(weights.sum(-1), torch.full((3,), 1.5))

    def test_gdn_prefill_matches_chunked_state_continuation(self):
        q, k, v = torch.randn(1, 7, 2, 8), torch.randn(1, 7, 2, 8), torch.randn(1, 7, 4, 6)
        a, b = torch.randn(7, 4), torch.randn(7, 4)
        alog, bias = torch.randn(4), torch.randn(4)
        state = torch.randn(1, 4, 6, 8)
        all_y, all_state = V.ref_gated_delta_rule(q,k,v,a,b,alog,bias,state,torch.tensor([0,7]),True)
        y1, s1 = V.ref_gated_delta_rule(q[:,:3],k[:,:3],v[:,:3],a[:3],b[:3],alog,bias,state,torch.tensor([0,3]),True)
        y2, s2 = V.ref_gated_delta_rule(q[:,3:],k[:,3:],v[:,3:],a[3:],b[3:],alog,bias,s1,torch.tensor([0,4]),True)
        torch.testing.assert_close(torch.cat([y1,y2],1), all_y, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(s2, all_state, atol=1e-6, rtol=1e-6)

    def test_gdn_single_step_explicit_delta_formula(self):
        q = torch.tensor([[[[1., 2.]]]])
        k = torch.tensor([[[[.5, -.25]]]])
        v = torch.tensor([[[[3., 4.]]]])
        initial = torch.tensor([[[[1.,2.],[3.,4.]]]])
        a=b=torch.zeros(1,1)
        out, final = V.ref_gated_delta_rule(q,k,v,a,b,torch.zeros(1),torch.zeros(1),initial,torch.tensor([0,1]))
        decayed=initial*.5
        delta=(v[0,0,0] - decayed[0,0] @ k[0,0,0])*.5
        expected=decayed[0,0] + delta[:,None]*k[0,0,0]
        torch.testing.assert_close(final[0,0], expected)
        torch.testing.assert_close(out[0,0,0], expected @ (q[0,0,0] / 2**.5))

    def test_causal_conv_state_continuation(self):
        x, w, state = torch.randn(2, 3, 11), torch.randn(3, 4), torch.randn(2, 3, 3)
        full, fs = V.causal_conv1d_ref(x, w, initial_states=state, return_final_states=True)
        first, mid = V.causal_conv1d_ref(x[...,:5], w, initial_states=state, return_final_states=True)
        second, end = V.causal_conv1d_ref(x[...,5:], w, initial_states=mid, return_final_states=True)
        torch.testing.assert_close(torch.cat([first,second],-1), full)
        torch.testing.assert_close(end, fs, rtol=0, atol=0)

    def test_sparse_attention_sink_and_empty_rows(self):
        q, kv = torch.zeros(2, 3, 4), torch.ones(2, 1, 4)
        idx = torch.tensor([[[0,1]],[[-1,-1]]])
        out, *_ = V.reference_mla_sparse_prefill(q, kv, idx, .5, 4, attn_sink=torch.full((3,), math_log_two()))
        torch.testing.assert_close(out[0], torch.full((3,4), .5))
        torch.testing.assert_close(out[1], torch.zeros(3,4), rtol=0, atol=0)

    def test_mhc_sinkhorn_and_post_transpose(self):
        mix = V.sinkhorn_normalize_ref(torch.randn(3,4,4)*.1,20,1e-6)
        torch.testing.assert_close(mix.sum(-1), torch.ones(3,4), rtol=0, atol=3e-6)
        torch.testing.assert_close(mix.sum(-2), torch.ones(3,4), rtol=0, atol=3e-6)
        x, r, p = torch.randn(3,7).bfloat16(), torch.randn(3,4,7).bfloat16(), torch.rand(3,4,1)
        expected=torch.stack([torch.stack([sum(mix[t,j,i]*r[t,j].float() for j in range(4)) + p[t,i]*x[t].float() for i in range(4)]) for t in range(3)]).bfloat16()
        torch.testing.assert_close(V.mhc_post_ref(x,r,p,mix), expected)

    def test_mrope_rotates_64_dims_and_preserves_tail(self):
        case=self.cases['qwen3.5-mrope-interleaved-bf16']
        inputs,out,_=execute(case,case['shapes']['small'])
        torch.testing.assert_close(out['query_rotated'][...,64:],inputs['query'][...,64:],rtol=0,atol=0)
        torch.testing.assert_close(out['key_rotated'][...,64:],inputs['key'][...,64:],rtol=0,atol=0)
        self.assertTrue(torch.equal(inputs['positions_thw'][:,:8],torch.arange(8).repeat(3,1)))

    def test_compressor_bytes_and_skipped_slots(self):
        case=self.cases['deepseek-v4-compressor-c4-fp8-ue8m0']
        inputs,out,_=execute(case,case['shapes']['small'])
        state=inputs['state_cache']; gather=inputs['gather_slots'][0]; valid=gather>=0
        cols=torch.where(torch.arange(8)>=4,512,0)[:,None]+torch.arange(512)
        rows=state[0,gather.clamp_min(0)]
        vals=rows.gather(1,cols)
        scores=rows.gather(1,cols+1024).masked_fill(~valid[:,None],-torch.inf)
        pooled=(vals*scores.softmax(0)).sum(0)
        norm=pooled*torch.rsqrt(pooled.square().mean()+1e-6)*inputs['rms_weight']
        qt=quantize(norm.bfloat16().float()[:448].reshape(1,448),'fp8-e4m3',64,'ue8m0')
        self.assertTrue(torch.equal(out['packed_kv_cache'][0,:448],qt.values.view(torch.uint8).flatten()))
        self.assertTrue(torch.equal(out['packed_kv_cache'][0,3*576:3*576+7],qt.storage['scale_ue8m0'].flatten()))
        blank=V._make_cache(1,3)
        V._run_compress_eager(state,inputs['gather_slots'],inputs['positions'],torch.full((3,),-1),
            inputs['rms_weight'],1e-6,inputs['cos_sin_cache'],blank,3,4)
        self.assertTrue((blank==0).all())

    def test_golden_corruption_missing_key_and_dtype_are_failures(self):
        case=self.cases['quant-nvfp4-roundtrip-boundaries']
        bundle=run_case(case)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'golden.pt';save_bundle(bundle,path)
            self.assertEqual(compare_bundle(bundle,path,case),0.)
            bad=copy.deepcopy(bundle);bad['outputs']['dequantized'] += 10;save_bundle(bad,path)
            with self.assertRaises(AssertionError):compare_bundle(bundle,path,case)
            bad=copy.deepcopy(bundle);del bad['outputs']['packed'];save_bundle(bad,path)
            with self.assertRaises(AssertionError):compare_bundle(bundle,path,case)
            bad=copy.deepcopy(bundle);bad['outputs']['packed']=bad['outputs']['packed'].long();save_bundle(bad,path)
            with self.assertRaises(AssertionError):compare_bundle(bundle,path,case)

    def test_fp8_golden_compares_storage_bytes(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            actual={'q':torch.tensor([-0.]).to(dtype)}
            expected={'q':torch.tensor([0.]).to(dtype)}
            with self.assertRaises(AssertionError):
                compare_outputs(actual,expected,{'atol':1e-5,'rtol':1e-5})

    def test_qwen_moe_matches_tokenwise_three_gemm_formula(self):
        case=self.cases['qwen3.5-moe-bf16']
        shape=dict(tokens=3,hidden=8,intermediate=4,experts=3,topk=2)
        inputs,outputs,_=execute(case,shape)
        probabilities=inputs['logits'].softmax(-1)
        vals,ids=probabilities.topk(2,-1)
        vals=vals/vals.sum(-1,keepdim=True)
        expected=[]
        def dense_ffn(x,gu,down):
            gate,up=(x.float()@gu.float().T).bfloat16().float().chunk(2,-1)
            act=(torch.nn.functional.silu(gate)*up).bfloat16().float()
            return (act@down.float().T).bfloat16().float()
        for t in range(3):
            x=inputs['x'][t]
            routed=sum(vals[t,j]*dense_ffn(x,inputs['expert_gate_up'][ids[t,j]],inputs['expert_down'][ids[t,j]]) for j in range(2))
            shared=dense_ffn(x,inputs['shared_gate_up'],inputs['shared_down'])
            shared*=torch.sigmoid(x.float()@inputs['shared_expert_gate'].T)
            expected.append((routed+shared).bfloat16())
        torch.testing.assert_close(outputs['y'],torch.stack(expected),rtol=0,atol=0)

    def test_missing_golden_and_empty_filter_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=subprocess.run([sys.executable,str(ROOT/'verify_all.py'),'--filter','quant-nvfp4','--compare-dir',tmp],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('required golden missing',result.stdout)
        result=subprocess.run([sys.executable,str(ROOT/'verify_all.py'),'--filter','does-not-exist'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)

    def test_full_shape_memory_guard_precedes_allocation(self):
        with self.assertRaises(MemoryError):
            run_case(self.cases['deepseek-v4-moe-mxfp4-fp8'],'default',max_memory_gib=.01)


def math_log_two():
    import math
    return math.log(2.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
