"""Model-derived shapes, precision provenance, and independent dense FFN checks."""
import json
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _support.runtime import discover, run_case, estimated_bytes
from _support.lowp import quantize
from tools.mine_dense_workloads import mine


def decode(storage, prefix, fmt, group, logical_shape, block=0):
    """Independent byte/scale decoder, using FP64 for the GEMM oracle."""
    s = {k.removeprefix(prefix): v for k, v in storage.items() if k.startswith(prefix)}
    if fmt in ("bf16", "fp32"):
        return s["values"].double()
    if "packed" in s:
        b = s["packed"].long()
        codes = torch.stack((b & 15, b >> 4), -1).flatten(-2)
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float64)
        values = table[codes & 7] * torch.where(codes < 8, 1., -1.)
    else:
        values = s["values"].double()
    if "global_multiplier" in s:
        scales = s["block_scale_e4m3"].double() / s["global_multiplier"].double()
    elif "scale_ue8m0" in s:
        scales = torch.pow(2., s["scale_ue8m0"].double() - 127.)
    else:
        scales = s["scales"].double()
    scales = scales.repeat_interleave(block or group, -1)
    if block:
        scales = scales.repeat_interleave(block, 0)
    n, k = logical_shape
    return values[:n, :k] * scales[:n, :k]


class DenseWorkloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cases = [c for c in discover() if "workload" in c]

    def test_mining_is_reproducible_from_archived_vllm(self):
        self.assertEqual(mine(), json.loads((ROOT / "upstream/workloads/dense_ffn.json").read_text()))

    def test_every_shape_and_model_source_matches_mined_workload(self):
        mined = json.loads((ROOT / "upstream/workloads/dense_ffn.json").read_text())
        self.assertEqual(len(self.cases), 82)
        self.assertEqual(sum(c["operator"] == "dense_ffn" for c in self.cases), 24)
        for case in self.cases:
            with self.subTest(case=case["name"]):
                w = case["workload"]
                model = mined["models"][w["model_key"]]
                self.assertEqual(case["source"]["model_config"], model["config"])
                self.assertEqual(w["tensor_parallel_size"], 1)
                self.assertIn(w["m"], mined["benchmark_m"])
                shape = case["shapes"]["default"]
                if case["operator"] == "dense_ffn":
                    self.assertEqual(shape, dict(tokens=w["m"], hidden=model["hidden"], intermediate=model["intermediate"]))
                else:
                    call = model["runs"][str(w["m"])]["gemms"][0 if w["role"] == "gate-up" else 1]
                    self.assertEqual(shape, {k: call[k] for k in ("m", "n", "k")})

    def test_precision_variants_and_real_fp8_checkpoint_exclusions(self):
        cfg = json.loads((ROOT / "upstream/models/qwen3.5-27b-fp8.json").read_text())
        q = cfg["quantization_config"]
        self.assertEqual(q["quant_method"], "fp8")
        self.assertEqual(q["activation_scheme"], "dynamic")
        self.assertEqual(q["weight_block_size"], [128, 128])
        self.assertFalse(any(".mlp." in n and ".visual." not in n for n in q["modules_to_not_convert"]))
        for c in self.cases:
            spec = c["quantization"]
            if c["variant"] == "deployment_precision":
                self.assertEqual(c["workload"]["model_key"], "qwen3.5-27b")
                self.assertEqual(spec["activation"], "fp8-e4m3")
                self.assertEqual(spec["weight_block"], 128)
                self.assertEqual(c["precision_model_config"]["model"], "Qwen/Qwen3.5-27B-FP8")
            elif spec["activation"] != "bf16":
                self.assertEqual(c["variant"], "npu_design_variant")
        self.assertEqual({c["quantization"]["activation"] for c in self.cases},
                         {"bf16", "fp32", "fp8-e4m3", "fp8-e5m2", "mxfp4", "nvfp4", "mxfp8", "int8"})

    def test_dense_ffn_from_physical_bytes_and_second_activation_quantization(self):
        for case in self.cases:
            if case["operator"] != "dense_ffn" or case["workload"]["model_key"] != "qwen3.5-4b":
                continue
            with self.subTest(case=case["name"]):
                bundle = run_case(case)
                inp, out = bundle["inputs"], bundle["outputs"]
                spec = case["quantization"]
                af, wf = spec["activation"], spec["weight"]
                ag, wg = spec["activation_group"], spec["weight_group"]
                x = decode(inp, "gate_up.quant.activation.", af, ag, inp["x"].shape)
                w = decode(inp, "gate_up.quant.weight.", wf, wg, inp["gate_up_weight"].shape, spec["weight_block"])
                gu = (x @ w.T).bfloat16()
                torch.testing.assert_close(out["gate_up"], gu, atol=.015625, rtol=.01)
                # Check native BF16 SiLU rounding and gate/up order exactly.
                gate, up = out["gate_up"].chunk(2, -1)
                activated = F.silu(gate) * up
                torch.testing.assert_close(out["activated"], activated, atol=0, rtol=0)
                q2 = quantize(activated, af, ag, spec["scale_mode"])
                for key, val in q2.storage.items():
                    actual = inp["down.quant.activation." + key]
                    self.assertTrue(torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                                                val.contiguous().reshape(-1).view(torch.uint8)), key)
                a = decode(inp, "down.quant.activation.", af, ag, activated.shape)
                dw = decode(inp, "down.quant.weight.", wf, wg, inp["down_weight"].shape, spec["weight_block"])
                expected = (a @ dw.T).bfloat16()
                torch.testing.assert_close(out["y"], expected, atol=.0078125, rtol=.01)
                self.assertEqual(set(out), {"gate_up", "activated", "y"})

    def test_bf16_dense_ffn_matches_separate_gate_up_oracle(self):
        case = next(c for c in self.cases if c["name"] == "qwen3.5-4b-dense-prefill-m128-ffn-bf16")
        b = run_case(case)
        x, w, down = (b["inputs"][k].double() for k in ("x", "gate_up_weight", "down_weight"))
        gate_weight, up_weight = w.chunk(2, 0)
        gate = (x @ gate_weight.T).bfloat16()
        up = (x @ up_weight.T).bfloat16()
        expected = ((F.silu(gate) * up).double() @ down.T).bfloat16()
        torch.testing.assert_close(b["outputs"]["y"], expected, atol=.0078125, rtol=.01)

    def test_fp32_inputs_and_dense_full_memory_guard(self):
        case = next(c for c in self.cases if c["name"].endswith("gate-up-fp32"))
        bundle = run_case(case)
        self.assertEqual(bundle["inputs"]["x"].dtype, torch.float32)
        self.assertEqual(bundle["inputs"]["weight"].dtype, torch.float32)
        torch.testing.assert_close(bundle["outputs"]["y"].double(),
                                   bundle["inputs"]["x"].double() @ bundle["inputs"]["weight"].double().T,
                                   atol=2e-6, rtol=2e-5)
        case = next(c for c in self.cases if c["name"] == "qwen3.5-27b-dense-prefill-m128-ffn-bf16")
        self.assertGreater(estimated_bytes(case, case["shapes"]["default"]), 2 << 30)
        with self.assertRaises(MemoryError):
            run_case(case, "default", max_memory_gib=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
