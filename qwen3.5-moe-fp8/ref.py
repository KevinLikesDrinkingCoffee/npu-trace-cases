#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'qwen3.5-moe-fp8',
 'seed': 2014,
 'operator': 'moe',
 'model_family': 'qwen3.5',
 'stage': 'prefill+decode',
 'precision': ['fp8-e4m3', 'fp8-e4m3', 'bf16', 'fp32'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'tokens': 128, 'hidden': 2048, 'intermediate': 512, 'experts': 256, 'topk': 8},
            'small': {'tokens': 9, 'hidden': 256, 'intermediate': 128, 'experts': 8, 'topk': 8}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'torch_topk': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_fused_topk.py#L19-L45',
                                    '_torch_topk_softplus_sqrt': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_topk_softplus_sqrt.py#L25-L85',
                                    'silu_clamp': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/activation.py#L239-L243',
                                    'native_w8a8_block_matmul': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L92-L140'},
            'model_config': {'model': 'Qwen/Qwen3.5-35B-A3B',
                             'revision': '2508b2437e382c605eb0fc52b83f5545960f6b4a',
                             'url': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json',
                             'sha256': '5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'vLLM routing and clamped activation; local expert gather/scatter fixture; three '
                          'GEMMs, second activation requantization, explicit shared expert; excludes decoder '
                          'residual.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'quantization': {'activation': 'fp8-e4m3',
                  'weight': 'fp8-e4m3',
                  'activation_group': 128,
                  'weight_group': 128,
                  'weight_block': 128,
                  'scale_mode': 'float32'},
 'shared_quantization': {'activation': 'fp8-e4m3',
                         'weight': 'fp8-e4m3',
                         'activation_group': 128,
                         'weight_group': 128,
                         'weight_block': 128,
                         'scale_mode': 'float32'}}

if __name__ == '__main__':
    main(CASE)
