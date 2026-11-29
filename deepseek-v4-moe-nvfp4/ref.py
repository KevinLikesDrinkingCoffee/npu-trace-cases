#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'deepseek-v4-moe-nvfp4',
 'seed': 2018,
 'operator': 'moe',
 'model_family': 'deepseek-v4',
 'stage': 'prefill+decode',
 'precision': ['nvfp4', 'nvfp4', 'bf16', 'fp32'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'tokens': 128, 'hidden': 4096, 'intermediate': 2048, 'experts': 256, 'topk': 6},
            'small': {'tokens': 9, 'hidden': 256, 'intermediate': 128, 'experts': 8, 'topk': 6}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'torch_topk': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_fused_topk.py#L19-L45',
                                    '_torch_topk_softplus_sqrt': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/moe/test_topk_softplus_sqrt.py#L25-L85',
                                    'silu_clamp': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/activation.py#L239-L243',
                                    'native_w8a8_block_matmul': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L92-L140',
                                    'ref_nvfp4_quant': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L791-L805',
                                    'cast_to_fp4': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L777-L788',
                                    'break_fp4_bytes': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quantization/nvfp4_utils.py#L70-L91'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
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
 'quantization': {'activation': 'nvfp4',
                  'weight': 'nvfp4',
                  'activation_group': 16,
                  'weight_group': 16,
                  'weight_block': 0,
                  'scale_mode': 'float32'},
 'shared_quantization': {'activation': 'fp8-e4m3',
                         'weight': 'fp8-e4m3',
                         'activation_group': 128,
                         'weight_group': 128,
                         'weight_block': 128,
                         'scale_mode': 'ue8m0'}}

if __name__ == '__main__':
    main(CASE)
