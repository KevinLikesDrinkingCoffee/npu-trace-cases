#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'quant-fp8-e4m3-roundtrip-boundaries',
 'seed': 2046,
 'operator': 'quant_primitive',
 'model_family': 'generic',
 'stage': 'primitive',
 'precision': ['fp8-e4m3', 'fp32'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'rows': 128, 'cols': 4096}, 'small': {'rows': 7, 'cols': 131}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'cast_to_fp4': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L777-L788',
                                    'ref_nvfp4_quant': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py#L791-L805',
                                    'break_fp4_bytes': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quantization/nvfp4_utils.py#L70-L91',
                                    'native_per_token_group_quant_int8': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/quant_utils.py#L165-L195'},
            'model_config': None,
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Extracted E2M1/NVFP4/INT8 functions; MX scale bit-rounding translated from vLLM '
                          'Triton; E5M2 explicit design variant; zero-padding of physical K.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'format': 'fp8-e4m3',
 'group': 32}

if __name__ == '__main__':
    main(CASE)
