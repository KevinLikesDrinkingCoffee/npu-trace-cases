#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'qwen3.5-gdn-prefill-fp8-input-state-fp32',
 'seed': 2024,
 'operator': 'gdn',
 'model_family': 'qwen3.5',
 'stage': 'prefill',
 'precision': ['bf16', 'fp32', 'fp8-e4m3'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'batch': 1,
                        'tokens': 2048,
                        'key_heads': 16,
                        'value_heads': 32,
                        'key_dim': 128,
                        'value_dim': 128},
            'small': {'batch': 2,
                      'tokens': 9,
                      'key_heads': 2,
                      'value_heads': 4,
                      'key_dim': 32,
                      'value_dim': 32}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'ref_gated_delta_rule': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mamba/cpu/test_cpu_gdn_ops.py#L125-L199',
                                    'ref_l2norm': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mamba/cpu/test_cpu_gdn_ops.py#L104-L110',
                                    'ref_gdn_gating': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mamba/cpu/test_cpu_gdn_ops.py#L113-L122'},
            'model_config': {'model': 'Qwen/Qwen3.5-35B-A3B',
                             'revision': '2508b2437e382c605eb0fc52b83f5545960f6b4a',
                             'url': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json',
                             'sha256': '5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted recurrent reference; BF16 Q/K/V, FP32 persistent state; kernel '
                          'tuning/chunk implementation excluded.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'input_quantization': 'fp8-e4m3'}

if __name__ == '__main__':
    main(CASE)
