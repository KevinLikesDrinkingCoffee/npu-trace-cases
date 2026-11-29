#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'qwen3.5-gated-attn-decode-paged-fp8-kv-bf16',
 'seed': 2030,
 'operator': 'paged_attention',
 'model_family': 'qwen3.5',
 'stage': 'decode-paged-fp8-kv',
 'precision': ['bf16', 'fp32', 'fp8-e4m3'],
 'variant': 'npu_design_variant',
 'priority': 'core',
 'shapes': {'default': {'batch': 32,
                        'query': 1,
                        'kv': 65536,
                        'q_heads': 16,
                        'kv_heads': 2,
                        'head_dim': 256,
                        'page': 16,
                        'block': 128},
            'small': {'batch': 2,
                      'query': 1,
                      'kv': 69,
                      'q_heads': 4,
                      'kv_heads': 2,
                      'head_dim': 32,
                      'page': 16,
                      'block': 7}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'ref_paged_attn': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_triton_unified_attention.py#L549-L605'},
            'model_config': {'model': 'Qwen/Qwen3.5-35B-A3B',
                             'revision': '2508b2437e382c605eb0fc52b83f5545960f6b4a',
                             'url': 'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json',
                             'sha256': '5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Q/K are post-norm/post-RoPE inputs. Random physical page order; local corrected '
                          'online softmax checked against extracted eager reference; inclusive causal '
                          'diagonal; optional sigmoid output gate.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'output_gate': True,
 'kv_quantization': 'fp8-e4m3'}

if __name__ == '__main__':
    main(CASE)
