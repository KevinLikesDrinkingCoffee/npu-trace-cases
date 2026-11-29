#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'paged-kv-cache-append-gather-bf16',
 'seed': 2032,
 'operator': 'cache_io',
 'model_family': 'generic',
 'stage': 'primitive',
 'precision': ['bf16', 'fp32'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'batch': 32, 'kv_heads': 2, 'head_dim': 256, 'page': 16},
            'small': {'batch': 4, 'kv_heads': 2, 'head_dim': 32, 'page': 16}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'ref_paged_attn': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_triton_unified_attention.py#L549-L605'},
            'model_config': None,
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Local append/gather fixture using the extracted paged-attention token-major '
                          'layout, with exact K AND V round-trip checks; physical pages are preallocated, no '
                          'allocator/free-list simulation.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'}}

if __name__ == '__main__':
    main(CASE)
