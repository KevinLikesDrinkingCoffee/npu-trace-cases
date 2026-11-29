#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'deepseek-v4-indexer-fp8-topk',
 'seed': 2035,
 'operator': 'indexer',
 'model_family': 'deepseek-v4',
 'stage': 'primitive',
 'precision': ['fp8-e4m3', 'fp32', 'int64'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'batch': 32, 'heads': 64, 'head_dim': 128, 'kv': 16384, 'topk': 512},
            'small': {'batch': 3, 'heads': 4, 'head_dim': 128, 'kv': 37, 'topk': 8}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'_reference_paged_mqa_logits': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L1108-L1125'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted FP8 paged-MQA score reference; query scale folded into head '
                          'weight; mask invalid tail before top-k.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'}}

if __name__ == '__main__':
    main(CASE)
