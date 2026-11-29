#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'deepseek-v4-mhc-post-bf16',
 'seed': 2039,
 'operator': 'mhc',
 'model_family': 'deepseek-v4',
 'stage': 'primitive',
 'precision': ['bf16', 'fp32'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'tokens': 2048, 'hidden': 4096}, 'small': {'tokens': 7, 'hidden': 128}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'mhc_pre_ref': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mhc/test_mhc_kernels.py#L931-L972',
                                    'mhc_post_ref': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mhc/test_mhc_kernels.py#L975-L983',
                                    'sinkhorn_normalize_ref': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/mhc/test_mhc_kernels.py#L922-L928'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted vLLM/TileLang pre/post reference; hc_mult=4 and 20 Sinkhorn '
                          'iterations.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'mhc_stage': 'post'}

if __name__ == '__main__':
    main(CASE)
