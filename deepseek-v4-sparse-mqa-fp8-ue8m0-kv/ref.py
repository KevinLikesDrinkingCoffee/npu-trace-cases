#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'deepseek-v4-sparse-mqa-fp8-ue8m0-kv',
 'seed': 2034,
 'operator': 'sparse_attention',
 'model_family': 'deepseek-v4',
 'stage': 'prefill+decode',
 'precision': ['bf16', 'fp32', 'fp8-e4m3', 'ue8m0'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'tokens': 32, 'heads': 64, 'head_dim': 512, 'kv': 16384, 'topk': 640},
            'small': {'tokens': 5, 'heads': 4, 'head_dim': 128, 'kv': 67, 'topk': 17}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'reference_mla_sparse_prefill': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L27-L78',
                                    '_merge_two_lse': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/attention/test_xpu_mla_sparse.py#L14-L23'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted sparse MQA reference with caller-supplied indices and attention '
                          'sink; compression and top-k selection are separate cases. No full-model '
                          'equivalence claim.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'},
 'kv_quantization': 'fp8-e4m3'}

if __name__ == '__main__':
    main(CASE)
