#!/usr/bin/env python3
"""See CASE.source for pinned vLLM provenance and adaptation boundaries."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _support.runtime import main

CASE = {'schema_version': 2,
 'name': 'deepseek-v4-compressor-c128-fp8-ue8m0',
 'seed': 2037,
 'operator': 'compressor',
 'model_family': 'deepseek-v4',
 'stage': 'primitive',
 'precision': ['fp8-e4m3', 'ue8m0', 'bf16', 'fp32'],
 'variant': 'model_operator',
 'priority': 'core',
 'shapes': {'default': {'compress_ratio': 128, 'tokens': 32}, 'small': {'compress_ratio': 128, 'tokens': 3}},
 'shape_policy': 'default uses pinned model dimensions and representative serving batch/length; small '
                 'intentionally reduces dimensions, heads and expert count for CPU regression',
 'source': {'repository': 'https://github.com/vllm-project/vllm',
            'commit': '3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d',
            'reference_functions': {'_run_compress_eager': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L256-L336',
                                    '_run_save_partial_states_eager': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L205-L221',
                                    '_apply_gptj_rope': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_deepseek_v4_cpu_kernels.py#L71-L76',
                                    'make_cos_sin_cache': 'https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py#L50-L62'},
            'model_config': {'model': 'deepseek-ai/DeepSeek-V4-Flash',
                             'revision': '60d8d70770c6776ff598c94bb586a859a38244f1',
                             'url': 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/60d8d70770c6776ff598c94bb586a859a38244f1/config.json',
                             'sha256': 'b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818'},
            'trace_verified': False,
            'input_origin': 'deterministic synthetic fixtures',
            'adaptation': 'Call extracted compression/state-store functions; real head_dim=512 and NoPE/RoPE '
                          'byte layout. RoPE cache is supplied as an input using upstream test cache, not '
                          'full model YaRN preprocessing.'},
 'tolerance': {'atol': 1e-05,
               'rtol': 1e-05,
               'integer_and_packed': 'exact',
               'scope': 'reference regression; hardware-specific rounding tolerance must be agreed '
                        'separately'}}

if __name__ == '__main__':
    main(CASE)
