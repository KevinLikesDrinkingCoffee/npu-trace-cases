# Qwen3-0.6B BF16：NPU prefill / decode 吐字测试

此目录包含实际模型推理代码及所需的 **24 类算子 × prefill/decode 两种场景 = 48 个独立测试**。
每个 `ops/<name>/ref.py` 都含真实 Python 计算本体，可复制到空目录单独运行。
`model.py` 加载这些文件的 `run()` 连接完整 28 层计算图；修改某个算子文件会影响端到端执行。
端到端实现不调用 Transformers 的模型 `forward()` 或 `generate()`；Transformers 仅用于
tokenizer/chat template 和可选的独立模型对照。

## 模型与数值契约

- 官方模型：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。配置、revision 和哈希保存在 `config.json`、`MODEL_LOCK.json`。
- 28 层；H=1024，I=3072；Q heads=16，KV heads=8，D=128；词表 V=151936；embedding 与 LM head 共享权重。
- **Q 投影为 1024→2048，O 投影为 2048→1024**。不能使用 `hidden_size / num_attention_heads` 推断本模型的 head_dim。
- 权重、激活、KV cache、attention score/probability、logits 均为 **BF16**。RMSNorm 归约、RoPE 角度/trig、softmax 内部为 FP32；GEMM 使用 BF16 输入输出及后端 FP32 累加。没有 FP16 路径。token/position 使用 int64。
- Q/K 各有一组独立的 128 维 learned RMSNorm；epsilon=1e-6。普通 RMSNorm 使用直接 gamma，不是 Qwen3.5 的 `1+weight_delta`。
- RoPE：NeoX half rotation、全部 128 维、theta=1e6、绝对位置，不使用 mRoPE/YaRN。BF16 运算边界匹配 Transformers eager。
- attention 为 GQA：每个 KV head 对应相邻两个 Q head。prefill 使用包含自身的 causal mask；decode 访问全部已写入的 KV。KV 保存 post-RoPE K 和原始 V。
- greedy argmax 用于确定性吐字；并列值取较小 token ID。支持 EOS 停止；不包含 top-k/top-p/temperature 随机采样。

当前完整吐字入口固定 **B=1、TP=1、无 padding、连续 KV cache**；不是 paged/多请求 serving engine。
缓存容量预分配，越界明确失败。prompt 超过容量时请调大 `--capacity`，上限为配置的 40960；
本实现 materialize attention score，长序列开销不能代表优化 attention kernel 性能。
tokenizer、chat template、循环控制、EOS 判断和文本解码由 host 执行；布局操作在算子清单中单列。

## 运行

以下命令均在仓库根目录执行。CUDA 需要本机匹配的 CUDA PyTorch 环境；独立算子仅依赖 PyTorch。

```bash
python -m pip install -r smoke_test/qwen3_0_6b/requirements.txt

# 48 个独立场景；默认使用真实 H/I/head/词表尺寸
python smoke_test/qwen3_0_6b/verify_ops.py --device cuda
# 快速 CPU 验证，明确缩小模型维度
python smoke_test/qwen3_0_6b/verify_ops.py --small

# 单文件，可以拷到任意目录运行；可保存 inputs / outputs
python smoke_test/qwen3_0_6b/ops/kv_append/ref.py --phase decode --device cuda --save golden/kv-decode.pt

# 完整真实模型吐字；首次使用自动下载锁定版本的 BF16 safetensors 与 tokenizer
python smoke_test/qwen3_0_6b/run.py --device cuda \
  --prompt '请用一句话介绍你自己。' --max-new-tokens 32 --verify-hf \
  --report golden/qwen3-generation.json

# 已有官方 checkpoint 时完全使用本地文件
python smoke_test/qwen3_0_6b/run.py --model-dir /path/to/Qwen3-0.6B --device cuda
```

`--verify-hf` 以同一 tokenizer、prompt、greedy/EOS 策略执行 Transformers eager 模型，要求生成的
token 序列完全相同，否则非零退出。另报告 teacher-forced logits 的最大绝对差，用于定位数值差异。
权重、tokenizer 大文件和导出的 `.pt` 不提交到 Git；默认 checkpoint 从固定 revision 下载。
`--model-dir` 会校验模型配置、全部权重的 shape/dtype 和 tied weight，但本地自定义权重不冒充已核验的官方 revision。

## 逐算子导出与 NPU 接入

```bash
# 导出 prefill 和第一个 decode；默认选择第 0 层及全局 embedding/final norm/LM head/argmax
python smoke_test/qwen3_0_6b/run.py --device cuda --max-new-tokens 4 \
  --trace-dir golden/qwen3-trace --trace-layers 0 --trace-steps 2

# 在相同设备与软件环境逐算子回放，浮点也严格零容差
python smoke_test/qwen3_0_6b/verify_ops.py --device cuda --trace-dir golden/qwen3-trace

# 换成 NPU 适配器；每次调用与对应 reference 对拍，错误立即失败
python smoke_test/qwen3_0_6b/run.py --device cpu --backend /path/to/npu_backend.py
```

适配器接口为 `execute(op_name, **inputs)`，op_name 即下表目录名，参数同该文件 `run(**inputs)`。
`backend_example.py` 提供可运行的参考转发示例，用于验证接口连接；该示例本身不执行 NPU。
返回对应的 PyTorch tensor 或 tuple，shape/dtype 与 reference 相同，并放回输入所在设备。
`kv_append` 还必须原地更新传入的 K/V cache，完整缓存严格比较；只返回正确的 prefix 不算通过。
普通浮点对拍默认 atol=0.03125、rtol=0.02，可通过 CLI 调整；整数 token ID 必须完全一致。
这组容差是 BF16 初始 smoke 门槛，硬件最终累加/舍入契约需要另定。

`index.json` 记录 phase、step、layer、operator 与 bundle 文件；`op-*.pt` 保存调用前输入和调用后输出。
共享 `weight-*.pt` 只保存一次，原地 KV 更新的输入先快照，避免导出的输入被后续 decode 覆盖。
默认只导出两步一层以控制数据量；`--trace-layers all --trace-steps N` 可扩大范围。
使用空目录，已有 trace 会被拒绝，避免混入另一轮数据。prefill 是 step=0，后续为 decode。

## 来源与验证

vLLM 固定 commit `3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d` 的 Qwen3 模型源码保存在
`upstream/qwen3.py.txt`；逐函数来源、哈希、Apache-2.0 许可证见 `upstream/`。
RoPE 与 SiLU 使用摘取的 vLLM native 函数；RMSNorm 使用 Transformers 4.57.6 的 Qwen3 原函数，
因为此 vLLM 版本的 RMSNorm native 入口转调其 IR，不是独立数学函数。
GEMM、embedding、attention 分解、cache 和控制流为本地 PyTorch 适配。
上游打包的 QKV 和 gate/up 在这里拆开，便于逐算子接口验证；仍加载原模型对应的投影权重。
该数值契约是 BF16 eager 路径，不声称与 vLLM 的融合 CUDA kernel 逐位一致。

`tests/test_smoke_qwen3.py` 检查独立文件运行、源代码哈希、GQA 顺序、绝对位置 mask、
chunked prefill/token decode 与完整 causal forward 的一致性、缓存边界、EOS/reset、trace 回放，
以及缩小模型的 Transformers eager 数学对照。结果与真实模型验证保存在 `reports/`。

2026-12-09 验证结果（PyTorch 2.10.0+cu128、Transformers 4.57.6、RTX 5060 Ti）：

| 验证 | 结果 | 报告 |
|---|---|---|
| 单文件、数学、KV/EOS/reset、来源与 backend 回归 | 10 项通过 | [regressions.txt](reports/regressions.txt) |
| CPU small 算子 prefill/decode | 48/48 通过 | [ops-small-cpu.json](reports/ops-small-cpu.json) |
| CUDA 真实模型维度算子 prefill/decode | 48/48 通过 | [ops-full-cuda.json](reports/ops-full-cuda.json) |
| 真实权重 CUDA 吐字 | prompt 27 token；8 个输出 token，7 次 decode，正常 EOS；输出 `1 + 1 = 2` | [generation-cuda.json](reports/generation-cuda.json) |
| 真实权重 CPU 吐字 | 4 个输出 token；与同设备 HF eager 完全一致 | [generation-cpu.json](reports/generation-cpu.json) |
| CUDA 实际 prefill/首次 decode trace 回放 | 62/62 通过，零容差 | [trace-replay-cuda.json](reports/trace-replay-cuda.json) |

两次真实权重吐字的 token 序列均与同设备 HF eager 完全一致，teacher-forced logits 最大绝对差均为 0。
权重 SHA256 已核验，见 [checkpoint.json](reports/checkpoint.json)。这些结果验证 Python reference 与
参考转发接口，尚未在实际 NPU 上执行；不声称 CPU/CUDA 之间或融合 GPU kernel 之间逐位一致。

`build_cases.py` 从 `_ops.py`、`_vendor.py` 和 `_fixture.py` 重建文件；重建会覆盖本地算子修改。
`python smoke_test/qwen3_0_6b/build_cases.py --check` 只检查，不写文件。

## 算子接口清单

记 B=1，H=1024，I=3072，D=128，Hq=16，Hkv=8，V=151936。
投影宽度简写 Q=Hq×D=2048、KV=Hkv×D=1024。
prefill fixture 的 T=16、P=0；decode fixture 的 T=1、P=16；L=P+T，cache 容量 C=64。
完整模型使用实际 prompt 长度和累计 P；LM head 只消费最后一个 token。除 int64 token/position 和
Python 标量参数外，下表所有 tensor 均为 BF16。small 维度仅用于测试，不用于真实吐字。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [embedding](ops/embedding/ref.py) | `embedding(token_ids:i64, weight:bf16) → bf16` | [B,T], [V,H] → [B,T,H] | Token embedding / tied LM-head weight, BF16[V,H]. |
| [rms_norm](ops/rms_norm/ref.py) | `rms_norm(x:bf16, weight:bf16, eps:float) → bf16` | [B,T,H], [H] → [B,T,H] | Input/post-attention RMSNorm; FP32 reduction, BF16 output, epsilon=1e-6. |
| [q_proj](ops/q_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [Q,H] → [B,T,Q] | Query projection 1024 -> 2048; no bias. |
| [k_proj](ops/k_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [KV,H] → [B,T,KV] | Key projection 1024 -> 1024; no bias. |
| [v_proj](ops/v_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [KV,H] → [B,T,KV] | Value projection 1024 -> 1024; no bias. |
| [reshape_heads](ops/reshape_heads/ref.py) | `reshape_heads(x:bf16, heads:int, head_dim:int) → bf16` | [B,T,heads×D] → [B,heads,T,D] | [B,T,heads*128] -> [B,heads,T,128]; Q=16, KV=8 heads. |
| [qk_norm](ops/qk_norm/ref.py) | `rms_norm(x:bf16, weight:bf16, eps:float) → bf16` | [B,Hq或Hkv,T,D], [D] → 同 x | Independent learned Q/K RMSNorm over each 128-dim head. |
| [rope_table](ops/rope_table/ref.py) | `rope_table(positions:i64, head_dim:int, theta:float) → (bf16,bf16)` | [T] → cos/sin[T,D/2] | Absolute positions -> BF16 cos/sin; FP32 trig, theta=1e6, full 128 rotary dims. |
| [rope](ops/rope/ref.py) | `rope(x:bf16, cos:bf16, sin:bf16) → bf16` | x[B,heads,T,D], cos/sin[T,D/2] → 同 x | NeoX half rotation on normalized Q/K; BF16 intermediate rounding. |
| [kv_append](ops/kv_append/ref.py) | `kv_append(k_cache:bf16, v_cache:bf16, key:bf16, value:bf16, start:int) → (bf16,bf16)` | cache[B,Hkv,C,D], key/value[B,Hkv,T,D] → K/V[B,Hkv,L,D] | Append post-RoPE K and raw V to BF16 [B,8,capacity,128] cache; return valid prefix. |
| [gqa_expand](ops/gqa_expand/ref.py) | `gqa_expand(x:bf16, repeats:int) → bf16` | [B,Hkv,L,D] → [B,Hq,L,D] | Repeat each KV head twice, in adjacent Q-head order. |
| [qk_matmul](ops/qk_matmul/ref.py) | `qk_matmul(query:bf16, key:bf16) → bf16` | [B,Hq,T,D], [B,Hq,L,D] → [B,Hq,T,L] | Q @ K.T -> BF16 scores [B,16,T,L]. |
| [scale_mask_softmax](ops/scale_mask_softmax/ref.py) | `scale_mask_softmax(scores:bf16, positions:i64, head_dim:int) → bf16` | [B,Hq,T,L], [T] → [B,Hq,T,L] | Scale by 1/sqrt(128), inclusive absolute-position causal mask; FP32 softmax -> BF16. |
| [pv_matmul](ops/pv_matmul/ref.py) | `pv_matmul(probabilities:bf16, value:bf16) → bf16` | [B,Hq,T,L], [B,Hq,L,D] → [B,Hq,T,D] | BF16 probabilities @ BF16 V -> [B,16,T,128]. |
| [merge_heads](ops/merge_heads/ref.py) | `merge_heads(x:bf16) → bf16` | [B,Hq,T,D] → [B,T,Hq×D] | [B,16,T,128] -> [B,T,2048]. |
| [o_proj](ops/o_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,Q], [H,Q] → [B,T,H] | Attention output projection 2048 -> 1024; no bias. |
| [residual_add](ops/residual_add/ref.py) | `residual_add(x:bf16, residual:bf16) → bf16` | 两组 [B,T,H] → [B,T,H] | BF16 add after attention and after dense FFN. |
| [gate_proj](ops/gate_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [I,H] → [B,T,I] | Dense FFN gate projection 1024 -> 3072. |
| [up_proj](ops/up_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [I,H] → [B,T,I] | Dense FFN up projection 1024 -> 3072. |
| [silu_mul](ops/silu_mul/ref.py) | `silu_mul(gate:bf16, up:bf16) → bf16` | 两组 [B,T,I] → [B,T,I] | Native vLLM SiLU(gate)*up, BF16 activation boundaries. |
| [down_proj](ops/down_proj/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,I], [H,I] → [B,T,H] | Dense FFN down projection 3072 -> 1024. |
| [final_norm](ops/final_norm/ref.py) | `rms_norm(x:bf16, weight:bf16, eps:float) → bf16` | [B,T,H], [H] → [B,T,H] | Final learned RMSNorm after 28 decoder layers. |
| [lm_head](ops/lm_head/ref.py) | `linear(x:bf16, weight:bf16) → bf16` | [B,T,H], [V,H] → [B,T,V] | Tied BF16 embedding weight: 1024 -> 151936; generation evaluates last token only. |
| [greedy_argmax](ops/greedy_argmax/ref.py) | `greedy_argmax(logits:bf16) → i64` | [B,V] → [B] | Last-token logits -> int64 next token; deterministic greedy, first index on ties. |
