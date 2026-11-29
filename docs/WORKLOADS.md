# 从 Qwen3.5 dense 模型提取 GEMM / FFN 验证负载

本次新增 **82 个 case：58 个独立 GEMM + 24 个完整 dense FFN**，活动矩阵共 132 个。
逐 case 的函数签名（含 dtype）、default/small shape 和说明均在 [CASE_LIST.md](CASE_LIST.md)；
所有 case 都有包含实际计算本体的独立 `ref.py`。

## 选择依据与来源

NPU 的矩阵单元需要覆盖模型中真实出现的矩形矩阵、低 token 数 decode、较大 token 数 prefill，
以及低精度存储、scale、FP32 累加和层间舍入。只测随机方阵或量化原语，无法体现 dense FFN
的扩维/缩维，也无法验证激活后的第二次量化。为此，同时保留单个 GEMM 和完整 FFN 子图。

N/K 来自官方模型配置与实际 vLLM 层构造。`Qwen3_5DecoderLayer` 在 `qwen3_5_text` 分支使用
`Qwen3NextMLP`；该符号是 `Qwen3MoeMLP` 的别名。尽管类名含 MoE，这条路径是普通 dense MLP，
没有 router、专家 dispatch 或 shared expert。它用 `MergedColumnParallelLinear(H,[I,I])`
合并 gate/up，用 `RowParallelLinear(I,H)` 做 down，`bias=False`。

来源固定在 vLLM commit `3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d`：

- [Dense decoder 的选择与参数](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/models/qwen3_5.py)
- [复用的 MLP 构造与 forward](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/models/qwen3_moe.py)
- [Native SiluAndMul](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/model_executor/layers/activation.py)
- [GEMM benchmark 的 M 候选值](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/benchmarks/kernels/benchmark_fp8_gemm.py)

`tools/mine_dense_workloads.py` 执行归档的原始 MLP 类代码，以 PyTorch meta tensor 和 TP=1 的
shape-only linear adapter 替代分布式层，记录两次 GEMM 的输入、权重、输出 shape。
模型构造和 forward 原文没有重写；activation 使用摘取的 native 函数，融合量化 helper 绑定为 unfused 路径。
这验证的是模型层的数据流与 shape；没有运行完整 vLLM engine、加载 checkpoint 权重或采集线上 trace。
所有运行数据仍为确定性合成数据，`source.trace_verified=false`。
M 来自该 benchmark 的候选集合，本文为其赋予 decode/prefill 测试场景；这些 token 数不是模型配置或线上观测。

归档原文、逐段 URL/行号/SHA256 和机器可读结果在 [upstream/workloads](../upstream/workloads)。
原始摘录沿用上游 Apache-2.0 许可，见 [LICENSE.vllm](../upstream/LICENSE.vllm)。

## 实际模型维度

均使用 TP=1 的全局维度。记 GEMM 为 `Y[M,N] = X[M,K] @ W[N,K].T`。

| 模型 | H | I | decoder 层数 | gate/up GEMM (N,K) | down GEMM (N,K) | 配置来源 |
|---|---:|---:|---:|---|---|---|
| Qwen3.5-4B | 2560 | 9216 | 32 | (18432,2560) | (2560,9216) | [固定 revision](https://huggingface.co/Qwen/Qwen3.5-4B/raw/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json) |
| Qwen3.5-9B | 4096 | 12288 | 32 | (24576,4096) | (4096,12288) | [固定 revision](https://huggingface.co/Qwen/Qwen3.5-9B/raw/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) |
| Qwen3.5-27B | 5120 | 17408 | 64 | (34816,5120) | (5120,17408) | [固定 revision](https://huggingface.co/Qwen/Qwen3.5-27B/raw/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json) |

相同层形状只收录一次，以 `workload.repeated_layers` 记录重复次数。small 档明确缩小为
4B `(H,I)=(160,288)`、9B `(256,384)`、27B `(320,544)`，M=1 保留，否则缩到 7；
small 用于功能与非对齐尾块回归，不表示真实模型维度或性能。

## 覆盖矩阵

三个模型各取四组精度：**BF16、FP8 E4M3、NVFP4 W4A4、MXFP4/FP8 W4A8**。
每组收录下面六个场景，共 `3 × 4 × 6 = 72` 个 case：

| 类型 | 场景 | M | default 输入/权重/输出 shape | 数量 |
|---|---|---:|---|---:|
| gate/up GEMM | 单 token decode | 1 | X[M,H], W[2I,H] → Y[M,2I] | 12 |
| gate/up GEMM | prefill | 2048 | X[M,H], W[2I,H] → Y[M,2I] | 12 |
| down GEMM | batched decode | 16 | X[M,I], W[H,I] → Y[M,H] | 12 |
| down GEMM | chunked prefill | 128 | X[M,I], W[H,I] → Y[M,H] | 12 |
| 完整 dense FFN | 单 token decode | 1 | X[M,H], Wgu[2I,H], Wd[H,I] → Y[M,H] | 12 |
| 完整 dense FFN | chunked prefill | 128 | X[M,H], Wgu[2I,H], Wd[H,I] → Y[M,H] | 12 |

另外，Qwen3.5-9B 的 gate/up 和 down 各补充 M=1 的 **FP32、E5M2、INT8 W8A8、MXFP8 W8A8、
MXFP4 W4A4**，共 10 个独立 GEMM。没有宣称覆盖所有 shape/精度的笛卡尔积。

BF16 为模型算子基线。27B E4M3 的 `deployment_precision` 来自官方
[Qwen3.5-27B-FP8 配置](https://huggingface.co/Qwen/Qwen3.5-27B-FP8/raw/97f5941bf617e31c5e237364a8602ce3f03a551a/config.json)：
dynamic activation、128×128 weight block；text MLP 不在排除列表中。
这里使用合成 BF16 数据生成量化存储，没有读取 checkpoint 中已经量化的权重，不能据此声称 checkpoint 逐位一致。
其他非 BF16 组合全部标为 `npu_design_variant`，包括 FP4、E5M2、MXFP8、INT8 和 FP32 对照。
4B/9B 的 E4M3 也按设计变体处理，未用 27B 的精度配置推断其他 checkpoint。

## 计算与 dtype 契约

独立 GEMM 的输出为 FP32，输入准备数据为 BF16；FP32 case 的输入、权重也实际为 FP32。
低精度 GEMM 另外保存真实 FP8/INT8 `values` 或 FP4 `packed`，以及各自的 scale。
完整 FFN 的计算次序是：

```text
X:BF16 → quantize_A1 ─┐
Wgu:BF16 → quantize_W1 ┴→ GEMM(FP32 accumulation) → gate_up:BF16[M,2I]
gate_up → native SiLU(gate) * up → activated:BF16[M,I]
activated → quantize_A2 ─┐
Wd:BF16 → quantize_W2 ───┴→ GEMM(FP32 accumulation) → Y:BF16[M,H]
```

SiLU 使用上游 native Python 的 BF16 计算边界：先把 SiLU 结果舍入到 BF16，再与 up 相乘并舍入。
融合 kernel 可能选择不同的中间舍入，本 reference 不声称与所有融合实现逐位一致。
完整 FFN 输出 `gate_up`、`activated`、`y`，输入存储包含 `gate_up.quant.*` 和 `down.quant.*`。
没有 bias、residual addition、router 或 shared expert。

| 格式 | 激活 A | 权重 W | 累加 |
|---|---|---|---|
| BF16 / FP32 | 对应 dtype，无 scale | 对应 dtype，无 scale | FP32 |
| E4M3 block FP8 | K-group=128，FP32 scale | 128×128 block，FP32 scale | FP32 |
| NVFP4 W4A4 | E2M1，group=16，E4M3 scale + FP32 global multiplier | 同 A | FP32 |
| MXFP4/FP8 W4A8 | E4M3，group=128，UE8M0 scale | E2M1，group=32，UE8M0 scale | FP32 |
| E5M2 / INT8 | group=32，FP32 scale | 同 A | FP32 |
| MXFP8 W8A8 | E4M3，group=32，UE8M0 scale | 同 A | FP32 |
| MXFP4 W4A4 | E2M1，group=32，UE8M0 scale | 同 A | FP32 |

FP16 继续排除。FP4 的两个值按低 nibble 在前装入一个 uint8。small 的 K/N 尾部按照量化规则补零并裁回逻辑 shape；
具体 storage shape 与全部 dtype 见 [CASE_IO_SCHEMA.json](CASE_IO_SCHEMA.json)。

## 重现与验证

```bash
# 从已归档源码重新执行 meta shape 提取，不需要模型权重或 vLLM 安装
python tools/mine_dense_workloads.py --check

# 一个可独立复制、可在 GPU 上运行的 FFN
python qwen3.5-4b-dense-prefill-m128-ffn-nvfp4-w4a4/ref.py --small --device cuda

# 所有新 case（small）；CPU 和 CUDA 的 golden 分开生成和比较
python verify_all.py --filter=-dense- --save-dir golden/dense-cpu
python verify_all.py --filter=-dense- --compare-dir golden/dense-cpu
python verify_all.py --filter=-dense- --device cuda --save-dir golden/dense-cuda
python verify_all.py --filter=-dense- --device cuda --compare-dir golden/dense-cuda

# 真实模型维度；明确提高默认 2 GiB 的估算门槛
python qwen3.5-4b-dense-decode-m1-ffn-bf16/ref.py --full --device cuda --max-memory-gib 6
```

`tests/test_dense_workloads.py` 检查来源重现、所有 default N/K/M、checkpoint 精度排除列表，
并从实际低精度存储字节独立反量化，用 FP64 GEMM 对照完整 FFN 的两个投影。
BF16 还有拆开 gate/up 的独立数学对照；第二次激活量化按字节比较。
所有活动文件复制到空目录独立运行的检查，以及 CPU/CUDA small 保存回读，仍覆盖整个矩阵。
报告见 [regressions.txt](../reports/regressions.txt)、[CPU 比较](../reports/small-compare.json)、
[CUDA 比较](../reports/standalone-cuda-compare.json)。
本次 37 项回归、CPU/CUDA 各 132/132 个 small case 通过；同后端 golden 比较最大绝对差为 0。
另有 12/12 个真实 shape CUDA 执行检查通过，用 `python tools/verify_dense_full.py` 复现。
真实 shape 的部分 CUDA 验证见 [dense-full-cuda.json](../reports/dense-full-cuda.json)；
只代表报告中列出的模型、精度、M 和 shape，不代表全部 default 都已执行。
