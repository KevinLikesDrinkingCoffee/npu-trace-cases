# NPU operator reference cases — Qwen3.5 / DeepSeek-V4 / FP4 / FP8

当前活动矩阵为 **132 个 case**：Qwen3.5 105 个、DeepSeek-V4 15 个、通用低精度及缓存 12 个。
新增 **58 个模型 GEMM + 24 个 dense FFN**，来源、精度矩阵和 shape 提取方法见 [WORKLOADS.md](docs/WORKLOADS.md)。
动机、选择规则及逐 case 的带 dtype 接口与 default/small shape，见 [Case List 技术文档](docs/CASE_LIST.md)；完整 small 张量字段见 [I/O schema](docs/CASE_IO_SCHEMA.json)。
旧版 36 个目录已退役，其中 16 个程序直接使用 `torch.float16`。活动 case 不再产生 FP16 张量。
迁移记录见 `migration.json`；迁移前的旧库归档仅保存在维护者本地，不随公开仓库分发。

这是确定性合成输入驱动的**算子/子图参考库**。生产档采用模型配置中的维度和选定 serving 长度；
没有声称抓取了真实 serving trace，也没有声称所有低精度变体都是模型官方 checkpoint 的默认精度。

每个目录的 **`ref.py` 都是可独立运行的完整 Python 文件**，包含该算子的计算本体、所需的
vLLM 数学函数、量化/打包辅助函数，以及运行和 golden 比较代码。文件没有 `_support` 导入；
只复制一个 `ref.py` 到任意目录也能运行。`verify_all.py` 加载并执行各目录自己的实现，
因此直接修改某个 `ref.py` 的计算代码会影响该 case 的单独运行和批量验证。

## 完整模型吐字 smoke test

新增 [Qwen3-0.6B BF16 smoke test](smoke_test/qwen3_0_6b/README.md)：完整 prefill/decode、24 类独立算子、
连续 KV cache、真实权重 greedy 吐字、逐算子 trace 和 NPU backend 对拍接口。此目录使用独立 manifest，
不计入下方 132 个原有算子 case。

## 从 GitHub 克隆并运行

```bash
git clone https://github.com/KevinLikesDrinkingCoffee/npu-trace-cases.git
cd npu-trace-cases
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 数学、数据格式与失败行为回归
python -m unittest discover -s tests -v

# 首次克隆后生成 small golden，再回读比较全部 132 个 case
python verify_all.py --save-dir golden/small
python verify_all.py --compare-dir golden/small
```

仓库包含源码、模型配置、文档、I/O schema 和验证报告；`golden/` 为可再生成的本地数据，不提交到 Git。
因此首次克隆后应先执行保存命令，再执行比较命令或 `python tools/render_case_list.py` 重建文档。
已验证环境是 Python 3.13、PyTorch 2.8.0 CPU；算子运行不需要 GPU、vLLM 安装或模型权重。

## 单文件运行与 CUDA

```bash
cd qwen3.5-gdn-prefill-bf16-state-fp32
python ref.py --small                       # CPU 默认
python ref.py --small --device cuda         # 使用当前环境的 CUDA PyTorch
python ref.py --device cuda --save gdn.pt
python ref.py --device cuda --compare gdn.pt
```

程序接口同样在该文件中：`run_case(CASE, profile="small", device="cuda")` 返回输入、输出和诊断。
阅读时先看 `Operator body`，再看同文件中的 `Required math and quantization helpers`；例如 GDN 的
`ref_gated_delta_rule` 包含逐 token 状态更新，MoE 包含专家选择、三 GEMM 和共享专家组合，
低精度 GEMM 的 `scaled_mm` / `native_w8a8_block_matmul` 包含量化、分块乘法及累加。

CUDA 路径已在 RTX 5060 Ti、PyTorch 2.10.0+cu128 / CUDA 12.8 上验证全部 132 个 small case。
它使用 PyTorch CUDA 运算执行数学 reference，未实现专门优化的 CUDA/Triton kernel。
需要 CUDA 版 PyTorch；CPU 版环境请求 `--device cuda` 会明确失败，不会静默回退。
CUDA 路径关闭 TF32 并使用确定性算法；GDN、compressor 等 Python 循环会触发同步，不应用其耗时评价 NPU/GPU 性能。

CPU 和 CUDA 使用各自的随机数与运算后端，golden 中记录 `device`，分别保存、分别比较：

```bash
python verify_all.py --device cuda --save-dir golden/cuda
python verify_all.py --device cuda --compare-dir golden/cuda
```

保存时将张量复制到 CPU，便于读取文件；这不会把运行设备改成 CPU。比较要求后端标记一致，
CPU/CUDA 交叉数值一致性没有由上述同后端 golden 回读测试证明。

## 上游版本与复用方式

- vLLM commit：`3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d`（2026-11-28）。
- Qwen/Qwen3.5-35B-A3B 配置 revision：`2508b2437e382c605eb0fc52b83f5545960f6b4a`。
- deepseek-ai/DeepSeek-V4-Flash 配置 revision：`60d8d70770c6776ff598c94bb586a859a38244f1`。
- 新增 Qwen3.5-4B/9B/27B 与 27B-FP8 的固定 revision 配置；dense MLP 原文和 meta shape 记录位于 `upstream/workloads/`。
- `upstream/models/LOCK.json` 保存模型配置 URL/revision/SHA256，配置文件随库保存；不下载模型权重。
- `_support/vendor.py` 摘取了 **31 个上游参考函数**。来源主要是 vLLM kernel tests，以及其 native/emulation 实现。
- `upstream/SOURCES.json` 逐函数记录原文件、符号、行号、固定 commit URL、源文件 SHA256、原始摘录 SHA256 和导出代码 SHA256。
- `upstream/excerpts/*.py.txt` 保留摘录原文；`upstream/LICENSE.vllm` 保留 Apache-2.0 许可证。
  mHC 的上游 TileLang 来源、稀疏 MLA 的 FlashMLA 来源也保留了归属说明。

摘取函数包括 GDN recurrence/gating/L2Norm、causal conv、NVFP4 quant、FP4 unpack、block-scaled GEMM、
softmax/top-k、DeepSeek sqrt-softplus/hash router、sparse/paged attention、compressed cache、mHC/Sinkhorn、
gated RMSNorm、mRoPE interleave、native SiluAndMul 和 clamped SwiGLU。函数体保持上游代码；类方法只去缩进和改名，模块导入被最小 CPU 依赖替代。

生成模板位于 `_support/lowp.py`、`_support/operators.py`：生成输入、配置形状、打包、组合子图、
连接共享专家、建立随机页表，以及独立的在线 softmax 对照实现。MXFP4 的 scale 位运算从上游 Triton 函数
`_compute_quant_and_scale` 翻译为 PyTorch；它不是直接摘取的 Python 函数。各 case 的 `source.adaptation` 明确记录边界。

重建摘录需先将 vLLM checkout 固定到上述 commit，然后运行：

```bash
python tools/vendor_vllm.py /path/to/pinned/vllm
python tools/mine_dense_workloads.py --checkout /path/to/pinned/vllm
python tools/build_catalog.py
```

`tools/build_catalog.py` 会生成含计算本体的单文件入口；仅重新展开当前 manifest 可用
`python tools/inline_refs.py`。这些重建操作会替换各 `ref.py` 的本地修改，先提交或保存修改；
`python tools/inline_refs.py --check` 只检查与模板的差异，不写文件。运行 case 不需要这些生成工具或模板。

## 架构与算子覆盖

| 类别 | 数量 | 覆盖内容 |
|---|---:|---|
| Linear | 71 | Qwen QKV+gate、O projection、LM head；DeepSeek Q-LoRA/Q-up；FP4/FP8/INT8 非对齐尾块；新增 dense 模型真实层的 58 个 GEMM |
| Dense FFN | 24 | Qwen3.5-4B/9B/27B；gate/up → native SiLU×up → down；BF16/E4M3/NVFP4/MXFP4-FP8，decode/prefill |
| MoE | 6 | Qwen softmax top-8 + gated shared expert；DeepSeek sqrt-softplus top-6 + shared expert；完整 gate/up/down 三 GEMM |
| Router | 3 | softmax top-8、sqrt-softplus top-6、hash top-6；修正偏置只影响选择，权重按原始 score 归一化 |
| Gated DeltaNet | 3 | prefill、decode、FP8 输入设计变体；BF16 运算接口、FP32 持久状态 |
| Causal convolution | 2 | kernel width=4 的 depthwise conv，prefill/decode，输入状态和输出状态 |
| Gated GQA attention | 5 | prefill、chunked prefill、paged decode、FP8 KV、speculative verify；包含 sigmoid 输出门控 |
| Sparse MQA | 2 | DeepSeek-V4 的稀疏索引、attention sink；BF16 和 NoPE-FP8/RoPE-BF16 KV |
| Indexer | 1 | FP8 多头 ReLU dot 加权归约、变长有效区 mask、top-k |
| KV compression | 2 | C4 overlap / C128；per-channel softmax pooling、RMSNorm、RoPE、FP8/UE8M0 字节缓存 |
| mHC | 2 | pre/post，4 条 residual stream，20 轮 Sinkhorn |
| Norm / RoPE / activation | 4 | Qwen weight-delta RMSNorm、GDN gated RMSNorm、interleaved mRoPE、DeepSeek clamped SwiGLU |
| Paged KV I/O | 1 | token-major 页布局、乱序物理页、跨页与页内 append、K/V gather 与 pad mask |
| Quantization primitives | 6 | NVFP4、MXFP4、E4M3、E5M2、MXFP8、INT8；零值、舍入边界、尾块 |

Qwen3.5-35B-A3B 的配置为 hidden=2048、full-attention Q heads=16 / KV heads=2、head_dim=256。
QKV 投影还包含逐 head 的 output gate，因此输出宽度为 **9216**。GDN 有 16 个 key head、32 个 value head，
head_dim=128，短卷积通道数 8192。MoE 为 256 个 routed expert、top-8、intermediate=512，并带 shared expert 的 sigmoid gate。

DeepSeek-V4-Flash 的配置为 hidden=4096、head_dim=512、64 attention heads、1 KV head；
NoPE=448、RoPE=64。MoE 为 256 个 routed expert、top-6、intermediate=2048，路由权重归一化后乘 1.5。
原生 FP4 专家对应上游 MXFP4 路径；FP8 dense/shared 路径使用真实的 128×128 weight block scale。

## 精度约定

| 格式 | 数据与 scale 语义 | 本库用途 |
|---|---|---|
| NVFP4 | E2M1，16 元素/group；E4M3 block scale + FP32 global multiplier | W4A4 linear/MoE 与量化原语；明确标为 NPU 精度设计变体 |
| MXFP4 | E2M1，32 元素/group；UE8M0 scale | DeepSeek W4A8，以及 W4A4 设计变体 |
| FP8 E4M3FN | 实际 `torch.float8_e4m3fn` 编码，max=448；per-group 或二维 block scale | FP8 projection/MoE/KV/indexer |
| FP8 E5M2 | 实际 `torch.float8_e5m2` 编码，max=57344 | 独立线性与量化设计变体；不声称是 Qwen/DeepSeek 默认 checkpoint 格式 |
| MXFP8 | E4M3 数据，32 元素/group，UE8M0 scale，明确的 ceil-to-power-of-two 策略 | 真实 dense 层 GEMM 与量化设计变体 |
| INT8 | signed INT8、per-group scale、nearest-even rounding | 线性与量化原语的补充覆盖 |
| BF16 | 激活接口、敏感算子输出、KV 的 RoPE 部分 | 保留数学基线和高精度边界；与 FP16 分开处理 |
| FP32 | scale、归约、GDN state、router、softmax、参考累加 | 混合精度语义中的必要中间值 |

FP4 是 E2M1 的 16 种 sign/magnitude 编码，不是 INT4。两个值装入一个 uint8，先出现的值在低 nibble。
NVFP4 解码为 `E2M1_value * block_scale_e4m3 / global_multiplier`；MX scale 字节解码为 `2**(code-127)`。
MXFP4 scale 采用锁定上游的 max-bit rounding 策略，不替换成另一种 `ceil(log2(amax/6))` 策略。

所有格式只接受有限输入。零输入和 K 尾块有专门测试；padding 在物理 K 末尾补零，输出保留逻辑 K。
FP8 存储字节、FP4 packed bytes、整数和布尔输出均严格相等；普通浮点输出按 per-case tolerance 比较。

GEMM 指定为每个 K tile 先 dot、再乘 scale、按递增 K 累加至 FP32。MoE 两个矩阵乘阶段之间有明确 BF16
舍入，并对第二个 GEMM 的激活再次量化。这是确定的参考运算顺序，**不保证与任意硬件累加树逐位相同**。
量化误差相对原始浮点数据仅作诊断；它与实现误差、golden 比较容差是不同的指标。

`variant` 区分：`model_operator`、`deployment_precision`、`npu_design_variant`。模型维度是配置来源，
不意味着该 case 的每种精度都是官方默认部署。特别是 FP4 Qwen projection、FP8 GDN 输入、FP8 LM head、
E5M2 和 MXFP8 均明确标注为设计变体。

## 目录与运行

```text
<case>/ref.py              # 元数据 + 实际算子/数学/量化代码 + CPU/CUDA CLI
_support/vendor.py        # 用于生成的固定版本上游摘录
_support/lowp.py           # 用于生成的量化模板
_support/operators.py     # 用于生成的算子/输入模板
_support/standalone_runtime.py # 用于生成的单文件 CLI/golden 模板
_support/runtime.py       # 批量加载各目录的 ref.py
tools/inline_refs.py      # 提取所需依赖并生成可读的单文件源码
upstream/                 # 源码锁定、摘录、许可证、模型配置
manifest.json             # 与每个 CASE 一致的完整机器可读清单
migration.json            # 旧 case 退役记录
verify_all.py             # 批量执行、保存/比较、元数据导出
tests/test_regressions.py  # 数学/格式/负向回归
reports/                  # 检查结果与实际环境
golden/small/*.pt          # 生成的 132 份 small 输入/输出包；不纳入 git
```

依赖仅为 PyTorch 和 NumPy，无需安装 vLLM、Triton、CUDA，也不下载模型权重。
单 case 和批量运行均**默认 small**。`--full` 使用元数据的 `default` shape；显式 `--full` 不受旧的
`NPU_CASE_SMALL` 环境变量覆盖。small 明确缩小 hidden/head/expert 数，保留组缩放、尾块、门控和索引机制，
不能用它推断生产尺寸的性能。

```bash
# 全量 CPU 数学/数据格式检查
python verify_all.py

# 子集与单 case
python verify_all.py --filter fp4
python qwen3.5-gdn-prefill-bf16-state-fp32/ref.py --small
python deepseek-v4-moe-mxfp4-fp8/ref.py --meta

# 元数据导出：不会执行任何 case
python verify_all.py --export-manifest manifest.json

# 生成/比较所有小形状输入、量化存储和期望输出
python verify_all.py --save-dir golden/small --report reports/small-save.json
python verify_all.py --compare-dir golden/small --report reports/small-compare.json

# 单 case 保存/比较同样使用完整 bundle
python quant-nvfp4-roundtrip-boundaries/ref.py --save /tmp/nvfp4.pt
python quant-nvfp4-roundtrip-boundaries/ref.py --compare /tmp/nvfp4.pt

# 数学、边界、负向回归
python -m unittest discover -s tests -v

# 显式生产维度；先检查内存估算，默认上限 2 GiB
python qwen3.5-35b-a3b-decode-qkv-gate-fp8-e4m3/ref.py --full
```

`--max-memory-gib` 是可调整的参考实现内存估算门槛，不是硬件 DRAM 流量/峰值内存的实测值。
完整 MoE 的权重导出会很大；未在本机执行全部 default shape。可通过 `NPU_CASE_THREADS` 设置 CPU 线程数，默认 2。

## Golden 数据合同

`--save` 保存 schema 2 的字典：

- `case_name / case_fingerprint / implementation_fingerprint / upstream_commit`：定位 case 和实际实现；实现指纹为对应完整 `ref.py` 的 SHA256。
- `profile / shape / seed / torch_version / device`：复现条件。
- `inputs`：输入、权重、初始状态、页表/路由参数，以及实际量化值或 packed bytes、scale。
- `outputs`：期望输出、更新后的状态/缓存、必要的中间结果。
- `metrics / seconds`：诊断，不参与结果正确性的判定。

输入与输出使用具名 tensor dict。FP4 padded K、group size、scale 规则由 `CASE.quantization`、`CASE.format`
和 shape 决定。GDN 状态布局为 `[batch, value_heads, value_dim, key_dim]`；分页 KV 布局为
`[physical_blocks, page_size, kv_heads, head_dim]`。V4 compressor 导出与上游测试相同的 NoPE-FP8/RoPE-BF16
字节缓存和 UE8M0 scale 区域。

比较要求：case/实现/shape/seed 相同，输入字节相同，输出 key/shape/dtype 完整，误差低于阈值。
不匹配、缺少 golden、空过滤结果均返回非零退出码；没有“缺失就跳过”或“只打印误差也 PASS”的路径。
源码或 case 元数据变化后需重新生成 golden。对于外部 DUT，可调用 `_support.runtime.compare_outputs` 比较 tensor dict；
ISA、内存地址映射和 RTL 驱动尚未定义。

## 已修复的旧版问题与验证边界

- 在线 softmax 用 `max(old_max, block_max)` 同时缩放旧/新贡献；测试三块递减最大值、多分块和全 mask。
- 分页布局统一为 token-major，并随机打乱物理页；不再混排 head 与 token。
- chunked/spec attention 包含自身的 causal 对角线。
- top-k 权重重新归一化；DeepSeek correction bias 只用于选专家，权重使用原始 sqrt-softplus score。
- MoE 包含 gate/up/down 三 GEMM、shared expert、Qwen shared gate、第二次激活量化；不擅自把 residual 加进 MoE 输出。
- Qwen mRoPE 按 [11,11,10] 的频率分区、THW interleave、64 rotary dims 实现，文本三个轴同步。
- 替换 V3 absorbed MLA 的巨大 materialized cache；V4 sparse reference 只 gather 指定 token。
- 保存/比较机制统一，量化原语也实际保存 packed 数据和输出。

测试包含 FP4 全部 256 种 packed byte、正负 ties-to-even、scale 边界、非整组尾部、零值、独立 FP64 GEMM 对照、
GDN/卷积连续状态、mHC mixing、稀疏 attention sink、缓存字节，以及损坏/缺失 golden 的失败行为。
37 项回归通过；CPU 和 CUDA 各 132/132 个 small case 保存/回读通过，同后端最大绝对差为 0。
结果见 `reports/regressions.txt`、`reports/small-compare.json` 和 `reports/standalone-cuda-compare.json`。
另有 12/12 个真实模型 default shape 的 CUDA 执行检查通过，覆盖 4B 四种精度的 decode/prefill FFN、
9B/27B 的 BF16 decode FFN，以及 4B 的 M=2048 BF16/FP8 gate/up GEMM。
范围与实际 shape 见 [完整尺寸报告](reports/dense-full-cuda.json)，复现命令为 `python tools/verify_dense_full.py`。
这是执行、有限数值和接口检查，不是外部 kernel 对拍或性能测评。
单文件重构的 CPU 输入/输出与重构前 golden 以零容差比较，50/50 通过，见 `reports/standalone-cpu-equivalence.json`。
CUDA 的保存/回读结果见 `reports/standalone-cuda-save.json` 和 `reports/standalone-cuda-compare.json`。
额外检查覆盖：132 个文件逐个复制到空目录后独立启动、修改本地算子后批量执行随之变化、内嵌上游函数哈希保持一致。

尚未进行 CUDA kernel 对拍、NPU/RTL 仿真或真实权重端到端精度评测。Sparse MQA 接收外部 indices；compressor 接收外部
RoPE cache，fixture 使用上游 kernel test 的 cache builder；完整模型 YaRN/压缩索引调度不包含在该 case 内。
分页 I/O 使用预分配物理页，不模拟 allocator。训练、TP/EP 通信、完整视觉编码器和 sampling 暂不在新矩阵中。

## 完整 case 清单

以下清单由 manifest 生成。名称为实际目录名；每个目录的 `ref.py --meta` 可查看形状和来源。

| Case | Operator | Precision | Variant |
|---|---|---|---|
| `deepseek-v4-compressor-c128-fp8-ue8m0` | compressor | fp8-e4m3, ue8m0, bf16, fp32 | model_operator |
| `deepseek-v4-compressor-c4-fp8-ue8m0` | compressor | fp8-e4m3, ue8m0, bf16, fp32 | model_operator |
| `deepseek-v4-flash-prefill-q-lora-fp8-ue8m0` | linear | fp8-e4m3, ue8m0, bf16, fp32 | model_operator |
| `deepseek-v4-flash-prefill-q-up-fp8-ue8m0` | linear | fp8-e4m3, ue8m0, bf16, fp32 | model_operator |
| `deepseek-v4-indexer-fp8-topk` | indexer | fp8-e4m3, fp32, int64 | model_operator |
| `deepseek-v4-mhc-post-bf16` | mhc | bf16, fp32 | model_operator |
| `deepseek-v4-mhc-pre-bf16` | mhc | bf16, fp32 | model_operator |
| `deepseek-v4-moe-fp8` | moe | fp8-e4m3, fp8-e4m3, bf16, fp32 | npu_design_variant |
| `deepseek-v4-moe-mxfp4-fp8` | moe | fp8-e4m3, mxfp4, bf16, fp32 | model_operator |
| `deepseek-v4-moe-nvfp4` | moe | nvfp4, nvfp4, bf16, fp32 | npu_design_variant |
| `deepseek-v4-router-hash-top6-fp32` | routing | fp32, int32 | model_operator |
| `deepseek-v4-router-sqrtsoftplus-top6-fp32` | routing | fp32, int32 | model_operator |
| `deepseek-v4-sparse-mqa-bf16` | sparse_attention | bf16, fp32 | model_operator |
| `deepseek-v4-sparse-mqa-fp8-ue8m0-kv` | sparse_attention | bf16, fp32, fp8-e4m3, ue8m0 | model_operator |
| `deepseek-v4-swiglu-clamp-bf16` | swiglu | bf16, fp32 | model_operator |
| `linear-fp8-e5m2-w8a8-tails` | linear | fp8-e5m2, fp8-e5m2, fp32 | npu_design_variant |
| `linear-int8-w8a8-tails` | linear | int8, int8, fp32 | npu_design_variant |
| `linear-mxfp4-fp8-w4a8-tails` | linear | fp8-e4m3, mxfp4, fp32 | npu_design_variant |
| `linear-mxfp4-w4a4-tails` | linear | mxfp4, mxfp4, fp32 | npu_design_variant |
| `linear-nvfp4-w4a4-tails` | linear | nvfp4, nvfp4, fp32 | npu_design_variant |
| `paged-kv-cache-append-gather-bf16` | cache_io | bf16, fp32 | model_operator |
| `quant-fp8-e4m3-roundtrip-boundaries` | quant_primitive | fp8-e4m3, fp32 | npu_design_variant |
| `quant-fp8-e5m2-roundtrip-boundaries` | quant_primitive | fp8-e5m2, fp32 | npu_design_variant |
| `quant-int8-roundtrip-boundaries` | quant_primitive | int8, fp32 | npu_design_variant |
| `quant-mxfp4-roundtrip-boundaries` | quant_primitive | mxfp4, fp32 | npu_design_variant |
| `quant-mxfp8-roundtrip-boundaries` | quant_primitive | mxfp8, fp32 | npu_design_variant |
| `quant-nvfp4-roundtrip-boundaries` | quant_primitive | nvfp4, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m1-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-decode-m1-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-decode-m1-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m1-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m1-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-decode-m1-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-decode-m1-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m1-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m16-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-decode-m16-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-decode-m16-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-decode-m16-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m128-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-prefill-m128-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-prefill-m128-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m128-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m128-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-prefill-m128-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-prefill-m128-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m128-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m2048-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-27b-dense-prefill-m2048-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-27b-dense-prefill-m2048-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-27b-dense-prefill-m2048-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-35b-a3b-decode-lm-head-fp8` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-35b-a3b-decode-o-proj-fp8` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-35b-a3b-decode-qkv-gate-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-35b-a3b-prefill-qkv-gate-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | deployment_precision |
| `qwen3.5-35b-a3b-prefill-qkv-gate-mxfp4` | linear | mxfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-35b-a3b-prefill-qkv-gate-nvfp4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-decode-m1-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-decode-m1-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m1-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m16-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-decode-m16-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m16-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-decode-m16-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-prefill-m128-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-prefill-m128-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m128-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m2048-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-4b-dense-prefill-m2048-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m2048-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-4b-dense-prefill-m2048-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-down-fp32` | linear | fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-down-fp8-e5m2` | linear | fp8-e5m2, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-down-int8-w8a8` | linear | int8, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-down-mxfp4-w4a4` | linear | mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-down-mxfp8-w8a8` | linear | mxfp8, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-decode-m1-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-decode-m1-gate-up-fp32` | linear | fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-fp8-e5m2` | linear | fp8-e5m2, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-int8-w8a8` | linear | int8, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-mxfp4-w4a4` | linear | mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-mxfp8-w8a8` | linear | mxfp8, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m1-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m16-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-decode-m16-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m16-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-decode-m16-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-down-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-prefill-m128-down-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-down-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-down-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-ffn-bf16` | dense_ffn | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-prefill-m128-ffn-fp8-e4m3` | dense_ffn | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-ffn-mxfp4-fp8-w4a8` | dense_ffn | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m128-ffn-nvfp4-w4a4` | dense_ffn | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m2048-gate-up-bf16` | linear | bf16, fp32 | model_operator |
| `qwen3.5-9b-dense-prefill-m2048-gate-up-fp8-e4m3` | linear | fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m2048-gate-up-mxfp4-fp8-w4a8` | linear | fp8-e4m3, mxfp4, bf16, fp32, ue8m0 | npu_design_variant |
| `qwen3.5-9b-dense-prefill-m2048-gate-up-nvfp4-w4a4` | linear | nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-causal-conv1d-decode-bf16` | convolution | bf16, fp32 | model_operator |
| `qwen3.5-causal-conv1d-prefill-bf16` | convolution | bf16, fp32 | model_operator |
| `qwen3.5-gated-attn-chunked-prefill-bf16` | paged_attention | bf16, fp32 | model_operator |
| `qwen3.5-gated-attn-decode-paged-bf16` | paged_attention | bf16, fp32 | model_operator |
| `qwen3.5-gated-attn-decode-paged-fp8-kv-bf16` | paged_attention | bf16, fp32, fp8-e4m3 | npu_design_variant |
| `qwen3.5-gated-attn-prefill-bf16` | paged_attention | bf16, fp32 | model_operator |
| `qwen3.5-gated-attn-spec-verify-bf16` | paged_attention | bf16, fp32 | model_operator |
| `qwen3.5-gated-rmsnorm-bf16` | normalization | bf16, fp32 | model_operator |
| `qwen3.5-gdn-decode-bf16-state-fp32` | gdn | bf16, fp32 | model_operator |
| `qwen3.5-gdn-prefill-bf16-state-fp32` | gdn | bf16, fp32 | model_operator |
| `qwen3.5-gdn-prefill-fp8-input-state-fp32` | gdn | bf16, fp32, fp8-e4m3 | npu_design_variant |
| `qwen3.5-moe-bf16` | moe | bf16, bf16, bf16, fp32 | model_operator |
| `qwen3.5-moe-fp8` | moe | fp8-e4m3, fp8-e4m3, bf16, fp32 | npu_design_variant |
| `qwen3.5-moe-nvfp4` | moe | nvfp4, nvfp4, bf16, fp32 | npu_design_variant |
| `qwen3.5-mrope-interleaved-bf16` | mrope | bf16, fp32 | model_operator |
| `qwen3.5-rmsnorm-bf16` | normalization | bf16, fp32 | model_operator |
| `qwen3.5-router-softmax-top8-fp32` | routing | fp32, int32 | model_operator |
