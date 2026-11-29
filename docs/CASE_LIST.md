# NPU 验证 Case List：Motivation、选择规则与接口定义

面向 NPU 架构、编译器/算子开发和验证工程师。本文件说明当前 50 个算子/子图 case 的选择依据与输入输出契约，帮助选择验证负载、准备 DUT 数据接口和解释比较结果。依据是当前 manifest、实际 reference 实现和已保存的 small golden；不是整模型性能或任务精度报告。

文档快照：2026-11-29；case schema=2；Qwen3.5 23 个、DeepSeek-V4 15 个、通用低精度/缓存 12 个。表中的 dtype 从 golden 的真实张量读取；default shape 来自 manifest，small shape 对照已保存张量核验。

## Motivation

我们需要在 NPU 设计阶段，把模型中的真实计算模式转成可复现、可检查的数据与数学契约。case 要能帮助回答：矩阵单元需要支持哪些低精度表示和 scale 粒度，向量单元需要哪些非线性与归约，片上状态和分页缓存应如何读写，以及这些单元组合后能否得到一致结果。

模型侧覆盖 Qwen3.5 的 gated attention、Gated DeltaNet、短卷积和 MoE，以及 DeepSeek-V4 的稀疏 MQA、压缩 KV、不同 router 和 mHC，使验证范围包含矩阵乘、递归状态、稀疏选择、归约及数据搬运。

精度侧根据当前 NPU 方向排除 FP16，加入 NVFP4、MXFP4、FP8 E4M3FN/E5M2、MXFP8，并补充 INT8。保留 BF16 接口及 FP32 状态/累加，明确低精度存储与计算边界；实际打包字节、scale、舍入和尾块也是验证对象。

参考实现优先采用固定版本的 vLLM native/emulation 与 kernel-test reference。沿用上游数学并记录本地适配，降低从零重写带来的语义漂移。确定性输入、完整输入输出包和失败即非零退出码，使这些 case 可以作为后续 NPU/RTL 对拍的起点。

## 选择规则

1. 架构来源可追溯：模型维度来自固定 revision 的 Qwen3.5-35B-A3B 和 DeepSeek-V4-Flash 配置；算子语义关联固定 vLLM commit。batch、序列长度和随机数据是人为选择的验证场景，没有标成真实 serving trace。
2. 按计算机制选择：覆盖 GEMM、MoE dispatch/组合、router、递归状态、因果卷积、attention、索引/压缩、归一化、位置编码、激活和缓存 I/O。相同数学仅在精度、规模、阶段或边界行为有区别时拆成独立 case。
3. 精度必须有具体格式：区分 E2M1、E4M3FN、E5M2、UE8M0，以及 group/block/global scale；不能只写“FP4/FP8”。FP16 不入选；BF16 与 FP16 分开处理。
4. 区分来源与扩展：模型算子表示对应的模型计算边界；部署精度表示该部署格式；设计变体用于探索 NPU 精度。后两者以及合成 BF16 基线不能被解释为官方 checkpoint 的全套实际部署。
5. 同时保留 default 与 small：default 固定模型关键维度，采用代表性 serving 长度；small 缩小维度、head、expert 数供 CPU 回归。shape 缩小不代表生产性能。GDN 采用 packed variable-length 布局，不能简单把 batch×tokens 当作真实输入长度。
6. 包含边界与状态：覆盖 prefill/decode、短 query/长 KV、非整组尾块、跨页、乱序页表、mask、量化零值与舍入、状态续接。部分边界由 tests/test_regressions.py 验证，不表示每一个 case 都覆盖所有边界。
7. 每个 case 可独立复现：具备确定 seed、明确输入/输出与量化存储、来源和比较规则。优先复用上游；本地组合、布局和量化策略翻译必须注明。
8. 当前纳入单算子与有限子图：尚未覆盖整模型真实权重评测、TP/EP 通信、完整视觉编码器、sampling、页分配器、ISA/地址映射。Sparse MQA 的 indices 和 compressor 的 RoPE cache 作为外部输入；没有包含完整模型的索引调度与 YaRN 预处理。

## 函数签名、dtype 与 shape 的阅读约定

表格中的函数签名是对当前 fixture 输入/输出的文档化表示，不是新增的 Python API。每个目录的 ref.py 内含算子本体、所需数学/量化函数和 CLI，execute(case, shape) → (inputs, outputs, metrics) 调用同文件的算子实现；可以将单个 ref.py 复制到其他目录直接运行，批量验证也加载各文件的实现。函数名对应 operator；参数名保留 golden 的实际 key。固定配置如 topk、epsilon、compress_ratio 放在 shape 或 description 中。

bf16= torch.bfloat16；fp32= torch.float32；f8e4m3= torch.float8_e4m3fn；f8e5m2= torch.float8_e5m2；i64/i32/i8/u8 对应整数存储；bool 为掩码。[] 表示标量。FP4 使用 u8 打包，没有 torch.float4 参数。W4A8 表示权重 FP4、激活 FP8。

storage 是表格为可读性使用的结构体简写，汇总 golden 中展开的 quant.*、expertN.*、shared.*、query.quant.*、key_cache.quant.* 等字段；这些量化张量由 fixture 生成并随 inputs 保存，不是额外随机生成的独立输入。原始 BF16 输入和低精度存储同时列明。MoE 的 expertN 字段只为本次选中的专家生成。完整展开的字段、dtype 和 small 实际 shape 见同目录 CASE_IO_SCHEMA.json。

每组表格前定义张量 shape 模式；每行 shape 给出该模式的 default 和 small 数值。维度符号仅在所在分组有效；a,b 等向量长度由本组公式定义。该组合完整确定逻辑 shape，物理量化 shape 按下面的规则计算。

## 低精度存储结构

对二维逻辑张量 [R,K]，定义 G=group size、J=ceil(K/G)、Kp=G×J，末尾补零，反量化输出裁剪为 [R,K]。FP4 两个值装入一个字节，先出现的值位于低 nibble。

NVFP4：G=16；packed:u8[R,Kp/2]、block_scale_e4m3:f8e4m3[R,J]、global_multiplier:fp32[]；解码为 E2M1×block_scale/global_multiplier。MXFP4：G=32；packed:u8[R,Kp/2]、scale_ue8m0:u8[R,J]，scale=2^(code−127)，采用锁定上游的 max-bit rounding 策略。

分组 FP8：values:f8e4m3 或 f8e5m2[R,Kp]；scales:fp32[R,J]，或 scale_ue8m0:u8[R,J]。MXFP8 固定 G=32、E4M3 数据、UE8M0 scale，采用 ceil-to-power-of-two。INT8：values:i8[R,Kp]、scales:fp32[R,J]。

二维 block 权重：FP8 values:[N,K]；scale:[ceil(N/128),ceil(K/128)]。量化时内部补齐到 128×128 block，导出 values 裁剪到逻辑 N,K。对应 activation 仍按每行沿 K 分组。普通 BF16 GEMM 也保存 activation.values、weight.values，不带 scale。

量化原语的 G：NVFP4 为 16，其余为 32；GEMM 的 G 与 scale 模式写在对应行。GDN FP8 输入及 Qwen FP8 KV 的 G=32、FP32 scale；DeepSeek sparse MQA 的 NoPE G=64、UE8M0，RoPE 部分保留 BF16。Indexer 的每个 128 维向量共用一个 FP32 scale，query scale 已折入 effective_weight。

## Case list

共 50 行，按计算机制分组。每行包含 case name、函数签名（含 dtype）、shape、description。

### Linear / projection（13）

M,K,N 分别为行数、输入维度、输出维度：x[M,K]、weight[N,K]、y[M,N]。QKV+gate 额外输出 q/gate[M,Hq,D]、k/v[M,Hkv,D]，N=(2Hq+2Hkv)D；按每个 Q head 分出 Q 与 gate。所有 y 和拆分输出均为 FP32。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-flash-prefill-q-lora-fp8-ue8m0`](../deepseek-v4-flash-prefill-q-lora-fp8-ue8m0/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32) | default: M=2048, K=4096, N=1024<br>small: M=7, K=256, N=256 | Query 低秩下投影，4096→1024；不含相邻 norm。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。 [模型算子] |
| [`deepseek-v4-flash-prefill-q-up-fp8-ue8m0`](../deepseek-v4-flash-prefill-q-up-fp8-ue8m0/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32) | default: M=2048, K=1024, N=32768<br>small: M=7, K=256, N=256 | Query 上投影，1024→64×512；不含后续 norm/RoPE。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。 [模型算子] |
| [`linear-fp8-e5m2-w8a8-tails`](../linear-fp8-e5m2-w8a8-tails/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e5m2, W=fp8-e5m2])<br>→ (y: fp32) | default: M=127, K=4096, N=1024<br>small: M=7, K=131, N=37 | 通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。 A=fp8-e5m2，W=fp8-e5m2；A group=32；W group=32；FP8/INT8 scale=FP32；FP32 累加。 [设计变体] |
| [`linear-int8-w8a8-tails`](../linear-int8-w8a8-tails/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=int8, W=int8])<br>→ (y: fp32) | default: M=127, K=4096, N=1024<br>small: M=7, K=131, N=37 | 通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。 A=int8，W=int8；A group=32；W group=32；FP8/INT8 scale=FP32；FP32 累加。 [设计变体] |
| [`linear-mxfp4-fp8-w4a8-tails`](../linear-mxfp4-fp8-w4a8-tails/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=mxfp4])<br>→ (y: fp32) | default: M=127, K=4096, N=1024<br>small: M=7, K=131, N=37 | 通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。 A=fp8-e4m3，W=mxfp4；A group=128；W group=32；scale=UE8M0；FP32 累加。 [设计变体] |
| [`linear-mxfp4-w4a4-tails`](../linear-mxfp4-w4a4-tails/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=mxfp4, W=mxfp4])<br>→ (y: fp32) | default: M=127, K=4096, N=1024<br>small: M=7, K=131, N=37 | 通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。 A=mxfp4，W=mxfp4；A group=32；W group=32；FP32 累加。 [设计变体] |
| [`linear-nvfp4-w4a4-tails`](../linear-nvfp4-w4a4-tails/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=nvfp4, W=nvfp4])<br>→ (y: fp32) | default: M=127, K=4096, N=1024<br>small: M=7, K=131, N=37 | 通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。 A=nvfp4，W=nvfp4；A group=16；W group=16；FP32 累加。 [设计变体] |
| [`qwen3.5-35b-a3b-decode-lm-head-fp8`](../qwen3.5-35b-a3b-decode-lm-head-fp8/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32) | default: M=32, K=2048, N=248320<br>small: M=5, K=128, N=1024 | Decode hidden→词表 logits，2048→248320；不含 softmax/sampling。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。 [设计变体] |
| [`qwen3.5-35b-a3b-decode-o-proj-fp8`](../qwen3.5-35b-a3b-decode-o-proj-fp8/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32) | default: M=32, K=4096, N=2048<br>small: M=5, K=128, N=256 | Decode attention 输出投影，4096→2048。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。 [设计变体] |
| [`qwen3.5-35b-a3b-decode-qkv-gate-fp8-e4m3`](../qwen3.5-35b-a3b-decode-qkv-gate-fp8-e4m3/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32, q: fp32, gate: fp32, k: fp32, v: fp32) | default: M=32, K=2048, N=9216, Hq=16, Hkv=2, D=256<br>small: M=9, K=128, N=384, Hq=4, Hkv=2, D=32 | Qwen decode 的 QKV+output gate 联合投影；Q 与 gate 按 head 拆分。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。 [部署精度] |
| [`qwen3.5-35b-a3b-prefill-qkv-gate-fp8-e4m3`](../qwen3.5-35b-a3b-prefill-qkv-gate-fp8-e4m3/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3])<br>→ (y: fp32, q: fp32, gate: fp32, k: fp32, v: fp32) | default: M=2048, K=2048, N=9216, Hq=16, Hkv=2, D=256<br>small: M=9, K=128, N=384, Hq=4, Hkv=2, D=32 | Qwen prefill 的 QKV+output gate 联合投影；Q 与 gate 按 head 拆分。 A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。 [部署精度] |
| [`qwen3.5-35b-a3b-prefill-qkv-gate-mxfp4`](../qwen3.5-35b-a3b-prefill-qkv-gate-mxfp4/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=mxfp4, W=mxfp4])<br>→ (y: fp32, q: fp32, gate: fp32, k: fp32, v: fp32) | default: M=2048, K=2048, N=9216, Hq=16, Hkv=2, D=256<br>small: M=7, K=128, N=384, Hq=4, Hkv=2, D=32 | Qwen prefill 的 QKV+output gate 联合投影；Q 与 gate 按 head 拆分。 A=mxfp4，W=mxfp4；A group=32；W group=32；FP32 累加。 [设计变体] |
| [`qwen3.5-35b-a3b-prefill-qkv-gate-nvfp4`](../qwen3.5-35b-a3b-prefill-qkv-gate-nvfp4/ref.py) | linear(x: bf16, weight: bf16, storage: Storage[A=nvfp4, W=nvfp4])<br>→ (y: fp32, q: fp32, gate: fp32, k: fp32, v: fp32) | default: M=2048, K=2048, N=9216, Hq=16, Hkv=2, D=256<br>small: M=7, K=128, N=384, Hq=4, Hkv=2, D=32 | Qwen prefill 的 QKV+output gate 联合投影；Q 与 gate 按 head 拆分。 A=nvfp4，W=nvfp4；A group=16；W group=16；FP32 累加。 [设计变体] |

### MoE（6）

T,H,I,E,J 为 token、hidden、intermediate、expert 数、top-k：x[T,H]；logits[T,E]；expert_gate_up[E,2I,H]；expert_down[E,H,I]；shared_gate_up[2I,H]；shared_down[H,I]；Qwen shared_expert_gate[1,H]；DeepSeek correction_bias[E]。weights/expert_ids[T,J]；routed/shared/y[T,H]。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-moe-fp8`](../deepseek-v4-moe-fp8/ref.py) | moe(logits: fp32, correction_bias: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, storage: Storage[A=fp8-e4m3, W=fp8-e4m3; shared A=fp8-e4m3, W=fp8-e4m3])<br>→ (weights: fp32, expert_ids: i32, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=4096, I=2048, E=256, J=6<br>small: T=9, H=256, I=128, E=8, J=6 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 DeepSeek sqrt-softplus top-6，bias 仅影响选择，权重和为 1.5，SwiGLU clamp=10。 Routed: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。Shared: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。 [设计变体] |
| [`deepseek-v4-moe-mxfp4-fp8`](../deepseek-v4-moe-mxfp4-fp8/ref.py) | moe(logits: fp32, correction_bias: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, storage: Storage[A=fp8-e4m3, W=mxfp4; shared A=fp8-e4m3, W=fp8-e4m3])<br>→ (weights: fp32, expert_ids: i32, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=4096, I=2048, E=256, J=6<br>small: T=9, H=256, I=128, E=8, J=6 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 DeepSeek sqrt-softplus top-6，bias 仅影响选择，权重和为 1.5，SwiGLU clamp=10。 Routed: A=fp8-e4m3，W=mxfp4；A group=128；W group=32；scale=UE8M0；FP32 累加。Shared: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。 [模型算子] |
| [`deepseek-v4-moe-nvfp4`](../deepseek-v4-moe-nvfp4/ref.py) | moe(logits: fp32, correction_bias: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, storage: Storage[A=nvfp4, W=nvfp4; shared A=fp8-e4m3, W=fp8-e4m3])<br>→ (weights: fp32, expert_ids: i32, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=4096, I=2048, E=256, J=6<br>small: T=9, H=256, I=128, E=8, J=6 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 DeepSeek sqrt-softplus top-6，bias 仅影响选择，权重和为 1.5，SwiGLU clamp=10。 Routed: A=nvfp4，W=nvfp4；A group=16；W group=16；FP32 累加。Shared: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；scale=UE8M0；FP32 累加。 [设计变体] |
| [`qwen3.5-moe-bf16`](../qwen3.5-moe-bf16/ref.py) | moe(logits: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, shared_expert_gate: fp32, storage: Storage[A=bf16, W=bf16; shared A=bf16, W=bf16])<br>→ (weights: fp32, expert_ids: i64, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=2048, I=512, E=256, J=8<br>small: T=9, H=256, I=128, E=8, J=8 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 Qwen softmax top-8，权重和为 1，shared 分支带 sigmoid gate。 Routed: BF16×BF16；FP32 累加。Shared: BF16×BF16；FP32 累加。 [模型算子] |
| [`qwen3.5-moe-fp8`](../qwen3.5-moe-fp8/ref.py) | moe(logits: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, shared_expert_gate: fp32, storage: Storage[A=fp8-e4m3, W=fp8-e4m3; shared A=fp8-e4m3, W=fp8-e4m3])<br>→ (weights: fp32, expert_ids: i64, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=2048, I=512, E=256, J=8<br>small: T=9, H=256, I=128, E=8, J=8 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 Qwen softmax top-8，权重和为 1，shared 分支带 sigmoid gate。 Routed: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。Shared: A=fp8-e4m3，W=fp8-e4m3；A group=128；W block=128×128；FP8/INT8 scale=FP32；FP32 累加。 [设计变体] |
| [`qwen3.5-moe-nvfp4`](../qwen3.5-moe-nvfp4/ref.py) | moe(logits: fp32, x: bf16, expert_gate_up: bf16, expert_down: bf16, shared_gate_up: bf16, shared_down: bf16, shared_expert_gate: fp32, storage: Storage[A=nvfp4, W=nvfp4; shared A=nvfp4, W=nvfp4])<br>→ (weights: fp32, expert_ids: i64, routed: fp32, shared: fp32, y: bf16) | default: T=128, H=2048, I=512, E=256, J=8<br>small: T=9, H=256, I=128, E=8, J=8 | 包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。 Qwen softmax top-8，权重和为 1，shared 分支带 sigmoid gate。 Routed: A=nvfp4，W=nvfp4；A group=16；W group=16；FP32 累加。Shared: A=nvfp4，W=nvfp4；A group=16；W group=16；FP32 累加。 [设计变体] |

### Router（3）

T,E,J 为 token、expert 数、top-k：logits[T,E]；correction_bias[E]（DeepSeek）；weights/expert_ids[T,J]。Hash fixture 的 input_ids[T]、hash_table[64,J]；64 是合成查表行数，不是模型词表大小。Qwen expert_ids 为 i64，DeepSeek 为 i32。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-router-hash-top6-fp32`](../deepseek-v4-router-hash-top6-fp32/ref.py) | routing(logits: fp32, correction_bias: fp32, input_ids: i64, hash_table: i64)<br>→ (weights: fp32, expert_ids: i32) | default: T=4096, E=256, J=6<br>small: T=13, E=16, J=6 | sqrt(softplus) 得分；选择后用原始得分归一化并乘 1.5。 专家 ID 来自 hash_table；correction_bias 在该选择路径不决定 ID。 [模型算子] |
| [`deepseek-v4-router-sqrtsoftplus-top6-fp32`](../deepseek-v4-router-sqrtsoftplus-top6-fp32/ref.py) | routing(logits: fp32, correction_bias: fp32)<br>→ (weights: fp32, expert_ids: i32) | default: T=4096, E=256, J=6<br>small: T=13, E=16, J=6 | sqrt(softplus) 得分；选择后用原始得分归一化并乘 1.5。 correction_bias 只作用于 top-k 选择。 [模型算子] |
| [`qwen3.5-router-softmax-top8-fp32`](../qwen3.5-router-softmax-top8-fp32/ref.py) | routing(logits: fp32)<br>→ (weights: fp32, expert_ids: i64) | default: T=4096, E=256, J=8<br>small: T=13, E=16, J=8 | Softmax 后取 top-8，重归一化使权重和为 1。 [模型算子] |

### Gated DeltaNet（3）

B,T,Hk,Hv,Dk,Dv 为 batch、名义每序列长度和 head/dim。T=1 时每序列长为 1，否则 length_i=max(1,T−i%3)，U=sum(length_i)。query/key[1,U,Hk,Dk]；value/y[1,U,Hv,Dv]；a/b[U,Hv]；A_log/dt_bias[Hv]；initial_state/final_state[B,Hv,Dv,Dk]；cu_seqlens[B+1]。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`qwen3.5-gdn-decode-bf16-state-fp32`](../qwen3.5-gdn-decode-bf16-state-fp32/ref.py) | gdn(query: bf16, key: bf16, value: bf16, a: bf16, b: bf16, A_log: fp32, dt_bias: fp32, initial_state: fp32, cu_seqlens: i32)<br>→ (y: bf16, final_state: fp32) | default: B=32, T=1, Hk=16, Hv=32, Dk=128, Dv=128, U=32<br>small: B=2, T=1, Hk=2, Hv=4, Dk=32, Dv=32, U=2 | 单 token decode；Q/K L2 norm、gating、递归 delta 更新；输出 BF16，持久状态 FP32。 [模型算子] |
| [`qwen3.5-gdn-prefill-bf16-state-fp32`](../qwen3.5-gdn-prefill-bf16-state-fp32/ref.py) | gdn(query: bf16, key: bf16, value: bf16, a: bf16, b: bf16, A_log: fp32, dt_bias: fp32, initial_state: fp32, cu_seqlens: i32)<br>→ (y: bf16, final_state: fp32) | default: B=1, T=2048, Hk=16, Hv=32, Dk=128, Dv=128, U=2048<br>small: B=2, T=9, Hk=2, Hv=4, Dk=32, Dv=32, U=17 | 变长 packed prefill；Q/K L2 norm、gating、递归 delta 更新；输出 BF16，持久状态 FP32。 [模型算子] |
| [`qwen3.5-gdn-prefill-fp8-input-state-fp32`](../qwen3.5-gdn-prefill-fp8-input-state-fp32/ref.py) | gdn(query: bf16, key: bf16, value: bf16, a: bf16, b: bf16, A_log: fp32, dt_bias: fp32, initial_state: fp32, cu_seqlens: i32, storage: Storage[E4M3/fp32-scale])<br>→ (y: bf16, final_state: fp32) | default: B=1, T=2048, Hk=16, Hv=32, Dk=128, Dv=128, U=2048<br>small: B=2, T=9, Hk=2, Hv=4, Dk=32, Dv=32, U=17 | 变长 packed prefill；Q/K L2 norm、gating、递归 delta 更新；输出 BF16，持久状态 FP32。 Q/K/V 先 E4M3 G=32 量化再解码为 BF16；不是 FP8 状态递推。 [设计变体] |

### Causal convolution（2）

B,C,T 为 batch、通道、长度：x/y[B,C,T]、weight[C,4]、initial_state/final_state[B,C,3]。当前 reference 没有 bias，也未启用卷积后的激活；算子边界是 width=4 的 depthwise causal convolution。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`qwen3.5-causal-conv1d-decode-bf16`](../qwen3.5-causal-conv1d-decode-bf16/ref.py) | convolution(x: bf16, weight: bf16, initial_state: bf16)<br>→ (y: bf16, final_state: bf16) | default: B=1, C=8192, T=1<br>small: B=2, C=32, T=1 | Decode 状态续接，携带前 3 个样本并导出末尾状态。 [模型算子] |
| [`qwen3.5-causal-conv1d-prefill-bf16`](../qwen3.5-causal-conv1d-prefill-bf16/ref.py) | convolution(x: bf16, weight: bf16, initial_state: bf16)<br>→ (y: bf16, final_state: bf16) | default: B=1, C=8192, T=2048<br>small: B=2, C=32, T=11 | Prefill 因果卷积，携带前 3 个样本并导出末尾状态。 [模型算子] |

### Gated GQA attention（5）

B,Q,L,Hq,Hkv,D,P,Kb 为 batch、query 长度、最大 KV 长度、head、dim、page size、在线 softmax 的 K block。R=ceil(L/P)、Np=B×R；query/gate/y[BQ,Hq,D]；key_cache/value_cache[Np,P,Hkv,D]；block_table[B,R]；query_lens/kv_lens[B]。第 i 个序列 KV 长度=max(Q,L−3i)。Q/K 已经完成 norm/RoPE。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`qwen3.5-gated-attn-chunked-prefill-bf16`](../qwen3.5-gated-attn-chunked-prefill-bf16/ref.py) | paged_attention(query: bf16, key_cache: bf16, value_cache: bf16, block_table: i64, query_lens: i32, kv_lens: i64, gate: bf16)<br>→ (y: bf16) | default: B=1, Q=128, L=4096, Hq=16, Hkv=2, D=256, P=16, Kb=128<br>small: B=2, Q=17, L=69, Hq=4, Hkv=2, D=32, P=16, Kb=7 | 带历史 KV 的分块 prefill；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。 [模型算子] |
| [`qwen3.5-gated-attn-decode-paged-bf16`](../qwen3.5-gated-attn-decode-paged-bf16/ref.py) | paged_attention(query: bf16, key_cache: bf16, value_cache: bf16, block_table: i64, query_lens: i32, kv_lens: i64, gate: bf16)<br>→ (y: bf16) | default: B=32, Q=1, L=65536, Hq=16, Hkv=2, D=256, P=16, Kb=128<br>small: B=2, Q=1, L=69, Hq=4, Hkv=2, D=32, P=16, Kb=7 | 单 query 长 KV decode；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。 [模型算子] |
| [`qwen3.5-gated-attn-decode-paged-fp8-kv-bf16`](../qwen3.5-gated-attn-decode-paged-fp8-kv-bf16/ref.py) | paged_attention(query: bf16, key_cache: bf16, value_cache: bf16, block_table: i64, query_lens: i32, kv_lens: i64, gate: bf16, storage: Storage[E4M3/fp32-scale])<br>→ (y: bf16) | default: B=32, Q=1, L=65536, Hq=16, Hkv=2, D=256, P=16, Kb=128<br>small: B=2, Q=1, L=69, Hq=4, Hkv=2, D=32, P=16, Kb=7 | 单 query 长 KV decode，K/V 以 E4M3 G=32 保存；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。 [设计变体] |
| [`qwen3.5-gated-attn-prefill-bf16`](../qwen3.5-gated-attn-prefill-bf16/ref.py) | paged_attention(query: bf16, key_cache: bf16, value_cache: bf16, block_table: i64, query_lens: i32, kv_lens: i64, gate: bf16)<br>→ (y: bf16) | default: B=1, Q=2048, L=2048, Hq=16, Hkv=2, D=256, P=16, Kb=128<br>small: B=2, Q=17, L=17, Hq=4, Hkv=2, D=32, P=16, Kb=7 | 完整 prefill；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。 [模型算子] |
| [`qwen3.5-gated-attn-spec-verify-bf16`](../qwen3.5-gated-attn-spec-verify-bf16/ref.py) | paged_attention(query: bf16, key_cache: bf16, value_cache: bf16, block_table: i64, query_lens: i32, kv_lens: i64, gate: bf16)<br>→ (y: bf16) | default: B=1, Q=8, L=4096, Hq=16, Hkv=2, D=256, P=16, Kb=128<br>small: B=2, Q=8, L=69, Hq=4, Hkv=2, D=32, P=16, Kb=7 | 多 token speculative verification 的因果 attention；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。 [模型算子] |

### Sparse MQA（2）

T,H,D,L,J 为 query token、head、dim、KV 长度、每 query 索引数：query/y[T,H,D]；kv[L,1,D]；indices[T,1,J]；attention_sink[H]。KV 的相同向量用于 K 和 V，indices 中 −1 表示无效槽。FP8 变体分成 NoPE=D−64 与 RoPE=64。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-sparse-mqa-bf16`](../deepseek-v4-sparse-mqa-bf16/ref.py) | sparse_attention(query: bf16, kv: bf16, indices: i32, attention_sink: fp32)<br>→ (y: bf16) | default: T=32, H=64, D=512, L=16384, J=640<br>small: T=5, H=4, D=128, L=67, J=17 | 按外部 indices gather 的稀疏共享 KV attention，包含 attention sink 和无效索引；不执行 indexer/compressor。BF16 KV 数学基线。 [模型算子] |
| [`deepseek-v4-sparse-mqa-fp8-ue8m0-kv`](../deepseek-v4-sparse-mqa-fp8-ue8m0-kv/ref.py) | sparse_attention(query: bf16, kv: bf16, indices: i32, attention_sink: fp32, storage: Storage[E4M3/UE8M0])<br>→ (y: bf16) | default: T=32, H=64, D=512, L=16384, J=640<br>small: T=5, H=4, D=128, L=67, J=17 | 按外部 indices gather 的稀疏共享 KV attention，包含 attention sink 和无效索引；不执行 indexer/compressor。NoPE E4M3/UE8M0，RoPE 64 维 BF16。 [模型算子] |

### FP8 indexer（1）

B,H,D,L,J 为 batch、head、dim、最大 key 长度、top-k：query_fp8[B,H,D]；effective_weight[B,H]；keys_i[L−i,D]；key_scales_i[L−i]；lengths[B]；scores/valid[B,L]；topk_ids[B,J]。索引选择前 mask 无效尾部；导出的 scores 本身仍是上游原始分数。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-indexer-fp8-topk`](../deepseek-v4-indexer-fp8-topk/ref.py) | indexer(query_fp8: f8e4m3, effective_weight: fp32, lengths: i64, keys: List[f8e4m3], key_scales: List[fp32])<br>→ (scores: fp32, valid: bool, topk_ids: i64) | default: B=32, H=64, D=128, L=16384, J=512<br>small: B=3, H=4, D=128, L=37, J=8 | 每 head 的 FP8 query-key dot 经 ReLU 与 head weight 加权归约；变长尾部 mask 后 stable top-k。keys_i 为逻辑 key 列表，fixture 没有构造物理页表。 [模型算子] |

### KV compressor（2）

C 为 compress_ratio，T 为待生成的压缩 token 数。a=2（C=4）或 1（C=128），W=512a、F=aC、S=(T+1)C。state_cache[1,S,2W]；gather_slots[T,F]；positions/kv_slot_mapping[T]；rms_weight[512]；cos_sin_cache[S,64]；packed_kv_cache[1,584T]。输入状态已包含 KV 与 score+APE。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-compressor-c128-fp8-ue8m0`](../deepseek-v4-compressor-c128-fp8-ue8m0/ref.py) | compressor(state_cache: fp32, gather_slots: i64, positions: i64, kv_slot_mapping: i64, rms_weight: fp32, cos_sin_cache: fp32)<br>→ (packed_kv_cache: u8) | default: C=128, T=32, S=4224, out=[1,18688]<br>small: C=128, T=3, S=512, out=[1,1752] | C128，128 槽窗口；per-channel softmax pooling→RMSNorm→NoPE E4M3/UE8M0 与 RoPE BF16。输出 576T 字节 token data + 8T 字节 scale 区，7 个有效 scale 字节/条并保留填充；RoPE cache 由外部提供。 [模型算子] |
| [`deepseek-v4-compressor-c4-fp8-ue8m0`](../deepseek-v4-compressor-c4-fp8-ue8m0/ref.py) | compressor(state_cache: fp32, gather_slots: i64, positions: i64, kv_slot_mapping: i64, rms_weight: fp32, cos_sin_cache: fp32)<br>→ (packed_kv_cache: u8) | default: C=4, T=32, S=132, out=[1,18688]<br>small: C=4, T=3, S=16, out=[1,1752] | C4 overlap，8 槽窗口；per-channel softmax pooling→RMSNorm→NoPE E4M3/UE8M0 与 RoPE BF16。输出 576T 字节 token data + 8T 字节 scale 区，7 个有效 scale 字节/条并保留填充；RoPE cache 由外部提供。 [模型算子] |

### mHC（2）

T,H 为 token、hidden，固定 4 条 residual stream：residual[T,4,H]；fn[24,4H]；hc_scale[3]；hc_base[24]；post_mix[T,4,1]；residual_mix[T,4,4]；layer_input/x[T,H]；post 输出 y[T,4,H]。post fixture 还保存生成混合系数所用 fn/hc_scale/hc_base，它们是准备数据，post 核心只消费 x、residual 和两类 mix。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-mhc-post-bf16`](../deepseek-v4-mhc-post-bf16/ref.py) | mhc(residual: bf16, fn: fp32, hc_scale: fp32, hc_base: fp32, x: bf16, post_mix: fp32, residual_mix: fp32)<br>→ (y: bf16) | default: T=2048, H=4096<br>small: T=7, H=128 | 组合 x×post_mix 与 residual_mix 的转置混合，输出 4 路 residual。 [模型算子] |
| [`deepseek-v4-mhc-pre-bf16`](../deepseek-v4-mhc-pre-bf16/ref.py) | mhc(residual: bf16, fn: fp32, hc_scale: fp32, hc_base: fp32)<br>→ (post_mix: fp32, residual_mix: fp32, layer_input: bf16) | default: T=2048, H=4096<br>small: T=7, H=128 | 4 residual streams；pre 计算归一化投影、sigmoid 系数、20 轮 Sinkhorn 与 layer_input。 [模型算子] |

### Normalization（2）

T,H 为行数和归一化宽度：x/z/y[T,H]；weight 或 weight_delta[H]。gated 版本按一个 value head 的宽度测试，未在行维度显式展开全部 head。固定 epsilon=1e−6。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`qwen3.5-gated-rmsnorm-bf16`](../qwen3.5-gated-rmsnorm-bf16/ref.py) | normalization(x: bf16, weight: fp32, z: bf16)<br>→ (y: bf16) | default: T=2048, H=128<br>small: T=13, H=128 | RMSNorm(x, weight) 后乘 SiLU(z)，最终 BF16。 [模型算子] |
| [`qwen3.5-rmsnorm-bf16`](../qwen3.5-rmsnorm-bf16/ref.py) | normalization(x: bf16, weight_delta: fp32)<br>→ (y: bf16) | default: T=2048, H=2048<br>small: T=13, H=128 | Qwen weight-delta 约定：实际 gamma=1+weight_delta，FP32 归约后输出 BF16。 [模型算子] |

### mRoPE（1）

T,Hq,Hkv,D 为 token、head 和 dim：query/query_rotated[T,Hq,D]；key/key_rotated[T,Hkv,D]；positions_thw[3,T]。仅前 64 个维度旋转，后 D−64 维保留。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`qwen3.5-mrope-interleaved-bf16`](../qwen3.5-mrope-interleaved-bf16/ref.py) | mrope(query: bf16, key: bf16, positions_thw: i64)<br>→ (query_rotated: bf16, key_rotated: bf16) | default: T=2048, Hq=16, Hkv=2, D=256<br>small: T=17, Hq=4, Hkv=2, D=256 | THW interleaved mRoPE，频率分区 [11,11,10]、rotary_dim=64、theta=1e7，NeoX half rotation；fixture 同时含文本与模拟视觉位置。 [模型算子] |

### Clamped SwiGLU（1）

T,I 为 token、intermediate：gate_up[T,2I]、y[T,I]；先沿最后一维拆分 gate/up。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`deepseek-v4-swiglu-clamp-bf16`](../deepseek-v4-swiglu-clamp-bf16/ref.py) | swiglu(gate_up: bf16)<br>→ (y: bf16) | default: T=2048, I=2048<br>small: T=7, I=128 | gate 上界截断 10，up 截断到 [−10,10]；y=SiLU(gate)×up。FP32 中间计算，BF16 输出。 [模型算子] |

### Paged KV I/O（1）

B,Hkv,D,P 为 batch、KV head、dim、page size，每序列预分配 4 页：key_cache/value_cache[4B,P,Hkv,D]；block_table[B,4]；lengths[B]；new_key/new_value[B,Hkv,D]；gathered_key/gathered_value[B,4P,Hkv,D]；valid[B,4P]。length_i=P−1+i，append 后加 1。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`paged-kv-cache-append-gather-bf16`](../paged-kv-cache-append-gather-bf16/ref.py) | cache_io(key_cache: bf16, value_cache: bf16, block_table: i64, lengths: i64, new_key: bf16, new_value: bf16)<br>→ (key_cache: bf16, value_cache: bf16, lengths: i64, gathered_key: bf16, gathered_value: bf16, valid: bool) | default: B=32, Hkv=2, D=256, P=16<br>small: B=4, Hkv=2, D=32, P=16 | 预分配乱序页表，单步 append K/V 后按逻辑顺序 gather；页内/跨页边界；无效容量置零并输出 valid，不模拟 allocator。 [模型算子] |

### Quantization primitives（6）

R,K 为行数、逻辑列数：x/dequantized[R,K]；其余输出按前述 storage 规则。small 的 K=131 刻意覆盖补零尾部，NVFP4 的 Kp=144，其余 Kp=160。

| Case name | 函数签名（含 dtype） | Shape | Description |
|---|---|---|---|
| [`quant-fp8-e4m3-roundtrip-boundaries`](../quant-fp8-e4m3-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (scales: fp32, values: f8e4m3, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | fp8-e4m3 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |
| [`quant-fp8-e5m2-roundtrip-boundaries`](../quant-fp8-e5m2-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (scales: fp32, values: f8e5m2, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | fp8-e5m2 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |
| [`quant-int8-roundtrip-boundaries`](../quant-int8-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (values: i8, scales: fp32, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | int8 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |
| [`quant-mxfp4-roundtrip-boundaries`](../quant-mxfp4-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (packed: u8, scale_ue8m0: u8, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | mxfp4 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |
| [`quant-mxfp8-roundtrip-boundaries`](../quant-mxfp8-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (scale_ue8m0: u8, values: f8e4m3, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | mxfp8 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |
| [`quant-nvfp4-roundtrip-boundaries`](../quant-nvfp4-roundtrip-boundaries/ref.py) | quant_primitive(x: fp32)<br>→ (packed: u8, block_scale_e4m3: f8e4m3, global_multiplier: fp32, dequantized: fp32) | default: R=128, K=4096<br>small: R=7, K=131 | nvfp4 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。 [设计变体] |

## 来源、复现与验收边界

vLLM 固定 commit：3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d；30 个上游参考函数摘录。逐函数来源、哈希和适配见 upstream/SOURCES.json；模型配置 revision/哈希见 upstream/models/LOCK.json。函数体复用与本地组合的分界见各 CASE.source.adaptation。

本库为可选 CPU/CUDA 的 PyTorch reference。原始 CPU 基线的已验证环境为 Python 3.13.5、PyTorch 2.8.0+cpu、NumPy 2.2.6，不需要模型权重、vLLM 安装或 GPU。当前已有 31 项回归通过，50 份 small golden 保存/回读通过，比较最大绝对差为 0。CPU 单文件重构与旧 golden 的输入/输出以零容差比较，50/50 通过。CUDA 路径使用 RTX 5060 Ti 与 PyTorch 2.10.0+cu128，全部 50 个 small case 已执行；结果见 reports/standalone-cuda-save.json 和 reports/standalone-cuda-compare.json。这里的 0 是同后端可复现性结果，不等于 CPU/CUDA 交叉一致性、优化 kernel 或整模型精度已验证；未执行全部 default shape。

参考比较要求 case/实现指纹、shape、seed、输入字节一致；输出 key、shape、dtype 必须完整。FP4 打包字节、FP8 编码、整数/布尔严格相等；普通浮点使用每 case 的 atol=rtol=1e−5。这是参考回归容差，NPU 的累加顺序/舍入契约仍需单独确定。

默认运行 small/CPU；--device cuda 可切换 CUDA，CPU/CUDA golden 分开保存比较，device 记录于 bundle。--full 才使用 default，默认内存估算门槛 2 GiB。超过门槛需选择 small 或明确调整 --max-memory-gib。golden 缺失、损坏、比较超差或空过滤均失败，不静默跳过。变更 case/实现后需要重建 golden。每个 case 的实现指纹覆盖其完整 ref.py；编辑本地算子后需重新生成对应 golden。

在 npu-trace-cases 根目录运行 python verify_all.py --compare-dir golden/small 可比较现有 golden；python <case-name>/ref.py --meta 查看单 case 元数据。每次读取已有 golden 生成本文时，会检查其 case/实现指纹及 small shape；文档重建命令为 python tools/render_case_list.py。

接口字段明细：[CASE_IO_SCHEMA.json](CASE_IO_SCHEMA.json)；来源：[SOURCES.json](../upstream/SOURCES.json)；验证：[回归日志](../reports/regressions.txt)、[golden 比较报告](../reports/small-compare.json)。
