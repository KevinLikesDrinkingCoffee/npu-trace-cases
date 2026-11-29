#!/usr/bin/env python3
"""Render the case reference from metadata and verified, existing small bundles.

Does not run operators or change the catalog/goldens. Exact tensor schemas are
exported alongside the readable document, including all quantization storage.
"""
from pathlib import Path
import argparse
import html
import json
import sys
import re
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from _support.runtime import fingerprint, implementation_fingerprint

DT = {"torch.bfloat16": "bf16", "torch.float32": "fp32", "torch.float8_e4m3fn": "f8e4m3", "torch.float8_e5m2": "f8e5m2", "torch.int64": "i64", "torch.int32": "i32", "torch.int8": "i8", "torch.uint8": "u8", "torch.bool": "bool"}
VARIANT = {"model_operator": "模型算子", "deployment_precision": "部署精度", "npu_design_variant": "设计变体"}

INTRO = '''面向 NPU 架构、编译器/算子开发和验证工程师。本文件说明当前 {total} 个算子/子图 case 的选择依据与输入输出契约，帮助选择验证负载、准备 DUT 数据接口和解释比较结果。依据是当前 manifest、实际 reference 实现和已保存的 small golden；不是整模型性能或任务精度报告。

文档快照：2026-11-29；case schema=2；Qwen3.5 {qwen} 个、DeepSeek-V4 {deepseek} 个、通用低精度/缓存 {generic} 个。表中的 dtype 从 golden 的真实张量读取；default shape 来自 manifest，small shape 对照已保存张量核验。
'''
MOTIVATION = '''我们需要在 NPU 设计阶段，把模型中的真实计算模式转成可复现、可检查的数据与数学契约。case 要能帮助回答：矩阵单元需要支持哪些低精度表示和 scale 粒度，向量单元需要哪些非线性与归约，片上状态和分页缓存应如何读写，以及这些单元组合后能否得到一致结果。

模型侧覆盖 Qwen3.5 的 gated attention、Gated DeltaNet、短卷积、MoE，以及 4B/9B/27B dense FFN 的独立 GEMM 和完整子图；另覆盖 DeepSeek-V4 的稀疏 MQA、压缩 KV、不同 router 和 mHC，使验证范围包含矩阵乘、递归状态、稀疏选择、归约及数据搬运。

精度侧根据当前 NPU 方向排除 FP16，加入 NVFP4、MXFP4、FP8 E4M3FN/E5M2、MXFP8，并补充 INT8。保留 BF16 接口及 FP32 状态/累加，明确低精度存储与计算边界；实际打包字节、scale、舍入和尾块也是验证对象。

参考实现优先采用固定版本的 vLLM native/emulation 与 kernel-test reference。沿用上游数学并记录本地适配，降低从零重写带来的语义漂移。确定性输入、完整输入输出包和失败即非零退出码，使这些 case 可以作为后续 NPU/RTL 对拍的起点。
'''
RULES = '''1. 架构来源可追溯：模型维度来自固定 revision 的 Qwen3.5-35B-A3B、dense 4B/9B/27B 和 DeepSeek-V4-Flash 配置；算子语义关联固定 vLLM commit。dense FFN 通过上游 MLP 的 meta 执行提取实际层的 N/K；M 从上游 GEMM benchmark 取 1/16/128/2048。batch、序列长度和随机数据是选定验证场景，没有标成真实 serving trace。
2. 按计算机制选择：覆盖 GEMM、MoE dispatch/组合、router、递归状态、因果卷积、attention、索引/压缩、归一化、位置编码、激活和缓存 I/O。相同数学仅在精度、规模、阶段或边界行为有区别时拆成独立 case。
3. 精度必须有具体格式：区分 E2M1、E4M3FN、E5M2、UE8M0，以及 group/block/global scale；不能只写“FP4/FP8”。FP16 不入选；BF16 与 FP16 分开处理。
4. 区分来源与扩展：模型算子表示对应的模型计算边界；部署精度表示该部署格式；设计变体用于探索 NPU 精度。后两者以及合成 BF16 基线不能被解释为官方 checkpoint 的全套实际部署。
5. 同时保留 default 与 small：default 固定模型关键维度，采用代表性 serving 长度；small 缩小维度、head、expert 数供 CPU 回归。shape 缩小不代表生产性能。GDN 采用 packed variable-length 布局，不能简单把 batch×tokens 当作真实输入长度。
6. 包含边界与状态：覆盖 prefill/decode、短 query/长 KV、非整组尾块、跨页、乱序页表、mask、量化零值与舍入、状态续接。部分边界由 tests/test_regressions.py 验证，不表示每一个 case 都覆盖所有边界。
7. 每个 case 可独立复现：具备确定 seed、明确输入/输出与量化存储、来源和比较规则。优先复用上游；本地组合、布局和量化策略翻译必须注明。
8. 当前纳入单算子与有限子图：尚未覆盖整模型真实权重评测、TP/EP 通信、完整视觉编码器、sampling、页分配器、ISA/地址映射。Sparse MQA 的 indices 和 compressor 的 RoPE cache 作为外部输入；没有包含完整模型的索引调度与 YaRN 预处理。
'''
CONVENTIONS = '''表格中的函数签名是对当前 fixture 输入/输出的文档化表示，不是新增的 Python API。每个目录的 ref.py 内含算子本体、所需数学/量化函数和 CLI，execute(case, shape) → (inputs, outputs, metrics) 调用同文件的算子实现；可以将单个 ref.py 复制到其他目录直接运行，批量验证也加载各文件的实现。函数名对应 operator；参数名保留 golden 的实际 key。固定配置如 topk、epsilon、compress_ratio 放在 shape 或 description 中。

bf16= torch.bfloat16；fp32= torch.float32；f8e4m3= torch.float8_e4m3fn；f8e5m2= torch.float8_e5m2；i64/i32/i8/u8 对应整数存储；bool 为掩码。[] 表示标量。FP4 使用 u8 打包，没有 torch.float4 参数。W4A8 表示权重 FP4、激活 FP8。

storage 是表格为可读性使用的结构体简写，汇总 golden 中展开的 quant.*、expertN.*、shared.*、query.quant.*、key_cache.quant.* 等字段；这些量化张量由 fixture 生成并随 inputs 保存，不是额外随机生成的独立输入。原始 BF16 输入和低精度存储同时列明。MoE 的 expertN 字段只为本次选中的专家生成。完整展开的字段、dtype 和 small 实际 shape 见同目录 CASE_IO_SCHEMA.json。

每组表格前定义张量 shape 模式；每行 shape 给出该模式的 default 和 small 数值。维度符号仅在所在分组有效；a,b 等向量长度由本组公式定义。该组合完整确定逻辑 shape，物理量化 shape 按下面的规则计算。
'''
STORAGE = '''对二维逻辑张量 [R,K]，定义 G=group size、J=ceil(K/G)、Kp=G×J，末尾补零，反量化输出裁剪为 [R,K]。FP4 两个值装入一个字节，先出现的值位于低 nibble。

NVFP4：G=16；packed:u8[R,Kp/2]、block_scale_e4m3:f8e4m3[R,J]、global_multiplier:fp32[]；解码为 E2M1×block_scale/global_multiplier。MXFP4：G=32；packed:u8[R,Kp/2]、scale_ue8m0:u8[R,J]，scale=2^(code−127)，采用锁定上游的 max-bit rounding 策略。

分组 FP8：values:f8e4m3 或 f8e5m2[R,Kp]；scales:fp32[R,J]，或 scale_ue8m0:u8[R,J]。MXFP8 固定 G=32、E4M3 数据、UE8M0 scale，采用 ceil-to-power-of-two。INT8：values:i8[R,Kp]、scales:fp32[R,J]。

二维 block 权重：FP8 values:[N,K]；scale:[ceil(N/128),ceil(K/128)]。量化时内部补齐到 128×128 block，导出 values 裁剪到逻辑 N,K。对应 activation 仍按每行沿 K 分组。普通 BF16 GEMM 也保存 activation.values、weight.values，不带 scale。

量化原语的 G：NVFP4 为 16，其余为 32；GEMM 的 G 与 scale 模式写在对应行。GDN FP8 输入及 Qwen FP8 KV 的 G=32、FP32 scale；DeepSeek sparse MQA 的 NoPE G=64、UE8M0，RoPE 部分保留 BF16。Indexer 的每个 128 维向量共用一个 FP32 scale，query scale 已折入 effective_weight。
'''

GROUPS = [
 ("linear", "Linear / projection（13）", "M,K,N 分别为行数、输入维度、输出维度：x[M,K]、weight[N,K]、y[M,N]。QKV+gate 额外输出 q/gate[M,Hq,D]、k/v[M,Hkv,D]，N=(2Hq+2Hkv)D；按每个 Q head 分出 Q 与 gate。所有 y 和拆分输出均为 FP32。"),
 ("dense_ffn", "Dense FFN", "M,H,I 分别为 token 数、hidden、intermediate：x[M,H]、gate_up_weight[2I,H]、down_weight[H,I]；输出 gate_up[M,2I]、activated[M,I]、y[M,H] 均为 BF16。TP=1，无 bias；gate_up 沿最后一维先 gate 后 up，调用上游 native SiLU(gate)×up；两段 GEMM 各自量化激活和权重。两段量化存储分别为 gate_up.quant.*、down.quant.*。"),
 ("moe", "MoE（6）", "T,H,I,E,J 为 token、hidden、intermediate、expert 数、top-k：x[T,H]；logits[T,E]；expert_gate_up[E,2I,H]；expert_down[E,H,I]；shared_gate_up[2I,H]；shared_down[H,I]；Qwen shared_expert_gate[1,H]；DeepSeek correction_bias[E]。weights/expert_ids[T,J]；routed/shared/y[T,H]。"),
 ("routing", "Router（3）", "T,E,J 为 token、expert 数、top-k：logits[T,E]；correction_bias[E]（DeepSeek）；weights/expert_ids[T,J]。Hash fixture 的 input_ids[T]、hash_table[64,J]；64 是合成查表行数，不是模型词表大小。Qwen expert_ids 为 i64，DeepSeek 为 i32。"),
 ("gdn", "Gated DeltaNet（3）", "B,T,Hk,Hv,Dk,Dv 为 batch、名义每序列长度和 head/dim。T=1 时每序列长为 1，否则 length_i=max(1,T−i%3)，U=sum(length_i)。query/key[1,U,Hk,Dk]；value/y[1,U,Hv,Dv]；a/b[U,Hv]；A_log/dt_bias[Hv]；initial_state/final_state[B,Hv,Dv,Dk]；cu_seqlens[B+1]。"),
 ("convolution", "Causal convolution（2）", "B,C,T 为 batch、通道、长度：x/y[B,C,T]、weight[C,4]、initial_state/final_state[B,C,3]。当前 reference 没有 bias，也未启用卷积后的激活；算子边界是 width=4 的 depthwise causal convolution。"),
 ("paged_attention", "Gated GQA attention（5）", "B,Q,L,Hq,Hkv,D,P,Kb 为 batch、query 长度、最大 KV 长度、head、dim、page size、在线 softmax 的 K block。R=ceil(L/P)、Np=B×R；query/gate/y[BQ,Hq,D]；key_cache/value_cache[Np,P,Hkv,D]；block_table[B,R]；query_lens/kv_lens[B]。第 i 个序列 KV 长度=max(Q,L−3i)。Q/K 已经完成 norm/RoPE。"),
 ("sparse_attention", "Sparse MQA（2）", "T,H,D,L,J 为 query token、head、dim、KV 长度、每 query 索引数：query/y[T,H,D]；kv[L,1,D]；indices[T,1,J]；attention_sink[H]。KV 的相同向量用于 K 和 V，indices 中 −1 表示无效槽。FP8 变体分成 NoPE=D−64 与 RoPE=64。"),
 ("indexer", "FP8 indexer（1）", "B,H,D,L,J 为 batch、head、dim、最大 key 长度、top-k：query_fp8[B,H,D]；effective_weight[B,H]；keys_i[L−i,D]；key_scales_i[L−i]；lengths[B]；scores/valid[B,L]；topk_ids[B,J]。索引选择前 mask 无效尾部；导出的 scores 本身仍是上游原始分数。"),
 ("compressor", "KV compressor（2）", "C 为 compress_ratio，T 为待生成的压缩 token 数。a=2（C=4）或 1（C=128），W=512a、F=aC、S=(T+1)C。state_cache[1,S,2W]；gather_slots[T,F]；positions/kv_slot_mapping[T]；rms_weight[512]；cos_sin_cache[S,64]；packed_kv_cache[1,584T]。输入状态已包含 KV 与 score+APE。"),
 ("mhc", "mHC（2）", "T,H 为 token、hidden，固定 4 条 residual stream：residual[T,4,H]；fn[24,4H]；hc_scale[3]；hc_base[24]；post_mix[T,4,1]；residual_mix[T,4,4]；layer_input/x[T,H]；post 输出 y[T,4,H]。post fixture 还保存生成混合系数所用 fn/hc_scale/hc_base，它们是准备数据，post 核心只消费 x、residual 和两类 mix。"),
 ("normalization", "Normalization（2）", "T,H 为行数和归一化宽度：x/z/y[T,H]；weight 或 weight_delta[H]。gated 版本按一个 value head 的宽度测试，未在行维度显式展开全部 head。固定 epsilon=1e−6。"),
 ("mrope", "mRoPE（1）", "T,Hq,Hkv,D 为 token、head 和 dim：query/query_rotated[T,Hq,D]；key/key_rotated[T,Hkv,D]；positions_thw[3,T]。仅前 64 个维度旋转，后 D−64 维保留。"),
 ("swiglu", "Clamped SwiGLU（1）", "T,I 为 token、intermediate：gate_up[T,2I]、y[T,I]；先沿最后一维拆分 gate/up。"),
 ("cache_io", "Paged KV I/O（1）", "B,Hkv,D,P 为 batch、KV head、dim、page size，每序列预分配 4 页：key_cache/value_cache[4B,P,Hkv,D]；block_table[B,4]；lengths[B]；new_key/new_value[B,Hkv,D]；gathered_key/gathered_value[B,4P,Hkv,D]；valid[B,4P]。length_i=P−1+i，append 后加 1。"),
 ("quant_primitive", "Quantization primitives（6）", "R,K 为行数、逻辑列数：x/dequantized[R,K]；其余输出按前述 storage 规则。small 的 K=131 刻意覆盖补零尾部，NVFP4 的 Kp=144，其余 Kp=160。"),
]

AXES = {
 "linear": [("M","m"),("K","k"),("N","n"),("Hq","q_heads"),("Hkv","kv_heads"),("D","head_dim")],
 "dense_ffn": [("M","tokens"),("H","hidden"),("I","intermediate")],
 "moe": [("T","tokens"),("H","hidden"),("I","intermediate"),("E","experts"),("J","topk")],
 "routing": [("T","tokens"),("E","experts"),("J","topk")],
 "gdn": [("B","batch"),("T","tokens"),("Hk","key_heads"),("Hv","value_heads"),("Dk","key_dim"),("Dv","value_dim")],
 "convolution": [("B","batch"),("C","channels"),("T","tokens")],
 "paged_attention": [("B","batch"),("Q","query"),("L","kv"),("Hq","q_heads"),("Hkv","kv_heads"),("D","head_dim"),("P","page"),("Kb","block")],
 "sparse_attention": [("T","tokens"),("H","heads"),("D","head_dim"),("L","kv"),("J","topk")],
 "indexer": [("B","batch"),("H","heads"),("D","head_dim"),("L","kv"),("J","topk")],
 "compressor": [("C","compress_ratio"),("T","tokens")],
 "mhc": [("T","tokens"),("H","hidden")],
 "normalization": [("T","tokens"),("H","hidden")],
 "mrope": [("T","tokens"),("Hq","q_heads"),("Hkv","kv_heads"),("D","head_dim")],
 "swiglu": [("T","tokens"),("I","intermediate")],
 "cache_io": [("B","batch"),("Hkv","kv_heads"),("D","head_dim"),("P","page")],
 "quant_primitive": [("R","rows"),("K","cols")],
}

def quant_desc(q):
    a,w=q['activation'],q['weight']
    if a == w == 'bf16': return 'BF16×BF16；FP32 累加'
    if a == w == 'fp32': return 'FP32×FP32；FP32 输入、输出与累加'
    suffix = f"A group={q['activation_group']}；" + (f"W block={q['weight_block']}×{q['weight_block']}" if q['weight_block'] else f"W group={q['weight_group']}")
    modes = '；scale=UE8M0' if q['scale_mode']=='ue8m0' else '；FP8/INT8 scale=FP32' if 'fp8' in a or a=='int8' else ''
    return f"A={a}，W={w}；{suffix}{modes}；FP32 累加"

def description(c):
    op,n=c['operator'],c['name']; out=[]
    if op=='linear':
        if 'workload' in c:
            w=c['workload'];role='gate/up 合并投影，N=2I、K=H' if w['role']=='gate-up' else 'down 投影，N=H、K=I'
            out.append(w['model_key']+' dense FFN '+role+'；TP=1；'+w['m_scenario']+'。N/K 由锁定 vLLM MLP meta 执行提取；M 为上游 benchmark 场景值。独立 GEMM 保留 FP32 输出，完整 FFN 另测 BF16 层间舍入。')
        elif c.get('projection')=='qkv_gate': out.append('Qwen '+c['stage']+' 的 QKV+output gate 联合投影；Q 与 gate 按 head 拆分。')
        elif 'o-proj' in n: out.append('Decode attention 输出投影，4096→2048。')
        elif 'lm-head' in n: out.append('Decode hidden→词表 logits，2048→248320；不含 softmax/sampling。')
        elif 'q-lora' in n: out.append('Query 低秩下投影，4096→1024；不含相邻 norm。')
        elif 'q-up' in n: out.append('Query 上投影，1024→64×512；不含后续 norm/RoPE。')
        else: out.append('通用低精度 GEMM；default 的 M=127，small 的 K=131/N=37 覆盖非对齐尾块。')
        out.append(quant_desc(c['quantization'])+'。')
    elif op=='dense_ffn':
        out.append(c['workload']['model_key']+' dense FFN：gate/up GEMM → BF16 → 上游 native SiLU×up → down 激活再量化 → down GEMM → BF16。无 router/shared expert/residual；保留 native BF16 SiLU 舍入，不保证 fused kernel 逐位一致。'+c['workload']['m_scenario']+'；TP=1。')
        out.append(quant_desc(c['quantization'])+'。')
    elif op=='moe':
        out.append('包含 routed/shared expert 的 gate/up/down、激活、第二次量化和加权合并；GEMM 之间有 BF16 舍入，不包含 decoder residual。')
        out.append('Qwen softmax top-8，权重和为 1，shared 分支带 sigmoid gate。' if c['model_family']=='qwen3.5' else 'DeepSeek sqrt-softplus top-6，bias 仅影响选择，权重和为 1.5，SwiGLU clamp=10。')
        out.append('Routed: '+quant_desc(c['quantization'])+'。Shared: '+quant_desc(c['shared_quantization'])+'。')
    elif op=='routing':
        out.append('Softmax 后取 top-8，重归一化使权重和为 1。' if c['model_family']=='qwen3.5' else 'sqrt(softplus) 得分；选择后用原始得分归一化并乘 1.5。')
        if c['model_family']=='deepseek-v4':out.append('专家 ID 来自 hash_table；correction_bias 在该选择路径不决定 ID。' if c.get('hash_routing') else 'correction_bias 只作用于 top-k 选择。')
    elif op=='gdn':
        out.append(('单 token decode' if c['stage']=='decode' else '变长 packed prefill')+'；Q/K L2 norm、gating、递归 delta 更新；输出 BF16，持久状态 FP32。')
        if c.get('input_quantization'):out.append('Q/K/V 先 E4M3 G=32 量化再解码为 BF16；不是 FP8 状态递推。')
    elif op=='convolution':out.append(('Decode 状态续接' if c['stage']=='decode' else 'Prefill 因果卷积')+'，携带前 3 个样本并导出末尾状态。')
    elif op=='paged_attention':
        out.append({'prefill':'完整 prefill','chunked-prefill':'带历史 KV 的分块 prefill','decode-paged':'单 query 长 KV decode','decode-paged-fp8-kv':'单 query 长 KV decode，K/V 以 E4M3 G=32 保存','spec-verify':'多 token speculative verification 的因果 attention'}[c['stage']]+'；随机物理页；含自身 causal 对角线和 sigmoid 输出门控，FP32 softmax/累加。')
    elif op=='sparse_attention':out.append('按外部 indices gather 的稀疏共享 KV attention，包含 attention sink 和无效索引；不执行 indexer/compressor。'+('NoPE E4M3/UE8M0，RoPE 64 维 BF16。' if c.get('kv_quantization') else 'BF16 KV 数学基线。'))
    elif op=='indexer':out.append('每 head 的 FP8 query-key dot 经 ReLU 与 head weight 加权归约；变长尾部 mask 后 stable top-k。keys_i 为逻辑 key 列表，fixture 没有构造物理页表。')
    elif op=='compressor':out.append(('C4 overlap，8 槽窗口' if c['shapes']['default']['compress_ratio']==4 else 'C128，128 槽窗口')+'；per-channel softmax pooling→RMSNorm→NoPE E4M3/UE8M0 与 RoPE BF16。输出 576T 字节 token data + 8T 字节 scale 区，7 个有效 scale 字节/条并保留填充；RoPE cache 由外部提供。')
    elif op=='mhc':out.append('4 residual streams；pre 计算归一化投影、sigmoid 系数、20 轮 Sinkhorn 与 layer_input。' if c['mhc_stage']=='pre' else '组合 x×post_mix 与 residual_mix 的转置混合，输出 4 路 residual。')
    elif op=='normalization':out.append('RMSNorm(x, weight) 后乘 SiLU(z)，最终 BF16。' if c.get('gated') else 'Qwen weight-delta 约定：实际 gamma=1+weight_delta，FP32 归约后输出 BF16。')
    elif op=='mrope':out.append('THW interleaved mRoPE，频率分区 [11,11,10]、rotary_dim=64、theta=1e7，NeoX half rotation；fixture 同时含文本与模拟视觉位置。')
    elif op=='swiglu':out.append('gate 上界截断 10，up 截断到 [−10,10]；y=SiLU(gate)×up。FP32 中间计算，BF16 输出。')
    elif op=='cache_io':out.append('预分配乱序页表，单步 append K/V 后按逻辑顺序 gather；页内/跨页边界；无效容量置零并输出 valid，不模拟 allocator。')
    elif op=='quant_primitive':out.append(c['format']+' 量化/反量化；保存实际 values/packed、scale 与 dequantized；零行、含舍入测试值的行和 K 尾块。量化误差为诊断，不是 golden 比较容差。')
    return ' '.join(out)+' ['+VARIANT[c['variant']]+']'

def shape_text(c):
    rows=[]
    for p in ('default','small'):
        s=c['shapes'][p]; pairs=[f'{a}={s[k]}' for a,k in AXES[c['operator']] if k in s]
        if c['operator']=='gdn': pairs.append('U='+str(sum(1 if s['tokens']==1 else max(1,s['tokens']-i%3) for i in range(s['batch']))))
        if c['operator']=='compressor': pairs.extend(['S='+str((s['tokens']+1)*s['compress_ratio']), 'out=[1,'+str(584*s['tokens'])+']'])
        rows.append(p+': '+', '.join(pairs))
    return '\n'.join(rows)

def storage_type(c):
    if c['operator'] in ('linear','moe','dense_ffn'):
        q=c['quantization'];label='A='+q['activation']+', W='+q['weight']
        if c['operator']=='moe':
            s=c['shared_quantization'];label+='; shared A='+s['activation']+', W='+s['weight']
        return 'Storage['+label+']'
    return 'Storage[E4M3/UE8M0]' if c['operator']=='sparse_attention' else 'Storage[E4M3/fp32-scale]'

def signature(c,b):
    core=[(k,v) for k,v in b['inputs'].items() if '.' not in k]
    if c['operator']=='indexer':
        core=[(k,v) for k,v in core if not re.match(r'(keys|key_scales)_\d+',k)]
        extra=['keys: List[f8e4m3]', 'key_scales: List[fp32]']
    else:extra=[]
    args=[k+': '+DT[str(v.dtype)] for k,v in core]+extra
    if len(core)!=len(b['inputs']) and c['operator']!='indexer': args.append('storage: '+storage_type(c))
    outs=[k+': '+DT[str(v.dtype)] for k,v in b['outputs'].items()]
    return c['operator']+'('+', '.join(args)+')\n→ ('+', '.join(outs)+')'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--xml',type=Path);args=ap.parse_args()
    cases=json.loads((ROOT/'manifest.json').read_text());schemas=[];rows={}
    for c in cases:
        b=torch.load(ROOT/'golden/small'/f"{c['name']}.pt",map_location='cpu',weights_only=True)
        assert b['case_fingerprint']==fingerprint(c) and b['implementation_fingerprint']==implementation_fingerprint(c),c['name']
        assert b['shape']==c['shapes']['small'] and b['profile']=='small'
        schema={k:b[k] for k in ('case_name','case_fingerprint','implementation_fingerprint','profile','shape','seed','device','torch_version')}
        for side in ('inputs','outputs'):
            schema[side]={k:{'dtype':str(v.dtype),'shape':list(v.shape)} for k,v in b[side].items()}
        schemas.append(schema)
        rows[c['name']]=[c['name'],signature(c,b),shape_text(c),description(c)]
    docdir=ROOT/'docs';docdir.mkdir(exist_ok=True)
    (docdir/'CASE_IO_SCHEMA.json').write_text(json.dumps(schemas,ensure_ascii=False,indent=2)+'\n')
    blocks=[]
    def section(title,text):
        blocks.append(('h1',title))
        for p in text.strip().split('\n\n'):blocks.append(('p',p))
    counts=Counter(c['model_family'] for c in cases)
    intro=INTRO.format(total=len(cases),qwen=counts['qwen3.5'],deepseek=counts['deepseek-v4'],generic=counts['generic'])
    blocks.extend(('p',p) for p in intro.strip().split('\n\n'))
    section('Motivation',MOTIVATION);section('选择规则',RULES)
    section('函数签名、dtype 与 shape 的阅读约定',CONVENTIONS)
    section('低精度存储结构',STORAGE)
    section('模型 GEMM 与 dense FFN 来源', '新增的 58 个 GEMM 和 24 个 dense FFN 来源于 Qwen3.5-4B/9B/27B 的真实层定义，包含 BF16、E4M3、NVFP4 W4A4、MXFP4/FP8 W4A8；9B 的独立 GEMM 额外覆盖 FP32、E5M2、INT8、MXFP8、MXFP4 W4A4。27B E4M3 对应官方 FP8 配置，其他非 BF16 格式按设计变体标记。shape 推导、来源、覆盖矩阵和运行方法见 docs/WORKLOADS.md；机器可读证据见 upstream/workloads/dense_ffn.json。')
    section('Case list',f'共 {len(cases)} 行，按计算机制分组。每行包含 case name、函数签名（含 dtype）、shape、description。')
    allnames=[]
    for op,title,definition in GROUPS:
        selected=[c for c in cases if c['operator']==op];allnames.extend(c['name'] for c in selected)
        title=re.sub(r'（\d+）$', '', title)+f'（{len(selected)}）'
        blocks.extend([('h2',title),('p',definition)])
        blocks.append(('table',[rows[c['name']] for c in selected]))
    assert len(allnames)==len(cases) and set(allnames)==set(rows)
    section('来源、复现与验收边界', '''vLLM 固定 commit：3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d；31 个上游参考函数摘录。逐函数来源、哈希和适配见 upstream/SOURCES.json；模型配置 revision/哈希见 upstream/models/LOCK.json。函数体复用与本地组合的分界见各 CASE.source.adaptation。

本库为可选 CPU/CUDA 的 PyTorch reference。CPU 验证环境为 Python 3.13.5、PyTorch 2.8.0+cpu、NumPy 2.2.6，不需要模型权重、vLLM 安装或 GPU。回归结果见 reports/regressions.txt；全部活动 case 的 small golden 保存/回读结果见 reports/small-save.json、reports/small-compare.json。CUDA 路径使用 RTX 5060 Ti 与 PyTorch 2.10.0+cu128，结果见 reports/standalone-cuda-save.json 和 reports/standalone-cuda-compare.json。这里的比较是同后端可复现性，不等于 CPU/CUDA 交叉一致性、优化 kernel 或整模型精度已验证；未执行全部 default shape。

参考比较要求 case/实现指纹、shape、seed、输入字节一致；输出 key、shape、dtype 必须完整。FP4 打包字节、FP8 编码、整数/布尔严格相等；普通浮点使用每 case 的 atol=rtol=1e−5。这是参考回归容差，NPU 的累加顺序/舍入契约仍需单独确定。

默认运行 small/CPU；--device cuda 可切换 CUDA，CPU/CUDA golden 分开保存比较，device 记录于 bundle。--full 才使用 default，默认内存估算门槛 2 GiB。超过门槛需选择 small 或明确调整 --max-memory-gib。golden 缺失、损坏、比较超差或空过滤均失败，不静默跳过。变更 case/实现后需要重建 golden。每个 case 的实现指纹覆盖其完整 ref.py；编辑本地算子后需重新生成对应 golden。

在 npu-trace-cases 根目录运行 python verify_all.py --compare-dir golden/small 可比较现有 golden；python <case-name>/ref.py --meta 查看单 case 元数据。每次读取已有 golden 生成本文时，会检查其 case/实现指纹及 small shape；文档重建命令为 python tools/render_case_list.py。''')
    title='NPU 验证 Case List：Motivation、选择规则与接口定义'
    md=['# '+title,''];xml=['<title>'+html.escape(title)+'</title>']
    for typ,data in blocks:
        if typ=='table':
            md+=['| Case name | 函数签名（含 dtype） | Shape | Description |','|---|---|---|---|']
            xml.append('<table><colgroup><col width="200"/><col width="300"/><col width="220"/><col width="300"/></colgroup><thead><tr>')
            xml.extend('<th><p>'+h+'</p></th>' for h in ('Case name','函数签名（含 dtype）','Shape','Description'))
            xml.append('</tr></thead><tbody>')
            for row in data:
                mrow=[f'[`{row[0]}`](../{row[0]}/ref.py)']+[x.replace('|','\\|').replace('\n','<br>') for x in row[1:]]
                md.append('| '+' | '.join(mrow)+' |')
                xml.append('<tr>'+''.join('<td><p>'+html.escape(x).replace('\n','<br/>')+'</p></td>' for x in row)+'</tr>')
            xml.append('</tbody></table>');md.append('')
        else:
            md.extend([('#'*(2 if typ=='h1' else 3)+' ' if typ!='p' else '')+data,''])
            xml.append('<'+typ+(' seq="auto"' if typ!='p' else '')+'>'+html.escape(data).replace('\n','<br/>')+'</'+typ+'>')
    md+=['接口字段明细：[CASE_IO_SCHEMA.json](CASE_IO_SCHEMA.json)；来源：[SOURCES.json](../upstream/SOURCES.json)；验证：[回归日志](../reports/regressions.txt)、[golden 比较报告](../reports/small-compare.json)。','']
    (docdir/'CASE_LIST.md').write_text('\n'.join(md))
    if args.xml:
        xml.extend(['<h1 seq="auto">可下载附件与上游版本</h1>',
                    f'<p>附件为本文本地 Markdown 版本，以及 {len(cases)} 个 case 展开的全部 small 输入输出字段、dtype 和 shape。</p>',
                    '<source path="@./docs/CASE_LIST.md" name="NPU_CASE_LIST.md"/>',
                    '<source path="@./docs/CASE_IO_SCHEMA.json" name="NPU_CASE_IO_SCHEMA.json"/>',
                    '<p><a href="https://github.com/vllm-project/vllm/tree/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d">固定版本 vLLM 源码</a></p>'])
        args.xml.write_text('\n'.join(xml)+'\n')
    print(json.dumps({'cases':len(cases),'tables':len(GROUPS),'schema_tensors':sum(len(s['inputs'])+len(s['outputs']) for s in schemas),'markdown':str(docdir/'CASE_LIST.md'),'xml':str(args.xml) if args.xml else None},ensure_ascii=False))

if __name__=='__main__':main()
