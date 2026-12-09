# NPU 吐字 smoke test

[Qwen3-0.6B BF16](qwen3_0_6b/README.md) 包含完整 prefill / decode 推理链路、24 类独立算子、
真实权重生成入口、逐算子数据导出及 DUT 对拍接口。

该目录有自己的 manifest，独立于根目录现有的 132 个算子 case。根目录 `verify_all.py`
仍验证原矩阵；smoke test 使用 `qwen3_0_6b/verify_ops.py` 和 `qwen3_0_6b/run.py`。
