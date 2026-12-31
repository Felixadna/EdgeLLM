# EdgeLLM｜C++/CUDA 大语言模型推理与算子优化引擎

- 基于 C++17、CUDA Driver API 和 cuBLAS 构建 Qwen3-0.6B/4B 推理运行时，实现分片权重转换、原生 BPE、分块 Prefill 和增量解码。4B 在固定 22 个位置核对 435 处张量，同精度参考的 Top-1 全部一致。
- 编写融合 Add + RMSNorm、Q/K RoPE、SwiGLU 和向量化 INT4 GEMV。RTX 4090 上，4096 × 2560、M=1、g128 的融合 GEMV 中位耗时从逐字节读取的 15.00 µs 降至 7.27 µs。
- 实现分组对称 INT4 与 W4A16 混合执行。4B 权重从 8.04 GB 降至 2.65 GB。4090 单请求 128 输入、32 输出时，解码从 FP16 的 92.54 提升至 174.02 token/s，314 个目标 token 的回归集困惑度由 37.24 升至 44.21。
- 实现分页 GQA、共享前缀写时复制、Split-KV 和 CUDA Graph。在 4090 上固定 4B FP16、单请求 512 输入、128 输出、Graph 开启，1 路改为 16 路 Split-KV 后解码从 28.38 提升至 82.04 token/s。

以上四条为项目级草稿。项目含既有原型与 AI 辅助开发，使用前按[贡献边界](PROJECT_CONTRIBUTIONS.md)确认本人实际负责的内容。未改动现有正式简历。