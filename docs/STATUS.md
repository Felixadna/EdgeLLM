# 进度与恢复

2027-01-01。本轮已完成两个模型的实际交付和独立复核。先读 [最终审计](FINAL_AUDIT.md)、[证据索引](EVIDENCE.md)、[实验记录](BENCHMARK_LOG.md)、[取舍](DECISIONS.md)、[缺陷](BUG_LOG.md) 和 [阶段标准](PROJECT_PLAN.md)。没有发布远端。

| 状态 | 当前范围 |
|---|---|
| VERIFIED | M0、M1、M3、M4、M5、M6、M8，限最终审计列出的实际工作负载 |
| IN_PROGRESS | M2 的全 FP32 严格夹具仍有选词差异。M7 具备实测，外部框架和全矩阵未覆盖 |
| BLOCKED | Nsight Compute 硬件计数器 ERR_NVGPUCTRPERM |
| IMPLEMENTED_UNVERIFIED | GitHub Actions CPU 工作流未在托管 CI 运行 |
| NOT_STARTED | BF16 原生后端、8B、Tensor Core 流水线、Jetson、自动分片选择等 |

从 `python tools/check_evidence.py` 开始核对保存结果。完整复测见 [BUILD](BUILD.md)。scripts/verify.sh 会如实返回原始夹具的失败，scripts/accept.sh 检查限定的验收项目。下一轮优先扩展语料和真实 Prefill 基准，保留失败记录和负收益。