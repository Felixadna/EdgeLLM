# 最终验收与发布边界

**结论**　可作为单卡推理系统研究项目展示。两个真实模型均已通过本轮约定的精度匹配检查，支持中文 CLI 和本机 HTTP。保留 FP32 严格夹具、默认 cuBLAS 归约的差异和未覆盖项。尚无独立第三方评审，本页为开发后切换到审查模式的复核。

## 各阶段

| 阶段 | 状态 | 证据和范围 |
|---|---|---|
| M0 工程 | VERIFIED | Linux 干净构建、[4/4 CTest](../evidence/runs/accept.log)、[CPU Debug](../evidence/runs/san-final.log)、[Windows](../evidence/runs/windows-smoke.log) |
| M1 模型 | VERIFIED | 两个指定版本，FP16、W4 g64/g128、中文问答及 [多轮与种子复现](../evidence/runs/cli-check.json) |
| M2 数值 | IN_PROGRESS | [同精度对照](CORRECTNESS_REPORT.md)通过，严格 FP32 小模型 Top-1 尚有差异 |
| M3 CUDA | VERIFIED | [6 版 GEMM](gemm.csv)、[W4](w4.csv)、[融合与注意力](ops.csv)。实验 GEMM 保留在基准程序 |
| M4 量化 | VERIFIED | 对称分组、压缩、显式/融合/混合、[314 位置评分](../evidence/runs/quality4.json) |
| M5 KV 和图 | VERIFIED | [批次与前缀](../evidence/runs/accept.log)、[写时复制 Memcheck](../evidence/runs/cow.log)、[图调用](../evidence/runs/graph.txt) |
| M6 接口 | VERIFIED | [动态请求和回收](../evidence/runs/http-final.log)，仅本机贪心子集 |
| M7 性能 | IN_PROGRESS | [两模型扫描](PERFORMANCE_REPORT.md)，硬件计数器 BLOCKED，外部引擎对比 NOT RUN |
| M8 交付 | VERIFIED | 源码包、[复核入口](EVIDENCE.md)、双语说明、许可证、[简历草稿](RESUME_CN.md)。未发布 |

VERIFIED 仅适用于表中列出的测试范围。性能样本包含预热、复测和负面结果。报告中依配置挑选可比样本，保留原始输入参数和全部单步间隔。

## 18 项检查

| 编号 | 验收问题 | 结论与证据 |
|---:|---|---|
| 1 | 新目录构建 | 新建 build-accept 配置并编译，4/4，通过 [验收脚本](../scripts/accept.sh)。新物理机器和 Docker 镜像未额外验证 |
| 2 | 真实模型 | 官方两版检查点，0.6B 单文件、4B 三分片，摘要和准备方法见 [BUILD](BUILD.md) |
| 3 | 文本表现 | [4B 生成](../evidence/runs/text4.log)包含正确中文问答。0.6B 有事实错误，不保证通用回答质量 |
| 4 | 自研模块 | C++ 前向、内存生命周期、分页、CUDA 内核、量化格式和测试系统，见[贡献边界](PROJECT_CONTRIBUTIONS.md) |
| 5 | 三方组件 | CUDA Driver、NVRTC、cuBLAS、PCRE2、Unicode 系统库、Python 转换和参考组件，见[声明](../THIRD_PARTY_NOTICES) |
| 6 | 真实 CUDA 路径 | [Engine::forward](../include/edge/model.hpp) 直接调 RMS、Q/K 旋转、KV 写入、GQA、SwiGLU 等。Nsight Systems 观测 w4vec、gqa、merge_gqa |
| 7 | 自研核性能 | M=1、N=4096、K=2560，g128 向量融合 7.27 µs，标量 15.00 µs，见[微基准](CUDA_OPTIMIZATION.md) |
| 8 | 成熟实现差距 | 同形状密集 FP16 GEMV 13.31 µs，存储格式不同。M=32 时自研最佳密集 GEMM 仅达 cuBLAS 约 14.7% |
| 9 | 权重降幅 | [0.6B / 4B g128](PERFORMANCE_REPORT.md) 为 54.84% / 67.04%，未混入上下文内存 |
| 10 | 精度损失 | [4B 回归集](CORRECTNESS_REPORT.md) FP16 37.24 → g128 44.21。22 个位置相对 FP16 改变 3 个首选词 |
| 11 | 解码 | 4B B1、输入 128、输出 32，Graph 和 8 路分片下 92.54 → 174.02 token/s。大批结果不同 |
| 12 | 分页正确性 | 六组单行导出逐位一致，多行参考按相对误差验证。[独立测试](../tests/operators.cpp)包含随机页表、空分片及部分填充 |
| 13 | 回收安全性 | 10,000 次页池循环、耗尽回滚、取消、分叉、重用、HTTP 结束后 64 页全部归还。未做无限时压力验证 |
| 14 | Graph 价值 | [4B 单分片](4B.csv) FP16 69.86 → 71.69 token/s。另有捕获成本。基线开关逐次 token ID 通过脚本比较 |
| 15 | 完整生成 | 4B 同一主表配置总吞吐 87.73 → 142.25 token/s，TTFT 29.72 → 46.77 ms，不含模型加载和网络 |
| 16 | 不足 | 串行 Prefill 接纳、全 logits 回传、长上下文预填充成本、有限语料、无服务鉴权。详见[问题记录](BUG_LOG.md) |
| 17 | 可写简历 | [四条草稿](RESUME_CN.md)仅列已测技术结果，需按个人实际参与程度使用 |
| 18 | 后续 | 扩展公开语料，补成熟 W4 和注意力对照，在可访问计数器的机器上复测。优先分析 Prefill 和大批量性能 |

## 剩余范围

- **BLOCKED**　Nsight Compute 硬件性能计数器。理论占用率保留为设备 API 估计。未更改驱动、权限或宿主机设置。
- **NOT RUN**　FlashInfer、FlashAttention、Marlin、llama.cpp 同条件速度对比，完整 PyTorch 端到端性能对照，4B 的 16K 输入，所有规格的笛卡尔积，标准大语料评测，生产级长稳压测，进程级瞬时显存峰值。CI 文件已提供，远端 CI 未触发。
- **NOT_STARTED**　原生 BF16 计算、8B、KV 量化、Jetson、多 GPU、Tensor Core 专门流水线、自动前缀索引与自动选择 Split-KV 分片数。BF16 输入会转换为 FP16。没有把普通分组权重量化称为 AWQ 或 GPTQ。
- **已知差异**　严格 FP32 夹具和默认归约对照详见 [BUG_LOG](BUG_LOG.md)。这两个诊断的非零结果不计为通过。部分高级选项不具备普适性能收益。

## 交付检查

检查源码权重边界、设备分配与释放、共享尾页、流同步、参考精度、性能口径、发布文件列表及敏感字段。独立记录格式选择与失败病例。仓库不含模型权重、SSH 信息、ASR 内部数据、构建缓存或可执行文件。私有工作目录保留可运行模型和本机产物。