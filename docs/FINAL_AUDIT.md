# EdgeLLM 最终总验收报告

**结论 A，达到单卡推理研发项目的求职展示和正式交付标准。冻结 v1.0.0。** 验收范围为指定版本的 Qwen3-0.6B 和 Qwen3-4B、CUDA 12、单 GPU、本地服务。严格 FP32 夹具仍有排名差异，量化有损，大批解码和长输入首字仍有瓶颈。未宣称生产就绪、全部测试通过或个人独立编写全部源码。

以下记录反映 v1.0.0 本地验收时的状态，后续 GitHub 分发见[发布审计](DISTRIBUTION.md)。基线为 6386717。复核了原任务书、Git 历史、阶段计划、设计决策、缺陷和全部 108 个历史证据文件。新增 C++/CUDA 源在 57be913 独立克隆构建，后续补充 Python 流式读取和发布材料。历史 4090 证据与新增 3060 实验分开。未重新启用或释放云实例，未推送 GitHub。

[执行图](ARCHITECTURE.md) · [逐算子表与消融](KERNEL_AUDIT.md) · [数值判据](CORRECTNESS_REPORT.md) · [排名与精度诊断](DIAGNOSTICS.md) · [性能主表](PERFORMANCE_REPORT.md) · [本机补测](LAPTOP.md) · [四条简历](RESUME_FINAL_CN.md) · [逐条证据](RESUME_FINAL_EVIDENCE.md) · [发布说明](../RELEASE_NOTES.md)

## 1　逐项验收

VERIFIED 指指定范围已有运行证据。IMPLEMENTED_UNVERIFIED 指有代码而验证不完整。PARTIAL 指只达到部分目标。NOT_IMPLEMENTED 指无实现。BLOCKED 指受外部条件阻塞。旧日志中的历史状态保留原貌。

| 范围 | 状态 | 事实与证据 |
|---|---|---|
| M0，C++17、CMake、Debug/Release、CPU 测试、GPU 冒烟、脚本、Git 和依赖配置 | VERIFIED | [Linux CTest 4/4](../evidence/runs/accept.log)、[Debug 消毒器](../evidence/runs/san-final.log)、[Windows 独立克隆](../evidence/final/clone.log)。采用等价自测程序，未使用 GoogleTest |
| Tensor、TensorView、Shape、DataType、GPU Buffer、分配与 Workspace | VERIFIED | [model.hpp](../include/edge/model.hpp)、[gpu.hpp](../include/edge/gpu.hpp)。二维矩阵与分组 scale，Buffer 独占、可移动，GPU 跟踪 live/peak。引擎按上限预分配和复用 |
| Stride、Device、CPU Buffer、通用 Allocator/MemoryPool、日志 | PARTIAL | 物理行距由 K 和编码决定，页表和 KV 使用显式步长。设备由单 GPU 上下文确定，CPU 暂存用 vector，显存直接分配和 KV 专用页池。无任意步长、多设备统一张量、通用缓存分配器或完整日志框架。已有 JSON、CSV 与错误输出 |
| RAII、页租约、流、错误与边界 | VERIFIED | [core](../tests/core.cpp)、[页池](../tests/pages.cpp)、[泄漏](../evidence/runs/leaks.log)。按请求、引擎、模型、GPU 顺序释放。形状、部分乘法、编码、EOF、容量和重复请求检查。未对设备故障做全事务承诺 |
| M1，config、分片、权重映射与两种 Qwen3 | VERIFIED | [转换器](../tools/convert.py)离线解析 JSON 与 F16/BF16/F32 SafeTensors，C++ 校验头、维度和布局并按块上传。输入 BF16 转 FP16。[新旧七份产物](../evidence/final/roundtrip.json)一致 |
| 原生分词、编码与解码、聊天、流式生成 | VERIFIED | [Tokenizer](../include/edge/tokenizer.hpp)、[CLI](../apps/cli.cpp)、[中文实测](../evidence/runs/windows4.log)、[双轮与随机种子](../evidence/runs/cli-check.json)。Greedy、Temperature、Top-K、Top-P、EOS、长度上限，交互重编历史 |
| Transformer 全前向、Prefill、Decode | VERIFIED | [Engine::forward](../include/edge/model.hpp)。Embedding、RMS、Q/K/V、Q/K Norm、RoPE、因果 GQA、O、残差、Post Norm、Gate/Up、SwiGLU、Down、残差、Final Norm、LM Head 与主机采样。独立 head_dim 和共享权重处理 |
| M2，逐层导出、连续与增量、单块与分块、错误权重/布局 | VERIFIED | [逐层](CORRECTNESS_REPORT.md)、[多请求与增量](../tests/batch.cpp)、[非法格式](../tests/invalid.py)、[分片头](../tests/headers.py)。同精度六组零首选差异，含非有限、相对误差、余弦与 Top-K。不能检测所有形状相同的错误参数 |
| 严格 FP32 小夹具 | PARTIAL | [原失败](../evidence/runs/toy.log)与[本机定位](DIAGNOSTICS.md)。两种布局同一位置翻转，舍入参考复现，没有改断言 |
| M3，GEMM V0–5、密集 GEMV、W4 与融合核 | VERIFIED | [逐核矩阵](KERNEL_AUDIT.md)列出入口、正确性、独立计时、库对照、模型接入及瓶颈。实验密集核、独立 softmax/silu 不进入模型。其余内核按配置执行 |
| 所有核均有成熟库和独立端到端对照 | PARTIAL | cuBLAS 对照覆盖矩阵计算。Embedding 与归约辅助函数无独立计时。未跑成熟 W4、FlashAttention、FlashInfer、llama.cpp 和完整 Transformers 速度横评 |
| M4，分组 g64/g128、scale、打包、融合与显式路径 | VERIFIED | [格式](QUANTIZATION.md)、[W4 原始数据](../evidence/runs/w4-strict.csv)、[分派](KERNEL_AUDIT.md)。组尾补零、零组、最近偶数和按行偏移码，逐层七种投影。单请求解码融合，预填充可混合 |
| 专用预排列与自动后端选择 | PARTIAL | 按运行次序和 K 维物理打包，同布局字节与向量读取。按 M、K 和模式选择，无 tile 交织布局消融或自动调优 |
| 拟合和保留投影 | VERIFIED | [314 个目标与权重误差](DIAGNOSTICS.md)。仅限重构和评分，未取代速度基线 |
| 拟合与保留投影的全套中间张量、所有设备速度 | IMPLEMENTED_UNVERIFIED | 仅原三种格式有完整真实模型逐层审计。新变体不可引用 4090 的旧吞吐 |
| M5，连续/分页 KV、页表、请求隔离、回收、异常、前缀与写时复制 | VERIFIED | [原理](ATTENTION.md)、[10,000 次循环](../evidence/final/clone.log)、[COW Memcheck](../evidence/runs/cow.log)。显式前缀 fork、耗尽预检、跨页与复用通过 |
| GQA、Online Softmax、Split-KV、稳定归并、长上下文 | VERIFIED | [随机物理页 CPU 对照](../tests/operators.cpp)、[4B 8192 输入](../evidence/runs/sweep-4B/long128.csv)。连续和分页共享同一核，另有独立数值参考 |
| CUDA Graph capture/replay、动态页表、固定地址、按批大小缓存 | VERIFIED | [时间线摘录](../evidence/runs/graph.txt)、[批次检查](../evidence/final/clone.log)。追踪和分块预填充使用 eager，固定批的不同位置和页表可重放 |
| Graph 捕获异常自动回退 | IMPLEMENTED_UNVERIFIED | [Engine::run](../include/edge/model.hpp)有捕获失败分支，未故意注入失败，不能推断所有驱动错误可恢复 |
| M6，SDK、CLI、队列、HTTP、SSE、取消、动态批解码 | VERIFIED | [调度器](../tools/server.py)、[worker](../apps/worker.cpp)、[并发与错误请求](../tests/http_test.py)。队列 64，串行接纳，解码同一次前向多行，实测峰值批 4，回收 64 页 |
| 服务兼容性与长稳 | PARTIAL | 本机贪心聊天子集，断流写失败后取消，非流式无主动取消。序列与页池压力已测，未验证数小时持续负载、鉴权与生产隔离 |
| M7，微基准、单层、端到端、并发、Graph、显存、稳定性 | VERIFIED | [协议](BENCHMARK.md)、[实验记录](BENCHMARK_LOG.md)、[4090](PERFORMANCE_REPORT.md)、[3060](LAPTOP.md)。显存限引擎显式峰值 |
| 全进程瞬时显存、全组合与标准语料 | PARTIAL | 有显式分配和设备空闲量变化，未测全进程精确峰值。短语料仅回归。无全笛卡尔积 |
| 硬件计数器、3060 上 4B FP16 | BLOCKED | [ERR_NVGPUCTRPERM](../evidence/runs/ncu.log)，未修改驱动或权限。以 CUDA Event 和 Systems 补证。4B FP16 权重超过 6 GiB |
| ASan、UBSan、Compute Sanitizer | VERIFIED | [CPU](../evidence/runs/san-final.log)、[Memcheck](../evidence/runs/memcheck.log)、[Racecheck](../evidence/runs/racecheck.log)、[Synccheck](../evidence/runs/synccheck.log)为旧构建限定测试。新增核在 3060 做数值测试，没有重跑消毒器 |
| 原生 BF16、8B、Tensor Core 专用流水线、KV 量化、自适应 Split、全局前缀索引、Jetson、多 GPU | NOT_IMPLEMENTED | 扩展范围，未作为成果。生产密集路径使用 cuBLAS |
| M8，独立目录构建、回归、文档、发布前检查 | VERIFIED | [克隆日志](../evidence/final/clone.log)、[构建命令](BUILD.md)、[来源](PROJECT_CONTRIBUTIONS.md)、[第三方声明](../THIRD_PARTY_NOTICES)。复核由同一助手执行，未做独立第三方审计 |
| 托管 CI | IMPLEMENTED_UNVERIFIED | 有 [CPU workflow](../.github/workflows/cpu.yml)，没有远端执行 |

## 2　测量范围与关键取舍

- **原始样本**　4090 两个模型共 497 行，0.6B 为 258 行含 170 稳态，4B 为 239 行含 157 稳态。FP16 和 g128 均覆盖输入 128/512/1024/2048/4096/8192，输出 32/128/256，批 1/2/4/8/16。批量扫描在 128→32，128 输出主要在 512 输入，256 输出在 128 输入。g64 速度对照限 B1、128→32。0.6B 另有 g128 输入 16384 和输出 1024。逐配置见 [4B](4B.csv)、[0.6B](0.6B.csv)。
- **新增样本**　3060 的 116 行含 76 稳态，4B g128 固定 B1 128/512→32，0.6B FP16 和 g128 为 B1/2/4/8、128→32。[完整 ITL 与吞吐表](laptop.csv)。单行、串行接纳、同步批解码、动态服务分别看待。端到端从提交首段至主机选出最后一个 token，排除模型加载、分词和网络。
- **主结果**　4090 4B 单请求 128→32、块 64、Graph、8 分片、两次预热后五次中位。FP16 → g128 hybrid 权重 8.04→2.65 GB，降 67.04%。解码 92.54→174.02 token/s，增 88.1%。总吞吐 87.73→142.25，增 62.15%。TTFT 29.72→46.77 ms。显式峰值 7725.99→2630.13 MiB，KV 均为 22.50 MiB。B16 时 small 仅 451.12，FP16 达 754.33。8192 输入的 hybrid 首字约 14.67 秒。
- **内核归因**　标量融合到向量融合是主配置的主要解码增量。Graph 和 Split 在两端都开启。FP16 单分片 Graph 开关 69.86→71.69。另一组 512→128 的 FP16、Graph 开启，1→16 分片 28.38→82.04。连续与分页速度接近。自研密集 GEMM 最佳版在主形状仅为 cuBLAS 吞吐的 14.7%，保留库路径。[消融详表](KERNEL_AUDIT.md)。
- **首字**　重复展开全部投影和较小分块带来额外读写、发射与同步。3060 4B 原 g128、块 64 的 hybrid 到块 128 的 hybrid8，稳态首字 279.52→121.34 ms，显式峰值增加 12.69 MiB，解码 52.32→51.46。未复测 4090 新路径，无法宣称已消除其 FP16 差距。
- **精度**　原 4B FP16→g128，314 个目标 PPL 37.24→44.21。本地同口径 g128 为 44.21，拟合为 44.09，四个 Down 投影回到 FP16 为 42.84，多约 148 MB。分组极值及重构误差是主要线索。原 4B g128 相对同精度参考 0/22 首选差异，相对引擎 FP16 为 3/22。0.6B 在 [HTTP 测试](../evidence/final/clone.log)仍有事实错误。

![主场景的速度与内存](tradeoffs.png)

## 3　冻结和交付

原生 CLI 的推理、分词、采样和流式输出在 C++ 内完成。CUDA Driver、NVRTC、cuBLAS、PCRE2 与 Unicode 库为外部依赖。Python 用于离线转换、参考、报告和可选 HTTP 调度。自研范围、已有原型及 AI 辅助边界见[贡献说明](PROJECT_CONTRIBUTIONS.md)。[正式项目简历](RESUME_FINAL_CN.md)与[证据映射](RESUME_FINAL_EVIDENCE.md)只引用已有测量。

发布材料包含双语入口、图、精度与性能报告、复现脚本、MIT 许可和第三方组件说明。保留本地源码 ZIP 与 Git 备份，排除模型、构建产物、临时解压目录、连接信息和个人路径。具体校验命令见[发布说明](../RELEASE_NOTES.md)。现有局限已列明，不再扩展本版功能。
