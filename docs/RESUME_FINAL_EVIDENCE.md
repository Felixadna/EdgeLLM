# 四条项目经历的证据映射

[正式项目经历](RESUME_FINAL_CN.md) · [贡献说明](PROJECT_CONTRIBUTIONS.md) · [逐核验收](KERNEL_AUDIT.md) · [实验口径](BENCHMARK.md)

四条经历采用 [6386717](https://github.com/Felixadna/EdgeLLM/commit/6386717) 归档的 RTX 4090 实验。它是首次归档提交，不能据此断言每个中间构建的精确哈希。可执行文件在仓库根目录启动。以下复现命令假定已按 [BUILD](BUILD.md) 准备 4B 的官方检查点、词表和派生权重，已构建 build，并建立 runs 目录。下载摘要见 [4B.txt](../tools/4B.txt)。测量需分开运行。

## 1 · C++ 推理引擎

[6386717 · Engine](https://github.com/Felixadna/EdgeLLM/blob/6386717/include/edge/model.hpp) 中的 Model、Engine::run、Engine::forward 与 [GPU/Buffer](../include/edge/gpu.hpp) 对应模型所有权和增量执行。[Tokenizer::encode/decode](../include/edge/tokenizer.hpp) 与 [sample](../apps/cli.cpp) 串起原生 CLI。冻结版 [f6ce653](https://github.com/Felixadna/EdgeLLM/commit/f6ce653) 调整了离线分片读取，[七份转换产物](../evidence/final/roundtrip.json)与原产物摘要一致。

```bash
python tests/audit.py build/edgellm-cli models/4B runs/q4 0 64 128
build/test-batch models/4B/0.edge models/4B/128.edge
```

[逐层对照](../tests/audit.py)在 [q4-0.json](../evidence/runs/q4-0.json) 中保留 36 层 × 12 处加嵌入、末端归一化和 logits 共 435 个检查点。22 个固定位置同精度 Top-1 差异 0，模块最小行余弦 ≥ 0.999、相对 L2 ≤ 0.025、无非有限数。另见[批次日志](../evidence/runs/accept.log)。严格 FP32 小夹具的[已知差异](DIAGNOSTICS.md)独立记录。

## 2 · 融合 GEMV

[6386717 · w4、w4vec、sum32](https://github.com/Felixadna/EdgeLLM/blob/6386717/src/kernels.cu) 与 [bench.cpp](../apps/bench.cpp) 的 bench、[GPU::strict_reduction/measure](../include/edge/gpu.hpp) 配套。模型由 Engine::linear 选择 w4vec。每个 lane 读取一个字、计算八项局部点积，再乘组 scale。每个 warp 产生一个输出。

```bash
build/edgellm-bench > runs/w4-strict.csv
```

[原始记录](../evidence/runs/w4-strict.csv)筛选 n=4096、k=2560、group=128。M=1，12 次预热，31 轮 × 20 次同流 Event 计时。中位数为 w4 15.0016、w4vec 7.2704、显式解包加库 50.0224、FP16 cuBLAS 13.3120 µs。CPU 检查解包及点积，核结果与严格归约的库对照。逻辑矩阵一致，存储精度不同。没有测成熟 W4 库。

## 3 · 权重、解码与精度

[6386717 · pack/convert](https://github.com/Felixadna/EdgeLLM/blob/6386717/tools/convert.py)、[Engine::linear](../include/edge/model.hpp)、[unpack4 和 w4vec](../src/kernels.cu)、[throughput](../apps/throughput.cpp)。七个投影按行沿 K 分组，词嵌入、输出头和归一化保留 FP16。混合执行按 M 切换计算路径。

```bash
build/edgellm-throughput models/4B/0.edge 1 128 32 5 64 8 baseline 1
build/edgellm-throughput models/4B/128.edge 1 128 32 5 64 8 hybrid 1
python tests/quality.py build/edgellm-cli models/4B runs/quality4.json
```

[FP16](../evidence/runs/sweep-4B/0_1_128_32_64_8_baseline_1.csv)与 [W4 hybrid](../evidence/runs/sweep-4B/hybrid-final.csv) 均开 Graph，8 分片，块 64。排除 trial −2、−1，五次稳态逐次求速再取中位数。解码为 31000 / decode_ms，总吞吐为 32000 / (ttft_ms + decode_ms)。权重 8,044,936,192 → 2,651,732,992 字节，降 67.04%。解码 92.5354 → 174.0249 token/s，增 88.1%。总吞吐 87.73 → 142.25，TTFT 29.72 → 46.77 ms。此为整条路径的对照，分母不含权重加载和网络。另测 [314 个目标](../evidence/runs/quality4.json)的单行评分，PPL 37.24 → 44.21。

## 4 · KV、Attention 与图

[6386717 · PagePool::Lease](https://github.com/Felixadna/EdgeLLM/blob/6386717/include/edge/pages.hpp) 的 ensure/fork/detach 和析构、[append/gqa/merge_gqa](../src/kernels.cu)、[Graph::capture/replay](../include/edge/gpu.hpp) 与 Engine::run。

```bash
build/test-pages
build/test-operators
build/test-batch models/4B/0.edge models/4B/128.edge
build/edgellm-throughput models/4B/0.edge 1 512 128 3 64 1 small 1
build/edgellm-throughput models/4B/0.edge 1 512 128 3 64 16 small 1
```

[1 分片](../evidence/runs/sweep-4B/0_1_512_128_64_1_small_1.csv)与 [16 分片](../evidence/runs/sweep-4B/0_1_512_128_64_16_small_1.csv)均为 FP16，small 对密集层没有作用。两次初始运行后取三次稳态中位数，127000 / decode_ms 为 28.3837 → 82.0367 token/s。图和分页均保持开启，增量归于分片对照。[随机页测试](../tests/operators.cpp)、[共享尾页检查](../evidence/runs/cow.log)、[图调用](../evidence/runs/graph.txt)和[回收日志](../evidence/final/clone.log)支撑正确性。

## 另存的笔记本实验

[57be913](https://github.com/Felixadna/EdgeLLM/commit/57be913) 引入 [unpack8](../src/kernels.cu)、[分派及输出缓冲区调整](../include/edge/model.hpp)、[混合权重](../tools/mixed.py)与 [C++ 评分](../apps/score.cpp)。新增记录随 f6ce653 归档。实验期间代码逐步落地，归档号用于定位源码和结果，不充当逐次构建标识。

```bash
build/edgellm-throughput models/4B/128.edge 1 128,512 32 5 64 8 hybrid 1
build/edgellm-throughput models/4B/128.edge 1 128,512 32 5 128 8 hybrid8 1
python tools/mixed.py models/4B
python tests/score.py build/edgellm-score models/4B runs/final 128 down
```

3060 Laptop 上的 [旧路径](../evidence/final/sweep/4B-128-hybrid-64-128_512-1-32.csv)与[新路径](../evidence/final/sweep/4B-128-hybrid8-128-128_512-1-32.csv)均使用缩小后的 logits 预留。128 入时首字 279.52 → 121.34 ms，显式峰值多 12.69 MiB。单独评分 [g128](../evidence/final/score-128.json)与[四层 Down](../evidence/final/score-down.json)为 44.21 → 42.84，文件增加 147,865,600 字节。没有把这两组结果或设备合并进简历中的速度数据。

项目方向、目标和资源由项目本人确定。已有原型、AI 辅助实现、实验执行和开源参考的归属见[贡献说明](PROJECT_CONTRIBUTIONS.md)。三个验收提交的作者元数据为 Codex。个人独立编写比例与掌握程度无法从提交推断。
