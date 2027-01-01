# 简历证据映射

[唯一正式项目条目](RESUME_CN.md) · [来源与作者边界](PROJECT_CONTRIBUTIONS.md)

| 条目 | 代码和函数 | 验证与原始记录 | 解释限制 |
|---|---|---|---|
| Runtime | [Model、Engine::run/forward](../include/edge/model.hpp)、[Buffer](../include/edge/gpu.hpp)、[Tokenizer](../include/edge/tokenizer.hpp)、[sample](../apps/cli.cpp)、[convert](../tools/convert.py) | [audit.py](../tests/audit.py)、[4B FP16 全部模块与 22 个 ID](../evidence/runs/q4-0.json)、[中文 CLI](../evidence/runs/windows4.log)、[采样](../evidence/runs/cli-check.json) | 435 是 36×12+3 个张量检查点，独立参考按激活边界舍入。HF 解析与分片转换离线使用 Python，词表运行使用 PCRE2 和 Unicode 库 |
| CUDA | [w4、w4vec、sum32](../src/kernels.cu)、[GPU::measure](../include/edge/gpu.hpp) | [bench.cpp](../apps/bench.cpp)、[原始 31 轮](../evidence/runs/w4-strict.csv)、[汇总](w4.csv)，筛选 4096,2560,128 | 同一可精确重建的合成矩阵，权重存储不同。没有成熟 W4 库同精度速度对比。密集 GEMM 仍落后于 cuBLAS |
| 压缩和推理 | [pack](../tools/convert.py)、[Engine::linear](../include/edge/model.hpp)、[throughput](../apps/throughput.cpp) | [FP16](../evidence/runs/sweep-4B/0_1_128_32_64_8_baseline_1.csv)、[g128 hybrid](../evidence/runs/sweep-4B/hybrid-final.csv)、[每位置损失](../evidence/runs/quality4.json)、[计分](../tests/quality.py) | B1、块 64、8 分片、Graph 开，过滤 trial < 0，五次中位。GB 十进制，PPL 单独按标量单行测。无新拟合或混合层结果混入 |
| KV / Attention | [PagePool::Lease](../include/edge/pages.hpp)、[Engine::fork/run](../include/edge/model.hpp)、[gqa 和 merge_gqa](../src/kernels.cu)、[Graph](../include/edge/gpu.hpp) | [页池](../tests/pages.cpp)、[批量回归](../tests/batch.cpp)、[图追踪](../evidence/runs/graph.txt)、[1 分片](../evidence/runs/sweep-4B/0_1_512_128_64_1_small_1.csv)、[16 分片](../evidence/runs/sweep-4B/0_1_512_128_64_16_small_1.csv) | 两端都开 Graph，三次稳态中位，增加的收益仅与分片对照相关。文件名 small 对 FP16 无作用。未对比 FlashInfer |

项目目标、求职方向、租用设备和交付要求由本人提出。仓库已有原型的具体个人作者归属没有独立证据。代码开发、测试执行、数据整理和报告均有 AI 编程助手参与。本轮新增补强由助手执行。未将第三方库实现、公共模型训练或其他团队工作计入个人独立成果。未改动其他求职材料。
