# 证据索引

本轮另运行 `python tools/check_final.py`，使用 `python tools/report.py evidence/final` 重建本地汇总，最后用 `python tools/release_figures.py` 重建两张发布图。新增 [验收记录](../evidence/final/)、[克隆回归](../evidence/final/clone.log)、[简历映射](RESUME_FINAL_EVIDENCE.md)。

历史证据先运行 `python tools/check_evidence.py` 核查保存结果，再运行 `python tools/report.py` 重新生成表格和图。两条命令均无需权重。表格 source 列映射到对应模型的原始 CSV。

| 可复核事项 | 实现 | 证据 |
|---|---|---|
| 真实分片加载及中文 CLI | [转换](../tools/convert.py)、[BPE](../include/edge/tokenizer.hpp)、[CLI](../apps/cli.cpp) | [4B](../evidence/runs/text4.log)、[0.6B](../evidence/runs/text06.log)、[本机多轮与采样](../evidence/runs/cli-check.json) |
| 张量和批请求 | [Model / Engine](../include/edge/model.hpp) | [真实批次回归](../tests/batch.cpp)、[验收日志](../evidence/runs/accept.log) |
| KV 生命周期 | [页池](../include/edge/pages.hpp)、[设备读写](../src/kernels.cu) | [页池测试](../tests/pages.cpp)、[乱序页测试](../tests/operators.cpp)、[HTTP 并发](../evidence/runs/http-final.log) |
| 量化误差与模型质量 | [逐层参考](../tests/audit.py)、[教师强制评分](../tests/quality.py) | [数值报告](CORRECTNESS_REPORT.md)、[4B 原始误差](../evidence/runs/q4-128.json) |
| CUDA 性能与限制 | [核函数](../src/kernels.cu)、[Event 封装](../include/edge/gpu.hpp) | [W4](w4.csv)、[GEMM](gemm.csv)、[GQA 等](ops.csv)、[权限限制](../evidence/runs/ncu.log) |
| 端到端吞吐 | [测量逻辑](../apps/throughput.cpp)、[扫描](../scripts/sweep.sh) | [4B 汇总](4B.csv)、[0.6B 汇总](0.6B.csv)、[分析](PERFORMANCE_REPORT.md) |
| 构建与检测 | [CMake](../CMakeLists.txt)、[测试脚本](../scripts/check_gpu.sh) | [CPU](../evidence/runs/sanitizers.log)、[Memcheck](../evidence/runs/memcheck.log)、[Racecheck](../evidence/runs/racecheck.log)、[Synccheck](../evidence/runs/synccheck.log)、[泄漏检测](../evidence/runs/leaks.log) |

权重摘要清单 [0.6B](../tools/0.6B.txt) 和 [4B](../tools/4B.txt) 对应固定官方 revision。所有模型与 tokenizer 导出物均排除在 Git 之外。