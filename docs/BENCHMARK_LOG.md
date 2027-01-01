# 实验记录

2027-01-01，上海时间。主机与工具链见 [BUILD](BUILD.md)。未指定机器时为云端 4090。原始数据保存在 [evidence/runs](../evidence/runs/)。

| 实验 | 命令或关键入口 | 原始记录 |
|---|---|---|
| 夹具 FP32 对比 | python tests/fixture.py，python tests/compare.py build/edgellm-cli | toy.log，失败保留 |
| 夹具精度匹配 | python tests/audit.py build/edgellm-cli runs/fixture/0 runs/toy-audit 0 64 128 | toy-audit-*.json |
| 完整模型 | python tests/audit.py build/edgellm-cli models/4B runs/q4 0 64 128，0.6B 前缀 q06 | q4-*.json、q06-*.json |
| 生成与困惑度 | tests/text.py、tests/quality.py，参数见 scripts/verify.sh | text4.log、text06.log、quality4.json、quality06.json |
| 初期 W4 及 GEMM | apps/bench.cpp、apps/gemm.cpp | original.csv、w4.csv、gemm.csv，默认归约 |
| 端到端 | bash scripts/sweep.sh 0.6B，bash scripts/sweep.sh 4B | sweep-*/，含冷启动及预热，另有 hybrid 复测 |
| 长序列 | 1 4096,8192 32 3 128 32 hybrid 1，4B 重复 2 次 | long0.csv、long128.csv |
| 16K 与长生成 | 0.6B g128，1 16384 32 2 128 32 hybrid 1 和 1 128 1024 2 64 16 hybrid 1 | ctx16k.csv、stability.csv |
| 诊断 | bash scripts/check_gpu.sh | memcheck、leaks、racecheck、synccheck、ncu、eager、graph |
| 最终复核 | bash scripts/accept.sh build-accept，另跑 edgellm-bench --default-reduction | accept.log、rounding.log、w4-strict.csv、gemm-strict.csv、ops-final.csv、layer-*.jsonl、http-final.log |
| 3060 Windows | scripts/windows.ps1、tests/text.py、test-batch，双轮 CLI，温度 0.7、top-p 0.9、top-k 20、seed 42 | windows*.log，cli-check.json |

阶段性测量使用当时的构建，最终复核保留了前期与后期数据。主表采用常规 sweep 的 FP16 与 small、最终 hybrid 的五次稳态中位数。内核报告优先读取 strict 微基准。热缓存、批大小和分片数都会改变结论。未将其他精度或不同设备的数据拼成单项加速比。

## 2027-01-01 最终本地补测

- [3060 原始记录](../evidence/final/)包含 116 行端到端、1500 组矩阵 Event、385 组算子回归 Event、4 组每 token 损失、252 个抽样投影、排名与独立克隆日志。命令见 [BUILD](BUILD.md)。主测试依次运行，期间有 CPU 转换任务，主机时间受影响。保留首轮波动与批量负收益。
- 以 6386717 的 108 个证据文件为历史基准，未改写原始采样。旧 4090 未重新开机，当前新增代码的 GPU 验证设备为 3060 Laptop。
