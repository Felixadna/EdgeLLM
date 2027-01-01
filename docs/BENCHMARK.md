# 基准协议

所有命令从仓库根目录运行，输入版本和摘要见 tools/download.py 及 tools/*.txt。先完成 BUILD.md 中的准备。独占一张 GPU，避免同时启动服务、其他基准或性能分析器。

```bash
mkdir -p runs
build/edgellm-bench > runs/w4.csv
build/edgellm-gemm > runs/gemm.csv
build/test-operators > runs/ops.csv
bash scripts/sweep.sh 0.6B
bash scripts/sweep.sh 4B
python tools/report.py runs --out runs/report
```

已有证据可直接运行 `python tools/check_evidence.py` 和 `python tools/report.py`。前者只需标准库，后者需 Matplotlib。原始日志归档时移除了机器目录前缀、终端控制字符、行尾空格，计时及模型输出值不变。

## 端到端

```bash
build/edgellm-throughput models/4B/128.edge 1,2,4 128,512 32 5 64 8 hybrid 1
```

参数依次为模型文件、批大小、输入长度、输出长度、稳态重复次数、Prefill 分块、KV 分片、后端和 Graph。后端为 baseline、unfused、contiguous、explicit、vector、small、hybrid 或 hybrid8。非量化权重总是交给 cuBLAS。baseline 使用分页、融合残差归一化和单字节 W4。contiguous 与 unfused 分别只改变布局或归一化融合。多个请求按顺序提交提示，再同步批解码。

输入来自 apps/throughput.cpp 中固定中英文本的循环 token，按请求编号偏移。贪心选词，固定生成长度，忽略提前 EOS。计时从提交首段前开始，包含页表、上传、每步 logits 下载和主机选词，结束点是最后一个 token 选出。权重加载、词表加载、NVRTC 编译和 HTTP 不计入。主机时钟配合流同步，微基准使用同流 CUDA Event 和终点同步。

- trial -2、-1 是每个配置的首次与预热样本。cold_ttft 是引擎首次调用，不代表从进程启动到响应。图捕获单列。正样本和 trial 0 用于稳态统计。
- TTFT 为整个批次首组 token 的等待时间，prefill_tps 包含初次选词。解码吞吐为 B × (L−1) ÷ 解码秒数，TPOT 为每轮平均耗时。total_tps 包含首词。一次生成保留首请求的全部 token ID、全批每步 ITL。报告给出中位数、均值与总体标准差，ITL 合并同配置样本后计算分位数。至少 100 个间隔才报 P99。重复间隔并非独立请求。
- peak_alloc 统计引擎显式设备分配峰值。free_delta 是相对模型加载前的设备可用量差值，含库、上下文变化或其他进程影响，两者都不能代表全进程精确瞬时峰值。
- GEMM 使用相同 FP16 存储和 FP32 累加。对比顺序、重复次数和校验见 apps/gemm.cpp 和 apps/bench.cpp。min_GBs 是一次读写的下界字节数除以时间，缓存命中时可以高于物理带宽。理论 occupancy 来自 Driver API 的资源上限，非硬件采样值。
- 单层用 `--profile-layer 8` 在 eager 前向中对第九层记录 CUDA Event。同步会扰动时间，层测量不用于报告整机吞吐。执行 `bash scripts/accept.sh build-accept` 前需要两个模型和 `python tests/fixture.py`。
- 长上下文复现示例为 `build/edgellm-throughput models/0.6B/128.edge 1 4096,8192 32 3 128 32 hybrid 1`。固定分片的曲线不混入改变分片数的长上下文实验。