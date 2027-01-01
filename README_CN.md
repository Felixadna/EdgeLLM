# EdgeLLM｜C++/CUDA 大语言模型推理与算子优化引擎

[English](README.md) · [源码地图](docs/SOURCE_CODE_MAP.md) · [构建指南](docs/BUILD.md) · [复现实验](docs/BENCHMARK.md) · [v1.0.0](https://github.com/Felixadna/EdgeLLM/releases/tag/v1.0.0)

EdgeLLM 在单张 NVIDIA GPU 上运行 Qwen3-0.6B 和 Qwen3-4B。C++17 运行时管理权重、分词、采样与 KV 页。项目重点研究解码阶段减少权重读取能提速多少，以及预填充延迟、显存和精度需要付出什么代价。

## 单请求解码快了多少

RTX 4090 上，Qwen3-4B 从 FP16 切到 W4A16 混合执行后，**解码从 92.54 提升至 174.02 token/s**。88.1% 是两条完整路径的差值。权重字节数减少 67.04%，计入首字的总吞吐从 87.73 提升至 142.25 token/s。

![4090 上的解码速度、权重和首字延迟](docs/figures/headline.png)

以上为 `6386717` 归档的[历史实验](docs/PERFORMANCE_REPORT.md)。单请求 128 入、32 出，块 64，8 路 Split-KV，Graph 开启，排除两次初始运行后取五次中位数。**首字延迟从 29.72 增至 46.77 ms**。另测 7 段、314 个目标的[回归集](docs/CORRECTNESS_REPORT.md)，PPL 从 **37.24 增至 44.21**。权重数字不含 KV、工作区或驱动分配。批量增至 16 时，W4 small 的解码总吞吐低于 FP16。

[FP16 原始数据](evidence/runs/sweep-4B/0_1_128_32_64_8_baseline_1.csv) · [W4 原始数据](evidence/runs/sweep-4B/hybrid-final.csv) · [批大小与显存曲线](docs/4B.png)

## 执行路径

![权重、请求和 KV 页从输入到 GPU 的三条路径](docs/figures/architecture.png)

[模型前向](include/edge/model.hpp)依次执行词嵌入、RMSNorm、Q/K/V 投影、Q/K Norm 和 RoPE、因果 GQA、输出投影与残差、归一化与 SwiGLU 前馈、第二次残差。末端归一化和共享词表投影生成 logits，主机选出下一个 token。

- **线性层**　密集 FP16 使用 cuBLAS。[离线转换](tools/convert.py)沿 K 维按 64 或 128 个权重一组打包。hybrid 在至少 64 行时解包单个投影到复用区再调用 cuBLAS。单行解码在寄存器中解包并融合反量化与点积，小批共享权重字。
- **注意力**　[页池](include/edge/pages.hpp)按 16 个位置一页分配，前缀共享尾页采用写时复制。[CUDA 内核](src/kernels.cu)在线更新局部最大值、指数和与加权向量，再稳定归并。批解码按批大小缓存执行图，每轮重写位置和页表后回放。
- **接口**　原生 CLI 转换后可独立运行。[本机服务](tools/server.py)由 Python 调度常驻 C++ worker，提示串行接纳，活跃请求在同一次解码前向中合批。

![4090 四种矩阵形状下的 W4A16 与 FP16 cuBLAS](docs/figures/matrices.png)

微基准使用可精确重建的同一逻辑矩阵，权重编码不同。自研密集 GEMM 保留作实验对照。[逐核验收](docs/KERNEL_AUDIT.md) · [CUDA Event 原始记录](evidence/runs/w4-strict.csv)

## RTX 3060 Laptop 专项实验

4B g128 从块 64 的 hybrid 切到块 128 的 hybrid8，稳态首字 **279.52 → 121.34 ms**，降低 56.59%，引擎显式分配增加 12.69 MiB，解码从 52.32 略降至 51.46 token/s。另一次评分将四层 Down 投影保留为 FP16，PPL 从 44.21 降到 42.84，权重多约 148 MB。这两项没有 4090 复测数据。

[首字与精度图](docs/figures/laptop.png) · [3060 性能](docs/LAPTOP.md) · [精度诊断](docs/DIAGNOSTICS.md)

## 快速运行

验证环境为 Ubuntu 22.04、CUDA 12.4、RTX 4090，以及 Windows 11、CUDA 12.1 动态库、RTX 3060 Laptop 6 GiB。Linux 需要 CMake、C++17、CUDA Driver、NVRTC、cuBLAS、PCRE2 与 libunistring，参考测试使用 Python 3.12 和 PyTorch。所有命令从项目根目录执行。

```bash
git clone https://github.com/Felixadna/EdgeLLM.git
cd EdgeLLM
GPU=ON bash scripts/build.sh
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/prepare.sh 0.6B
build/edgellm-cli --model models/0.6B/128.edge --chat --prompt "用一句话解释什么是 GPU。" --new 64 --chunk 64 --w4 hybrid --graph --splits 8
```

准备脚本按 SHA-256 核对公开检查点，导出词表及 FP16、g64、g128 权重。运行大模型时把准备参数和路径换为 4B。[固定版本](tools/download.py) · [设备与依赖](docs/BUILD.md) · [中文 CLI、多轮、SDK 与服务](docs/USAGE.md)

## 核验与复现

前两条命令只需 Python 标准库。后两条需要 GPU 构建及模型。CPU 测试可运行 `bash scripts/build.sh build-cpu`。

```bash
python tools/check_evidence.py
python tools/check_final.py
build/edgellm-bench
build/edgellm-throughput models/0.6B/128.edge 1 128 32 5 64 8 hybrid 1
```

[4B 复现命令与证据](docs/RESUME_FINAL_EVIDENCE.md) · [原始记录](evidence/runs/) · [最终验收](docs/FINAL_AUDIT.md)。安装 Matplotlib 后运行 `python docs/figures/render.py` 可从原始记录复算首页数字并生成图表。

**限制**　严格 FP32 夹具有一次近并列选词翻转。同精度回归在每个模型和格式的 22 个位置上首选一致。短语料不能代表通用质量。硬件计数器受限，服务仅提供本机贪心聊天子集。[已知问题](docs/BUG_LOG.md)

项目源码使用 [MIT](LICENSE)。[贡献说明](docs/PROJECT_CONTRIBUTIONS.md)区分已有原型、AI 辅助研发和外部组件。模型与依赖遵循[各自许可](THIRD_PARTY_NOTICES)，仓库不分发权重或 GPU 二进制。
