# EdgeLLM｜C++/CUDA 大语言模型推理与算子优化引擎

[架构](docs/ARCHITECTURE.md) · [构建](docs/BUILD.md) · [性能报告](docs/PERFORMANCE_REPORT.md) · [精度报告](docs/CORRECTNESS_REPORT.md) · [验收边界](docs/FINAL_AUDIT.md)

项目支持 Qwen3-0.6B 与 Qwen3-4B。C++17 管理权重、请求和执行，自研 CUDA 算子负责分组 INT4 融合乘法、分页 GQA、Split-KV 和归一化等操作，FP16 矩阵乘法使用 cuBLAS。下载和转换完成后，可单独运行 C++ CLI。

## v1.0.0 · 实测范围

4090 上，Qwen3-4B 单请求 128 入、32 出、块 64、Graph 开、8 分片，FP16 与 g128 hybrid 稳态解码分别为 **92.54 和 174.02 token/s**。权重从 8.04 降至 2.65 GB，首字从 29.72 增至 46.77 ms。另测 314 个目标的 PPL 从 37.24 升至 44.21。此处保留原版实测口径。

![解码、延迟及显存取舍](docs/tradeoffs.png)

本轮可选参数 `--w4 hybrid8 --chunk 128` 在 3060 Laptop 同长度上将旧 hybrid 块 64 的稳态首字从 279.52 降至 121.34 ms，显式分配增加 12.69 MiB。新路径尚未在 4090 测量。[版本说明](RELEASE_NOTES.md) · [架构图](docs/ARCHITECTURE.md) · [逐核验收](docs/KERNEL_AUDIT.md) · [3060 对照](docs/LAPTOP.md) · [精度诊断](docs/DIAGNOSTICS.md)

## Linux 快速运行

推荐在 RTX 4090、Ubuntu 22.04、CUDA 12.4 和 PyTorch 2.5.1 环境执行。工具版本、镜像和 CPU-only 复现方法见[环境说明](docs/BUILD.md)。

```bash
GPU=ON bash scripts/build.sh
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/prepare.sh 4B

build/edgellm-cli --model models/4B/0.edge --prompt "请介绍一下 GPU。" --chat --new 96 --chunk 64 --splits 8 --graph
build/edgellm-cli --model models/4B/128.edge --prompt "请解释 Transformer。" --chat --new 96 --chunk 64 --splits 8 --graph --w4 hybrid
build/edgellm-cli --model models/4B/128.edge --interactive --new 128 --temperature 0.7 --top-p 0.9 --top-k 20 --seed 42 --chunk 64 --w4 small --graph --splits 8
```

输入空行结束多轮会话。模型文件头决定精度，0、64、128 分别为 FP16、INT4 分组 64 和分组 128。默认贪心、单行、单分片、无 Graph。将模型路径换成已转换的 0.6B 即可复用命令。启动时不加载任意远程 Python 模型代码。

## 本机 Windows

在已有 build-win 与转换权重的目录打开 PowerShell，运行以下命令。脚本尝试从本机 Anaconda 目录定位 DLL，仅在当前进程内调整 PATH。可显式传入 CudaDllDir 和 TextDllDir。重新构建用 `./scripts/windows.ps1 -Zig build-tools/ziglang/zig.exe -Gpu`，Zig 可换成其他安装路径。

```powershell
./scripts/local.ps1 -Prompt '用一句话解释什么是 GPU。'
./scripts/local.ps1 -Size 0.6B -Group 0 -Prompt '中国的首都是哪里？'
```

## C++ SDK

在应用工程链接 CMake 的 edge 接口目标。头文件示例从模型文件所在目录之外的项目根执行。

```cpp
#include "edge/model.hpp"
int main() {
    edge::GPU gpu("src/kernels.cu");
    edge::Model model(gpu, "models/4B/128.edge");
    edge::Options opts;
    opts.w4 = edge::W4::Small;
    opts.graph = true;
    opts.splits = 8;
    edge::Engine engine(model, 512, 64, 2, opts);
    auto a = engine.request();
    engine.run({&a}, {10, 11, 12}, false);
    auto b = engine.fork(a);
    auto logits = engine.run({&a, &b}, {13, 14});
    return logits.size() == 2u * model.c.vocab ? 0 : 1;
}
```

## 本地 HTTP

```bash
python tools/server.py --model models/4B/128.edge --port 8080 --max-batch-size 4 --context 2048
```

另开终端执行以下请求。

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"解释一下 KV Cache。"}],"stream":true,"max_tokens":64,"temperature":0}'
```

仅支持 system、user、assistant 文本消息、max_tokens、stream、temperature=0，model 字段可传但不会动态换模型。服务默认仅监听本机。Python 负责 HTTP、分词和调度，C++ 常驻子进程负责整条模型前向。流式断连在写失败后取消。请勿直接暴露到公网。

## 查结果

- [量化格式](docs/QUANTIZATION.md)、[注意力与回收](docs/ATTENTION.md)、[算子取舍](docs/CUDA_OPTIMIZATION.md)。
- [基准协议](docs/BENCHMARK.md)、[原始数据](evidence/runs/)、[复现入口](docs/EVIDENCE.md)。
- [项目来源和边界](docs/PROJECT_CONTRIBUTIONS.md)、[未通过检查](docs/BUG_LOG.md)、[当前进度](docs/STATUS.md)。

本项目使用 MIT 许可。模型和外部依赖按各自许可获取，见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。