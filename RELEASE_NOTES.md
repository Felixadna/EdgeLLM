# EdgeLLM v1.0.0 · 2027-01-01

技术冻结版 [v1.0.0](https://github.com/Felixadna/EdgeLLM/releases/tag/v1.0.0) 对应 f6ce653。面向单卡 CUDA 推理、算子研究和可复核的求职展示。main 在此基础上更新展示、图表、简历与源码导航，见[发布审计](docs/DISTRIBUTION.md)。项目源代码采用 [MIT](LICENSE)，外部组件和模型见 [第三方声明](THIRD_PARTY_NOTICES)。

## 版本内容

- C++17 CLI 和头文件 SDK，Qwen3-0.6B/4B，FP16 与分组对称 W4，分页 GQA、Split-KV、前缀写时复制、按批捕获的 CUDA Graph。Python 提供可选本机 HTTP/SSE 传输与动态调度。
- 相对 6386717 新增可选 hybrid8、按请求数分配 logits、密集 GEMV 和小批对照、C++ 固定语料评分、分组拟合与选择性保留 FP16 的实验。流式读取分片，保留原始 EDGEQ301，新增实验 EDGEQ302。旧读取器不能解析后者。
- 既有 4090 基准与 3060 新实验分离。原 g128 权重压缩 67.04%，4090 的 4B 单请求 128→32 解码提升 88.1%，伴随 TTFT 和 PPL 增加。[实测口径](docs/PERFORMANCE_REPORT.md)。新增向量解包只在 3060 验收，详见[取舍](docs/LAPTOP.md)。

## 核验

从源码根目录运行。前两条只依赖 Python 标准库，不下载模型。图表重建需要 Matplotlib。实际 GPU 构建与模型复测见[构建说明](docs/BUILD.md)。

```bash
python tools/check_evidence.py
python tools/check_final.py
python tests/headers.py
python tools/report.py
python tools/report.py evidence/final
python tools/release_figures.py
```

本地独立备份不作为 GitHub Release 附件。源码备份为 EdgeLLM-v1.0.0-source.zip，含 Git 历史与标签的备份为 EdgeLLM-v1.0.0.bundle。校验文件 EdgeLLM-v1.0.0-SHA256.txt 与两份备份放在同一目录。可用 `git clone EdgeLLM-v1.0.0.bundle restored` 恢复。模型、二进制、临时目录、工具链与私有配置不在归档内。

## 已知限制

严格 FP32 夹具的一次排名翻转仍会令原测试非零退出。默认 cuBLAS 低精度中间归约的差异另行保留。量化有损，七段样本不能代表通用质量。完整 logits 回传、串行提示接纳、长输入和大批吞吐仍有限制。硬件计数器受权限限制，进程级峰值未测。未做新版本 Linux 全量重跑、生产压测或独立第三方审计。[完整验收](docs/FINAL_AUDIT.md)
