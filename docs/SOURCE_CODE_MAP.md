# EdgeLLM 源码地图

基准为 [v1.0.0](https://github.com/Felixadna/EdgeLLM/tree/v1.0.0) 的 f6ce653。按文件和函数定位，行号随展示文档变化无需调整。[优先级清单](MUST_MASTER_CHECKLIST.md) · [执行图](ARCHITECTURE.md) · [实测索引](RESUME_FINAL_EVIDENCE.md)

## 目录与职责

| 路径 | 入口 |
|---|---|
| 根目录 | [CMakeLists.txt](../CMakeLists.txt) 构建目标和 CTest，requirements.txt 供 Python 工具使用，README、RELEASE_NOTES、LICENSE、THIRD_PARTY_NOTICES 管理交付信息。.clang-format、.gitignore、.gitattributes 管理格式和跟踪范围 |
| [.github/workflows](../.github/workflows/) | cpu.yml 为 Linux Debug、Release 构建与 CPU 测试 |
| [apps](../apps/) | cli.cpp 与 worker.cpp 为交互和常驻入口。bench.cpp 测 W4，gemm.cpp 测密集矩阵，linear.cpp 测 GEMV 与小批，throughput.cpp 测完整生成，score.cpp 做固定目标评分 |
| [include/edge](../include/edge/) | gpu.hpp 设备、流、图、cuBLAS、Buffer。model.hpp 权重、二维张量、Model 与 Engine。pages.hpp 页池。tokenizer.hpp 分词与聊天模板 |
| [src](../src/) | kernels.cu 为 NVRTC 编译单元，含真实前向与实验内核 |
| [tools](../tools/) | download.py、ranges.py 与两份 txt 管理检查点。vocab.py、convert.py 负责离线导出。mixed.py、sensitivity.py 分析精度。server.py 提供 HTTP。local_sweep.py 负责笔记本扫描。check_evidence.py、check_final.py、report.py、release_figures.py 校验和汇总 |
| [scripts](../scripts/) | build、prepare、verify、accept、sweep、check_gpu 为 Linux 构建、模型、回归与诊断入口。windows.ps1、local.ps1 为 Windows 构建及运行 |
| [tests](../tests/) | core、pages、smoke、operators、batch 为 C++ 检查。headers、invalid、roundtrip 检查文件。fixture、compare、audit、rank_audit 检查中间值。text、http_test 验证文本与服务。quality、score 与 corpus.txt 用于评分 |
| [evidence](../evidence/) | runs 保存原 4090 数据及早期本机验证，final 保存 3060 专项与独立构建回归。按文件和记录识别硬件 |
| [docs](./) | 专项报告、表、图与发布资料。[figures/render.py](figures/render.py) 从原始数据重建首页图。models、build、build-win、runs 为本地生成目录，不随仓库分发 |

## 入口与所有权

1. [cli.cpp](../apps/cli.cpp) 的 main 解析参数。文本经 chat_turn（可选）→ [Tokenizer::encode](../include/edge/tokenizer.hpp) → nfc、正则切分、字节映射和 merge。直接传入 ID 可跳过分词。
2. 离线 [convert.py](../tools/convert.py) 的 convert → layout → metadata/read_rows，从 config、分片索引及张量生成 EDGEQ301。词表经 [vocab.py](../tools/vocab.py) 的 export 生成 tokenizer.bin。head_dim 单独保存。BF16 输入会舍入为 FP16。
3. [gpu.hpp](../include/edge/gpu.hpp) 的 GPU 建立上下文和流，加载 CUDA 源与库。[model.hpp](../include/edge/model.hpp) 的 Model → Reader::config/shape → Config::check → load，按张量校验形状和分组，经 8 MiB 暂存分块上传。共享词表由 head 复用 embed 视图。
4. Tensor 拥有 Buffer，TensorView 保存设备地址、scale 地址、n/k/group。分配路径为 Engine::alloc → Buffer → GPU::allocate。模型权重与会话工作区分开。临时激活、页表、分片结果、必要时的 scratch 由 Engine 持有。没有通用 CPU/GPU 张量分配器。销毁顺序为 Request、Engine、Model、GPU。
5. Engine::request → run → forward 或 Graph::replay → GPU::download → to_float → sample → Tokenizer::decode → 输出。后续轮将选中的 ID 送回 run。停止点为 EOS 或生成上限。多轮交互重新编码历史。

## 单层和两类批次

[Engine::forward](../include/edge/model.hpp) 先调用 embed_rows。每层按下表顺序执行，末尾再经 rms、共享 head 和 CPU 选词。设备函数均在 [kernels.cu](../src/kernels.cu)。

| 阶段 | 关键对象与实现 |
|---|---|
| 输入归一化和投影 | x → rms → norm，linear 分别计算 Q、K、V。4B 隐藏宽 2560，Q 宽 4096，K/V 宽各 1024。Q、K 各按 128 维做 rms |
| 位置与注意力 | rotate_qk → append → gqa → 可选 merge_gqa。当前逻辑位置限制可见的 KV 范围 |
| 注意力输出 | linear(O) → add_norm，关闭融合时 residual 和 rms 分开执行 |
| 前馈与残差 | linear(Gate/Up) → swiglu → linear(Down) → residual。4B 中间宽 9728 |
| 模式 | 单请求多行表示同一提示的连续位置，最后一块只取末行 logits。多请求每行一个 token，各有独立页表。单请求单行也符合解码条件 |
| 图 | Engine::run 在固定地址上传 token、位置和页表。每个批大小首轮 eager，后续由 GPU::Graph::capture 实例化、replay 执行。捕获失败分支未专门注入故障 |

## 矩阵与量化

- 默认密集路径为 GPU::linear → cublasGemmEx。gemm0–5 由 [gemm.cpp](../apps/gemm.cpp) 驱动，gemv_warp 和 gemv_cta 由 [linear.cpp](../apps/linear.cpp) 驱动，均未替代模型的密集库路径。独立 softmax/silu 在真实前向由在线注意力和融合门控承担。
- convert.py 的 pack 对 7 种投影按行沿 K 以 64/128 分组，FP16 scale，整数范围 −7 至 7，加 8 存储，偶数列进低四位。Reader 根据 group 装载压缩数据和 scale，TensorView::dtype 决定密集或 W4 后端。
- Engine::linear 中 w4 支持尾部，w4vec 读 32 位字并局部累加后乘 scale，sum32 做 warp 归约。w4small 复用权重字最多处理四行。explicit 使用 unpack4 加库。hybrid 在 M ≥ 64 展开单个矩阵，单行解码用融合向量核，K 不对齐回退。详见[格式](QUANTIZATION.md)。

## 页池、并行与服务

[PagePool::acquire](../include/edge/pages.hpp) → Lease::ensure → 设备 table → append 写 K/V → gqa 通过页号和页内位置读出 → Lease 析构递减引用并归还页号。默认页宽 16。连续模式每请求使用一整块。Engine::fork → Lease::fork 共享前缀，共享尾页写入前用 detach 和 GPU::copy 复制有效部分。释放页号时设备总容量保持不变。

gqa 按查询头映射 KV 头，各分片维护局部最大值、指数和和加权向量，merge_gqa 按全局最大值重标定后求比值。[独立随机页测试](../tests/operators.cpp)和[批请求测试](../tests/batch.cpp)覆盖空分片、边界、共享和复用。

[Handler.do_POST](../tools/server.py) → Scheduler.run → [worker.cpp](../apps/worker.cpp)。A 命令逐请求预填充至最后一个提示 token 之前，B 命令将各请求当前 token 放进一次 Engine::run，D 命令释放。HTTP 使用 greedy、small、8 分片和 Graph。SSE 写失败通知取消。固定批扫描与在线动态批是两个入口。

## 结果回溯

| 观察 | 实现和证据 |
|---|---|
| 选词差异 | [compare.py](../tests/compare.py) → [rank_audit.py](../tests/rank_audit.py) → [轨迹](../evidence/final/rank.json)。t=13 输入 174，FP32 选 189，GPU 选 221。首个严格偏差位于 0.input，同精度舍入参考复现排名，完整解释见[诊断](DIAGNOSTICS.md) |
| 预填充 | [6386717 到 57be913 的差异](https://github.com/Felixadna/EdgeLLM/compare/6386717...57be913)中查 unpack8、vector_unpack、logits。块 64 到 128 使 128 入的投影展开次数从 504 减到 252。3060 对照两端均用精简后的输出区，见[本地结果](LAPTOP.md) |
| 权重敏感性 | [sensitivity.py](../tools/sensitivity.py) 每投影抽 32 行。[mixed.py](../tools/mixed.py) 比较全部 V 与第 0/12/23/35 层 Down，EDGEQ302 支持单个投影回到 FP16。[score.py](../tests/score.py) → [score.cpp](../apps/score.cpp)。近似预算对照，未穷举最优层 |
| 主速度 | [throughput.cpp](../apps/throughput.cpp) 为完整生成，[bench.cpp](../apps/bench.cpp) 为独立 W4 核，[记录与命令](RESUME_FINAL_EVIDENCE.md)逐项列出 88.1% 解码差异、7.27 µs 向量核、Split-KV 28.38→82.04 token/s 的不同口径 |
