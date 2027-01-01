# 专项验收 · CUDA 与执行路径

[总验收](FINAL_AUDIT.md) · [4090 性能](PERFORMANCE_REPORT.md) · [3060 复测](LAPTOP.md) · [4090 算子](CUDA_OPTIMIZATION.md)

## 逐算子核查

下面各行均有实际 CUDA 实现并通过所列范围的 GPU 对照，状态为 VERIFIED。入口全部位于 [kernels.cu](../src/kernels.cu)，模型调度见 [Engine::forward / linear](../include/edge/model.hpp)。表中“无”表示没有独立证据。未把复合路径的提升归给单个算子。

| Kernel 与机制 | 正确性检查 | 独立计时 | 成熟库速度比较 | 进入真实模型 | 整机收益与限制 |
|---|---|---|---|---|---|
| gemm0 逐输出点积 | G | G | cuBLAS | 否 | K 串行，仅作对照 |
| gemm1 合并访存、warp 分 K | G | G | cuBLAS | 否 | 跨输出复用不足 |
| gemm2 共享内存 | G | G | cuBLAS | 否 | 4090 主形状慢于 V1，需同步 |
| gemm3 寄存器 2×2 | G | G | cuBLAS | 否 | 仍依赖普通浮点指令 |
| gemm4 向量读写 | G | G | cuBLAS | 否 | 主形状 104.65 对 15.36 µs，约达库吞吐的 14.7% |
| gemm5 寄存器 4×4 | G | G | cuBLAS | 否 | 寄存器 72，理论 occupancy 50%，慢于 V4 |
| gemv_warp，gemv_cta | L | L | 同精度 cuBLAS | 否 | M=1 有竞争力，多个输入重复读 W |
| sum32，warp shuffle 归约 | G、L、W、O | 随调用者 | 无单测速度 | 是 | 多核复用，未拆分单指令贡献 |
| embed_rows | T | 无 | 无 | 是 | 按行查表，无独立归因 |
| rms，含 Q/K Norm | O、T | O | 无 | 是 | 归约及重复读取，未隔离整机增益 |
| residual，add_norm | O、T | O | 无 | 是 | 融合减少一次发射，4B eager 69.74 → 69.86 token/s，差异很小 |
| rotate_qk | O、T | O | 无 | 是 | Q/K 同次发射，保留三角函数，未与 KV 写入融合 |
| softmax，silu | O | O | 无 | 否 | 真实路径在 GQA 和 SwiGLU 内直接计算 |
| swiglu | O、T | O | 无 | 是 | SiLU × Up 融合，无单独整机消融 |
| append | O、T | O | 无 | 是 | 分页与连续共用。首要价值为位置正确和隔离 |
| gqa，merge_gqa | O、T、B | O 含归并 | 无 | 是 | 在线 Softmax，分片对长上下文有收益，短序列归并可能更慢 |
| unpack4，unpack8 | W、L、B | L 分别计时 | W 另测解包加库 | 是 | hybrid8 在 3060 降低 TTFT，仍写 FP16 临时矩阵 |
| w4，w4vec | W、T、B | W、L | 同一可精确重建矩阵的 FP16 cuBLAS | 是 | 单行融合向量化有效，多行重读 |
| w4small | W、L、B | L | 同上 | 是 | 复用权重字处理最多四行，较大 M 输给 cuBLAS |

- G 为 [GEMM 驱动](../apps/gemm.cpp)与[逐次记录](../evidence/runs/gemm-strict.csv)。各版均保留尾部测试与规则矩阵。V4 按 32 位对齐成对访问，边界回退。没有 WMMA、cp.async 或双缓冲流水线。
- L 为 [linear](../apps/linear.cpp)与[3060 原始数据](../evidence/final/linear.csv)，W 为 [bench](../apps/bench.cpp)与[4090 原始数据](../evidence/runs/w4-strict.csv)。L 逐元素核对解包，CPU 点积复核库，核输出与禁止低精度中间归约的库按 FP16 数值相等。切换默认归约的[反例](../evidence/runs/rounding.log)保留。
- O 为 [独立 GPU 算子测试](../tests/operators.cpp)与[计时](../evidence/runs/ops.csv)。T 为 [PyTorch 固定输入逐层检查](CORRECTNESS_REPORT.md)，B 为 [批请求、前缀和 logits 回归](../tests/batch.cpp)。T 的量化主对照为标量融合，不能外推为每个后端都跑过所有中间张量。
- [Nsight Systems](../evidence/runs/graph.txt)观测到 w4vec、gqa、merge_gqa 和图调用。其他真实路径通过代码调度、独立结果和模型测试核对。实际 DRAM 带宽、硬件 occupancy 受计数器权限限制。GEMM 表的 min_GBs 为最少读写量除以时间。

![各形状同设备下的对照](kernels.png)

## W4 数据流与归因

[格式](QUANTIZATION.md)按行沿 K 打包，低位在前，按执行次序排列张量。没有额外的列置换、交错 tile 布局或不同物理布局的消融。向量核与标量核读取相同字节。每层七个投影为 Q、K、V、O、Gate、Up、Down。两个正式模型的词嵌入与输出头共享 FP16 权重，Norm 保留 FP16。

| 层次 | 存储与执行 | 使用范围 |
|---|---|---|
| A 压缩存储 | 转换器写 g64/g128，模型按压缩字节上传 | 只说明权重节省，不能单凭文件大小推算速度 |
| B 显式展开 | unpack4 或 unpack8 写单个矩阵到可复用工作区，再调用 cuBLAS | explicit 全部量化投影，hybrid/hybrid8 中 M ≥ 64 的量化投影 |
| C 融合计算 | 字节或 32 位权重字在寄存器内解码，乘 scale 并累加，warp 内归约 | 标量 w4 支持尾部。向量 w4vec 要求 K 整除 8。small 和混合路径在 1 < M < 64 使用 w4small，M=1 用 w4vec。small 在更大 M 仍可强制运行 |

M 对单请求预填充是当前块行数，对同步解码是请求数。后端由用户模式、M、K 对齐共同决定，没有逐形状自动调优。未指定参数时为标量 W4、单行、单分片、eager。普通分组对称量化不含激活校准、AWQ 或 GPTQ。显式路径多一次 FP16 权重舍入，和融合路径无需逐位相同。

**88.1% 的来源**　[4B 原表](4B.csv)中固定 B1、128→32、块 64、Graph 开、8 分片。按相邻对照观察变化，不能把不同实验的百分比相加。

| 路径 | Decode token/s | 较前行变化 | 可得结论 |
|---|---:|---:|---|
| FP16 cuBLAS | 92.5354 | — | 两端都有图与分片 |
| g128 baseline | 98.8090 | +6.2736 | 精度、权重流量和计算核同时改变，无法隔离纯压缩 |
| g128 small | 173.8495 | +75.0405 | B1 解码走 w4vec，主要增量与向量融合相关，预填充后端也变化 |
| g128 hybrid | 174.0249 | +0.1754 | 解码核相同，变化落在运行波动内，主要改善是 TTFT 从 187.73 到 46.77 ms |

单分片 eager 另测显式 38.04、标量 63.83、向量 88.04 token/s。独立 W4 4090 微基准 g128、4096×2560 为 50.02、15.00、7.27 µs，密集库 13.31 µs。g64 与 g128 在 small、8 分片、Graph 下为 172.04 和 173.85 token/s。这几组是互相补充的证据，未测成熟 W4 库，不能宣称超越同类产品。

## 分页、分片、图和请求

[页池](../include/edge/pages.hpp)在固定容量内分配页号，连续基线每请求一整块。两者共用 GQA 算法，另有独立 CPU 与 PyTorch 参考。每 16 个位置跨页，GPU 元数据保存 token、位置、物理页号。每个查询头映射到其 KV 头，按因果范围遍历。分片按局部最大值重标定指数和及加权向量，[稳定归并公式](ATTENTION.md)覆盖空片。不同查询头仍可能重复读相同 KV，没有专用的跨头共享内存缓存。

- [随机页与页边界](../tests/operators.cpp)、[引用与失败回滚](../tests/pages.cpp)、[多请求前缀](../tests/batch.cpp)覆盖单位置、15/16/17、31/32/33、部分页、耗尽、释放和复用。共享尾页在写前复制。前缀通过 SDK 显式 fork，不含全局检索。容量在引擎构造时预留，释放请求只回收页号。
- 4B FP16 B1 单分片 eager 连续与分页为 69.89、69.86 token/s，分页未显示单请求增益。512→128、Graph 开，1→16 分片为 28.38→82.04，W4 small 为 33.49→149.69。独立 GQA 长度 1 时 1/16 路为 2.70/12.32 µs，长度 1025 时为 739.67/57.86 µs。分片数固定，没有自适应选择。
- [GPU::Graph](../include/edge/gpu.hpp)在固定地址上捕获和实例化，Engine 按批大小缓存。每步上传新页表和位置，预热后重放，分块提示和追踪走 eager。4B 128→32 单分片 FP16 从 69.86 到 71.69，标量 g128 从 63.83 到 64.95。对应捕获 3.39 和 2.54 ms。Nsight Systems 的 0.6B 主机 cuLaunchKernel 从 16727 到 2387，另有 31 次 cuGraphLaunch。图内设备工作仍在执行。
- [服务](../tools/server.py)负责 HTTP/SSE、队列和调度，[C++ worker](../apps/worker.cpp)逐个接纳提示，解码将多个请求在同一次前向中按行处理。批内请求各有页表。并发测试峰值批 4，最后归还 64 页。流中断在写失败后取消，没有非流式主动取消接口。吞吐程序固定批大小，不能直接推断在线服务排队延迟。
