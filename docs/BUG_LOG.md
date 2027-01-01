# 缺陷与诊断记录

| 现象 | 定位和处置 | 当前结果 |
|---|---|---|
| 旧夹具严格比较报两次 Top-1 失败 | 重跑后发现两种 KV 布局均在 untied FP16 夹具位置 13 选到 221，FP32 选到 189。加入逐步舍入的 PyTorch 参考，两种布局同时核验 | 同精度一致。原 [FP32 检查](../evidence/runs/toy.log) 保留失败，未调阈值 |
| 云端直连官方仓库超时、镜像单流慢 | 先取官方版本及摘要，按 16 MiB 分块请求，断点续取后再做整文件 SHA-256 校验 | 两个版本的权重均通过校验 |
| 跨系统清单中出现回车 | Windows 写出的 CRLF 使 Linux 读取的文件名带 CR。改为 LF，并加 .gitattributes | 重新下载和验证成功 |
| 本地一次派生权重误用 FP16 参数 | 文件名写 128 但命令漏传 --group。发现头部 group=0，重转并核对字节数 | 正式脚本显式传组大小，型号和精度取文件内容 |
| 7 行 W4 微基准与 cuBLAS 不相等 | [4090 诊断](../evidence/runs/rounding.log) 显示 N=1024、K=3072、g64、索引 63 的精确点积和融合值均为 0.603515625，默认 cuBLAS 为 0.60400390625。3060 在单行也遇到中间归约差异 | 微基准禁用低精度中间归约后原相等断言通过。保留 --default-reduction 复现实验，模型主路径仍用库默认归约 |
| 共享尾页余量判断过严 | 若同批包含某页的所有持有者，最后一个可以继续使用原页。预检查按引用数与实际写者数统计 | 新增恰好两页的双请求回归和复制失败时回滚检查 |
| HTTP 结果包含错误知识 | 0.6B g128 在较长提示中将 GPU 归为 CPU，文本传输和回收正常 | 保留原始输出。事实可靠性不在传输成功判据内 |
| Nsight Compute 无硬件计数器权限 | ERR_NVGPUCTRPERM，未改驱动或主机权限 | BLOCKED。Nsight Systems 时间线可用 |

历史 final.log 是引入严格微基准前的中间构建记录。后续 [accept.log](../evidence/runs/accept.log) 中 accept_exit=0 指标准验收，default_exit=1 指单独追加的默认归约诊断。

## 最终复核

- [FP32 选词反转](DIAGNOSTICS.md)定位到第 0 层输入 RMSNorm 的存储舍入与后续累积。严格路径仍保留失败。
- Windows 4B 转换曾在 Torch storage 读取时发生访问异常，缩小块后仍出现。元数据单独使用内存映射也曾触发 Windows 1455。改用有界文件读取并校验文件头、类型、无重叠连续偏移和总长度，未更改系统设置。见 [头部负例](../tests/headers.py)与[产物一致性](../evidence/final/roundtrip.json)。
- 保留旧临时解压目录 runs/package-check，跟踪文件及归档均不含 runs 工作目录。硬件计数器仍为 BLOCKED，使用 Event 和既有 Systems 记录。
