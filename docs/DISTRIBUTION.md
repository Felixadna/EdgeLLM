# GitHub 分发范围与复核

[源码版本](https://github.com/Felixadna/EdgeLLM/tree/v1.0.0) · [发布页](https://github.com/Felixadna/EdgeLLM/releases/tag/v1.0.0) · [CPU 构建记录](https://github.com/Felixadna/EdgeLLM/actions/workflows/cpu.yml)

## 版本约定

| 对象 | 含义 |
|---|---|
| 6386717 | 首次归档，含 RTX 4090 历史原始数据与早期 Windows 记录 |
| 57be913 | 3060 专项的 C++/CUDA 代码，独立目录构建回归见 [clone.log](../evidence/final/clone.log) |
| v1.0.0 → f6ce65381234f10187a65f33e7b6b56477ecb946 | 原验收标签，含最终离线转换器、报告与 219 个文件。Release 使用原有带说明标签 |
| main | 保留完整父提交，增加双语展示、原始数据作图脚本、使用入口、求职证据和学习索引。技术验收报告中的发布与 CI 状态以当时记录为准 |

GitHub 自动生成的 ZIP/TAR 指向标签，首页新增文档请看 main。本地独立 ZIP 及 bundle 保留原状，不作为 Release 附件，平台压缩包无需与本地 ZIP 字节相同。可按 Git 树核对内容。

## 分发清单与检查范围

- 分发 C++/CUDA 源码、构建脚本、Python 工具、轻量自测和自写语料、下载清单、图表、文档、实验 CSV/JSON、处理过的诊断日志、许可、贡献说明和 CPU 工作流。主分支还包含[一份项目简历](RESUME_FINAL_CN.md)、[证据映射](RESUME_FINAL_EVIDENCE.md)、[源码地图](SOURCE_CODE_MAP.md)及[知识清单](MUST_MASTER_CHECKLIST.md)。原版措辞仍在冻结标签中。
- 审查范围覆盖分支及标签可达的提交、标签、目录树、文件内容和文件名，检查常见凭据、连接标识、本机绝对路径、未脱敏字段、构建与模型扩展名、二进制类型、重复文件及体积。原标签含 3 个提交、1 个标签、30 棵树、245 个不同文件对象。两组扫描各保留一份相同的设备描述，以便分目录复核。
- 不分发模型、词表、派生权重、二进制依赖、构建目录、私有机器配置、临时解压目录、完整跟踪二进制和本地备份。日志保留测试时间、设备型号、驱动版本、回环测试地址、相对路径、输出内容和失败样例。模式扫描不能保证识别任意未知格式。
- [MIT](../LICENSE) 适用于项目源码。[外部组件声明](../THIRD_PARTY_NOTICES) 和 [贡献边界](PROJECT_CONTRIBUTIONS.md) 说明参考及依赖。未随仓库附带外部引擎或模型。模型另行获取，仓库只提供版本和校验清单。

## 可复核步骤

```bash
git clone https://github.com/Felixadna/EdgeLLM.git
cd EdgeLLM
git fsck --full --strict
git rev-parse 'v1.0.0^{}'
git diff --exit-code v1.0.0 HEAD -- apps include src tests tools scripts evidence .github CMakeLists.txt requirements.txt LICENSE THIRD_PARTY_NOTICES
python tools/check_evidence.py
python tools/check_final.py
python tests/headers.py
python docs/figures/render.py
```

前两项 Python 核验只需标准库，文件头测试使用 NumPy，图表需要 Matplotlib。[模型与构建](BUILD.md)中的固定来源为 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 与 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)。[官方脚本](../tools/download.py)指定 revision，prepare.sh 的镜像路径使用可变分支，只有与 [0.6B](../tools/0.6B.txt) 和 [4B](../tools/4B.txt) 清单匹配时才接受。镜像内容变化导致校验失败时可切回固定来源。分发核验未重新跑云端 GPU 基准。
