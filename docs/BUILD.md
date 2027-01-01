# 构建和复现

## 云端验证环境

Ubuntu 22.04 用户空间、Linux x86-64、GCC 11.4、CMake 3.22.1、Python 3.12.3、PyTorch 2.5.1+cu124、CUDA Toolkit 12.4.131、Driver 595.71.05、RTX 4090 24564 MiB。容器 CPU 限额 16 核，内存限额 120 GiB，数据盘 50 GiB。两个模型及三种格式建议留 35 GiB，完整 4B FP32 参考建议 32 GiB 以上主存。Docker 未使用。

Ubuntu 22.04 需要 g++、cmake、curl、python3-venv、libpcre2-8-0、libunistring2。GPU 测试需要可解析 libcuda.so.1、libnvrtc.so.12、libcublas.so.12，运行目录为项目根。代码在运行时读取 src/kernels.cu，首次编译和 cuBLAS 懒加载会影响首个调用。只加载可信代码和文件。CPU 测试无需 CUDA 或 Python。

```bash
bash scripts/build.sh build-cpu
TYPE=Debug SAN=ON bash scripts/build.sh build-san
GPU=ON bash scripts/build.sh build
```

## 准备数据

推荐在有 CUDA 12.4 与 PyTorch 2.5.1 的镜像内创建隔离环境。若镜像不带 PyTorch，在虚拟环境中先安装匹配版本。下面两条下载路线任选一条。脚本在本地生成大文件，重复转换会替换同名派生文件。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/prepare.sh 0.6B
bash scripts/prepare.sh 4B
```

prepare 先核对摘要，再从 ModelScope 或 HF 镜像拉取缺失文件。网络较慢时可以在 prepare 前运行 `python tools/ranges.py 4B 8` 按范围预取大文件并校验。主站可达时直接使用固定版本。

```bash
python tools/download.py 0.6B 4B
for size in 0.6B 4B; do
    python tools/vocab.py models/$size
    for g in 0 64 128; do
        OMP_NUM_THREADS=4 python tools/convert.py models/$size models/$size/$g.edge --group $g
    done
done
```

## 检验

```bash
bash scripts/verify.sh build 0.6B
python tests/http_test.py models/0.6B/128.edge
bash scripts/check_gpu.sh
```

verify 保留严格 FP32 夹具的非零返回值，继续运行精度匹配对照。详见 CORRECTNESS_REPORT。check_gpu 需要已激活的 .venv 与 build 目录，分别查看 runs 下的日志。nsys 需在 PATH 中，ncu 权限由机器提供者管理。

## Windows

实测 Windows 11 Home China、i9-12900H 14 核 20 线程、约 16 GiB RAM、RTX 3060 Laptop 6144 MiB、驱动 546.30。初检 C 盘剩余约 33.7 GiB，D 盘约 37.5 GiB。Git 2.54，Python 3.11.5。PATH 缺少 nvcc、GCC、CMake、Nsight、Docker。使用项目外置 Zig 0.15.2 工具、CUDA 12.1 版 PyTorch 携带的动态库、pcre2-8.dll 和 utf8proc.dll。独立 CLI 只需 DLL，不启动 Python。中文可将 UTF-8 字节通过标准输入交给 `--prompt -`。4B FP16 权重超过本机显存，使用 4B INT4。标准复现平台为上述 Linux。

## 冻结版补测

Windows 上从工程根目录运行，先将 CUDA 12、PCRE2、utf8proc 所在目录加入当前进程 PATH，或向构建脚本传入相应目录。新记录的离线 Python 为 3.13.7、NumPy 2.3.4、Torch 2.12.0+cpu、Transformers 5.10.2、tokenizers 0.22.2、safetensors 0.6.2。作图使用单独的 Matplotlib 环境。C++ GPU 执行仍用 CUDA 12.1。以下路径假设已准备两套模型，4B 在本机只需原始分片、词表和 g128 文件。试验派生物约需另外 11 GB。以下命令将结果留在 runs，不覆盖发布证据。

```powershell
./scripts/windows.ps1 -Zig zig -Gpu -Full
python tests/headers.py
python tests/fixture.py
python tests/invalid.py build-win/edgellm-cli.exe
python tests/rank_audit.py build-win/edgellm-cli.exe runs/rank.json
python tests/roundtrip.py runs/roundtrip.json
python tools/convert.py models/4B models/4B/fit.edge --group 128 --fit
python tools/mixed.py models/4B
python tests/score.py build-win/edgellm-score.exe models/4B runs/final 128 v down fit
python tools/sensitivity.py models/4B runs/final/sensitivity.csv
./build-win/test-batch.exe models/0.6B/0.edge models/0.6B/64.edge models/0.6B/128.edge models/4B/128.edge models/4B/down.edge
python tests/http_test.py models/0.6B/128.edge build-win/edgellm-worker.exe
python tools/local_sweep.py build-win/edgellm-throughput.exe runs/final/sweep
python -c "import subprocess; subprocess.run(['build-win/edgellm-linear.exe'], stdout=open('runs/final/linear.csv','wb'), check=True)"
python tools/report.py runs/final --out runs/summary
```

Linux 对应可执行文件位于 build 下，省去 .exe。roundtrip 以既有转换物为参照，重新生成的夹具可能随 Transformers 版本变化。旧 4090 的精确分配策略见 Git 6386717，新版缩小了 logits 预留。对外发布不附带二进制、权重或私有路径。
