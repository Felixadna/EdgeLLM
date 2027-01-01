# EdgeLLM

**A Lightweight C++/CUDA LLM Inference Engine with Optimized GPU Kernels**

[中文说明](README_CN.md) · [Build](docs/BUILD.md) · [Accuracy](docs/CORRECTNESS_REPORT.md) · [Performance](docs/PERFORMANCE_REPORT.md) · [Audit](docs/FINAL_AUDIT.md)

A single-GPU research engine for Qwen3-0.6B and Qwen3-4B. The native CLI performs byte-level BPE, chunked prefill, autoregressive decoding, sampling and streaming output. CUDA kernels are compiled at runtime. A separate offline converter accepts Hugging Face safetensors, including sharded models.

## v1.0.0 · measured scope

On RTX 4090, Qwen3-4B, one request, 128 input and 32 output tokens, 64-row chunks, graph on and eight KV partitions, g128 hybrid reached 174.02 vs 92.54 decode tokens/s for FP16. Weight allocations fell from 8.04 to 2.65 GB. TTFT rose from 29.72 to 46.77 ms. A separate 314-target regression went from 37.24 to 44.21 perplexity. These are historical runs from the original release candidate.

![Decode, latency and memory tradeoffs](docs/tradeoffs.png)

[Release notes](RELEASE_NOTES.md) · [Kernel comparisons](docs/KERNEL_AUDIT.md) · [Architecture diagram](docs/ARCHITECTURE.md) · [3060 measurements](docs/LAPTOP.md) · [Numerical diagnostics](docs/DIAGNOSTICS.md)

The new opt-in `--chunk 128 --w4 hybrid8` reduced warm TTFT from 279.52 to 121.34 ms vs 64-row hybrid on a 3060 Laptop at the same input and generation lengths. It added 12.69 MiB of engine allocations. No 4090 retest of this variant. Use `python tools/check_final.py` for the additional evidence.

## Quick start

Use Ubuntu 22.04 x86-64, CUDA 12.x, cuBLAS, NVRTC, PCRE2, libunistring2, CMake and a C++17 compiler. The commands assume Python 3.12 with a compatible PyTorch install. The model preparation step downloads public weights and creates FP16 and two group-wise W4 variants.

```bash
GPU=ON bash scripts/build.sh
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/prepare.sh 0.6B

build/edgellm-cli --model models/0.6B/0.edge --chat --prompt "What is a GPU?" --new 64 --chunk 64 --graph --splits 8
build/edgellm-cli --model models/0.6B/128.edge --chat --prompt "Describe a cache." --new 64 --chunk 64 --w4 hybrid --graph --splits 8
```

For 4B, prepare `4B` and change the model directory. Run from this directory so the executable can find `src/kernels.cu`. Use `bash scripts/build.sh build-cpu` to build and run the host tests on a machine without a GPU.

## Where the work happens

| Area | Implementation |
|---|---|
| Execution | [Model, shape checks, paged requests, streaming forward](include/edge/model.hpp) |
| GPU | [CUDA Driver API, events, NVRTC, graphs and cuBLAS](include/edge/gpu.hpp) |
| Kernels | [Online GQA, split reduction, W4, fused operations and GEMM experiments](src/kernels.cu) |
| Prefix sharing | [RAII leases and copy-on-write](include/edge/pages.hpp) |
| Tools | [Offline conversion](tools/convert.py), [differential audit](tests/audit.py), [benchmarks](docs/BENCHMARK.md) |

The Python HTTP adapter runs a persistent C++ model worker. It supports a local, greedy subset of chat completions with SSE. The CLI has no Python inference dependency.

## Evidence and limits

The [saved runs](evidence/runs/) cover a 4090 and selected laptop checks on a 3060. Run `python tools/check_evidence.py` to validate saved invariants and `python tools/report.py` to regenerate the plots. [Known failures](docs/BUG_LOG.md) include a greedy argmax flip against an FP32 toy oracle. The quantized models exhibit measurable quality loss. The custom GEMM variants are experiments. The runtime uses cuBLAS for dense projections.

[MIT](LICENSE) for original sources. See [third-party notices](THIRD_PARTY_NOTICES) for external components. No checkpoints are bundled.