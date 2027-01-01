# EdgeLLM — A Lightweight C++/CUDA LLM Inference Engine with Optimized GPU Kernels

[中文](README_CN.md) · [Source map](docs/SOURCE_CODE_MAP.md) · [Reproduction](docs/BUILD.md) · [Benchmark protocol](docs/BENCHMARK.md) · [v1.0.0](https://github.com/Felixadna/EdgeLLM/releases/tag/v1.0.0)

EdgeLLM runs Qwen3-0.6B and Qwen3-4B on one NVIDIA GPU. Its C++17 runtime owns model weights, tokenization, sampling and KV pages. The project investigates when compressed weight reads pay off during decode and what that choice costs during prefill.

## What changed at batch one

On an RTX 4090, Qwen3-4B decoded **174.02 tokens/s with W4A16 vs 92.54 with FP16**. The 88.1% gain compares two complete execution paths. Allocated weight bytes fell by 67.04%. Including the first token, throughput rose from 87.73 to 142.25 tokens/s.

![FP16 and g128 hybrid on RTX 4090, including slower time to first token](docs/figures/headline.png)

Those are [historical measurements](docs/PERFORMANCE_REPORT.md) archived at `6386717`. Both used 64-row chunks, eight KV partitions and CUDA Graph replay. Medians exclude two initial trials. Time to first token (TTFT) rose from **29.72 to 46.77 ms**. A separate [314-target regression](docs/CORRECTNESS_REPORT.md) saw perplexity rise from **37.24 to 44.21**. Weight bytes exclude KV, workspace and driver allocations. At batch 16, the W4 small path lost to dense FP16.

[FP16 samples](evidence/runs/sweep-4B/0_1_128_32_64_8_baseline_1.csv) · [W4 hybrid samples](evidence/runs/sweep-4B/hybrid-final.csv) · [Memory and batch scaling](docs/4B.png)

## Inside the runtime

![Three data paths from checkpoint, requests and KV pages to the CUDA stream](docs/figures/architecture.png)

The [forward pass](include/edge/model.hpp) runs embedding → RMSNorm → Q/K/V → Q/K Norm and RoPE → causal grouped-query attention → output projection and residual → RMSNorm and SwiGLU MLP → residual. Final normalization, a tied vocabulary head and host sampling produce the next token.

- **Linear layers.** Dense FP16 uses cuBLAS. The offline [converter](tools/convert.py) packs signed weights in groups of 64 or 128 along K. In hybrid mode, blocks of at least 64 rows expand one matrix into reusable storage before cuBLAS. Single-row decode unpacks eight codes per word in registers and fuses dequantization with the dot product. Small batches reuse weight words across rows.
- **Attention.** [Page leases](include/edge/pages.hpp) reference 16-token blocks with copy-on-write on shared tails. [CUDA kernels](src/kernels.cu) combine local maxima, sums and weighted values across KV partitions. The runtime updates token positions and page tables before replaying a graph keyed by decode batch size.
- **Serving.** A [local Python adapter](tools/server.py) queues requests for a persistent C++ worker. Prompts enter serially. Active requests share a batched decode step. The CLI runs independently of Python after conversion.

![GEMV microbenchmarks on four projection shapes](docs/figures/matrices.png)

The matrix benchmark uses identical representable values with different weight encodings. Custom dense GEMMs remain experiments. See the [kernel inventory](docs/KERNEL_AUDIT.md) and [raw CUDA Event trials](evidence/runs/w4-strict.csv).

### Separate RTX 3060 Laptop experiments

On the 6 GiB laptop GPU, switching 4B g128 from 64-row hybrid to 128-row hybrid8 reduced warm TTFT **279.52 → 121.34 ms** with 12.69 MiB more engine allocations. Decode moved from 52.32 to 51.46 tokens/s. Retaining four Down projections in FP16 separately reduced regression perplexity to 42.84 for 148 MB more weights. These variants have no new 4090 measurements.

[Latency and quality chart](docs/figures/laptop.png) · [Laptop measurements](docs/LAPTOP.md) · [Numerical diagnostics](docs/DIAGNOSTICS.md)

## Run Qwen3-0.6B

Tested on Ubuntu 22.04 with CUDA 12.4 and RTX 4090, plus Windows 11 with CUDA 12.1 libraries and RTX 3060 Laptop. Linux needs CMake, a C++17 compiler, CUDA Driver, NVRTC, cuBLAS, PCRE2, libunistring and Python 3.12 with PyTorch for the reference tests. Run from the repository root.

```bash
git clone https://github.com/Felixadna/EdgeLLM.git
cd EdgeLLM
GPU=ON bash scripts/build.sh
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/prepare.sh 0.6B
build/edgellm-cli --model models/0.6B/128.edge --chat --prompt "What is a GPU?" --new 64 --chunk 64 --w4 hybrid --graph --splits 8
```

Preparation downloads public model files, checks SHA-256 and exports the tokenizer and FP16/g64/g128 weights. Use `4B` for the larger checkpoint and allow sufficient disk space. [Pinned sources](tools/download.py) · [Linux and Windows setup](docs/BUILD.md) · [SDK and HTTP examples](docs/USAGE.md)

## Check results

The first two commands verify saved records with Python alone. The last two need the GPU build and prepared model. For CPU-only tests use `bash scripts/build.sh build-cpu`.

```bash
python tools/check_evidence.py
python tools/check_final.py
build/edgellm-bench
build/edgellm-throughput models/0.6B/128.edge 1 128 32 5 64 8 hybrid 1
```

For the exact 4B experiment commands see the [evidence map](docs/RESUME_FINAL_EVIDENCE.md). Run `python docs/figures/render.py` with Matplotlib to reproduce the diagrams and recompute the headline values.

**Limits.** One strict FP32 fixture changes a near-tied token. Precision-matched tests agree at all 22 checked positions per model and format. The short corpus cannot establish general accuracy. Hardware counter access was blocked. The worker is a local greedy chat subset. [Known issues](docs/BUG_LOG.md) · [Audit](docs/FINAL_AUDIT.md)

[MIT](LICENSE) covers the project sources. [Contributions](docs/PROJECT_CONTRIBUTIONS.md) distinguish the existing prototype, AI-assisted development and external libraries. [Third-party notices](THIRD_PARTY_NOTICES) cover separate dependencies. No checkpoints or GPU binaries are distributed.
