// Compiled by NVRTC without toolkit headers. All external buffers are contiguous.
using F16 = unsigned short;
using Offset = unsigned long long;
__device__ float fp(F16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}
__device__ F16 halfbits(float v) {
    F16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
__device__ float sum32(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return __shfl_sync(0xffffffff, x, 0);
}
extern "C" __global__ void w4(const unsigned char* w, const F16* scales, const F16* x, F16* y, int n, int k,
                              int group) {
    int batch = blockIdx.x / ((n + 3) / 4);
    int r = (blockIdx.x % ((n + 3) / 4)) * 4 + threadIdx.y, lane = threadIdx.x;
    x += batch * k;
    y += batch * n;
    if (r >= n)
        return;
    Offset stride = (k + 1) / 2, groups = (k + group - 1) / group;
    float acc = 0;
    for (int b = lane; b < stride; b += 32) {
        unsigned v = w[r * stride + b];
        float s = fp(scales[r * groups + 2 * b / group]);
        float dot = (int(v & 15) - 8) * fp(x[2 * b]);
        if (2 * b + 1 < k)
            dot += (int(v >> 4) - 8) * fp(x[2 * b + 1]);
        acc = fmaf(dot, s, acc);
    }
    acc = sum32(acc);
    if (!lane)
        y[r] = halfbits(acc);
}
extern "C" __global__ void rms(const F16* x, const F16* w, F16* y, int n, float eps) {
    __shared__ float sums[8];
    int i = threadIdx.x, base = blockIdx.x * n;
    float a = 0;
    for (int j = i; j < n; j += 256) {
        float z = fp(x[base + j]);
        a = fmaf(z, z, a);
    }
    a = sum32(a);
    if (i % 32 == 0)
        sums[i / 32] = a;
    __syncthreads();
    float inv = rsqrtf(sum32(i % 32 < 8 ? sums[i % 32] : 0) / n + eps);
    for (int j = i; j < n; j += 256)
        y[base + j] = halfbits(fp(x[base + j]) * inv * fp(w[j]));
}

extern "C" __global__ void embed_rows(const F16* w, F16* x, const int* meta, int stride, int n) {
    int row = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += 256)
        x[row * n + i] = w[Offset(meta[row * stride]) * n + i];
}
// One launch applies split-half RoPE to normalized Q and K.
extern "C" __global__ void rotate_qk(F16* q, F16* k, const int* meta, int stride, int heads, int kv,
                                     int dim, float theta) {
    int row = blockIdx.x / (heads + kv), h = blockIdx.x % (heads + kv), i = threadIdx.x;
    F16* dst = h < heads ? q + (row * heads + h) * dim : k + (row * kv + h - heads) * dim;
    float c, s;
    sincosf(meta[row * stride + 1] * powf(theta, -2.f * i / dim), &s, &c);
    float a = fp(dst[i]), b = fp(dst[i + dim / 2]);
    dst[i] = halfbits(a * c - b * s);
    dst[i + dim / 2] = halfbits(a * s + b * c);
}
extern "C" __global__ void add_norm(F16* x, const F16* delta, const F16* w, F16* y, int n, float eps) {
    int row = blockIdx.x, i = threadIdx.x;
    __shared__ float sums[8];
    float a = 0;
    for (int j = i; j < n; j += 256) {
        int p = row * n + j;
        F16 val = halfbits(fp(x[p]) + fp(delta[p]));
        x[p] = val;
        a = fmaf(fp(val), fp(val), a);
    }
    a = sum32(a);
    if (i % 32 == 0)
        sums[i / 32] = a;
    __syncthreads();
    float inv = rsqrtf(sum32(i % 32 < 8 ? sums[i % 32] : 0) / n + eps);
    for (int j = i; j < n; j += 256)
        y[row * n + j] = halfbits(fp(x[row * n + j]) * inv * fp(w[j]));
}
extern "C" __global__ void residual(F16* x, const F16* delta, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] = halfbits(fp(x[i]) + fp(delta[i]));
}
extern "C" __global__ void swiglu(F16* gate, const F16* up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float x = fp(gate[i]);
        gate[i] = halfbits(x / (1 + expf(-x)) * fp(up[i]));
    }
}
// Row metadata = token, logical position, physical page numbers.
__device__ Offset slot_at(const int* meta, int pos, int width) {
    return Offset(meta[2 + pos / width]) * width + pos % width;
}
extern "C" __global__ void append(const F16* k, const F16* v, F16* keys, F16* vals, const int* meta,
                                  int stride, int width, int n) {
    int row = blockIdx.x;
    const int* entry = meta + row * stride;
    Offset start = slot_at(entry, entry[1], width) * n;
    for (int i = threadIdx.x; i < n; i += 256) {
        keys[start + i] = k[row * n + i];
        vals[start + i] = v[row * n + i];
    }
}
// One warp per (row, query head, partition). A partition stores m, sum and
// unnormalised weighted values; empty partitions have zero mass.
extern "C" __global__ void gqa(const F16* q, const F16* k, const F16* v, const int* meta, F16* out,
                               int stride, int page, int kv_heads, int ratio, int dim, float* partial,
                               int splits) {
    int idx = blockIdx.x / splits, part = blockIdx.x % splits, heads = kv_heads * ratio;
    int h = idx % heads, lane = threadIdx.x;
    meta += idx / heads * stride;
    int length = meta[1] + 1;
    float a[8] = {}, query[8], m = -3.402823e38f, z = 0.f;
    for (int i = lane; i < dim; i += 32)
        query[i / 32] = fp(q[idx * dim + i]);
    for (int t = part * length / splits; t < (part + 1) * length / splits; t++) {
        Offset base = (slot_at(meta, t, page) * kv_heads + h / ratio) * dim;
        float dot = 0;
        for (int i = lane; i < dim; i += 32)
            dot = fmaf(query[i / 32], fp(k[base + i]), dot);
        float score = sum32(dot) * rsqrtf(float(dim));
        float next = fmaxf(m, score), alpha = expf(m - next), beta = expf(score - next);
        z = z * alpha + beta;
        for (int i = lane; i < dim; i += 32)
            a[i / 32] = a[i / 32] * alpha + beta * fp(v[base + i]);
        m = next;
    }
    if (splits == 1) {
        for (int i = lane; i < dim; i += 32)
            out[idx * dim + i] = halfbits(a[i / 32] / z);
    } else {
        float* dst = partial + Offset(blockIdx.x) * (dim + 2);
        if (!lane) {
            dst[0] = m;
            dst[1] = z;
        }
        for (int i = lane; i < dim; i += 32)
            dst[i + 2] = a[i / 32];
    }
}
extern "C" __global__ void merge_gqa(const float* partial, F16* out, int dim, int splits) {
    int idx = blockIdx.x;
    const float* p = partial + Offset(idx) * splits * (dim + 2);
    float m = -3.402823e38f;
    for (int j = 0; j < splits; j++)
        m = fmaxf(m, p[j * (dim + 2)]);
    for (int i = threadIdx.x; i < dim; i += 32) {
        float z = 0, y = 0;
        for (int j = 0; j < splits; j++) {
            auto r = p + j * (dim + 2);
            float a = expf(r[0] - m);
            z += a * r[1];
            y += a * r[2 + i];
        }
        out[idx * dim + i] = halfbits(y / z);
    }
}
extern "C" __global__ void unpack4(const unsigned char* w, const F16* s, F16* dst, int n, int k,
                                   int group) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * k)
        return;
    int r = i / k, c = i % k;
    int byte = w[r * ((k + 1) / 2) + c / 2];
    int value = ((byte >> (4 * (c % 2))) & 15) - 8;
    dst[i] = halfbits(value * fp(s[r * ((k + group - 1) / group) + c / group]));
}
// Fast path requires K divisible by 8. Each lane consumes one 32-bit word.
// K must be divisible by eight. Each lane expands one word into a 16-byte store.
extern "C" __global__ void unpack8(const unsigned* w, const F16* scales, uint4* out, int n, int k,
                                   int group) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * (k / 8))
        return;
    int r = i / (k / 8), col = i % (k / 8);
    float scale = fp(scales[r * ((k + group - 1) / group) + col * 8 / group]);
    unsigned bits = w[i], pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned lo = halfbits((int(bits & 15) - 8) * scale);
        unsigned hi = halfbits((int((bits >> 4) & 15) - 8) * scale);
        pair[j] = lo | (hi << 16);
        bits >>= 8;
    }
    out[i] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
}
extern "C" __global__ void w4vec(const unsigned* w, const F16* s, const F16* x, F16* y, int n, int k,
                                 int group) {
    int batch = blockIdx.x / ((n + 3) / 4);
    int row = (blockIdx.x % ((n + 3) / 4)) * 4 + threadIdx.y, lane = threadIdx.x;
    x += batch * k;
    y += batch * n;
    if (row >= n)
        return;
    float acc = 0;
    for (int b = lane; b < k / 8; b += 32) {
        unsigned word = w[Offset(row) * (k / 8) + b];
        float scale = fp(s[row * ((k + group - 1) / group) + 8 * b / group]);
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            dot = fmaf(int((word >> (j * 4)) & 15) - 8, fp(x[b * 8 + j]), dot);
        acc = fmaf(dot, scale, acc);
    }
    acc = sum32(acc);
    if (!lane)
        y[row] = halfbits(acc);
}
// Four activations per warp share each packed weight and group scale.
extern "C" __global__ void w4small(const unsigned* w, const F16* s, const F16* x, F16* y, int n, int k,
                                   int group, int rows) {
    int tiles = (n + 3) / 4, first = blockIdx.x / tiles * 4;
    int r = blockIdx.x % tiles * 4 + threadIdx.y, lane = threadIdx.x;
    if (r >= n)
        return;
    float acc[4] = {};
    for (int b = lane; b < k / 8; b += 32) {
        unsigned u = w[Offset(r) * (k / 8) + b];
        float scale = fp(s[r * ((k + group - 1) / group) + 8 * b / group]);
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (first + t < rows) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    dot = fmaf(int((u >> (j * 4)) & 15) - 8, fp(x[(first + t) * k + b * 8 + j]), dot);
                acc[t] = fmaf(dot, scale, acc[t]);
            }
    }
    for (int t = 0; t < 4 && first + t < rows; t++) {
        float value = sum32(acc[t]);
        if (!lane)
            y[(first + t) * n + r] = halfbits(value);
    }
}
// Laboratory GEMMs. X[M,K] W[N,K]^T, FP16 storage and FP32 accumulators.
// 0: scalar row per output. 1: cooperate across K using one warp per output.
// Independent dense decode study. The production FP16 backend stays cuBLAS.
extern "C" __global__ void gemv_warp(const F16* w, const F16* x, F16* y, int n, int k) {
    int tiles = (n + 3) / 4, b = blockIdx.x / tiles, r = blockIdx.x % tiles * 4 + threadIdx.y;
    if (r >= n)
        return;
    float acc = 0;
    for (int j = threadIdx.x; j < k; j += 32)
        acc = fmaf(fp(w[r * k + j]), fp(x[b * k + j]), acc);
    acc = sum32(acc);
    if (threadIdx.x == 0)
        y[b * n + r] = halfbits(acc);
}
extern "C" __global__ void gemv_cta(const F16* w, const F16* x, F16* y, int n, int k) {
    int b = blockIdx.x / n, r = blockIdx.x % n, lane = threadIdx.x, warp = threadIdx.y;
    int tid = lane + warp * 32;
    w += r * k;
    x += b * k;
    float acc = 0;
    if (k % 8 == 0) {
        for (int j = tid; j < k / 8; j += 128) {
            uint4 u = reinterpret_cast<const uint4*>(w)[j], v = reinterpret_cast<const uint4*>(x)[j];
            unsigned a[4] = {u.x, u.y, u.z, u.w}, z[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int p = 0; p < 4; p++) {
                acc = fmaf(fp(F16(a[p])), fp(F16(z[p])), acc);
                acc = fmaf(fp(F16(a[p] >> 16)), fp(F16(z[p] >> 16)), acc);
            }
        }
    } else {
        for (int j = tid; j < k; j += 128)
            acc = fmaf(fp(w[j]), fp(x[j]), acc);
    }
    __shared__ float parts[4];
    acc = sum32(acc);
    if (!lane)
        parts[warp] = acc;
    __syncthreads();
    if (!warp) {
        acc = sum32(lane < 4 ? parts[lane] : 0.f);
        if (!lane)
            y[blockIdx.x] = halfbits(acc);
    }
}
extern "C" __global__ void gemm0(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= m * n)
        return;
    float value = 0;
    for (int j = 0; j < k; j++)
        value = fmaf(fp(x[p / n * k + j]), fp(w[p % n * k + j]), value);
    y[p] = halfbits(value);
}
extern "C" __global__ void gemm1(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    int p = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (p >= m * n)
        return;
    float value = 0;
    for (int j = lane; j < k; j += 32)
        value = fmaf(fp(x[p / n * k + j]), fp(w[p % n * k + j]), value);
    value = sum32(value);
    if (!lane)
        y[p] = halfbits(value);
}
template <bool Vec>
__device__ void stage(float* tile, const F16* src, int row0, int rows, int size, int col0, int k) {
    // Pad shared stride to keep simultaneous column reads in distinct banks.
    if constexpr (Vec) {
        for (int p = threadIdx.x; p < size * 8; p += 256) {
            int r = p / 8, c = p % 8 * 2, i = row0 + r, j = col0 + c;
            unsigned pair = 0;
            if (i < rows && j < k) {
                if (k % 2 == 0)
                    pair = reinterpret_cast<const unsigned*>(src)[(i * k + j) / 2];
                else
                    pair = unsigned(src[i * k + j]) | (j + 1 < k ? unsigned(src[i * k + j + 1]) << 16 : 0);
            }
            tile[r * 17 + c] = fp(F16(pair));
            tile[r * 17 + c + 1] = fp(F16(pair >> 16));
        }
    } else {
        for (int p = threadIdx.x; p < size * 16; p += 256) {
            int r = p / 16, c = p % 16;
            tile[r * 17 + c] = (row0 + r < rows && col0 + c < k) ? fp(src[(row0 + r) * k + col0 + c]) : 0;
        }
    }
}
template <int R, bool V> __device__ void tiled(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    constexpr int size = 16 * R;
    __shared__ float a[size * 17], b[size * 17];
    int tiles = (n + size - 1) / size, row = blockIdx.x / tiles * size, col = blockIdx.x % tiles * size;
    int r = threadIdx.x / 16 * R, c = threadIdx.x % 16 * R;
    float acc[R][R] = {};
    for (int t = 0; t < k; t += 16) {
        stage<V>(a, x, row, m, size, t, k);
        stage<V>(b, w, col, n, size, t, k);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; i++) {
#pragma unroll
            for (int u = 0; u < R; u++) {
#pragma unroll
                for (int v = 0; v < R; v++)
                    acc[u][v] = fmaf(a[(r + u) * 17 + i], b[(c + v) * 17 + i], acc[u][v]);
            }
        }
        __syncthreads();
    }
    for (int u = 0; u < R && row + r + u < m; u++) {
        int start = (row + r + u) * n + col + c;
        for (int v = 0; v < R && col + c + v < n; v += (V ? 2 : 1)) {
            F16 lo = halfbits(acc[u][v]);
            if constexpr (V) {
                F16 hi = halfbits(acc[u][v + 1]);
                if (n % 2 == 0)
                    *reinterpret_cast<unsigned*>(y + start + v) = unsigned(lo) | (unsigned(hi) << 16);
                else {
                    y[start + v] = lo;
                    if (col + c + v + 1 < n)
                        y[start + v + 1] = hi;
                }
            } else
                y[start + v] = lo;
        }
    }
}
extern "C" __global__ void gemm2(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    tiled<1, false>(x, w, y, m, n, k);
}
extern "C" __global__ void gemm3(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    tiled<2, false>(x, w, y, m, n, k);
}
extern "C" __global__ void gemm4(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    tiled<2, true>(x, w, y, m, n, k);
}
extern "C" __global__ void gemm5(const F16* x, const F16* w, F16* y, int m, int n, int k) {
    tiled<4, true>(x, w, y, m, n, k);
}
extern "C" __global__ void silu(const F16* x, F16* y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fp(x[i]);
        y[i] = halfbits(v / (1 + expf(-v)));
    }
}
extern "C" __global__ void softmax(const F16* x, F16* y, int n) {
    int row = blockIdx.x, lane = threadIdx.x;
    x += row * n;
    y += row * n;
    float m = -3.402823e38f, s = 0;
    for (int i = lane; i < n; i += 32)
        m = fmaxf(m, fp(x[i]));
    for (int d = 16; d; d /= 2)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    for (int i = lane; i < n; i += 32)
        s += expf(fp(x[i]) - m);
    s = sum32(s);
    for (int i = lane; i < n; i += 32)
        y[i] = halfbits(expf(fp(x[i]) - m) / s);
}