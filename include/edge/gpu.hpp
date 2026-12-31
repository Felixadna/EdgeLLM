#pragma once
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace edge {
using Ptr = uint64_t;
using Handle = void*;

class Library {
    Handle lib = nullptr;

  public:
    Library([[maybe_unused]] const char* win, [[maybe_unused]] const char* linux_name) {
#ifdef _WIN32
        lib = LoadLibraryA(win);
        if (!lib)
            throw std::runtime_error(std::string("missing ") + win);
#else
        lib = dlopen(linux_name, RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            throw std::runtime_error(dlerror());
#endif
    }
    Library(const Library&) = delete;
    ~Library() {
#ifdef _WIN32
        FreeLibrary((HMODULE)lib);
#else
        dlclose(lib);
#endif
    }
    template <class Fn> Fn symbol(const char* name) const {
#ifdef _WIN32
        auto p = GetProcAddress((HMODULE)lib, name);
#else
        auto p = dlsym(lib, name);
#endif
        if (!p)
            throw std::runtime_error(std::string("missing symbol ") + name);
        return reinterpret_cast<Fn>(p);
    }
    template <class... Args> void invoke(const char* name, Args... args) const {
        int rc = symbol<int (*)(Args...)>(name)(args...);
        if (rc)
            throw std::runtime_error(std::string(name) + " failed " + std::to_string(rc));
    }
};

class GPU {
    Library drv{"nvcuda.dll", "libcuda.so.1"};
    Library rtc{"nvrtc64_120_0.dll", "libnvrtc.so.12"};
    Library blas{"cublas64_12.dll", "libcublas.so.12"};
    Handle ctx = nullptr, module = nullptr, stream = nullptr, handle = nullptr;
    std::map<std::string, Handle> functions;
    using Launch = int (*)(Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           Handle, void**, void**);
    Launch launch = drv.symbol<Launch>("cuLaunchKernel");

    void release() noexcept {
        try {
            if (stream)
                sync();
        } catch (...) {
        }
        try {
            if (handle)
                blas.invoke("cublasDestroy_v2", handle);
        } catch (...) {
        }
        try {
            if (module)
                drv.invoke("cuModuleUnload", module);
        } catch (...) {
        }
        try {
            if (stream)
                drv.invoke("cuStreamDestroy_v2", stream);
        } catch (...) {
        }
        try {
            if (ctx)
                drv.invoke("cuCtxDestroy_v2", ctx);
        } catch (...) {
        }
    }

  public:
    explicit GPU(const std::string& path) {
        std::ifstream f(path);
        if (!f)
            throw std::runtime_error("kernel source missing: " + path);
        std::string src((std::istreambuf_iterator<char>(f)), {});
        Handle prog = nullptr;
        try {
            drv.invoke("cuInit", 0u);
            int dev = 0, major = 0, minor = 0;
            drv.invoke("cuDeviceGet", &dev, 0);
            drv.invoke("cuDeviceGetAttribute", &major, 75, dev);
            drv.invoke("cuDeviceGetAttribute", &minor, 76, dev);
            drv.invoke("cuCtxCreate_v2", &ctx, 0u, dev);
            drv.invoke("cuStreamCreate", &stream, 1u);
            blas.invoke("cublasCreate_v2", &handle);
            blas.invoke("cublasSetStream_v2", handle, stream);
            rtc.invoke("nvrtcCreateProgram", &prog, src.c_str(), "kernels.cu", 0, (const char**)nullptr,
                       (const char**)nullptr);
            auto arch = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);
            const char* flags[] = {arch.c_str(), "--std=c++17"};
            try {
                rtc.invoke("nvrtcCompileProgram", prog, 2, flags);
            } catch (...) {
                size_t n = 0;
                rtc.invoke("nvrtcGetProgramLogSize", prog, &n);
                std::vector<char> msg(n + 1);
                rtc.invoke("nvrtcGetProgramLog", prog, msg.data());
                throw std::runtime_error(msg.data());
            }
            size_t n = 0;
            rtc.invoke("nvrtcGetPTXSize", prog, &n);
            std::vector<char> ptx(n);
            rtc.invoke("nvrtcGetPTX", prog, ptx.data());
            rtc.invoke("nvrtcDestroyProgram", &prog);
            drv.invoke("cuModuleLoadData", &module, ptx.data());
        } catch (...) {
            if (prog)
                try {
                    rtc.invoke("nvrtcDestroyProgram", &prog);
                } catch (...) {
                }
            release();
            throw;
        }
    }
    ~GPU() { release(); }
    GPU(const GPU&) = delete;
    std::string attributes(const std::string& name, int threads) {
        auto fn = functions.at(name);
        int regs = 0, shared = 0, count = 0, limit = 0, dev = 0;
        drv.invoke("cuFuncGetAttribute", &regs, 4, fn);
        drv.invoke("cuFuncGetAttribute", &shared, 1, fn);
        drv.invoke("cuOccupancyMaxActiveBlocksPerMultiprocessor", &count, fn, threads, size_t(0));
        drv.invoke("cuDeviceGet", &dev, 0);
        drv.invoke("cuDeviceGetAttribute", &limit, 39, dev);
        return std::to_string(regs) + "," + std::to_string(shared) + "," +
               std::to_string(double(threads) * count / limit);
    }
    size_t free_memory() {
        size_t available, total;
        drv.invoke("cuMemGetInfo_v2", &available, &total);
        return available;
    }
    void sync() { drv.invoke("cuStreamSynchronize", stream); }
    size_t live = 0, peak = 0;
    struct Graph {
        GPU& gpu;
        Handle exec = nullptr;
        explicit Graph(GPU& g) : gpu(g) {}
        Graph(const Graph&) = delete;
        ~Graph() {
            if (exec)
                try {
                    gpu.drv.invoke("cuGraphExecDestroy", exec);
                } catch (...) {
                }
        }
        template <class F> void capture(F body) {
            auto& d = gpu.drv;
            Handle graph = nullptr;
            d.invoke("cuStreamBeginCapture_v2", gpu.stream, 1);
            try {
                body();
            } catch (...) {
                try {
                    d.invoke("cuStreamEndCapture", gpu.stream, &graph);
                } catch (...) {
                }
                if (graph)
                    d.invoke("cuGraphDestroy", graph);
                throw;
            }
            d.invoke("cuStreamEndCapture", gpu.stream, &graph);
            try {
                d.invoke("cuGraphInstantiateWithFlags", &exec, graph, uint64_t(0));
            } catch (...) {
                d.invoke("cuGraphDestroy", graph);
                throw;
            }
            d.invoke("cuGraphDestroy", graph);
        }
        void replay() { gpu.drv.invoke("cuGraphLaunch", exec, gpu.stream); }
    };
    Ptr allocate(size_t n) {
        if (!n || n > SIZE_MAX - live)
            throw std::overflow_error("bad allocation");
        Ptr p = 0;
        drv.invoke("cuMemAlloc_v2", &p, n);
        live += n;
        if (live > peak)
            peak = live;
        return p;
    }
    void free(Ptr p, size_t bytes) noexcept {
        try {
            drv.invoke("cuMemFree_v2", p);
            live -= bytes;
        } catch (...) {
        }
    }
    void upload(Ptr dst, const void* src, size_t n) {
        sync();
        drv.invoke("cuMemcpyHtoDAsync_v2", dst, src, n, stream);
        sync();
    }
    void download(void* dst, Ptr src, size_t n) {
        sync();
        drv.invoke("cuMemcpyDtoH_v2", dst, src, n);
    }
    void copy(Ptr dst, Ptr src, size_t n) { drv.invoke("cuMemcpyDtoDAsync_v2", dst, src, n, stream); }
    template <class... Args>
    void run(const char* name, unsigned blocks, unsigned x, unsigned y, Args... args) {
        auto& fn = functions[name];
        if (!fn)
            drv.invoke("cuModuleGetFunction", &fn, module, name);
        void* params[] = {static_cast<void*>(&args)...};
        int rc = launch(fn, blocks, 1, 1, x, y, 1, 0, stream, params, nullptr);
        if (rc)
            throw std::runtime_error(std::string(name) + " launch " + std::to_string(rc));
    }
    void strict_reduction() {
        // CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION (CUDA 12).
        blas.invoke("cublasSetMathMode", handle, 16);
    }
    // W[N,K] and X[M,K] in row-major order. cuBLAS sees W^T and X^T.
    void linear(Ptr w, Ptr x, Ptr y, int n, int k, int m = 1) {
        float alpha = 1, beta = 0;
        blas.invoke("cublasGemmEx", handle, 1, 0, n, m, k, &alpha, (const void*)w, 2, k, (const void*)x, 2,
                    k, &beta, (void*)y, 2, n, 68, -1);
    }
    template <class Op> float measure(Op op, int count) {
        Handle a = nullptr, b = nullptr;
        float ms = 0;
        auto cleanup = [&]() noexcept {
            for (auto e : {a, b})
                if (e)
                    try {
                        drv.invoke("cuEventDestroy_v2", e);
                    } catch (...) {
                    }
        };
        try {
            drv.invoke("cuEventCreate", &a, 0u);
            drv.invoke("cuEventCreate", &b, 0u);
            drv.invoke("cuEventRecord", a, stream);
            for (int i = 0; i < count; ++i)
                op();
            drv.invoke("cuEventRecord", b, stream);
            drv.invoke("cuEventSynchronize", b);
            drv.invoke("cuEventElapsedTime", &ms, a, b);
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
        return ms / count;
    }
};
struct Buffer {
    GPU* gpu;
    Ptr p;
    size_t bytes;
    Buffer(GPU& g, size_t n) : gpu(&g), p(g.allocate(n)), bytes(n) {}
    Buffer(Buffer&& other) noexcept : gpu(other.gpu), p(other.p), bytes(other.bytes) { other.p = 0; }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p)
            gpu->free(p, bytes);
    }
};
} // namespace edge
