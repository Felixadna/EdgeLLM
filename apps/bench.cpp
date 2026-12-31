#include "edge/model.hpp"
#include <iostream>
#include <random>
#include <iomanip>
using namespace edge;

// Dyadic values make the reconstructed matrix and dot products exactly representable
// in FP32. cuBLAS and fused kernels must agree after rounding to FP16.
static void bench(GPU& g, int n, int k, int group) {
    int stride = (k + 1) / 2, groups = (k + group - 1) / group;
    std::vector<unsigned char> packed(n * stride);
    std::vector<uint16_t> scales(n * groups), x(k), y(n), baseline(n);
    std::mt19937 rng(42);
    for (auto& b : packed)
        b = (1 + rng() % 15) | ((1 + rng() % 15) << 4);
    for (auto& s : scales)
        s = uint16_t((9 + rng() % 3) << 10);
    for (auto& a : x)
        a = uint16_t(((10 + rng() % 3) << 10) | ((rng() % 2) << 15));
    Buffer w(g, packed.size()), s(g, 2 * scales.size()), in(g, k * 2), out(g, n * 2), fp(g, 2 * n * k);
    g.upload(w.p, packed.data(), w.bytes);
    g.upload(s.p, scales.data(), s.bytes);
    g.upload(in.p, x.data(), in.bytes);
    auto op = [&](int mode) {
        if (mode == 1)
            g.run("unpack4", (n * k + 255) / 256, 256, 1, w.p, s.p, fp.p, n, k, group);
        if (mode <= 1)
            g.linear(fp.p, in.p, out.p, n, k);
        else
            g.run(mode == 2 ? "w4" : "w4vec", (n + 3) / 4, 32, 4, w.p, s.p, in.p, out.p, n, k, group);
    };
    op(1);
    g.download(baseline.data(), out.p, out.bytes);
    std::vector<uint16_t> decoded(n * k);
    g.download(decoded.data(), fp.p, fp.bytes);
    for (int r = 0; r < n; r++) {
        float total = 0;
        for (int c = 0; c < k; c++) {
            int value = ((packed[r * stride + c / 2] >> (4 * (c % 2))) & 15) - 8;
            float ref = value * to_float(scales[r * groups + c / group]);
            if (to_float(decoded[r * k + c]) != ref)
                throw std::runtime_error("unpack mismatch");
            total += ref * to_float(x[c]);
        }
        if (std::abs(total - to_float(baseline[r])) > std::max(1e-6f, std::abs(total) * 0.0005f))
            throw std::runtime_error("cuBLAS mismatch n=" + std::to_string(n) + " k=" + std::to_string(k) +
                                     " row=" + std::to_string(r) + " exact=" + std::to_string(total) +
                                     " cublas=" + std::to_string(to_float(baseline[r])));
    }
    int modes = k % 8 ? 3 : 4;
    for (int mode = 0; mode < modes; mode++) {
        for (int i = 0; i < 12; i++)
            op(mode);
        g.download(y.data(), out.p, out.bytes);
        for (int r = 0; r < n; r++)
            if (to_float(y[r]) != to_float(baseline[r]))
                throw std::runtime_error("fused GEMV mismatch");
    }
    if (k % 8 == 0) {
        constexpr int m = 7;
        Buffer multi(g, 2 * m * k), result(g, 2 * m * n);
        std::vector<uint16_t> inputs(k * m), actual(n * m), expected(n * m);
        for (auto& a : inputs)
            a = uint16_t(((10 + rng() % 3) << 10) | ((rng() % 2) << 15));
        g.upload(multi.p, inputs.data(), multi.bytes);
        g.linear(fp.p, multi.p, result.p, n, k, m);
        g.download(expected.data(), result.p, result.bytes);
        auto small = [&]() {
            g.run("w4small", ((m + 3) / 4) * ((n + 3) / 4), 32, 4, w.p, s.p, multi.p, result.p, n, k, group,
                  m);
        };
        small();
        g.download(actual.data(), result.p, result.bytes);
        for (int i = 0; i < n * m; i++)
            if (to_float(actual[i]) != to_float(expected[i])) {
                double oracle = 0;
                for (int j = 0; j < k; j++)
                    oracle += to_float(decoded[(i % n) * k + j]) * to_float(inputs[(i / n) * k + j]);
                std::cerr << "n=" << n << " k=" << k << " g=" << group << " i=" << i
                          << " exact=" << std::setprecision(12) << oracle
                          << " fused=" << to_float(actual[i]) << " cublas=" << to_float(expected[i])
                          << '\n';
                throw std::runtime_error("small-batch W4 mismatch");
            }
    }
    const char* names[] = {"cublas", "unpack+cublas", "w4", "w4vec"};
    for (int i = 0; i < 31; i++)
        for (int j = 0; j < modes; j++) {
            int mode = (i + j) % modes;
            auto ms = g.measure([&]() { op(mode); }, 20);
            std::cout << n << ',' << k << ',' << group << ',' << names[mode] << ',' << i << ',' << ms * 1000
                      << '\n';
        }
}
int main(int argc, char** argv) try {
    GPU g("src/kernels.cu");
    if (argc == 1)
        g.strict_reduction();
    else if (argc != 2 || std::string(argv[1]) != "--default-reduction")
        return 2;
    std::cout << "n,k,group,backend,trial,us\n";
    for (int group : {64, 128}) {
        bench(g, 7, 129, group);
        bench(g, 2048, 1024, group);
        bench(g, 3072, 1024, group);
        bench(g, 1024, 3072, group);
        bench(g, 4096, 2560, group);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
