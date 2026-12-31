#include "edge/model.hpp"
#include <iostream>
#include <random>
using namespace edge;

static void series(GPU& g, int m, int n, int k) {
    Buffer w(g, 2 * n * k), x(g, 2 * m * k), y(g, 2 * m * n);
    std::mt19937 rng(137);
    for (auto dst : {&w, &x}) {
        std::vector<uint16_t> data(dst->bytes / 2);
        for (auto& h : data)
            h = uint16_t((rng() % 2 << 15) | ((10 + rng() % 3) << 10));
        g.upload(dst->p, data.data(), dst->bytes);
    }
    std::vector<uint16_t> ref(m * n), got(m * n);
    g.linear(w.p, x.p, y.p, n, k, m);
    g.download(ref.data(), y.p, y.bytes);
    for (int variant = -1; variant <= 5; variant++) {
        auto name = variant < 0 ? "cublas" : "gemm" + std::to_string(variant);
        int size = variant == 2 ? 16 : (variant == 5 ? 64 : 32);
        int blocks = variant == 0   ? (m * n + 255) / 256
                     : variant == 1 ? (m * n + 7) / 8
                                    : ((m + size - 1) / size) * ((n + size - 1) / size);
        auto op = [&]() {
            if (variant < 0)
                g.linear(w.p, x.p, y.p, n, k, m);
            else
                g.run(name.c_str(), blocks, 256, 1, x.p, w.p, y.p, m, n, k);
        };
        for (int i = 0; i < 5; i++)
            op();
        g.download(got.data(), y.p, y.bytes);
        for (int j = 0; j < m * n; j++)
            if (to_float(got[j]) != to_float(ref[j]))
                throw std::runtime_error(name + " mismatch");
        for (int trial = 0; trial < 15; trial++) {
            float us = g.measure(op, 10) * 1000;
            std::cout << m << ',' << n << ',' << k << ',' << name << ',' << trial << ',' << us << ','
                      << 2. * m * n * k / us / 1e6 << ',' << 2. * (m * k + n * k + m * n) / us / 1e3 << ','
                      << (variant < 0 ? ",," : g.attributes(name, 256)) << '\n';
        }
    }
}
int main() try {
    GPU g("src/kernels.cu");
    g.strict_reduction();
    std::cout << "m,n,k,op,trial,us,tflops,min_GBs,regs,shared_bytes,theoretical_occupancy\n";
    series(g, 17, 67, 129);
    series(g, 256, 256, 256);
    series(g, 64, 2048, 1024);
    series(g, 64, 3072, 1024);
    series(g, 32, 4096, 2560);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}