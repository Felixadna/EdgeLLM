#include "edge/model.hpp"
#include <iostream>
#include <random>
using namespace edge;

static void check(GPU& g, int n, int k) {
    constexpr int group = 128;
    std::mt19937 rnd(17);
    int stride = (k + 1) / 2, groups = (k + 127) / 128;
    std::vector<unsigned char> packed(n * stride);
    std::vector<uint16_t> scales(n * groups), x(8 * k);
    for (auto& v : packed)
        v = (1 + rnd() % 15) | ((1 + rnd() % 15) << 4);
    for (auto& s : scales)
        s = (9 + rnd() % 3) << 10;
    for (auto& a : x)
        a = ((10 + rnd() % 3) << 10) | ((rnd() % 2) << 15);
    Buffer w(g, packed.size()), s(g, 2 * scales.size()), in(g, 2 * x.size()), fp(g, 2 * n * k),
        out(g, 16 * n);
    g.upload(w.p, packed.data(), w.bytes);
    g.upload(s.p, scales.data(), s.bytes);
    g.upload(in.p, x.data(), in.bytes);
    auto expand = [&](bool vec) {
        g.run(vec ? "unpack8" : "unpack4", ((vec ? n * k / 8 : n * k) + 255) / 256, 256, 1, w.p, s.p, fp.p,
              n, k, group);
    };
    std::vector<uint16_t> decoded(n * k);
    expand(false);
    g.download(decoded.data(), fp.p, fp.bytes);
    for (int i = 0; i < n * k; i++) {
        int r = i / k, c = i % k;
        int q = int((packed[r * stride + c / 2] >> (4 * (c % 2))) & 15) - 8;
        if (to_float(decoded[i]) != q * to_float(scales[r * groups + c / group]))
            throw std::runtime_error("unpack");
    }
    if (k % 8 == 0) {
        std::vector<uint16_t> vec(n * k);
        expand(true);
        g.download(vec.data(), fp.p, fp.bytes);
        if (decoded != vec)
            throw std::runtime_error("unpack8");
    }
    for (int m : {1, 2, 4, 8}) {
        auto op = [&](int mode) {
            int blocks = ((n + 3) / 4) * m;
            switch (mode) {
            case 0:
                g.linear(fp.p, in.p, out.p, n, k, m);
                break;
            case 1:
                g.run("gemv_warp", blocks, 32, 4, fp.p, in.p, out.p, n, k);
                break;
            case 2:
                g.run("gemv_cta", n * m, 32, 4, fp.p, in.p, out.p, n, k);
                break;
            case 3:
                g.run("w4vec", blocks, 32, 4, w.p, s.p, in.p, out.p, n, k, group);
                break;
            case 4:
                g.run("w4small", ((m + 3) / 4) * ((n + 3) / 4), 32, 4, w.p, s.p, in.p, out.p, n, k, group,
                      m);
                break;
            default:
                expand(mode == 6);
            }
        };
        const char* names[] = {"cublas", "warp", "cta8", "w4vec", "w4small", "unpack4", "unpack8"};
        int count = k % 8 ? 3 : (m == 1 ? 7 : 5);
        std::vector<uint16_t> ref(m * n), host(m * n);
        for (int mode = 0; mode < count; mode++) {
            for (int i = 0; i < 8; i++)
                op(mode);
            if (mode >= 5)
                continue;
            g.download(host.data(), out.p, host.size() * 2);
            if (mode == 0) {
                ref = host;
                for (int i = 0; i < m * n; i++) {
                    float exact = 0;
                    for (int j = 0; j < k; j++)
                        exact += to_float(decoded[(i % n) * k + j]) * to_float(x[(i / n) * k + j]);
                    if (std::abs(exact - to_float(ref[i])) > std::max(1e-6f, std::abs(exact) * 0.0005f))
                        throw std::runtime_error("cuBLAS vs host");
                }
            }
            for (int i = 0; i < n * m; i++)
                if (to_float(ref[i]) != to_float(host[i]))
                    throw std::runtime_error(names[mode]);
        }
        for (int t = 0; t < 15; t++)
            for (int i = 0; i < count; i++) {
                int mode = (t + i) % count;
                auto ms = g.measure([&]() { op(mode); }, 20);
                std::cout << m << ',' << n << ',' << k << ',' << names[mode] << ',' << t << ',' << 1000 * ms
                          << '\n';
            }
    }
}
int main() try {
    GPU g("src/kernels.cu");
    g.strict_reduction();
    std::cout << "m,n,k,op,trial,us\n";
    check(g, 7, 129);
    check(g, 2048, 1024);
    check(g, 4096, 2560);
    check(g, 9728, 2560);
    check(g, 2560, 9728);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
