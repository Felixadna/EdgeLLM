#include "edge/gpu.hpp"
#include <iostream>
int main() try {
    edge::GPU g("src/kernels.cu");
    edge::Buffer w(g, 8), x(g, 4), out(g, 4);
    uint16_t a[] = {0x3c00, 0, 0, 0x4000}, b[] = {0x4000, 0x3c00}, y[2];
    g.upload(w.p, a, 8);
    g.upload(x.p, b, 4);
    g.linear(w.p, x.p, out.p, 2, 2);
    g.run("residual", 1, 256, 1, out.p, x.p, 2);
    g.download(y, out.p, 4);
    if (y[0] != 0x4400 || y[1] != 0x4200)
        throw std::runtime_error("wrong FP16 result");
    std::cout << "NVRTC + cuBLAS + residual OK\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
