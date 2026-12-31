#include "edge/model.hpp"
#include <iostream>
using namespace edge;
template <class F> void invalid(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}
int main() {
    Config c{1024, 3072, 28, 16, 8, 128, 151936, 40960, 1, 128, 151645, 1e-6f, 1e6f};
    c.check();
    invalid([]() { Shape{-1, 64}.elements(); });
    if (c.query() != 2048 || c.key() != 1024)
        return 1;
    invalid([&]() {
        auto a = c;
        a.d = 255;
        a.check();
    });
    invalid([&]() {
        auto a = c;
        a.group = 17;
        a.check();
    });
    invalid([&]() {
        auto a = c;
        a.kv = 0;
        a.check();
    });
    invalid([&]() {
        auto a = c;
        a.h = INT32_MAX;
        a.check();
    });
    invalid([&]() {
        auto a = c;
        a.heads = 15;
        a.check();
    });
    invalid([&]() {
        auto a = c;
        a.eps = NAN;
        a.check();
    });
    invalid([&]() { to_float(0xfc00); });
    invalid([&]() { to_float(0x7fff); });
    for (int i = 0; i < 65536; i++) {
        int e = (i >> 10) & 31, m = i & 1023;
        if (e == 31)
            continue;
        float expected = std::ldexp((i & 32768 ? -1.f : 1.f) * (e ? 1024 + m : m), e ? e - 25 : -24);
        if (to_float(uint16_t(i)) != expected)
            return 2;
    }
    std::cout << "configuration and finite half conversion OK\n";
}