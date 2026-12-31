#include "edge/pages.hpp"
#include <iostream>
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("page invariant");
}
int main() {
    edge::PagePool pool(3, 16);
    for (int i = 0; i < 10000; ++i) {
        auto a = pool.acquire();
        a.ensure(16);
        check(a.table().size() == 1);
        {
            auto b = pool.acquire();
            b.ensure(1);
            a.ensure(17);
            check(a.table()[0] != b.table()[0] && a.table()[1] != b.table()[0]);
            try {
                b.ensure(17);
                return 1;
            } catch (const std::length_error&) {
            }
            check(b.table().size() == 1 && pool.available() == 0);
        }
        check(pool.available() == 1);
        a.ensure(33);
        check(pool.available() == 0);
    }
    check(pool.available() == 3);
    {
        auto a = pool.acquire();
        a.ensure(17);
        auto b = a.fork();
        check(a.shared(1) && b.shared(0) && pool.available() == 1);
        try {
            b.detach(1, [](int, int) { throw std::runtime_error("copy failed"); });
            return 1;
        } catch (const std::runtime_error&) {
        }
        check(a.table() == b.table() && pool.available() == 1);
        b.detach(1, [](int old, int fresh) { check(old != fresh); });
        check(a.shared(0) && !a.shared(1) && pool.available() == 0);
        try {
            b.detach(0, [](int, int) {});
            return 1;
        } catch (const std::length_error&) {
        }
    }
    check(pool.available() == 3);
    std::cout << "10000 page cycles OK\n";
}
