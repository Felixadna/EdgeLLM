#include "edge/model.hpp"
#include <random>
#include <iostream>
using namespace edge;
using Half = uint16_t;

static void close_to(float a, float b) {
    if (!std::isfinite(a) || std::abs(a - b) > 0.0006f * std::abs(b) + 0.00001f)
        throw std::runtime_error("element mismatch " + std::to_string(a) + " expected " +
                                 std::to_string(b));
}
static std::vector<float> read(GPU& g, Buffer& a) {
    std::vector<Half> raw(a.bytes / 2);
    g.download(raw.data(), a.p, a.bytes);
    std::vector<float> data(raw.size());
    std::transform(raw.begin(), raw.end(), data.begin(), to_float);
    return data;
}
template <class F> void time_op(GPU& g, const std::string& name, int length, F op) {
    for (int j = 0; j < 8; j++)
        op();
    for (int i = 0; i < 11; i++)
        std::cout << name << ',' << length << ',' << i << ',' << 1000 * g.measure(op, 30) << '\n';
}
static void elementwise(GPU& g) {
    const int n = 1025;
    std::vector<Half> raw(n);
    for (int j = 0; j < n; j++)
        raw[j] = Half(((j % 2) << 15) | ((j % 5 + 12) << 10));
    Buffer x(g, n * 2), up(g, n * 2), y(g, n * 2), w(g, n * 2);
    g.upload(x.p, raw.data(), x.bytes);
    g.upload(up.p, raw.data(), x.bytes);
    std::vector<Half> ones(n, 0x3c00);
    g.upload(w.p, ones.data(), w.bytes);
    auto values = read(g, x);
    double z = 0, a = 0;
    for (float v : values) {
        z += std::exp(v);
        a += v * v;
    }
    for (std::string name : {"silu", "softmax", "rms", "swiglu", "add_norm", "residual"}) {
        auto op = [&]() {
            if (name == "silu")
                g.run("silu", 5, 256, 1, x.p, y.p, n);
            if (name == "softmax")
                g.run("softmax", 1, 32, 1, x.p, y.p, n);
            if (name == "rms")
                g.run("rms", 1, 256, 1, x.p, w.p, y.p, n, 1e-6f);
            if (name == "swiglu")
                g.run("swiglu", 5, 256, 1, up.p, x.p, n);
            if (name == "add_norm")
                g.run("add_norm", 1, 256, 1, up.p, x.p, w.p, y.p, n, 1e-6f);
            if (name == "residual")
                g.run("residual", 5, 256, 1, up.p, x.p, n);
        };
        g.upload(up.p, raw.data(), x.bytes);
        op();
        auto out = read(g, name == "swiglu" || name == "residual" ? up : y);
        for (int j = 0; j < n; j++) {
            float v = values[j];
            if (name == "silu")
                close_to(out[j], v / (1 + std::exp(-v)));
            if (name == "softmax")
                close_to(out[j], std::exp(v) / z);
            if (name == "rms")
                close_to(out[j], v / std::sqrt(a / n + 1e-6));
            if (name == "add_norm")
                close_to(out[j], 2 * v / std::sqrt(4 * a / n + 1e-6));
            if (name == "residual")
                close_to(out[j], 2 * v);
            if (name == "swiglu")
                close_to(out[j], v * v / (1 + std::exp(-v)));
        }
        // Repeated in-place SwiGLU needs bounded factors for timing.
        if (name == "swiglu")
            g.upload(x.p, ones.data(), x.bytes);
        time_op(g, name, n, op);
        if (name == "swiglu")
            g.upload(x.p, raw.data(), x.bytes);
    }
}
static void attention(GPU& g) {
    constexpr int d = 128, heads = 4, kv = 2, page = 16, pages = 65, stride = pages + 2, n = kv * d;
    std::mt19937 rng(7);
    std::vector<int> meta(stride);
    std::iota(meta.begin() + 2, meta.end(), 0);
    std::shuffle(meta.begin() + 2, meta.end(), rng);
    std::vector<Half> query(heads * d), keys(pages * page * n), values(keys.size());
    for (auto a : {&query, &keys, &values})
        for (auto& h : *a)
            h = Half(((rng() % 2) << 15) | ((rng() % 5 + 11) << 10));
    Buffer q(g, heads * d * 2), k(g, keys.size() * 2), v(g, k.bytes), table(g, stride * 4);
    Buffer output(g, q.bytes), partial(g, heads * 16 * (d + 2) * 4), raw(g, 2 * n), target(g, k.bytes),
        second(g, k.bytes);
    g.upload(k.p, keys.data(), k.bytes);
    g.upload(v.p, values.data(), v.bytes);
    g.upload(q.p, query.data(), q.bytes);
    g.upload(raw.p, values.data(), raw.bytes);
    for (int len : {1, 15, 16, 17, 31, 32, 33, 129, 1025}) {
        meta[1] = len - 1;
        g.upload(table.p, meta.data(), table.bytes);
        auto slot = [&](int t) { return meta[2 + t / page] * page + t % page; };
        auto append = [&]() {
            g.run("append", 1, 256, 1, raw.p, raw.p, target.p, second.p, table.p, stride, page, n);
        };
        append();
        std::vector<Half> back(n);
        g.download(back.data(), target.p + slot(len - 1) * n * 2, n * 2);
        if (!std::equal(back.begin(), back.end(), values.begin()))
            throw std::runtime_error("KV write");
        g.download(back.data(), second.p + slot(len - 1) * n * 2, n * 2);
        if (!std::equal(back.begin(), back.end(), values.begin()))
            throw std::runtime_error("V write");
        if (len == 17)
            time_op(g, "append", len, append);
        std::vector<double> ref(heads * d);
        for (int h = 0; h < heads; h++) {
            double z = 0;
            for (int t = 0; t < len; t++) {
                int base = (slot(t) * kv + h / 2) * d;
                double dot = 0;
                for (int j = 0; j < d; j++)
                    dot += to_float(query[h * d + j]) * to_float(keys[base + j]);
                double a = std::exp(dot / std::sqrt(double(d)));
                z += a;
                for (int j = 0; j < d; j++)
                    ref[h * d + j] += a * to_float(values[base + j]);
            }
            for (int j = 0; j < d; j++)
                ref[h * d + j] /= z;
        }
        for (int splits : {1, 4, 16}) {
            auto op = [&]() {
                g.run("gqa", heads * splits, 32, 1, q.p, k.p, v.p, table.p, output.p, stride, page, kv,
                      heads / kv, d, partial.p, splits);
                if (splits > 1)
                    g.run("merge_gqa", heads, 32, 1, partial.p, output.p, d, splits);
            };
            op();
            auto got = read(g, output);
            for (int j = 0; j < heads * d; j++)
                close_to(got[j], float(ref[j]));
            time_op(g, "gqa" + std::to_string(splits), len, op);
        }
    }
    // Split-half rotation, including different Q and K head counts.
    meta[1] = 17;
    g.upload(table.p, meta.data(), table.bytes);
    auto rotate = [&]() {
        g.run("rotate_qk", heads + kv, d / 2, 1, q.p, raw.p, table.p, stride, heads, kv, d, 1.e6f);
    };
    rotate();
    for (auto tensor : {&q, &raw}) {
        auto& src = tensor == &q ? query : values;
        auto got = read(g, *tensor);
        for (size_t i = 0; i < got.size(); i++) {
            int j = i % (d / 2);
            float theta = 17 * std::pow(1.e6f, -2.f * j / d);
            float t = i % d < d / 2 ? -to_float(src[i + d / 2]) : to_float(src[i - d / 2]);
            close_to(got[i], to_float(src[i]) * std::cos(theta) + t * std::sin(theta));
        }
    }
    time_op(g, "rotate_qk", 17, rotate);
}
int main() try {
    GPU g("src/kernels.cu");
    std::cout << "op,length,trial,us\n";
    elementwise(g);
    attention(g);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}