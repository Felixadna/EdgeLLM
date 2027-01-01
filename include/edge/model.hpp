#pragma once
#include "gpu.hpp"
#include "pages.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace edge {
inline float to_float(uint16_t h) {
    int exp = (h >> 10) & 31, mantissa = h & 1023;
    if (exp == 31)
        throw std::domain_error("nonfinite FP16 output");
    if (!exp)
        return (h & 32768 ? -1.f : 1.f) * mantissa * 0x1p-24f;
    uint32_t bits = (uint32_t(h & 32768) << 16) | (uint32_t(exp + 112) << 23) | (uint32_t(mantissa) << 13);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
struct Config {
    int h, f, layers, heads, kv, d, vocab, context, tied, group, eos;
    float eps, theta;
    int query() const { return heads * d; }
    int key() const { return kv * d; }
    void check() const {
        for (int v : {h, f, layers, heads, kv, d, vocab, context})
            if (v <= 0 || v > 1048576)
                throw std::invalid_argument("invalid dimension");
        if (layers > 256 || heads > 256 || heads % kv || d > 256 || d % 2 || h > 32768 || f > 131072 ||
            (tied != 0 && tied != 1) || (group != 0 && group != 64 && group != 128) || eos < -1 ||
            eos >= vocab || !(eps > 0 && eps < 1 && theta > 1 && std::isfinite(theta)))
            throw std::invalid_argument("unsupported model configuration");
    }
};
static_assert(sizeof(Config) == 52);
class Reader {
    std::ifstream f;
    size_t left;
    bool mixed = false;

  public:
    explicit Reader(const std::string& path) : f(path, std::ios::binary | std::ios::ate) {
        if (!f || f.tellg() < 60)
            throw std::runtime_error("missing or short model");
        left = size_t(f.tellg());
        f.seekg(0);
    }
    void read(void* dst, size_t n) {
        if (n > left || !f.read((char*)dst, n))
            throw std::runtime_error("truncated model");
        left -= n;
    }
    Config config() {
        char magic[8];
        read(magic, 8);
        mixed = std::memcmp(magic, "EDGEQ302", 8) == 0;
        if (!mixed && std::memcmp(magic, "EDGEQ301", 8))
            throw std::runtime_error("bad magic");
        Config c{};
        read(&c, sizeof(c));
        c.check();
        if (mixed && c.group != 128)
            throw std::runtime_error("mixed format requires g128");
        return c;
    }
    int shape(int n, int k, int group) {
        int dims[3];
        read(dims, 12);
        if (mixed && group == 128 && dims[2] == 0)
            group = 0;
        if (n != dims[0] || k != dims[1] || group != dims[2])
            throw std::runtime_error("tensor shape or encoding mismatch");
        return group;
    }
    size_t remaining() const { return left; }
};

enum class DataType { FP16, W4 };
struct Shape {
    int n, k;
    size_t elements() const {
        if (n <= 0 || k <= 0 || size_t(n) > SIZE_MAX / size_t(k))
            throw std::overflow_error("tensor shape");
        return size_t(n) * k;
    }
};
struct TensorView {
    Ptr data, scale;
    int n, k, group;
    DataType dtype() const { return group ? DataType::W4 : DataType::FP16; }
};
struct Tensor {
    Buffer storage;
    TensorView view;
    Tensor(GPU& g, Shape shape, int group, size_t payload, size_t bytes)
        : storage(g, bytes), view{storage.p, storage.p + payload, shape.n, shape.k, group} {}
};
using Matrix = TensorView;
struct Layer {
    Matrix input, q, k, v, qn, kn, o, post, gate, up, down;
};
class Model {
    std::vector<Tensor> memory;

  public:
    GPU& gpu;
    Config c;
    Matrix embed, final_norm, head;
    std::vector<Layer> layers;
    size_t weight_bytes = 0;
    Model(GPU& g, const std::string& path) : gpu(g) {
        Reader r(path);
        c = r.config();
        std::vector<char> staging(8 << 20);
        auto load = [&](int n, int k, int group = 0) {
            group = r.shape(n, k, group);
            Shape shape{n, k};
            size_t data = group ? size_t(n) * ((k + 1) / 2) : 2 * shape.elements();
            size_t scales = group ? size_t(n) * ((k + group - 1) / group) * 2 : 0;
            size_t bytes = data + scales;
            if (bytes > r.remaining() || (scales && data % 2))
                throw std::runtime_error("bad payload size or alignment");
            memory.emplace_back(g, shape, group, data, bytes);
            Ptr p = memory.back().view.data;
            for (size_t off = 0; off < bytes; off += staging.size()) {
                size_t count = std::min(bytes - off, staging.size());
                r.read(staging.data(), count);
                g.upload(p + off, staging.data(), count);
            }
            weight_bytes += bytes;
            return memory.back().view;
        };
        int h = c.h, f = c.f, q = c.query(), b = c.key(), a = c.group;
        embed = load(c.vocab, h);
        for (int i = 0; i < c.layers; i++) {
            Layer layer{load(1, h),    load(q, h, a), load(b, h, a), load(b, h, a),
                        load(1, c.d),  load(1, c.d),  load(h, q, a), load(1, h),
                        load(f, h, a), load(f, h, a), load(h, f, a)};
            layers.push_back(layer);
        }
        final_norm = load(1, h);
        head = c.tied ? embed : load(c.vocab, h);
        if (r.remaining())
            throw std::runtime_error("trailing payload");
    }
};

enum class W4 { Scalar, Vector, Small, Explicit, Hybrid };
struct Options {
    bool paged = true, graph = false, fused = true, vector_unpack = false;
    int splits = 1, profile_layer = -1;
    W4 w4 = W4::Scalar;
};

// Model and Engine must outlive their requests. Engine is single-threaded.
// Multiple rows may be consecutive tokens of one request or independent requests.
class Engine {
    Model& model;
    GPU& g;
    const Config& c;
    int capacity, width, blocks, rows, limit;
    Options opt;
    PagePool pool;
    std::vector<Buffer> memory;
    Ptr keys, values, table, x, norm, q, k, v, att, delta, gate, up, logits, partial, scratch = 0;
    std::ofstream trace;
    int position = 0;
    std::map<int, std::unique_ptr<GPU::Graph>> graphs;
    std::vector<bool> warm;
    Ptr alloc(size_t count, size_t unit = 2) {
        if (count > SIZE_MAX / unit)
            throw std::overflow_error("workspace overflow");
        memory.emplace_back(g, count * unit);
        return memory.back().p;
    }
    void dump(const std::string& name, Ptr p, int n) {
        if (!trace.is_open())
            return;
        std::vector<uint16_t> tmp(n);
        g.download(tmp.data(), p, 2 * n);
        trace << position << ' ' << name << ' ' << n << '\n';
        trace.write((char*)tmp.data(), 2 * n);
        if (!trace)
            throw std::runtime_error("trace write failed");
    }
    static int checked(int n, int limit) {
        if (n <= 0 || n > limit)
            throw std::invalid_argument("invalid engine extent");
        return n;
    }
    void linear(const Matrix& a, Ptr in, Ptr out, int m) {
        int n = a.n, k = a.k;
        if (a.dtype() == DataType::FP16)
            return g.linear(a.data, in, out, n, k, m);
        if (opt.w4 == W4::Explicit || (opt.w4 == W4::Hybrid && m >= 64)) {
            if (size_t(n) * k > INT32_MAX - 255)
                throw std::length_error("explicit matrix too large");
            bool vec = opt.vector_unpack && k % 8 == 0;
            int items = vec ? n * (k / 8) : n * k;
            g.run(vec ? "unpack8" : "unpack4", (items + 255) / 256, 256, 1, a.data, a.scale, scratch, n, k,
                  a.group);
            return g.linear(scratch, in, out, n, k, m);
        }
        if ((opt.w4 == W4::Small || opt.w4 == W4::Hybrid) && !(k % 8) && m > 1)
            return g.run("w4small", ((n + 3) / 4) * ((m + 3) / 4), 32, 4, a.data, a.scale, in, out, n, k,
                         a.group, m);
        const char* op = opt.w4 == W4::Scalar || k % 8 ? "w4" : "w4vec";
        g.run(op, ((n + 3) / 4) * m, 32, 4, a.data, a.scale, in, out, n, k, a.group);
    }
    void forward(int m, int outputs) {
        int stride = blocks + 2;
        g.run("embed_rows", m, 256, 1, model.embed.data, x, table, stride, c.h);
        dump("embed", x, c.h);
        for (int i = 0; i < c.layers; i++) {
            auto layer_body = [&]() {
                const Layer& l = model.layers[i];
                std::string prefix = trace.is_open() ? std::to_string(i) + "." : "";
                g.run("rms", m, 256, 1, x, l.input.data, norm, c.h, c.eps);
                dump(prefix + "input", norm, c.h);
                linear(l.q, norm, q, m);
                linear(l.k, norm, k, m);
                linear(l.v, norm, v, m);
                dump(prefix + "q", q, c.query());
                dump(prefix + "k", k, c.key());
                dump(prefix + "v", v, c.key());
                g.run("rms", m * c.heads, 256, 1, q, l.qn.data, q, c.d, c.eps);
                g.run("rms", m * c.kv, 256, 1, k, l.kn.data, k, c.d, c.eps);
                dump(prefix + "qn", q, c.query());
                dump(prefix + "kn", k, c.key());
                g.run("rotate_qk", m * (c.heads + c.kv), c.d / 2, 1, q, k, table, stride, c.heads, c.kv,
                      c.d, c.theta);
                dump(prefix + "qr", q, c.query());
                dump(prefix + "kr", k, c.key());
                size_t off = i * (kv_bytes / 2 / c.layers);
                g.run("append", m, 256, 1, k, v, keys + off, values + off, table, stride, width, c.key());
                g.run("gqa", m * c.heads * opt.splits, 32, 1, q, keys + off, values + off, table, att,
                      stride, width, c.kv, c.heads / c.kv, c.d, partial, opt.splits);
                if (opt.splits > 1)
                    g.run("merge_gqa", m * c.heads, 32, 1, partial, att, c.d, opt.splits);
                dump(prefix + "attention", att, c.query());
                linear(l.o, att, delta, m);
                if (opt.fused)
                    g.run("add_norm", m, 256, 1, x, delta, l.post.data, norm, c.h, c.eps);
                else {
                    g.run("residual", (m * c.h + 255) / 256, 256, 1, x, delta, m * c.h);
                    g.run("rms", m, 256, 1, x, l.post.data, norm, c.h, c.eps);
                }
                dump(prefix + "residual", x, c.h);
                linear(l.gate, norm, gate, m);
                linear(l.up, norm, up, m);
                g.run("swiglu", (m * c.f + 255) / 256, 256, 1, gate, up, m * c.f);
                linear(l.down, gate, delta, m);
                dump(prefix + "mlp", delta, c.h);
                g.run("residual", (m * c.h + 255) / 256, 256, 1, x, delta, m * c.h);
                dump(prefix + "hidden", x, c.h);
            };
            if (opt.profile_layer == i)
                layer_ms.push_back(g.measure(layer_body, 1));
            else
                layer_body();
        }
        if (outputs) {
            g.run("rms", outputs, 256, 1, x + size_t(m - outputs) * 2 * c.h, model.final_norm.data, norm,
                  c.h, c.eps);
            dump("final", norm, c.h);
            linear(model.head, norm, logits, outputs);
            dump("logits", logits, c.vocab);
        }
    }

  public:
    class Request {
        friend class Engine;
        Engine* engine;
        PagePool::Lease lease;
        int position = 0;
        explicit Request(Engine* e) : engine(e), lease(e->pool.acquire()) {}
        Request(Engine* e, const Request& src)
            : engine(e), lease(src.lease.fork()), position(src.position) {}

      public:
        int length() const { return position; }
    };
    Request request() { return Request(this); }
    Request fork(const Request& source) {
        if (source.engine != this || !opt.paged)
            throw std::invalid_argument("requires local paged prefix");
        return Request(this, source);
    }
    size_t available() const { return pool.available(); }
    size_t kv_bytes;
    std::vector<float> layer_ms;
    size_t replays = 0;
    double capture_ms = 0;
    Engine(Model& m, int max_len, int max_rows, int max_requests, Options options = {},
           const std::string& output = "")
        : model(m), g(m.gpu), c(m.c), capacity(checked(max_len, c.context)),
          width(options.paged ? 16 : capacity), blocks((capacity + width - 1) / width),
          rows(checked(max_rows, 512)), limit(max_requests), opt(options),
          pool(blocks * checked(max_requests, 256), width), warm(rows + 1, false) {
        checked(opt.splits, 64);
        if (opt.profile_layer < -1 || opt.profile_layer >= c.layers ||
            (opt.profile_layer >= 0 && (opt.graph || !output.empty())))
            throw std::invalid_argument("layer profiling requires valid eager layer without tracing");
        if (!output.empty()) {
            if (rows != 1 || opt.graph)
                throw std::invalid_argument("trace requires eager single row");
            trace.open(output, std::ios::binary);
            if (!trace)
                throw std::runtime_error("trace open failed");
        }
        size_t slots = size_t(blocks) * max_requests * width * c.layers * c.key();
        kv_bytes = 4 * slots;
        keys = alloc(slots);
        values = alloc(slots);
        table = alloc(rows * (blocks + 2), 4);
        x = alloc(rows * c.h);
        norm = alloc(rows * c.h);
        q = alloc(rows * c.query());
        k = alloc(rows * c.key());
        v = alloc(rows * c.key());
        att = alloc(rows * c.query());
        delta = alloc(rows * c.h);
        gate = alloc(rows * c.f);
        up = alloc(rows * c.f);
        logits = alloc(std::min(rows, limit) * c.vocab); // At most one output per request.
        partial = alloc(size_t(rows) * c.heads * opt.splits * (c.d + 2), 4);
        if (c.group && (opt.w4 == W4::Explicit || opt.w4 == W4::Hybrid))
            scratch = alloc(size_t(c.h) * std::max(c.f, c.query()));
    }
    Engine(const Engine&) = delete;
    // Total KV capacity remains fixed. Allow lightweight handles sharing a prefix
    // but check every materialisation before modifying any request.
    // Submit at most one token per request. For chunked prefill pass a single
    // request and many tokens. Only the last prefill row needs a vocabulary head.
    std::vector<float> run(const std::vector<Request*>& req, const std::vector<int>& tokens,
                           bool output = true) {
        if (req.size() > size_t(limit) || tokens.empty() || tokens.size() > size_t(rows) ||
            (req.size() != 1 && req.size() != tokens.size()))
            throw std::invalid_argument("batch shape");
        int m = int(tokens.size()), stride = blocks + 2;
        bool decode = req.size() == tokens.size();
        int outputs = output ? (decode ? m : 1) : 0;
        std::vector<int> meta(size_t(m) * stride);
        for (size_t i = 0; i < req.size(); i++) {
            auto r = req[i];
            if (!r || r->engine != this || r->position + (decode ? 1 : m) > capacity ||
                std::find(req.begin(), req.begin() + i, r) != req.begin() + i)
                throw std::invalid_argument("duplicate, foreign or full request");
        }
        size_t needed = 0;
        std::map<int, int> writers;
        for (auto r : req) {
            auto used = r->lease.table().size();
            auto after = size_t((r->position + (decode ? 1 : m) + width - 1) / width);
            if (after > used)
                needed += after - used;
            if (r->position % width && r->lease.shared(r->position / width)) {
                int index = r->position / width;
                int id = r->lease.table()[index];
                if (++writers[id] < r->lease.references(index))
                    ++needed;
            }
        }
        if (needed > pool.available())
            throw std::length_error("KV pool exhausted");
        for (int token : tokens)
            if (token < 0 || token >= c.vocab)
                throw std::out_of_range("token");
        for (auto r : req)
            if (r->position % width) {
                r->lease.detach(r->position / width, [&](int old, int fresh) {
                    size_t page_bytes = size_t(width) * c.key() * 2;
                    for (int layer = 0; layer < c.layers; layer++)
                        for (Ptr base : {keys, values}) {
                            Ptr start = base + layer * (kv_bytes / 2 / c.layers);
                            g.copy(start + fresh * page_bytes, start + old * page_bytes,
                                   size_t(r->position % width) * c.key() * 2);
                        }
                    g.sync();
                });
            }
        position = req[0]->position;
        for (int i = 0; i < m; i++) {
            auto& r = *req[decode ? i : 0];
            int* entry = meta.data() + size_t(i) * stride;
            entry[0] = tokens[i];
            entry[1] = r.position + (decode ? 0 : i);
            r.lease.ensure(entry[1] + 1);
            std::copy(r.lease.table().begin(), r.lease.table().end(), entry + 2);
        }
        g.upload(table, meta.data(), meta.size() * 4);
        auto body = [&]() { forward(m, outputs); };
        if (opt.graph && decode && output && warm[m]) {
            auto& graph = graphs[m];
            if (!graph) {
                auto start = std::chrono::steady_clock::now();
                graph = std::make_unique<GPU::Graph>(g);
                try {
                    graph->capture(body);
                } catch (const std::exception& e) {
                    graph.reset();
                    opt.graph = false;
                    std::fprintf(stderr, "capture failed, switching to eager: %s\n", e.what());
                }
                capture_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                        .count();
            }
            if (graph) {
                graph->replay();
                ++replays;
            } else
                body();
        } else {
            body();
            if (decode && output)
                warm[m] = true;
        }
        std::vector<uint16_t> raw(size_t(outputs) * c.vocab);
        if (output)
            g.download(raw.data(), logits, raw.size() * 2);
        else
            g.sync();
        std::vector<float> scores(raw.size());
        std::transform(raw.begin(), raw.end(), scores.begin(), to_float);
        for (auto r : req)
            r->position += decode ? 1 : m;
        return scores;
    }
};
} // namespace edge