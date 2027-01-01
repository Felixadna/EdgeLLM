#include "edge/model.hpp"
#include "edge/tokenizer.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>

using namespace edge;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static std::vector<int> list(const char* input, int limit) {
    std::vector<int> values;
    std::istringstream stream(input);
    std::string word;
    while (std::getline(stream, word, ',')) {
        int value = std::stoi(word);
        if (value < 1 || value > limit)
            throw std::invalid_argument("extent out of range");
        values.push_back(value);
    }
    if (values.empty())
        throw std::invalid_argument("empty list");
    return values;
}

int main(int argc, char** argv) try {
    if (argc != 10)
        throw std::invalid_argument("usage: edgellm-throughput FILE batches contexts output repeats chunk "
                                    "splits backend graph(0/1)");
    std::string file = argv[1], mode = argv[8];
    auto batches = list(argv[2], 256), contexts = list(argv[3], 1048576);
    int length = list(argv[4], 65536)[0], reps = list(argv[5], 10000)[0], chunk = list(argv[6], 512)[0];
    Options opt;
    opt.splits = list(argv[7], 64)[0];
    opt.graph = std::stoi(argv[9]) != 0;
    opt.vector_unpack = mode == "hybrid8";
    if (mode == "hybrid" || opt.vector_unpack)
        opt.w4 = W4::Hybrid;
    else if (mode == "vector")
        opt.w4 = W4::Vector;
    else if (mode == "small")
        opt.w4 = W4::Small;
    else if (mode == "explicit")
        opt.w4 = W4::Explicit;
    else if (mode == "unfused")
        opt.fused = false;
    else if (mode == "contiguous")
        opt.paged = false;
    else if (mode != "baseline")
        throw std::invalid_argument("backend");
    if (length < 2)
        throw std::invalid_argument("need at least two output tokens");
    GPU g("src/kernels.cu");
    size_t free_before = g.free_memory();
    Model model(g, file);
    Tokenizer tok(file.substr(0, file.find_last_of("/\\") + 1) + "tokenizer.bin");
    auto input =
        tok.encode("The GPU executes many threads in parallel. 端侧推理需要兼顾延迟、内存和准确性。\n");
    std::cout << "group,batch,context,length,chunk,splits,backend,graph,trial,ttft_ms,decode_ms,weight_"
                 "bytes,kv_bytes,peak_alloc,free_delta,capture_ms,replays,ids,itl_ms\n";
    for (int b : batches)
        for (int context : contexts) {
            if (context + length - 1 > model.c.context)
                throw std::length_error("context limit");
            g.peak = g.live;
            Engine e(model, context + length - 1, std::max(b, chunk), b, opt);
            for (int trial = -2; trial < reps; trial++) {
                auto initial = e.available();
                std::vector<Engine::Request> requests;
                for (int i = 0; i < b; i++)
                    requests.push_back(e.request());
                std::vector<Engine::Request*> batch;
                for (auto& request : requests)
                    batch.push_back(&request);
                std::vector<int> next(b);
                std::vector<double> itl;
                std::vector<int> ids;
                auto replay = e.replays;
                auto capture = e.capture_ms;
                auto start = Clock::now();
                // Prompts admitted serially. TTFT measures time to the entire batch's first tokens.
                for (int i = 0; i < b; i++) {
                    for (int off = 0; off < context; off += chunk) {
                        int count = std::min(chunk, context - off);
                        std::vector<int> part(count);
                        for (int j = 0; j < count; j++)
                            part[j] = input[(i + j + off) % input.size()];
                        auto scores = e.run({batch[i]}, part, off + count == context);
                        if (!scores.empty())
                            next[i] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
                    }
                }
                ids.push_back(next[0]);
                auto first = Clock::now(), last = first;
                for (int t = 1; t < length; t++) {
                    auto scores = e.run(batch, next);
                    for (int i = 0; i < b; i++) {
                        auto begin = scores.begin() + i * model.c.vocab;
                        next[i] = int(std::max_element(begin, begin + model.c.vocab) - begin);
                    }
                    ids.push_back(next[0]);
                    auto now = Clock::now();
                    itl.push_back(ms(last, now));
                    last = now;
                }
                auto remaining = g.free_memory();
                std::cout << std::setprecision(9) << model.c.group << ',' << b << ',' << context << ','
                          << length << ',' << chunk << ',' << opt.splits << ',' << mode << ',' << opt.graph
                          << ',' << trial << ',' << ms(start, first) << ',' << ms(first, last) << ','
                          << model.weight_bytes << ',' << e.kv_bytes << ',' << g.peak << ','
                          << (int64_t(free_before) - int64_t(remaining)) << ',' << e.capture_ms - capture
                          << ',' << e.replays - replay << ',';
                for (int id : ids)
                    std::cout << id << ' ';
                std::cout << ',';
                for (double dt : itl)
                    std::cout << dt << ' ';
                std::cout << std::endl;
                requests.clear();
                if (initial != e.available())
                    throw std::runtime_error("KV leak");
                if (opt.graph && !e.replays && trial >= 0)
                    throw std::runtime_error("graph not active");
            }
        }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}