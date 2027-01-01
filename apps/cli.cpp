#include "edge/model.hpp"
#include "edge/tokenizer.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <sstream>

using namespace edge;
using Clock = std::chrono::steady_clock;

int sample(const std::vector<float>& scores, float temp, int k, float p, std::mt19937& rng) {
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (!temp)
        return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    if (!k || k > int(ids.size()))
        k = int(ids.size());
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                      [&](int i, int j) { return scores[i] > scores[j]; });
    std::vector<double> weights(k);
    for (int i = 0; i < k; i++)
        weights[i] = std::exp((scores[ids[i]] - scores[ids[0]]) / temp);
    double remaining = p * std::accumulate(weights.begin(), weights.end(), 0.);
    for (int i = 0; i < k; i++)
        if ((remaining -= weights[i]) <= 0) {
            weights.resize(i + 1);
            break;
        }
    return ids[std::discrete_distribution<int>(weights.begin(), weights.end())(rng)];
}

int main(int argc, char** argv) try {
    std::string text, vocab;
    bool chat = false, encode = false, interactive = false;
    std::string model, ids, trace, kernels = "src/kernels.cu";
    int count = 1, k = 0, seed = 42;
    float temp = 0, p = 1;
    Options options;
    int chunk = 1;
    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        if (opt == "--chat") {
            chat = true;
            continue;
        }
        if (opt == "--interactive") {
            chat = interactive = true;
            continue;
        }
        if (opt == "--encode") {
            encode = true;
            continue;
        }
        if (opt == "--graph") {
            options.graph = true;
            continue;
        }
        if (opt == "--unfused") {
            options.fused = false;
            continue;
        }
        if (opt == "--contiguous") {
            options.paged = false;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("missing value");
        std::string val = argv[i];
        if (opt == "--model")
            model = val;
        else if (opt == "--prompt")
            text = val;
        else if (opt == "--vocab")
            vocab = val;
        else if (opt == "--ids")
            ids = val;
        else if (opt == "--trace")
            trace = val;
        else if (opt == "--kernels")
            kernels = val;
        else if (opt == "--new")
            count = std::stoi(val);
        else if (opt == "--temperature")
            temp = std::stof(val);
        else if (opt == "--top-p")
            p = std::stof(val);
        else if (opt == "--top-k")
            k = std::stoi(val);
        else if (opt == "--chunk")
            chunk = std::stoi(val);
        else if (opt == "--profile-layer")
            options.profile_layer = std::stoi(val);
        else if (opt == "--splits")
            options.splits = std::stoi(val);
        else if (opt == "--w4") {
            options.vector_unpack = val == "hybrid8";
            if (val == "hybrid" || options.vector_unpack)
                options.w4 = W4::Hybrid;
            else if (val == "small")
                options.w4 = W4::Small;
            else if (val == "vector")
                options.w4 = W4::Vector;
            else if (val == "explicit")
                options.w4 = W4::Explicit;
            else if (val == "scalar")
                options.w4 = W4::Scalar;
            else
                throw std::invalid_argument("unknown w4 backend");
        } else if (opt == "--seed")
            seed = std::stoi(val);
        else
            throw std::invalid_argument("unknown flag " + opt);
    }
    if (count <= 0 || count > 1048576 || k < 0 || !(temp >= 0 && std::isfinite(temp) && p > 0 && p <= 1))
        throw std::invalid_argument("invalid sampling parameters");
    std::mt19937 rng(seed);
    std::istringstream input(ids);
    std::vector<int> prompt;
    std::string part;
    while (std::getline(input, part, ',')) {
        size_t used = 0;
        int t = std::stoi(part, &used);
        if (used != part.size() || t < 0)
            throw std::invalid_argument("bad token");
        prompt.push_back(t);
    }
    std::unique_ptr<Tokenizer> tok;
    if (!text.empty() || interactive || encode) {
        if (!ids.empty())
            throw std::invalid_argument("choose ids or text");
        if (vocab.empty())
            vocab = model.substr(0, model.find_last_of("/\\") + 1) + "tokenizer.bin";
        tok = std::make_unique<Tokenizer>(vocab);
        if (text == "-" || (interactive && text.empty()))
            std::getline(std::cin, text);
        prompt = tok->encode(chat ? chat_turn(text) : text);
        if (encode) {
            for (size_t i = 0; i < prompt.size(); ++i)
                std::cout << (i ? "," : "") << prompt[i];
            std::cout << '\n';
            return 0;
        }
    }
    if (prompt.empty() || prompt.size() > 1048576 || model.empty())
        throw std::invalid_argument(
            "usage: edgellm-cli --model FILE (--ids 1,2,3 | --prompt TEXT [--chat]) [--new 16]");
    if ((interactive && !trace.empty()) || (!ids.empty() && ids.back() == ','))
        throw std::invalid_argument("invalid trace mode or token list");
    GPU g(kernels);
    Model m(g, model);
    std::string history;
    do {
        if (interactive && !history.empty())
            prompt = tok->encode(history + chat_turn(text));
        Engine s(m, int(prompt.size()) + count - 1, chunk, 1, options, trace);
        auto r = s.request();
        std::vector<float> scores;
        auto start = Clock::now();
        for (size_t i = 0; i < prompt.size(); i += chunk) {
            size_t end = std::min(prompt.size(), i + chunk);
            scores = s.run({&r}, {prompt.begin() + i, prompt.begin() + end},
                           !trace.empty() || end == prompt.size());
        }
        int token = sample(scores, temp, k, p, rng);
        auto first = Clock::now();
        std::string answer;
        int generated = 0;
        for (;;) {
            bool stop = token == m.c.eos || (tok && token == 151643);
            if (!tok)
                std::cout << (generated ? "," : "") << token;
            else if (!stop) {
                auto piece = tok->decode(token);
                answer += piece;
                std::cout << piece;
            }
            std::cout << std::flush;
            if (++generated >= count || stop)
                break;
            token = sample(s.run({&r}, {token}), temp, k, p, rng);
        }
        auto end = Clock::now();
        std::cout << '\n';
        if (!s.layer_ms.empty()) {
            std::cerr << "{\"layer\":" << options.profile_layer << ",\"ms\":[";
            for (size_t i = 0; i < s.layer_ms.size(); i++)
                std::cerr << (i ? "," : "") << s.layer_ms[i];
            std::cerr << "]}\n";
        }
        std::cerr << "{\"weight_bytes\":" << m.weight_bytes << ",\"kv_bytes\":" << s.kv_bytes
                  << ",\"graph_replays\":" << s.replays << ",\"capture_ms\":" << s.capture_ms
                  << ",\"engine_peak_bytes\":" << g.peak << ",\"generated\":" << generated
                  << ",\"ttft_ms\":" << std::chrono::duration<double, std::milli>(first - start).count()
                  << ",\"decode_ms\":" << std::chrono::duration<double, std::milli>(end - first).count()
                  << "}\n";
        if (interactive)
            history += chat_turn(text) + answer + "<|im_end|>\n";
    } while (interactive && std::getline(std::cin, text) && !text.empty());
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
