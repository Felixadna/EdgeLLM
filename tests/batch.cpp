#include "edge/model.hpp"
#include <iostream>
using namespace edge;

static void compare(const std::vector<float>& a, const std::vector<float>& b, int offset, float tol) {
    double error = 0, base = 0;
    for (size_t j = 0; j < a.size(); j++) {
        double d = a[j] - b.at(offset + j);
        error += d * d;
        base += a[j] * a[j];
    }
    if (std::sqrt(error / std::max(base, 1e-20)) > tol)
        throw std::runtime_error("logit drift");
}

int main(int argc, char** argv) try {
    if (argc < 2)
        return 2;
    GPU gpu("src/kernels.cu");
    for (int i = 1; i < argc; i++) {
        Model model(gpu, argv[i]);
        auto v = model.c.vocab;
        if (model.c.group && model.c.context >= 129) {
            std::vector<int> prompt(128);
            for (int j = 0; j < 128; ++j)
                prompt[j] = (j * 31 + 3) % v;
            auto run = [&](bool vectorized) {
                Options opt;
                opt.w4 = W4::Hybrid;
                opt.vector_unpack = vectorized;
                opt.splits = 8;
                Engine engine(model, 129, 128, 1, opt);
                auto r = engine.request();
                auto scores = engine.run({&r}, prompt);
                auto next = engine.run({&r}, {3});
                scores.insert(scores.end(), next.begin(), next.end());
                return scores;
            };
            auto scalar = run(false), wide = run(true);
            if (scalar.size() != 2u * v || scalar != wide)
                throw std::runtime_error("hybrid logits changed");
            std::cout << argv[i] << " hybrid vs hybrid8 exact, prefill + decode OK\n";
        }
        Options base;
        base.paged = false;
        Engine reference(model, 64, 1, 1, base);
        std::vector<int> tokens;
        std::vector<std::vector<float>> golden;
        auto single = reference.request();
        for (int j = 0; j < 37; j++) {
            tokens.push_back((j * 31 + 3) % v);
            golden.push_back(reference.run({&single}, {tokens.back()}));
        }
        {
            Engine tight(model, 16, 2, 2);
            auto a = tight.request();
            tight.run({&a}, {tokens[0]}, false);
            auto b = tight.fork(a);
            auto out = tight.run({&a, &b}, {tokens[1], tokens[1]});
            compare(golden[1], out, v, .015f);
            if (tight.available() != 0)
                return 11;
        }
        for (int splits : {1, 4}) {
            Options test;
            test.graph = true;
            test.splits = splits;
            test.w4 = W4::Small;
            Engine engine(model, 64, 37, 4, test);
            auto before = engine.available();
            {
                auto a = engine.request();
                auto b = engine.request();
                auto c = engine.request();
                auto d = engine.request();
                compare(golden.back(), engine.run({&a}, tokens), 0, .015f);
                compare(golden[15], engine.run({&b}, {tokens.begin(), tokens.begin() + 16}), 0, .015f);
                try {
                    engine.run({&c, &c}, {0, 0});
                    return 3;
                } catch (const std::invalid_argument&) {
                }
                try {
                    engine.run({&c}, {v});
                    return 4;
                } catch (const std::out_of_range&) {
                }
                for (int j = 0; j < 21; j++) {
                    auto scores = engine.run({&c, &b, &d}, {tokens[j], tokens[j + 16], tokens[j]});
                    compare(golden[j], scores, 0, .015f);
                    compare(golden[j + 16], scores, v, .015f);
                    compare(golden[j], scores, 2 * v, .015f);
                    compare({scores.begin(), scores.begin() + v}, scores, 2 * v, 0);
                }
            }
            for (int n : {15, 16, 17}) {
                auto prefix = engine.request();
                engine.run({&prefix}, {tokens.begin(), tokens.begin() + n}, false);
                auto free = engine.available();
                {
                    auto left = engine.fork(prefix);
                    auto right = engine.fork(prefix);
                    if (engine.available() != free)
                        return 8;
                    auto result = engine.run({&left, &right}, {tokens[n], (tokens[n] + 1) % v});
                    compare(golden[n], result, 0, .015f);
                    if (engine.available() + 2 != free)
                        return 9;
                }
                if (engine.available() != free)
                    return 10;
                compare(golden[n], engine.run({&prefix}, {tokens[n]}), 0, .015f);
            }
            if (engine.available() != before || engine.replays < 1)
                return 5;
            for (int j = 0; j < 20; j++) {
                auto again = engine.request();
                compare(golden[0], engine.run({&again}, {tokens[0]}), 0, .015f);
            }
            if (engine.available() != before)
                return 6;
            std::cout << argv[i] << " split=" << splits << " replay=" << engine.replays << " OK\n";
        }
    }
    if (gpu.live)
        return 7;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}