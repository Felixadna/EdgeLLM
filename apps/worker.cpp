// Single owner of the CUDA context. The local HTTP adapter provides token IDs.
#include "edge/model.hpp"
#include <iostream>
#include <sstream>
using namespace edge;
int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::invalid_argument("usage: edgellm-worker model max_batch context");
    GPU gpu("src/kernels.cu");
    Model model(gpu, argv[1]);
    int batch = std::stoi(argv[2]), context = std::stoi(argv[3]);
    Options opt;
    opt.graph = true;
    opt.w4 = W4::Small;
    opt.splits = 8;
    Engine engine(model, context, std::max(64, batch), batch, opt);
    std::map<int, Engine::Request> requests;
    std::cout << "READY " << model.c.eos << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        char op;
        int id, token;
        if (!(input >> op))
            break;
        if (op == 'A') {
            if (!(input >> id) || int(requests.size()) >= batch)
                throw std::invalid_argument("admit");
            auto inserted = requests.emplace(id, engine.request());
            if (!inserted.second)
                throw std::invalid_argument("duplicate");
            std::vector<int> prompt;
            while (input >> token)
                prompt.push_back(token);
            for (size_t i = 0; i < prompt.size(); i += 64)
                engine.run({&inserted.first->second},
                           {prompt.begin() + i, prompt.begin() + std::min(i + 64, prompt.size())}, false);
            std::cout << "OK" << std::endl;
        } else if (op == 'D') {
            if (!(input >> id) || !requests.erase(id))
                throw std::invalid_argument("release");
            std::cout << "OK " << engine.available() << std::endl;
        } else if (op == 'B') {
            std::vector<Engine::Request*> seq;
            std::vector<int> ids;
            while (input >> id >> token) {
                seq.push_back(&requests.at(id));
                ids.push_back(token);
            }
            auto logits = engine.run(seq, ids);
            for (size_t i = 0; i < ids.size(); i++) {
                auto a = logits.begin() + i * model.c.vocab;
                std::cout << std::max_element(a, a + model.c.vocab) - a << ' ';
            }
            std::cout << std::endl;
        } else
            throw std::invalid_argument("unknown operation");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}