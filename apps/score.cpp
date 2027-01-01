#include "edge/model.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
using namespace edge;
// One independent teacher-forced passage per input line. Reuse the loaded model.
int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::invalid_argument("usage: edgellm-score FILE");
    GPU gpu("src/kernels.cu");
    Model model(gpu, argv[1]);
    std::string line;
    std::cout << std::setprecision(17);
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<int> ids;
        int id;
        while (in >> id) {
            if (id < 0 || id >= model.c.vocab)
                throw std::out_of_range("target id");
            ids.push_back(id);
        }
        if (!in.eof() || ids.size() < 2 || ids.size() - 1 > size_t(model.c.context))
            throw std::invalid_argument("invalid token list");
        Engine e(model, int(ids.size() - 1), 1, 1);
        auto r = e.request();
        for (size_t i = 1; i < ids.size(); i++) {
            auto row = e.run({&r}, {ids[i - 1]});
            double mx = *std::max_element(row.begin(), row.end()), z = 0;
            for (float v : row)
                z += std::exp(double(v) - mx);
            std::cout << (std::log(z) + mx - row[ids[i]]) << ' ';
        }
        std::cout << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
