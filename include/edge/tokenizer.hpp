#pragma once
#include "gpu.hpp"
#include <algorithm>
#include <memory>
#include <unordered_map>

namespace edge {
// Compiled ByteLevel BPE dictionary. The regex comes from the pinned tokenizer.
class Tokenizer {
    Library re{"pcre2-8.dll", "libpcre2-8.so.0"};
#ifdef _WIN32
    Library unicode{"utf8proc.dll", ""};
#else
    Library unicode{"", "libunistring.so.2"};
#endif
    using Free = void (*)(Handle);
    std::unique_ptr<void, Free> code{nullptr, re.symbol<Free>("pcre2_code_free_8")};
    std::unique_ptr<void, Free> match{nullptr, re.symbol<Free>("pcre2_match_data_free_8")};
    std::vector<std::string> words;
    int regular = 0;
    std::array<int, 256> bytes{};
    struct Rule {
        int rank, id;
    };
    std::unordered_map<uint64_t, Rule> rules;
    static uint64_t pair(int a, int b) { return (uint64_t(a) << 32) | uint32_t(b); }

    std::string nfc(const std::string& in) {
        if (in.empty())
            return {};
#ifdef _WIN32
        auto fn = unicode.symbol<ptrdiff_t (*)(const char*, ptrdiff_t, char**, int)>("utf8proc_map");
        char* buf = nullptr;
        ptrdiff_t n = fn(in.data(), in.size(), &buf, 10); // STABLE | COMPOSE
        if (n < 0)
            throw std::invalid_argument("invalid UTF-8");
#else
        auto fn = unicode.symbol<char* (*)(Handle, const char*, size_t, char*, size_t*)>("u8_normalize");
        size_t n = 0;
        char* buf = fn(unicode.symbol<Handle>("uninorm_nfc"), in.data(), in.size(), nullptr, &n);
#endif
        std::unique_ptr<char, decltype(&std::free)> guard(buf, std::free);
        if (!buf)
            throw std::runtime_error("normalization failed");
        return std::string(buf, n);
    }
    void merge(const std::string& text, size_t begin, size_t end, std::vector<int>& output) const {
        std::vector<int> ids;
        for (size_t i = begin; i < end; i++)
            ids.push_back(bytes[(unsigned char)text[i]]);
        while (ids.size() > 1) {
            size_t pos = 0;
            Rule best{INT32_MAX, 0};
            for (size_t i = 1; i < ids.size(); i++) {
                auto it = rules.find(pair(ids[i - 1], ids[i]));
                if (it != rules.end() && it->second.rank < best.rank) {
                    pos = i;
                    best = it->second;
                }
            }
            if (!pos)
                break;
            ids[pos - 1] = best.id;
            ids.erase(ids.begin() + pos);
        }
        output.insert(output.end(), ids.begin(), ids.end());
    }

  public:
    explicit Tokenizer(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        auto read = [&](int size) {
            std::string s(size, '\0');
            if (!f.read(s.data(), size))
                throw std::runtime_error("missing or truncated tokenizer");
            return s;
        };
        auto number = [&](int limit) {
            int n;
            if (!f.read((char*)&n, 4) || n < 0 || n > limit)
                throw std::runtime_error("bad tokenizer index");
            return n;
        };
        if (read(8) != "EDGEBPE1")
            throw std::runtime_error("bad tokenizer");
        auto pattern = read(number(2048));
        int error = 0;
        size_t where = 0;
        auto compile =
            re.symbol<Handle (*)(const char*, size_t, unsigned, int*, size_t*, Handle)>("pcre2_compile_8");
        code.reset(compile(pattern.data(), pattern.size(), 0xa0000, &error, &where, nullptr)); // UTF + UCP
        if (!code)
            throw std::runtime_error("invalid pre-tokenizer");
        match.reset(re.symbol<Handle (*)(Handle, Handle)>("pcre2_match_data_create_from_pattern_8")(
            code.get(), nullptr));
        if (!match)
            throw std::bad_alloc();
        regular = number(200000);
        int total = number(regular + 256), count = number(400000);
        if (regular < 256 || total < regular)
            throw std::runtime_error("bad vocabulary");
        bytes.fill(-1);
        for (int i = 0; i < total; i++) {
            auto word = read(number(1024));
            if (word.empty())
                throw std::runtime_error("empty token");
            if (word.size() == 1 && i < regular)
                bytes[(unsigned char)word[0]] = i;
            words.push_back(word);
        }
        if (*std::min_element(bytes.begin(), bytes.end()) < 0)
            throw std::runtime_error("incomplete alphabet");
        for (int i = 0; i < count; i++) {
            int a = number(regular - 1), b = number(regular - 1), id = number(regular - 1);
            if (words[a] + words[b] != words[id])
                throw std::runtime_error("bad BPE rule");
            rules.emplace(pair(a, b), Rule{i, id});
        }
    }
    std::string decode(int id) const { return words.at(id); }
    std::vector<int> encode(const std::string& raw) {
        auto run = re.symbol<int (*)(Handle, const char*, size_t, size_t, unsigned, Handle, Handle)>(
            "pcre2_match_8");
        auto offsets = re.symbol<size_t* (*)(Handle)>("pcre2_get_ovector_pointer_8");
        auto text = nfc(raw);
        std::vector<int> out;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t limit = text.size();
            int special = -1;
            for (size_t i = regular; i < words.size(); i++) {
                auto j = text.find(words[i], pos);
                if (j < limit) {
                    limit = j;
                    special = int(i);
                }
            }
            while (pos < limit) {
                int rc = run(code.get(), text.data(), limit, pos, 0x80000000u, match.get(), nullptr);
                if (rc < 1)
                    throw std::runtime_error("pre-tokenization failed");
                size_t end = offsets(match.get())[1];
                if (end <= pos || end - pos > 16384)
                    throw std::length_error("oversized BPE span");
                merge(text, pos, end, out);
                pos = end;
            }
            if (special >= 0) {
                out.push_back(special);
                pos += words[special].size();
            }
        }
        return out;
    }
};
inline std::string chat_turn(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}
} // namespace edge