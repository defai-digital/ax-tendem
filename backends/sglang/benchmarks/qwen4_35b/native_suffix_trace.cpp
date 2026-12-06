// Feed the pinned SGLang corpus a direct target trajectory, one cold request at a time.
#include "ngram.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>

using Tokens = std::vector<int32_t>;
using Table = std::map<Tokens, int32_t>;
using namespace sglang::ngram;

Tokens read_tokens() {
    size_t n;
    if (!(std::cin >> n) || n > 1024) throw std::runtime_error("invalid token count");
    Tokens values(n);
    for (auto& id : values)
        if (!(std::cin >> id)) throw std::runtime_error("truncated token record");
    return values;
}

int proposal(const Tokens& tail, const Table& table, int stock) {
    for (size_t width = std::min<size_t>(5, tail.size()); width > 0; --width) {
        auto row = table.find(Tokens(tail.end() - width, tail.end()));
        if (row != table.end()) return row->second;
    }
    return stock;
}

void replay(const std::string& id, const Tokens& prompt, const Tokens& output,
            const Table& table, bool enabled) {
    Ngram corpus(8192, Param{1, 1, 8, 2, 0, 100000, "BFS"});
    corpus.asyncInsert({prompt});
    Tokens history = prompt;
    // Prefill emitted the first token. Each verify emits the target's next token
    // and, when the child matches, the bonus token (subject to EOS and the cap).
    for (size_t i = 0; i + 1 < output.size();) {
        history.push_back(output[i++]);
        Tokens tail(history.end() - std::min<size_t>(8, history.size()), history.end());
        corpus.synchronize();
        auto res = corpus.batchMatch({1}, {tail}, {history.size()});
        if (res.token.size() != 2 || res.token.front() != history.back() ||
            res.mask.size() != 4 || res.mask[0] != 1 || res.mask[1] != 0 ||
            res.mask[2] != 1 || res.mask[3] != 1)
            throw std::runtime_error("unexpected SGLang root or verification tree");
        int stock = res.token[1], child = enabled ? proposal(tail, table, stock) : stock;
        std::cout << id << ' ' << enabled << ' ' << i << ' ' << stock << ' ' << child << '\n';
        corpus.asyncInsert({tail});
        if (child == output[i]) history.push_back(output[i++]);
    }
}

int main() {
    Table table;
    size_t count;
    if (!(std::cin >> count) || count != 620) throw std::runtime_error("expected frozen table");
    for (size_t i = 0; i < count; ++i) {
        auto key = read_tokens();
        int token;
        if (!(std::cin >> token) || !table.emplace(key, token).second)
            throw std::runtime_error("invalid table entry");
    }
    std::string id;
    while (std::cin >> id) {
        auto prompt = read_tokens(), output = read_tokens();
        replay(id, prompt, output, table, false);
        replay(id, prompt, output, table, true);
    }
}
