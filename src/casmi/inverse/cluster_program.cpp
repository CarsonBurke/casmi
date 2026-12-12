// Variable elimination for the unique marked connected ion. Factor keys are
// partitions of included boundary vertices. A bit outside the ion is absent.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using Word = uint64_t;
constexpr int Max = 10;
using Key = std::array<unsigned char, Max>;
using Vertices = std::vector<int>;
using Terms = std::map<Key, int>;
struct Factor {
    Vertices vertices;
    Terms terms;
};

struct Op {
    int code, left, right;
};
enum Code {
    Atom = 1,
    Source = 2,
    Destination = 3,
    Open = 4,
    Closed = 5,
    Product = 6,
    Sum = 7,
    Finish = 16
};
struct Circuit {
    // Zero is a compile-time multiplicative identity, never a runtime operand.
    std::vector<Op> ops{{0, 0, 0}};
    std::unordered_map<Word, int> cache;
    std::vector<int> outputs;
    int op(int code, int x, int y = 0) {
        if (code == Product && (!x || !y)) return x + y;
        if (code >= Product && x > y) std::swap(x, y);
        Word hash = (Word(code) << 56) | (Word(x) << 28) | Word(y);
        auto entry = cache.emplace(hash, ops.size());
        if (entry.second) ops.push_back({code, x, y});
        return entry.first->second;
    }
    void add(Terms& terms, Key state, int value) {
        auto item = terms.emplace(state, value);
        if (!item.second) item.first->second = op(Sum, item.first->second, value);
    }
    void write(std::vector<Word>& stream) {
        std::vector<int> address(ops.size(), -1);
        int offset = stream.size();
        auto emit = [&](auto& self, int id) -> int {
            if (address[id] >= 0) return address[id];
            Op v = ops[id];
            if (v.code >= Product) {
                v.left = self(self, v.left);
                v.right = self(self, v.right);
            }
            int j = stream.size() - offset;
            if (j >= (1 << 24)) throw std::runtime_error("instruction overflow");
            stream.push_back(Word(v.code) | (Word(v.left) << 8) | (Word(v.right) << 32));
            return address[id] = j;
        };
        for (int id : outputs) {
            int j = emit(emit, id);
            if (stream[offset + j] & Finish) throw std::runtime_error("duplicate component");
            stream[offset + j] |= Finish;
        }
    }
};

// Keys label each block by the one-based index of its first member.
void merge(Key& k, int a, int b) {
    auto x = k[a], y = k[b];
    if (x == y) return;
    if (x > y) std::swap(x, y);
    for (auto& i : k)
        if (i == y) i = x;
}

Factor combine(Circuit& c, const Factor& a, const Factor& b) {
    Factor out;
    std::set_union(a.vertices.begin(), a.vertices.end(), b.vertices.begin(), b.vertices.end(),
                   std::back_inserter(out.vertices));
    if (out.vertices.size() > Max) throw std::runtime_error("separator too wide");
    auto mapping = [&](const Vertices& v) {
        Key index{};
        for (size_t i = 0; i < v.size(); ++i)
            index[i] =
                std::lower_bound(out.vertices.begin(), out.vertices.end(), v[i]) - out.vertices.begin();
        return index;
    };
    Key u = mapping(a.vertices), v = mapping(b.vertices);
    int na = a.vertices.size(), nb = b.vertices.size();
    unsigned mask = 0;
    for (int i = 0; i < na; ++i) mask |= 1u << u[i];
    for (const auto& [x, ax] : a.terms) {
        Key init{};
        for (int i = 0; i < na; ++i)
            if (x[i]) init[u[i]] = u[x[i] - 1] + 1;
        for (const auto& [y, by] : b.terms) {
            Key state = init;
            bool valid = true;
            for (int i = 0; i < nb; ++i) {
                int j = v[i];
                if ((mask >> j & 1u) && bool(state[j]) != bool(y[i])) {
                    valid = false;
                    break;
                }
                if (!y[i]) continue;
                if (!state[j]) state[j] = j + 1;
                merge(state, j, v[y[i] - 1]);
            }
            if (valid) c.add(out.terms, state, c.op(Product, ax, by));
        }
    }
    return out;
}

void compile(int n, int e, const uint8_t* src, const uint8_t* dst, const uint8_t* order,
             std::vector<Word>& stream) {
    std::vector<int> rank(n, -1);
    for (int i = 0; i < n; ++i) {
        if (order[i] >= n || rank[order[i]] != -1) throw std::runtime_error("bad order");
        rank[order[i]] = i;
    }
    Circuit c;
    std::vector<std::vector<Factor>> buckets(n);
    for (int i = 0; i < e; ++i) {
        if (src[i] >= n || dst[i] >= n || src[i] == dst[i]) throw std::runtime_error("bad endpoints");
        int a = rank[src[i]], b = rank[dst[i]];
        bool flip = a > b;
        if (flip) std::swap(a, b);
        buckets[a].push_back({{a, b},
                              {{{}, 0},
                               {{1, 0}, c.op(flip ? Destination : Source, i)},
                               {{0, 2}, c.op(flip ? Source : Destination, i)},
                               {{1, 2}, c.op(Closed, i)},
                               {{1, 1}, c.op(Open, i)}}});
    }
    for (int i = 0; i < n; ++i) {
        auto& factors = buckets[i];
        std::stable_sort(factors.begin(), factors.end(),
                         [](auto& a, auto& b) { return a.vertices.size() < b.vertices.size(); });
        int atom = c.op(Atom, order[i]);
        Factor f{{i}, {{{}, 0}, {{1}, atom}}};
        for (auto& other : factors) f = combine(c, f, other);
        Factor next;
        next.vertices.assign(f.vertices.begin() + 1, f.vertices.end());
        for (const auto& [state, value] : f.terms) {
            Key key{}, labels{};
            bool any = false;
            for (size_t j = 1; j < f.vertices.size(); ++j)
                if (int label = state[j]) {
                    // Label 1 may survive after the old representative is forgotten.
                    if (!labels[label - 1]) labels[label - 1] = j;
                    key[j - 1] = labels[label - 1];
                    any = true;
                }
            if (state[0] && !labels[0]) {
                if (!any) c.outputs.push_back(value);
            } else {
                c.add(next.terms, key, value);
            }
        }
        if (!next.vertices.empty()) buckets[next.vertices.front()].push_back(std::move(next));
    }
    c.write(stream);
}
}  // namespace

extern "C" int cluster_compile(int count, const int32_t* atoms, const int32_t* bonds,
                               const uint8_t* src, const uint8_t* dst, const uint8_t* order,
                               int32_t* offset, uint64_t* output, int capacity) {
    try {
        std::vector<Word> result;
        offset[0] = 0;
        for (int i = 0; i < count; ++i) {
            compile(atoms[i + 1] - atoms[i], bonds[i + 1] - bonds[i], src + bonds[i], dst + bonds[i],
                    order + atoms[i], result);
            offset[i + 1] = result.size();
        }
        if (int(result.size()) <= capacity) std::copy(result.begin(), result.end(), output);
        return result.size();
    } catch (...) {
        return -1;
    }
}
