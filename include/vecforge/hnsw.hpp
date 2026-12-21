#pragma once
// vecforge: HNSW approximate nearest-neighbour index (Malkov & Yashunin 2016).
// Header-only C++17. Layered navigable small-world graph: greedy descent on
// sparse upper layers, beam search (ef) on layer 0. Supports L2 / cosine,
// heuristic neighbour selection, tombstone deletes, label-filtered search,
// and binary save/load. Single-threaded; vectors stored contiguously.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vecforge {

enum class Metric { L2, Cosine };

struct Config {
  size_t dim = 0;
  size_t M = 16;               // max neighbours per node (upper layers)
  size_t ef_construction = 200;
  Metric metric = Metric::Cosine;
  uint64_t seed = 42;
};

struct Hit { uint64_t id; float distance; };

class Index {
 public:
  explicit Index(Config cfg) : cfg_(cfg), rng_(cfg.seed) {
    if (!cfg_.dim) throw std::invalid_argument("dim must be > 0");
    level_mult_ = 1.0 / std::log(static_cast<double>(cfg_.M));
  }

  size_t size() const { return live_; }
  size_t dim() const { return cfg_.dim; }
  int max_level() const { return max_level_; }

  void add(uint64_t id, const std::vector<float>& vec, int64_t label = 0) {
    if (vec.size() != cfg_.dim) throw std::invalid_argument("dim mismatch");
    if (pos_.count(id) && !nodes_[pos_[id]].deleted)
      throw std::invalid_argument("duplicate id");
    std::vector<float> v = vec;
    if (cfg_.metric == Metric::Cosine) normalize(v);
    int level = random_level();
    uint32_t idx = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(Node{id, label, level, false,
                          std::vector<std::vector<uint32_t>>(level + 1)});
    data_.insert(data_.end(), v.begin(), v.end());
    pos_[id] = idx;
    ++live_;
    if (entry_ == kNone) { entry_ = idx; max_level_ = level; return; }
    uint32_t ep = entry_;
    for (int l = max_level_; l > level; --l) ep = greedy(v.data(), ep, l);
    size_t m_max0 = cfg_.M * 2;
    for (int l = std::min(level, max_level_); l >= 0; --l) {
      auto cand = search_layer(v.data(), ep, cfg_.ef_construction, l, nullptr);
      auto chosen = select_neighbours(v.data(), cand, l == 0 ? m_max0 : cfg_.M);
      nodes_[idx].links[l] = chosen;
      for (uint32_t nb : chosen) {
        auto& links = nodes_[nb].links[l];
        links.push_back(idx);
        size_t cap = l == 0 ? m_max0 : cfg_.M;
        if (links.size() > cap) {  // prune with same heuristic, from nb's view
          std::vector<Hit> pool;
          for (uint32_t x : links)
            pool.push_back({x, dist(vec_of(nb), vec_of(x))});
          std::sort(pool.begin(), pool.end(),
                    [](const Hit& a, const Hit& b){ return a.distance < b.distance; });
          links = select_neighbours(vec_of(nb), pool, cap);
        }
      }
      if (!cand.empty()) ep = static_cast<uint32_t>(cand[0].id);
    }
    if (level > max_level_) { max_level_ = level; entry_ = idx; }
  }

  bool erase(uint64_t id) {  // tombstone: node stays routable, never returned
    auto it = pos_.find(id);
    if (it == pos_.end() || nodes_[it->second].deleted) return false;
    nodes_[it->second].deleted = true; --live_; return true;
  }

  std::vector<Hit> search(const std::vector<float>& q, size_t k,
                          size_t ef = 64, int64_t label_filter = INT64_MIN) const {
    if (q.size() != cfg_.dim) throw std::invalid_argument("dim mismatch");
    if (entry_ == kNone || k == 0) return {};
    std::vector<float> v = q;
    if (cfg_.metric == Metric::Cosine) normalize(v);
    uint32_t ep = entry_;
    for (int l = max_level_; l >= 1; --l) ep = greedy(v.data(), ep, l);
    std::function<bool(uint32_t)> accept;
    if (label_filter != INT64_MIN)
      accept = [&](uint32_t i){ return nodes_[i].label == label_filter; };
    // Filtered search needs a wider beam: non-matching nodes still route.
    size_t beam = accept ? std::max(ef, k * 8) : std::max(ef, k);
    auto cand = search_layer(v.data(), ep, beam, 0, accept ? &accept : nullptr);
    std::vector<Hit> out;
    for (auto& h : cand) {
      if (out.size() >= k) break;
      out.push_back({nodes_[static_cast<uint32_t>(h.id)].id, h.distance});
    }
    return out;
  }

  // Exact scan, for recall measurement / ground truth.
  std::vector<Hit> brute_force(const std::vector<float>& q, size_t k,
                               int64_t label_filter = INT64_MIN) const {
    std::vector<float> v = q;
    if (cfg_.metric == Metric::Cosine) normalize(v);
    std::vector<Hit> all;
    for (uint32_t i = 0; i < nodes_.size(); ++i) {
      if (nodes_[i].deleted) continue;
      if (label_filter != INT64_MIN && nodes_[i].label != label_filter) continue;
      all.push_back({nodes_[i].id, dist(v.data(), vec_of(i))});
    }
    std::partial_sort(all.begin(), all.begin() + std::min(k, all.size()),
                      all.end(),
                      [](const Hit& a, const Hit& b){ return a.distance < b.distance; });
    all.resize(std::min(k, all.size()));
    return all;
  }

  void save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open for write: " + path);
    auto w = [&](const void* p, size_t n){ f.write(reinterpret_cast<const char*>(p), n); };
    uint32_t magic = 0x56454346;  // VECF
    w(&magic, 4); w(&cfg_.dim, 8); w(&cfg_.M, 8); w(&cfg_.ef_construction, 8);
    uint8_t m = cfg_.metric == Metric::Cosine ? 1 : 0; w(&m, 1);
    w(&entry_, 4); w(&max_level_, 4);
    uint64_t n = nodes_.size(); w(&n, 8);
    w(data_.data(), data_.size() * sizeof(float));
    for (auto& nd : nodes_) {
      w(&nd.id, 8); w(&nd.label, 8); w(&nd.level, 4);
      uint8_t d = nd.deleted ? 1 : 0; w(&d, 1);
      for (auto& layer : nd.links) {
        uint64_t c = layer.size(); w(&c, 8); w(layer.data(), c * 4);
      }
    }
  }

  static Index load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + path);
    auto r = [&](void* p, size_t n){
      f.read(reinterpret_cast<char*>(p), n);
      if (!f) throw std::runtime_error("truncated file");
    };
    uint32_t magic; r(&magic, 4);
    if (magic != 0x56454346) throw std::runtime_error("bad magic");
    Config cfg; r(&cfg.dim, 8); r(&cfg.M, 8); r(&cfg.ef_construction, 8);
    uint8_t m; r(&m, 1); cfg.metric = m ? Metric::Cosine : Metric::L2;
    Index ix(cfg); r(&ix.entry_, 4); r(&ix.max_level_, 4);
    uint64_t n; r(&n, 8);
    ix.data_.resize(n * cfg.dim);
    r(ix.data_.data(), ix.data_.size() * sizeof(float));
    for (uint64_t i = 0; i < n; ++i) {
      Node nd; r(&nd.id, 8); r(&nd.label, 8); r(&nd.level, 4);
      uint8_t d; r(&d, 1); nd.deleted = d;
      nd.links.resize(nd.level + 1);
      for (auto& layer : nd.links) {
        uint64_t c; r(&c, 8); layer.resize(c); r(layer.data(), c * 4);
      }
      ix.pos_[nd.id] = static_cast<uint32_t>(i);
      if (!nd.deleted) ++ix.live_;
      ix.nodes_.push_back(std::move(nd));
    }
    return ix;
  }

 private:
  static constexpr uint32_t kNone = UINT32_MAX;
  struct Node {
    uint64_t id; int64_t label; int level; bool deleted;
    std::vector<std::vector<uint32_t>> links;
  };
  Config cfg_;
  std::vector<Node> nodes_;
  std::vector<float> data_;
  std::unordered_map<uint64_t, uint32_t> pos_;
  uint32_t entry_ = kNone;
  int max_level_ = -1;
  size_t live_ = 0;
  double level_mult_ = 1.0;
  mutable std::mt19937_64 rng_;
  mutable std::vector<uint32_t> visited_;
  mutable uint32_t visit_token_ = 0;

  const float* vec_of(uint32_t i) const { return &data_[size_t(i) * cfg_.dim]; }
  static void normalize(std::vector<float>& v) {
    double s = 0; for (float x : v) s += double(x) * x;
    s = std::sqrt(s); if (s > 0) for (float& x : v) x = float(x / s);
  }
  float dist(const float* a, const float* b) const {
    double s = 0;
    if (cfg_.metric == Metric::Cosine) {
      for (size_t i = 0; i < cfg_.dim; ++i) s += double(a[i]) * b[i];
      return float(1.0 - s);
    }
    for (size_t i = 0; i < cfg_.dim; ++i) { double d = a[i] - b[i]; s += d * d; }
    return float(s);
  }
  int random_level() {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    return int(-std::log(1.0 - u(rng_)) * level_mult_);
  }
  uint32_t greedy(const float* q, uint32_t ep, int layer) const {
    float best = dist(q, vec_of(ep)); bool improved = true;
    while (improved) {
      improved = false;
      if (layer > nodes_[ep].level) break;
      for (uint32_t nb : nodes_[ep].links[layer]) {
        float d = dist(q, vec_of(nb));
        if (d < best) { best = d; ep = nb; improved = true; }
      }
    }
    return ep;
  }
  // Beam search on one layer. Returns accepted, live candidates sorted asc.
  // Deleted / non-matching nodes are traversed but not collected.
  std::vector<Hit> search_layer(const float* q, uint32_t ep, size_t ef,
                                int layer,
                                const std::function<bool(uint32_t)>* accept) const {
    using P = std::pair<float, uint32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> frontier;
    std::priority_queue<P> best;  // max-heap of collected, capped at ef
    if (visited_.size() < nodes_.size()) visited_.resize(nodes_.size(), 0);
    ++visit_token_;
    if (visit_token_ == UINT32_MAX) { std::fill(visited_.begin(), visited_.end(), 0); visit_token_ = 1; }
    visited_[ep] = visit_token_;
    float d0 = dist(q, vec_of(ep));
    frontier.push({d0, ep});
    auto collect = [&](uint32_t i, float d) {
      if (nodes_[i].deleted) return;
      if (accept && !(*accept)(i)) return;
      best.push({d, i});
      if (best.size() > ef) best.pop();
    };
    collect(ep, d0);
    while (!frontier.empty()) {
      auto [d, cur] = frontier.top(); frontier.pop();
      if (best.size() >= ef && d > best.top().first) break;
      if (layer > nodes_[cur].level) continue;
      for (uint32_t nb : nodes_[cur].links[layer]) {
        if (visited_[nb] == visit_token_) continue;
        visited_[nb] = visit_token_;
        float nd = dist(q, vec_of(nb));
        if (best.size() < ef || nd < best.top().first || nodes_[nb].deleted ||
            (accept && !(*accept)(nb))) {
          frontier.push({nd, nb});
          collect(nb, nd);
        }
      }
    }
    std::vector<Hit> out;
    while (!best.empty()) { out.push_back({best.top().second, best.top().first}); best.pop(); }
    std::sort(out.begin(), out.end(),
              [](const Hit& a, const Hit& b){ return a.distance < b.distance; });
    return out;
  }
  // HNSW heuristic: keep candidate only if closer to query than to any
  // already-selected neighbour (diversity beats pure closeness).
  std::vector<uint32_t> select_neighbours(const float* q,
                                          const std::vector<Hit>& cand,
                                          size_t m) const {
    std::vector<uint32_t> chosen;
    for (auto& h : cand) {
      if (chosen.size() >= m) break;
      uint32_t c = static_cast<uint32_t>(h.id);
      bool good = true;
      for (uint32_t s : chosen)
        if (dist(vec_of(c), vec_of(s)) < h.distance) { good = false; break; }
      if (good) chosen.push_back(c);
    }
    if (chosen.size() < std::min(m, cand.size()))  // backfill if heuristic starved
      for (auto& h : cand) {
        if (chosen.size() >= m) break;
        uint32_t c = static_cast<uint32_t>(h.id);
        if (std::find(chosen.begin(), chosen.end(), c) == chosen.end())
          chosen.push_back(c);
      }
    (void)q;
    return chosen;
  }
};

}  // namespace vecforge
