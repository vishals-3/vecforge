#include "vecforge/hnsw.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <unordered_set>
using namespace vecforge;
int main() {
  const size_t N = 50000, DIM = 64, Q = 1000, K = 10;
  std::mt19937_64 rng(7);
  std::normal_distribution<float> nd(0, 1), tight(0, 0.6f);
  std::vector<std::vector<float>> centers(100, std::vector<float>(DIM));
  for (auto& c : centers) for (auto& x : c) x = nd(rng);
  auto sample = [&](size_t i) {
    std::vector<float> v(DIM);
    auto& c = centers[i % 100];
    for (size_t j = 0; j < DIM; ++j) v[j] = c[j] + tight(rng);
    return v;
  };
  Index ix(Config{DIM, 16, 200, Metric::Cosine, 42});
  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < N; ++i) ix.add(i, sample(i));
  auto t1 = std::chrono::steady_clock::now();
  printf("build %zu x %zu-dim: %.2fs (%.0f inserts/s), levels=%d\n", N, DIM,
         std::chrono::duration<double>(t1 - t0).count(),
         N / std::chrono::duration<double>(t1 - t0).count(), ix.max_level());
  std::vector<std::vector<float>> qs;
  for (size_t i = 0; i < Q; ++i) qs.push_back(sample(i * 37 + 5));
  for (size_t ef : {16, 32, 64, 128, 256}) {
    auto s = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (auto& q : qs) sink += ix.search(q, K, ef).size();
    auto e = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(e - s).count();
    double hit = 0;
    for (size_t i = 0; i < 100; ++i) {
      auto truth = ix.brute_force(qs[i], K);
      std::unordered_set<uint64_t> t;
      for (auto& h : truth) t.insert(h.id);
      for (auto& h : ix.search(qs[i], K, ef)) if (t.count(h.id)) ++hit;
    }
    printf("ef=%3zu recall@10=%.3f  %.0f qps  (sink=%zu)\n", ef, hit / 1000.0,
           Q / sec, sink);
  }
  auto s = std::chrono::steady_clock::now();
  for (size_t i = 0; i < 100; ++i) ix.brute_force(qs[i], K);
  double sec = std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - s).count();
  printf("brute force: %.0f qps\n", 100 / sec);
}
