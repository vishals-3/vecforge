#include "vecforge/hnsw.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <unordered_set>
using namespace vecforge;
static std::vector<std::vector<float>> gen(size_t n, size_t dim, uint64_t seed,
                                           int clusters = 20) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0, 1), tight(0, 0.15f);
  std::vector<std::vector<float>> centers(clusters, std::vector<float>(dim));
  for (auto& c : centers) for (auto& x : c) x = nd(rng);
  std::vector<std::vector<float>> out(n, std::vector<float>(dim));
  for (size_t i = 0; i < n; ++i) {
    auto& c = centers[i % clusters];
    for (size_t j = 0; j < dim; ++j) out[i][j] = c[j] + tight(rng);
  }
  return out;
}
static double recall(Index& ix, const std::vector<std::vector<float>>& qs,
                     size_t k, size_t ef, int64_t label = INT64_MIN) {
  double hit = 0, tot = 0;
  for (auto& q : qs) {
    auto truth = ix.brute_force(q, k, label);
    auto got = ix.search(q, k, ef, label);
    std::unordered_set<uint64_t> t;
    for (auto& h : truth) t.insert(h.id);
    for (auto& h : got) if (t.count(h.id)) ++hit;
    tot += truth.size();
  }
  return tot ? hit / tot : 1.0;
}
int main() {
  // exact self-match + duplicate/dim guards
  {
    Index ix(Config{4, 8, 64, Metric::Cosine, 1});
    ix.add(7, {1, 0, 0, 0}); ix.add(8, {0, 1, 0, 0});
    auto r = ix.search({1, 0, 0, 0}, 1);
    assert(r.size() == 1 && r[0].id == 7 && r[0].distance < 1e-5);
    bool threw = false;
    try { ix.add(7, {1, 0, 0, 0}); } catch (...) { threw = true; }
    assert(threw);
    threw = false;
    try { ix.add(9, {1, 0}); } catch (...) { threw = true; }
    assert(threw);
    assert(ix.erase(7) && !ix.erase(7));
    assert(ix.search({1, 0, 0, 0}, 1)[0].id == 8);
    assert(ix.size() == 1);
  }
  // recall on clustered data, ef tradeoff
  auto data = gen(5000, 32, 7);
  // queries: noisy copies of indexed points (same cluster distribution)
  std::mt19937_64 qrng(99); std::normal_distribution<float> qn(0, 0.05f);
  std::vector<std::vector<float>> queries;
  for (size_t i = 0; i < 100; ++i) {
    auto q = data[i * 50];
    for (auto& x : q) x += qn(qrng);
    queries.push_back(q);
  }
  Index ix(Config{32, 16, 200, Metric::Cosine, 42});
  for (size_t i = 0; i < data.size(); ++i) ix.add(i, data[i], int64_t(i % 5));
  double r16 = recall(ix, queries, 10, 16);
  double r64 = recall(ix, queries, 10, 64);
  double r256 = recall(ix, queries, 10, 256);
  printf("recall@10 ef16=%.3f ef64=%.3f ef256=%.3f levels=%d\n", r16, r64, r256,
         ix.max_level());
  assert(r64 > 0.90 && r256 >= r64 && r256 > 0.97);
  // filtered search only returns matching label, decent recall
  double rf = recall(ix, queries, 10, 64, 2);
  printf("filtered recall@10 label=2: %.3f\n", rf);
  assert(rf > 0.85);
  for (auto& h : ix.search(queries[0], 10, 64, 2)) assert(h.id % 5 == 2);
  // deletes: erase 20%, recall holds, erased never returned
  for (size_t i = 0; i < data.size(); i += 5) ix.erase(i);
  assert(ix.size() == 4000);
  double rd = recall(ix, queries, 10, 64);
  printf("recall@10 after 20%% deletes: %.3f\n", rd);
  assert(rd > 0.88);
  for (auto& q : queries)
    for (auto& h : ix.search(q, 10, 64)) assert(h.id % 5 != 0);
  // persistence round-trip preserves results exactly
  ix.save("/tmp/vecforge_test.bin");
  Index ix2 = Index::load("/tmp/vecforge_test.bin");
  assert(ix2.size() == ix.size());
  for (auto& q : queries) {
    auto a = ix.search(q, 10, 64), b = ix2.search(q, 10, 64);
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) assert(a[i].id == b[i].id);
  }
  // L2 metric
  Index l2(Config{16, 16, 200, Metric::L2, 3});
  auto d2 = gen(2000, 16, 5);
  for (size_t i = 0; i < d2.size(); ++i) l2.add(i, d2[i]);
  std::vector<std::vector<float>> q2;
  for (size_t i = 0; i < 50; ++i) { auto q = d2[i * 40]; for (auto& x : q) x += qn(qrng); q2.push_back(q); }
  double rl2 = recall(l2, q2, 10, 64);
  printf("L2 recall@10: %.3f\n", rl2);
  assert(rl2 > 0.90);
  printf("all tests passed\n");
}
