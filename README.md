# vecforge

[![CI](https://github.com/vishals-3/vecforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals-3/vecforge/actions/workflows/ci.yml)

An HNSW approximate nearest-neighbour index in header-only C++17 — the
vector-search layer underneath embedding / RAG / recommendation systems
(the FAISS / hnswlib / pgvector layer), built from the paper
(Malkov & Yashunin, 2016).

- Layered navigable small-world graph: greedy descent on sparse upper
  layers, beam search (`ef`) on layer 0
- Heuristic neighbour selection (diversity over pure closeness), with
  backfill; bidirectional links pruned to `M` / `2M` on layer 0
- Cosine and L2 metrics; vectors stored contiguously, visited-set via
  generation-stamped array (no per-query hash set)
- Label-filtered search (non-matching nodes still route, wider beam)
- Tombstone deletes (node stays routable, never returned)
- Binary save/load; exact `brute_force()` for recall ground truth

```cpp
#include "vecforge/hnsw.hpp"
vecforge::Index ix(vecforge::Config{/*dim=*/64, /*M=*/16,
                                    /*ef_construction=*/200,
                                    vecforge::Metric::Cosine});
ix.add(1, embedding, /*label=*/7);
auto hits = ix.search(query, /*k=*/10, /*ef=*/64);
auto filtered = ix.search(query, 10, 64, /*label_filter=*/7);
ix.erase(1);
ix.save("index.bin");
auto ix2 = vecforge::Index::load("index.bin");
```

## Measured (this repo's bench, 50k × 64-dim clustered vectors, cosine)

| ef | recall@10 | queries/s |
|----|-----------|-----------|
| 16 | 0.969 | 15,723 |
| 32 | 0.994 | 11,354 |
| 64 | 1.000 | 7,715 |
| 128 | 1.000 | 5,299 |
| 256 | 1.000 | 3,025 |
| brute force | 1.000 | 272 |

Build: 50k inserts in ~42s (~1,200/s, single-threaded, ef_construction=200).
Recall is measured against exact brute force on the same data, not assumed.
Clustered synthetic data is easier than real embeddings — treat the
recall/QPS tradeoff shape as the point, not the absolute numbers.

## Tests

`ctest` runs: exact self-match, duplicate/dim guards, recall@10 across ef,
label-filtered recall, recall after 20% tombstone deletes (erased ids never
returned), save/load round-trip (identical results), and L2 recall.
CI runs Release + ASan/UBSan.

## Honest limits

Single-threaded insert/search; no SIMD distance kernels; no quantization
(PQ/SQ) or mmap; deletes are tombstones (graph quality degrades under
heavy churn — rebuild periodically); save format is native-endian and
unversioned beyond a magic word.
