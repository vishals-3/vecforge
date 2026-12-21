# vecforge architecture

## Why HNSW
Exact kNN is O(N·dim) per query. HNSW builds a hierarchy of proximity
graphs: each node gets a random level (geometric, P(level ≥ l) = M^-l),
upper layers are sparse long-range "highways", layer 0 contains everyone.
Search greedily descends the highways, then beam-searches layer 0 with
width `ef` — `ef` is the recall/latency knob exposed at query time.

## Insert
1. Sample level; descend from the entry point to that level greedily.
2. On each layer ≤ level: beam-search with `ef_construction`, select up
   to `M` neighbours (`2M` on layer 0) with the diversity heuristic —
   a candidate is kept only if it is closer to the new node than to any
   already-selected neighbour. This avoids cliques of near-duplicates
   that trap greedy routing. If the heuristic starves the list, backfill
   with the closest remaining candidates.
3. Link bidirectionally; neighbours over capacity are re-pruned with the
   same heuristic from their own viewpoint.
4. If the new node's level exceeds the current max, it becomes the
   entry point.

## Filtered search & deletes
Tombstoned and label-non-matching nodes are *traversed* but never
*collected*: removing them from routing would disconnect the graph.
Filtered search widens the beam (`max(ef, 8k)`) because most visited
nodes won't match. This is the standard post-filtering compromise —
selective filters (≪1% match) still degrade; a production system would
add per-label subgraphs or pre-filtering.

## Layout
Vectors in one contiguous `float` array (cache-friendly distance scans);
links as per-node per-layer vectors; visited marking via a
generation-stamped `uint32_t` array instead of a hash set per query
(measured ~1.6× query throughput).

## Complexity
Search ≈ O(ef · M · dim) distance work, empirically logarithmic in N.
Insert is the expensive side (ef_construction beam per layer plus
neighbour re-pruning) — measured ~1,200 inserts/s at 64-dim,
ef_construction=200, single thread. Parallel insert with per-node locks
and SIMD (AVX2/FMA) distance kernels are the obvious next steps.
