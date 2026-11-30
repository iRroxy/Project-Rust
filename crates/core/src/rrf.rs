use crate::hybrid_search::RetrievedChunk;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Standard smoothing constant `k` from Cormack, Clarke & Buettcher (2009)
/// "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods".
pub const DEFAULT_RRF_K: usize = 60;

/// A candidate chunk after Reciprocal Rank Fusion (RRF) reranking across dense vector
/// and full-text keyword channels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedChunk {
    /// Underlying chunk content and provenance metadata.
    pub chunk: RetrievedChunk,
    /// Combined RRF score: `sum_{m in M} 1.0 / (k + rank_m(d))` with 1-based ranks.
    pub rrf_score: f64,
    /// 1-based rank in the dense vector recall channel, if recalled there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_rank: Option<usize>,
    /// 1-based rank in the full-text keyword recall channel, if recalled there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_rank: Option<usize>,
    /// Original cosine similarity from the dense vector channel, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_score: Option<f64>,
    /// Original `ts_rank_cd` / BM25 score from the keyword channel, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_score: Option<f64>,
    /// Second-stage cross-encoder or lexical rerank score, if reranking ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f64>,
}

/// Compute a single RRF rank contribution `1.0 / (k + rank)` for a 1-based rank.
#[inline]
pub fn rrf_contribution(rank_1_based: usize, k: usize) -> f64 {
    let denom = k.saturating_add(rank_1_based).max(1) as f64;
    1.0 / denom
}

/// Pure-Rust Reciprocal Rank Fusion (RRF) reranker over dense vector and keyword candidates.
///
/// Formula:
/// `RRF(d) = sum_{m in {vector, keyword}} 1.0 / (k + r_m(d))`
/// where `r_m(d)` is the 1-based position of document `d` in ranked list `m` (standard `k = 60`).
///
/// Properties:
/// - **Score-scale invariant**: Depends strictly on rank order, avoiding brittle min-max or
///   z-score normalization between cosine similarity (`[-1, 1]`) and `ts_rank_cd` (`[0, +inf)`).
/// - **Intra-channel deduplication**: If a single channel accidentally returns duplicate chunk IDs,
///   only its earliest (best) rank contributes so one list cannot double-count a chunk.
/// - **Deterministic tie-breaking**: Sorts by descending `rrf_score`, then ascending best single-channel
///   rank, then ascending `chunk.id`.
pub fn rrf_merge(
    vector_results: &[RetrievedChunk],
    keyword_results: &[RetrievedChunk],
    k: usize,
    top_n: usize,
) -> Vec<FusedChunk> {
    if top_n == 0 || (vector_results.is_empty() && keyword_results.is_empty()) {
        return Vec::new();
    }

    let capacity = vector_results.len().saturating_add(keyword_results.len());
    let mut fused_by_id: HashMap<&str, FusedChunk> = HashMap::with_capacity(capacity);

    let mut seen_vector: HashSet<&str> = HashSet::with_capacity(vector_results.len());
    let mut vector_rank = 0_usize;
    for item in vector_results {
        if !seen_vector.insert(item.id.as_str()) {
            continue;
        }
        vector_rank += 1;
        let contrib = rrf_contribution(vector_rank, k);
        fused_by_id.insert(
            item.id.as_str(),
            FusedChunk {
                chunk: item.clone(),
                rrf_score: contrib,
                vector_rank: Some(vector_rank),
                keyword_rank: None,
                vector_score: Some(item.score),
                keyword_score: None,
                rerank_score: None,
            },
        );
    }

    let mut seen_keyword: HashSet<&str> = HashSet::with_capacity(keyword_results.len());
    let mut keyword_rank = 0_usize;
    for item in keyword_results {
        if !seen_keyword.insert(item.id.as_str()) {
            continue;
        }
        keyword_rank += 1;
        let contrib = rrf_contribution(keyword_rank, k);

        if let Some(existing) = fused_by_id.get_mut(item.id.as_str()) {
            existing.rrf_score += contrib;
            existing.keyword_rank = Some(keyword_rank);
            existing.keyword_score = Some(item.score);
        } else {
            fused_by_id.insert(
                item.id.as_str(),
                FusedChunk {
                    chunk: item.clone(),
                    rrf_score: contrib,
                    vector_rank: None,
                    keyword_rank: Some(keyword_rank),
                    vector_score: None,
                    keyword_score: Some(item.score),
                    rerank_score: None,
                },
            );
        }
    }

    let mut ranked: Vec<FusedChunk> = fused_by_id.into_values().collect();
    ranked.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| {
                let best_a = match (a.vector_rank, a.keyword_rank) {
                    (Some(vr), Some(kr)) => vr.min(kr),
                    (Some(vr), None) => vr,
                    (None, Some(kr)) => kr,
                    (None, None) => usize::MAX,
                };
                let best_b = match (b.vector_rank, b.keyword_rank) {
                    (Some(vr), Some(kr)) => vr.min(kr),
                    (Some(vr), None) => vr,
                    (None, Some(kr)) => kr,
                    (None, None) => usize::MAX,
                };
                best_a.cmp(&best_b)
            })
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });

    ranked.truncate(top_n);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(id: &str, score: f64) -> RetrievedChunk {
        RetrievedChunk {
            id: id.to_string(),
            document_id: format!("docs/{id}.md"),
            chunk_index: 0,
            content: format!("content for {id}"),
            metadata: json!({ "id": id }),
            content_hash: format!("hash-{id}"),
            token_count: 16,
            score,
        }
    }

    /// Lightweight deterministic LCG PRNG for zero-dependency property tests.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            if bound == 0 {
                0
            } else {
                (self.next_u64() as usize) % bound
            }
        }

        fn shuffle<T>(&mut self, slice: &mut [T]) {
            for i in (1..slice.len()).rev() {
                let j = self.next_usize(i + 1);
                slice.swap(i, j);
            }
        }
    }

    #[test]
    fn rrf_boosts_dual_channel_consensus_above_single_channel_top1() {
        // Chunk "shared" is rank 2 in both channels:
        // RRF(shared) = 1/62 + 1/62 ≈ 0.032258 > RRF(v-only) = 1/61 ≈ 0.016393
        let vector = vec![
            chunk("v-only", 0.99),
            chunk("shared", 0.85),
            chunk("v-tail", 0.50),
        ];
        let keyword = vec![
            chunk("k-only", 12.5),
            chunk("shared", 3.1),
            chunk("k-tail", 0.4),
        ];

        let fused = rrf_merge(&vector, &keyword, DEFAULT_RRF_K, 10);
        assert_eq!(fused.len(), 5);
        assert_eq!(fused[0].chunk.id, "shared");
        assert_eq!(fused[0].vector_rank, Some(2));
        assert_eq!(fused[0].keyword_rank, Some(2));
        assert_eq!(fused[0].vector_score, Some(0.85));
        assert_eq!(fused[0].keyword_score, Some(3.1));

        let expected_shared = (1.0 / 62.0) + (1.0 / 62.0);
        assert!((fused[0].rrf_score - expected_shared).abs() < 1e-12);

        // Next two are tied at 1/61 ("k-only" vs "v-only"); deterministic tie-break orders by ID.
        assert_eq!(fused[1].chunk.id, "k-only");
        assert_eq!(fused[2].chunk.id, "v-only");
        assert!((fused[1].rrf_score - fused[2].rrf_score).abs() < 1e-12);
    }

    #[test]
    fn rrf_is_invariant_to_raw_score_scaling_and_handles_edge_cases() {
        let vec_a = vec![chunk("a", 0.9), chunk("b", 0.8)];
        let kw_a = vec![chunk("b", 10.0), chunk("c", 5.0)];

        // Arbitrarily rescale raw scores while keeping exact rank order.
        let vec_b = vec![chunk("a", 0.0002), chunk("b", -0.9999)];
        let kw_b = vec![chunk("b", 99999.0), chunk("c", 0.001)];

        let fused_a = rrf_merge(&vec_a, &kw_a, 60, 5);
        let fused_b = rrf_merge(&vec_b, &kw_b, 60, 5);

        let ids_a: Vec<&str> = fused_a.iter().map(|f| f.chunk.id.as_str()).collect();
        let ids_b: Vec<&str> = fused_b.iter().map(|f| f.chunk.id.as_str()).collect();
        assert_eq!(ids_a, ids_b);
        for (a, b) in fused_a.iter().zip(&fused_b) {
            assert!((a.rrf_score - b.rrf_score).abs() < 1e-12);
        }

        // Empty lists & top_n = 0
        assert!(rrf_merge(&[], &[], 60, 5).is_empty());
        assert!(rrf_merge(&vec_a, &kw_a, 60, 0).is_empty());

        // Single empty channel preserves remaining channel order exactly.
        let only_vec = rrf_merge(&vec_a, &[], 60, 5);
        assert_eq!(only_vec.len(), 2);
        assert_eq!(only_vec[0].chunk.id, "a");
        assert_eq!(only_vec[1].chunk.id, "b");

        // k = 0 does not divide by zero because rank is 1-based.
        let k_zero = rrf_merge(&vec_a, &kw_a, 0, 3);
        assert!(
            k_zero
                .iter()
                .all(|f| f.rrf_score.is_finite() && f.rrf_score > 0.0)
        );
        assert_eq!(k_zero[0].chunk.id, "b"); // 1/2 + 1/1 = 1.5 > 1.0
    }

    #[test]
    fn rrf_deduplicates_repeated_ids_within_same_channel() {
        // Duplicate "dup" inside vector channel must not double-count its vector score.
        let vector = vec![chunk("dup", 0.95), chunk("dup", 0.90), chunk("other", 0.85)];
        let keyword = vec![chunk("other", 2.0)];

        let fused = rrf_merge(&vector, &keyword, 60, 10);
        assert_eq!(fused.len(), 2);

        // "other" is rank 2 in vector (after dedup) + rank 1 in keyword = 1/62 + 1/61.
        // "dup" is rank 1 in vector only = 1/61.
        assert_eq!(fused[0].chunk.id, "other");
        assert_eq!(fused[0].vector_rank, Some(2));
        assert_eq!(fused[0].keyword_rank, Some(1));

        assert_eq!(fused[1].chunk.id, "dup");
        assert_eq!(fused[1].vector_rank, Some(1));
        assert_eq!(fused[1].keyword_rank, None);
        assert!((fused[1].rrf_score - (1.0 / 61.0)).abs() < 1e-12);
    }

    /// Property-based test across 200 randomized hybrid recall instances verifying all core RRF invariants:
    /// 1. Result count equals `min(top_n, |unique(V) U unique(K)|)`.
    /// 2. No duplicate chunk IDs in output.
    /// 3. Output is strictly non-increasing in `rrf_score`.
    /// 4. Every chunk's `rrf_score` matches exact formula `1/(k + r_v) + 1/(k + r_k)`.
    /// 5. Channel symmetry: swapping `vector` and `keyword` yields identical ID order & scores.
    #[test]
    fn property_rrf_invariants_hold_across_randomized_inputs() {
        let mut rng = Rng::new(0x5EED_CAFE_2026_0054);
        let pool: Vec<String> = (0..30).map(|i| format!("chunk-{i:02}")).collect();

        for trial in 0..200 {
            let mut vec_ids = pool.clone();
            let mut kw_ids = pool.clone();
            rng.shuffle(&mut vec_ids);
            rng.shuffle(&mut kw_ids);

            let v_len = rng.next_usize(18);
            let k_len = rng.next_usize(18);
            let k = [1, 10, 60, 120][rng.next_usize(4)];
            let top_n = rng.next_usize(25);

            let vector: Vec<RetrievedChunk> = vec_ids
                .iter()
                .take(v_len)
                .enumerate()
                .map(|(i, id)| chunk(id, 1.0 - (i as f64) * 0.03))
                .collect();
            let keyword: Vec<RetrievedChunk> = kw_ids
                .iter()
                .take(k_len)
                .enumerate()
                .map(|(i, id)| chunk(id, 20.0 - (i as f64) * 0.7))
                .collect();

            let fused = rrf_merge(&vector, &keyword, k, top_n);
            let swapped = rrf_merge(&keyword, &vector, k, top_n);

            // Invariant 1: Exact output cardinality
            let mut union_ids: HashSet<&str> = HashSet::new();
            for c in &vector {
                union_ids.insert(c.id.as_str());
            }
            for c in &keyword {
                union_ids.insert(c.id.as_str());
            }
            assert_eq!(
                fused.len(),
                top_n.min(union_ids.len()),
                "trial {trial}: cardinality mismatch"
            );

            // Invariant 2 & 3 & 4: Uniqueness, monotonicity, and exact formula
            let mut seen = HashSet::new();
            for (idx, item) in fused.iter().enumerate() {
                assert!(
                    seen.insert(item.chunk.id.as_str()),
                    "trial {trial}: duplicate id {}",
                    item.chunk.id
                );

                let expected_score = item.vector_rank.map_or(0.0, |r| rrf_contribution(r, k))
                    + item.keyword_rank.map_or(0.0, |r| rrf_contribution(r, k));
                assert!(
                    (item.rrf_score - expected_score).abs() < 1e-12,
                    "trial {trial}: score mismatch for {}",
                    item.chunk.id
                );

                if idx > 0 {
                    assert!(
                        fused[idx - 1].rrf_score >= item.rrf_score - 1e-15,
                        "trial {trial}: non-monotonic scores at index {idx}"
                    );
                }
            }

            // Invariant 5: Channel symmetry (exact same ordering and scores when channels are swapped)
            assert_eq!(fused.len(), swapped.len(), "trial {trial}: symmetry length");
            for (a, b) in fused.iter().zip(&swapped) {
                assert_eq!(a.chunk.id, b.chunk.id, "trial {trial}: symmetry order");
                assert!(
                    (a.rrf_score - b.rrf_score).abs() < 1e-12,
                    "trial {trial}: symmetry score"
                );
                assert_eq!(a.vector_rank, b.keyword_rank);
                assert_eq!(a.keyword_rank, b.vector_rank);
            }
        }
    }
}
