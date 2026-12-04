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

struct RankedChunk<'a> {
    chunk: &'a RetrievedChunk,
    rrf_score: f64,
    vector_rank: Option<usize>,
    keyword_rank: Option<usize>,
    keyword_score: Option<f64>,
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
    let mut fused_by_id: HashMap<&str, RankedChunk> = HashMap::with_capacity(capacity);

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
            RankedChunk {
                chunk: item,
                rrf_score: contrib,
                vector_rank: Some(vector_rank),
                keyword_rank: None,
                keyword_score: None,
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
                RankedChunk {
                    chunk: item,
                    rrf_score: contrib,
                    vector_rank: None,
                    keyword_rank: Some(keyword_rank),
                    keyword_score: Some(item.score),
                },
            );
        }
    }

    let mut ranked: Vec<_> = fused_by_id.into_values().collect();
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

    ranked
        .into_iter()
        .take(top_n)
        .map(|hit| FusedChunk {
            chunk: hit.chunk.clone(),
            rrf_score: hit.rrf_score,
            vector_rank: hit.vector_rank,
            keyword_rank: hit.keyword_rank,
            vector_score: hit.vector_rank.map(|_| hit.chunk.score),
            keyword_score: hit.keyword_score,
            rerank_score: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(id: &str, score: f64) -> RetrievedChunk {
        RetrievedChunk {
            id: id.into(),
            document_id: format!("docs/{id}.md"),
            chunk_index: 0,
            content: id.into(),
            metadata: json!({}),
            content_hash: id.into(),
            token_count: 8,
            score,
        }
    }

    #[test]
    fn rrf_boosts_dual_channel_consensus() {
        let v = vec![chunk("v-only", 0.99), chunk("shared", 0.8)];
        let k = vec![chunk("k-only", 9.0), chunk("shared", 3.0)];
        let fused = rrf_merge(&v, &k, DEFAULT_RRF_K, 10);
        assert_eq!(fused[0].chunk.id, "shared");
        assert_eq!(fused.len(), 3);
    }
}
