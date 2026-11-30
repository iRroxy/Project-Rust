use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Retrieval quality and latency metrics for a single [`crate::EvalCase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseRetrievalMetrics {
    pub recall_at_k: f64,
    pub precision_at_k: f64,
    pub mrr: f64,
    pub ndcg_at_k: f64,
    pub keyword_coverage: f64,
    pub latency_ms: f64,
}

/// Latency distribution summary across evaluated cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub mean_ms: f64,
}

/// Aggregated IR metrics across an entire [`crate::EvalDataset`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateRetrievalMetrics {
    pub cases: usize,
    pub top_k: usize,
    pub mean_recall_at_k: f64,
    pub mean_precision_at_k: f64,
    pub mrr: f64,
    pub mean_ndcg_at_k: f64,
    pub mean_keyword_coverage: f64,
    pub latency: LatencySummary,
}

/// Normalize repository-relative document IDs across Windows and POSIX separators.
pub fn normalize_doc_id(id: &str) -> String {
    let replaced = id.trim().replace('\\', "/");
    replaced.strip_prefix("./").unwrap_or(&replaced).to_string()
}

/// Evaluate IR metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `keyword_coverage`) for one query.
///
/// Multiple chunks from the same `document_id` are deduplicated in rank order before computing
/// document-level retrieval metrics so repeated chunks do not inflate Precision/Recall/nDCG.
pub fn evaluate_case(
    retrieved_doc_ids: &[String],
    retrieved_contents: &[String],
    expected_doc_ids: &[String],
    expected_keywords: &[String],
    top_k: usize,
    latency_ms: f64,
) -> CaseRetrievalMetrics {
    let expected: HashSet<String> = expected_doc_ids
        .iter()
        .map(|id| normalize_doc_id(id))
        .filter(|id| !id.is_empty())
        .collect();

    if top_k == 0 || expected.is_empty() {
        return CaseRetrievalMetrics {
            recall_at_k: 0.0,
            precision_at_k: 0.0,
            mrr: 0.0,
            ndcg_at_k: 0.0,
            keyword_coverage: compute_keyword_coverage(retrieved_contents, expected_keywords),
            latency_ms,
        };
    }

    let mut unique_docs: Vec<String> = Vec::with_capacity(top_k);
    let mut seen = HashSet::with_capacity(top_k);
    for doc_id in retrieved_doc_ids {
        let normalized = normalize_doc_id(doc_id);
        if !normalized.is_empty() && seen.insert(normalized.clone()) {
            unique_docs.push(normalized);
            if unique_docs.len() == top_k {
                break;
            }
        }
    }

    let mut relevant_hits = 0_usize;
    let mut first_relevant_rank: Option<usize> = None;
    let mut dcg = 0.0_f64;

    for (idx, doc_id) in unique_docs.iter().enumerate() {
        if expected.contains(doc_id) {
            relevant_hits += 1;
            let rank = idx + 1;
            if first_relevant_rank.is_none() {
                first_relevant_rank = Some(rank);
            }
            dcg += 1.0 / ((rank as f64) + 1.0).log2();
        }
    }

    let ideal_hits = expected.len().min(top_k);
    let idcg: f64 = (1..=ideal_hits)
        .map(|rank| 1.0 / ((rank as f64) + 1.0).log2())
        .sum();

    let recall_at_k = relevant_hits as f64 / expected.len() as f64;
    let precision_at_k = relevant_hits as f64 / top_k as f64;
    let mrr = first_relevant_rank.map_or(0.0, |rank| 1.0 / rank as f64);
    let ndcg_at_k = if idcg > 0.0 { dcg / idcg } else { 0.0 };

    let content_slice_end = retrieved_contents.len().min(top_k);
    let keyword_coverage =
        compute_keyword_coverage(&retrieved_contents[..content_slice_end], expected_keywords);

    CaseRetrievalMetrics {
        recall_at_k,
        precision_at_k,
        mrr,
        ndcg_at_k,
        keyword_coverage,
        latency_ms,
    }
}

fn compute_keyword_coverage(contents: &[String], expected_keywords: &[String]) -> f64 {
    let valid: Vec<String> = expected_keywords
        .iter()
        .map(|kw| kw.trim().to_lowercase())
        .filter(|kw| !kw.is_empty())
        .collect();
    if valid.is_empty() {
        return 1.0;
    }

    let joined = contents
        .iter()
        .map(|s| s.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    let matched = valid
        .iter()
        .filter(|kw| joined.contains(kw.as_str()))
        .count();
    matched as f64 / valid.len() as f64
}

/// Compute nearest-rank percentile (`p` in `[0.0, 100.0]`) on a sorted slice.
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = ((clamped / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

/// Aggregate per-case retrieval and latency metrics across a dataset.
pub fn aggregate_metrics(
    cases: &[CaseRetrievalMetrics],
    top_k: usize,
) -> AggregateRetrievalMetrics {
    if cases.is_empty() {
        return AggregateRetrievalMetrics {
            cases: 0,
            top_k,
            mean_recall_at_k: 0.0,
            mean_precision_at_k: 0.0,
            mrr: 0.0,
            mean_ndcg_at_k: 0.0,
            mean_keyword_coverage: 0.0,
            latency: LatencySummary {
                p50_ms: 0.0,
                p95_ms: 0.0,
                p99_ms: 0.0,
                mean_ms: 0.0,
            },
        };
    }

    let n = cases.len() as f64;
    let mut latencies: Vec<f64> = cases.iter().map(|c| c.latency_ms).collect();
    latencies.sort_by(f64::total_cmp);
    let mean_ms = latencies.iter().sum::<f64>() / n;

    AggregateRetrievalMetrics {
        cases: cases.len(),
        top_k,
        mean_recall_at_k: cases.iter().map(|c| c.recall_at_k).sum::<f64>() / n,
        mean_precision_at_k: cases.iter().map(|c| c.precision_at_k).sum::<f64>() / n,
        mrr: cases.iter().map(|c| c.mrr).sum::<f64>() / n,
        mean_ndcg_at_k: cases.iter().map(|c| c.ndcg_at_k).sum::<f64>() / n,
        mean_keyword_coverage: cases.iter().map(|c| c.keyword_coverage).sum::<f64>() / n,
        latency: LatencySummary {
            p50_ms: percentile(&latencies, 50.0),
            p95_ms: percentile(&latencies, 95.0),
            p99_ms: percentile(&latencies, 99.0),
            mean_ms,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_and_zero_hit_metrics_match_exact_ir_formulas() {
        let perfect = evaluate_case(
            &[
                ".\\crates\\core\\src\\rrf.rs".to_string(),
                "crates/db/src/chunks.rs".to_string(),
            ],
            &["fn rrf_merge".to_string(), "UNNEST".to_string()],
            &[
                "crates/core/src/rrf.rs".to_string(),
                "crates/db/src/chunks.rs".to_string(),
            ],
            &["rrf_merge".to_string(), "UNNEST".to_string()],
            2,
            1.5,
        );
        assert!((perfect.recall_at_k - 1.0).abs() < 1e-9);
        assert!((perfect.precision_at_k - 1.0).abs() < 1e-9);
        assert!((perfect.mrr - 1.0).abs() < 1e-9);
        assert!((perfect.ndcg_at_k - 1.0).abs() < 1e-9);
        assert!((perfect.keyword_coverage - 1.0).abs() < 1e-9);

        let miss = evaluate_case(
            &["other.rs".to_string()],
            &["unrelated".to_string()],
            &["crates/core/src/rrf.rs".to_string()],
            &["rrf_merge".to_string()],
            5,
            2.0,
        );
        assert_eq!(miss.recall_at_k, 0.0);
        assert_eq!(miss.precision_at_k, 0.0);
        assert_eq!(miss.mrr, 0.0);
        assert_eq!(miss.ndcg_at_k, 0.0);
        assert_eq!(miss.keyword_coverage, 0.0);
    }

    #[test]
    fn deduplicates_multiple_chunks_from_same_doc_and_computes_partial_ndcg() {
        let metrics = evaluate_case(
            &[
                "wrong.rs".to_string(),
                "target.rs".to_string(),
                "target.rs".to_string(),
            ],
            &[
                "unrelated".to_string(),
                "hit one".to_string(),
                "hit two".to_string(),
            ],
            &["target.rs".to_string()],
            &[],
            3,
            4.0,
        );
        assert!((metrics.recall_at_k - 1.0).abs() < 1e-9);
        assert!((metrics.precision_at_k - (1.0 / 3.0)).abs() < 1e-9);
        assert!((metrics.mrr - 0.5).abs() < 1e-9);
        // Hit at rank 2 (gain 1 / log2(3)), IDCG for 1 relevant doc at rank 1 = 1.0.
        let expected_ndcg = 1.0 / 3.0_f64.log2();
        assert!((metrics.ndcg_at_k - expected_ndcg).abs() < 1e-9);
        assert_eq!(metrics.keyword_coverage, 1.0);
    }

    #[test]
    fn aggregates_mean_and_latency_percentiles() {
        let cases = vec![
            CaseRetrievalMetrics {
                recall_at_k: 1.0,
                precision_at_k: 0.5,
                mrr: 1.0,
                ndcg_at_k: 1.0,
                keyword_coverage: 1.0,
                latency_ms: 1.0,
            },
            CaseRetrievalMetrics {
                recall_at_k: 0.5,
                precision_at_k: 0.25,
                mrr: 0.5,
                ndcg_at_k: 0.6,
                keyword_coverage: 0.5,
                latency_ms: 10.0,
            },
            CaseRetrievalMetrics {
                recall_at_k: 0.0,
                precision_at_k: 0.0,
                mrr: 0.0,
                ndcg_at_k: 0.0,
                keyword_coverage: 0.0,
                latency_ms: 2.0,
            },
        ];
        let agg = aggregate_metrics(&cases, 4);
        assert_eq!(agg.cases, 3);
        assert_eq!(agg.top_k, 4);
        assert!((agg.mean_recall_at_k - 0.5).abs() < 1e-9);
        assert!((agg.mrr - 0.5).abs() < 1e-9);
        assert_eq!(agg.latency.p50_ms, 2.0);
        assert_eq!(agg.latency.p95_ms, 10.0);
        assert_eq!(agg.latency.p99_ms, 10.0);
    }
}
