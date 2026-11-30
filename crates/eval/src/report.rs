use crate::metrics::{AggregateRetrievalMetrics, CaseRetrievalMetrics};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Per-case retrieval outcome recorded inside a [`StrategyEvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseEvalRecord {
    pub id: String,
    pub query: String,
    pub expected_doc_ids: Vec<String>,
    pub retrieved_doc_ids: Vec<String>,
    pub metrics: CaseRetrievalMetrics,
}

/// Evaluation summary for a single retrieval strategy (`vector`, `keyword`, `hybrid`, `hybrid-rerank`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyEvalReport {
    pub strategy: String,
    pub metrics: AggregateRetrievalMetrics,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_faithfulness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_answer_relevance: Option<f64>,
    pub case_results: Vec<CaseEvalRecord>,
}

/// Complete multi-strategy evaluation report emitted by `rag-eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub dataset_path: String,
    pub corpus_files: usize,
    pub corpus_chunks: usize,
    pub top_k: usize,
    pub strategies: Vec<StrategyEvalReport>,
}

impl EvalReport {
    pub fn render_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# RAG Retrieval Evaluation Report\n");
        let _ = writeln!(
            out,
            "- **Dataset**: `{}`\n- **Corpus**: {} files ({} chunks)\n- **Top-K**: {}\n",
            self.dataset_path, self.corpus_files, self.corpus_chunks, self.top_k
        );

        let _ = writeln!(
            out,
            "| Strategy | Cases | Recall@{} | Precision@{} | MRR | nDCG@{} | Keyword Cov | p50 (ms) | p99 (ms) |",
            self.top_k, self.top_k, self.top_k
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );

        for strat in &self.strategies {
            let m = &strat.metrics;
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} |",
                strat.strategy,
                m.cases,
                m.mean_recall_at_k,
                m.mean_precision_at_k,
                m.mrr,
                m.mean_ndcg_at_k,
                m.mean_keyword_coverage,
                m.latency.p50_ms,
                m.latency.p99_ms
            );
        }

        if let Some(best) = self.strategies.last() {
            let misses: Vec<&CaseEvalRecord> = best
                .case_results
                .iter()
                .filter(|c| c.metrics.recall_at_k < 1.0)
                .collect();
            if !misses.is_empty() {
                let _ = writeln!(
                    out,
                    "\n## Incomplete Recall Cases (`{}`: {} / {})\n",
                    best.strategy,
                    misses.len(),
                    best.case_results.len()
                );
                for miss in misses.iter().take(10) {
                    let _ = writeln!(
                        out,
                        "- `{}` (Recall={:.2}, MRR={:.2}): expected `{}` | got `{}`",
                        miss.id,
                        miss.metrics.recall_at_k,
                        miss.metrics.mrr,
                        miss.expected_doc_ids.join(", "),
                        miss.retrieved_doc_ids.join(", ")
                    );
                }
            }
        }

        out
    }
}
