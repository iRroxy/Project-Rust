pub mod dataset;
pub mod judge;
pub mod metrics;
pub mod report;
pub mod runner;

pub use dataset::{EvalCase, EvalDataset, EvalTurn};
pub use judge::{JudgeInput, JudgeOutcome, JudgeVerdict, LlmJudge};
pub use metrics::{
    AggregateRetrievalMetrics, CaseRetrievalMetrics, LatencySummary, aggregate_metrics,
    evaluate_case, normalize_doc_id, percentile,
};
pub use report::{CaseEvalRecord, EvalReport, StrategyEvalReport};
pub use runner::{CorpusIndex, EvalStrategy, run_evaluation};
