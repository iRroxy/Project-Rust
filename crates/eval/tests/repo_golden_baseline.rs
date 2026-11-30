use ai_eval::{CorpusIndex, EvalDataset, EvalStrategy, run_evaluation};
use std::path::PathBuf;

#[tokio::test]
async fn evaluates_repo_golden_dataset_across_all_four_strategies() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    let dataset_path = manifest_dir.join("datasets/repo_golden_v1.jsonl");
    let dataset = EvalDataset::load_from_path(&dataset_path).unwrap();
    assert!(dataset.cases.len() >= 25);

    let prev_dir = std::env::current_dir().unwrap();
    std::env::set_current_dir(workspace_root).unwrap();
    let index =
        CorpusIndex::build_from_paths(&[PathBuf::from("crates"), PathBuf::from("README.md")])
            .await
            .unwrap();
    let report = run_evaluation(
        &index,
        &dataset,
        &dataset_path,
        &[
            EvalStrategy::Vector,
            EvalStrategy::Keyword,
            EvalStrategy::Hybrid,
            EvalStrategy::HybridRerank,
        ],
        5,
        60,
    )
    .await;
    std::env::set_current_dir(prev_dir).unwrap();

    let report = report.unwrap();
    assert_eq!(report.strategies.len(), 4);
    assert!(report.corpus_chunks >= 100);

    let hybrid = &report.strategies[2];
    let reranked = &report.strategies[3];
    assert!(
        hybrid.metrics.mean_recall_at_k >= 0.75,
        "hybrid Recall@5 was too low: {}",
        hybrid.metrics.mean_recall_at_k
    );
    assert!(
        reranked.metrics.mean_recall_at_k >= 0.75,
        "hybrid-rerank Recall@5 was too low: {}",
        reranked.metrics.mean_recall_at_k
    );
    assert!(
        reranked.metrics.mrr >= 0.65,
        "hybrid-rerank MRR was too low: {}",
        reranked.metrics.mrr
    );
}
