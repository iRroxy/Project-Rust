use crate::dataset::EvalDataset;
use crate::metrics::{aggregate_metrics, evaluate_case, normalize_doc_id};
use crate::report::{CaseEvalRecord, EvalReport, StrategyEvalReport};
use ai_core::provider::BoxFuture;
use ai_core::{
    DEFAULT_RRF_K, EmbeddingProvider, HybridSearchError, HybridSearchRequest, HybridSearchService,
    KeywordRetriever, KeywordSearchParams, LocalLexicalReranker, MockEmbeddingProvider,
    RetrievedChunk, VectorRetriever, VectorSearchParams,
};
use ai_parser::{DocumentChunker, DocumentChunkerConfig, RepositoryScanner};
use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const EMBEDDING_DIMS: usize = 1536;

/// Retrieval strategy evaluated by [`run_evaluation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalStrategy {
    Vector,
    Keyword,
    Hybrid,
    HybridRerank,
}

impl EvalStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vector => "vector",
            Self::Keyword => "keyword",
            Self::Hybrid => "hybrid",
            Self::HybridRerank => "hybrid-rerank",
        }
    }
}

impl std::fmt::Display for EvalStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone)]
struct IndexedChunk {
    chunk: RetrievedChunk,
    embedding: Vec<f32>,
}

/// In-memory corpus index constructed from repository paths using `ai-parser` + `MockEmbeddingProvider`.
pub struct CorpusIndex {
    entries: Arc<Vec<IndexedChunk>>,
    file_count: usize,
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_retriever: Arc<InMemoryVectorRetriever>,
    keyword_retriever: Arc<InMemoryKeywordRetriever>,
}

impl CorpusIndex {
    pub async fn build_from_paths(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            bail!("at least one corpus path must be provided");
        }

        let chunker = DocumentChunker::new(DocumentChunkerConfig::default());
        let embeddings: Arc<dyn EmbeddingProvider> =
            Arc::new(MockEmbeddingProvider::new(EMBEDDING_DIMS));
        let mut raw_chunks = Vec::new();
        let mut seen_files = HashSet::new();

        for path in paths {
            if !path.exists() {
                bail!("corpus path does not exist: {}", path.display());
            }

            if path.is_file() {
                let doc_id = normalize_doc_id(&path.to_string_lossy());
                let text = fs::read_to_string(path)
                    .with_context(|| format!("failed to read {}", path.display()))?;
                seen_files.insert(doc_id.clone());
                let chunks = chunker
                    .chunk_file(&doc_id, &doc_id, &text)
                    .with_context(|| format!("failed to chunk {}", path.display()))?;
                raw_chunks.extend(chunks);
                continue;
            }

            let report = RepositoryScanner::scan_directory(path)
                .with_context(|| format!("failed to scan directory {}", path.display()))?;
            let prefix = normalize_doc_id(&path.to_string_lossy());
            let prefix = prefix.trim_end_matches('/');

            for doc in report.documents {
                let doc_id = if prefix.is_empty() || prefix == "." {
                    normalize_doc_id(&doc.path)
                } else {
                    format!("{prefix}/{}", normalize_doc_id(&doc.path))
                };
                let full_path = path.join(&doc.path);
                let text = fs::read_to_string(&full_path)
                    .with_context(|| format!("failed to read {}", full_path.display()))?;
                seen_files.insert(doc_id.clone());
                let chunks = chunker
                    .chunk_file(&doc_id, &doc_id, &text)
                    .with_context(|| format!("failed to chunk {}", full_path.display()))?;
                raw_chunks.extend(chunks);
            }
        }

        if raw_chunks.is_empty() {
            bail!("no supported chunks were produced from the provided corpus paths");
        }

        let texts: Vec<String> = raw_chunks.iter().map(|c| c.content.clone()).collect();
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(64) {
            let embedded = embeddings.embed_batch(batch).await?;
            vectors.extend(embedded);
        }

        let mut entries = Vec::with_capacity(raw_chunks.len());
        for (chunk, embedding) in raw_chunks.into_iter().zip(vectors) {
            let metadata = serde_json::to_value(&chunk.metadata)?;
            entries.push(IndexedChunk {
                chunk: RetrievedChunk {
                    id: chunk.chunk_id,
                    document_id: chunk.file_id,
                    chunk_index: i32::try_from(chunk.chunk_index).unwrap_or(i32::MAX),
                    content: chunk.content,
                    metadata,
                    content_hash: chunk.content_hash,
                    token_count: i32::try_from(chunk.token_count).unwrap_or(i32::MAX),
                    score: 0.0,
                },
                embedding,
            });
        }

        let entries = Arc::new(entries);
        let vector_retriever = Arc::new(InMemoryVectorRetriever {
            entries: Arc::clone(&entries),
        });
        let keyword_retriever = Arc::new(InMemoryKeywordRetriever::build(Arc::clone(&entries)));

        Ok(Self {
            entries,
            file_count: seen_files.len(),
            embeddings,
            vector_retriever,
            keyword_retriever,
        })
    }

    pub fn file_count(&self) -> usize {
        self.file_count
    }

    pub fn chunk_count(&self) -> usize {
        self.entries.len()
    }

    fn hybrid_service(&self, with_reranker: bool) -> HybridSearchService {
        let service = HybridSearchService::new(
            Arc::clone(&self.embeddings),
            Arc::clone(&self.vector_retriever) as Arc<dyn VectorRetriever>,
            Arc::clone(&self.keyword_retriever) as Arc<dyn KeywordRetriever>,
        );
        if with_reranker {
            service.with_reranker(Arc::new(LocalLexicalReranker::new()))
        } else {
            service
        }
    }
}

struct InMemoryVectorRetriever {
    entries: Arc<Vec<IndexedChunk>>,
}

impl VectorRetriever for InMemoryVectorRetriever {
    fn search_vectors<'a>(
        &'a self,
        params: VectorSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        let entries = Arc::clone(&self.entries);
        Box::pin(async move {
            let mut scored: Vec<(f64, usize)> = Vec::with_capacity(entries.len());
            for (idx, entry) in entries.iter().enumerate() {
                if let Some(ref doc_filter) = params.document_id
                    && entry.chunk.document_id != *doc_filter
                {
                    continue;
                }
                let sim: f64 = params
                    .query_vector
                    .iter()
                    .zip(&entry.embedding)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                if sim >= f64::from(params.min_similarity) {
                    scored.push((sim, idx));
                }
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored.truncate(params.limit);

            Ok(scored
                .into_iter()
                .map(|(score, idx)| {
                    let mut chunk = entries[idx].chunk.clone();
                    chunk.score = score;
                    chunk
                })
                .collect())
        })
    }
}

struct InMemoryKeywordRetriever {
    entries: Arc<Vec<IndexedChunk>>,
    postings: HashMap<String, Vec<(usize, u32)>>,
    doc_lengths: Vec<f64>,
    avg_doc_len: f64,
}

impl InMemoryKeywordRetriever {
    fn build(entries: Arc<Vec<IndexedChunk>>) -> Self {
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut doc_lengths = Vec::with_capacity(entries.len());
        let mut total_terms = 0_usize;

        for (doc_idx, entry) in entries.iter().enumerate() {
            let mut tf: HashMap<String, u32> = HashMap::new();
            let mut len = 0_usize;
            for tok in tokenize_terms(&entry.chunk.content) {
                *tf.entry(tok).or_insert(0) += 1;
                len += 1;
            }
            total_terms += len;
            doc_lengths.push(len as f64);
            for (term, freq) in tf {
                postings.entry(term).or_default().push((doc_idx, freq));
            }
        }

        let avg_doc_len = if entries.is_empty() {
            1.0
        } else {
            (total_terms as f64 / entries.len() as f64).max(1.0)
        };

        Self {
            entries,
            postings,
            doc_lengths,
            avg_doc_len,
        }
    }
}

impl KeywordRetriever for InMemoryKeywordRetriever {
    fn search_keywords<'a>(
        &'a self,
        params: KeywordSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let query_terms = tokenize_terms(&params.query_text);
            if query_terms.is_empty() {
                return Ok(Vec::new());
            }

            let n_docs = self.entries.len() as f64;
            let k1 = 1.2_f64;
            let b = 0.75_f64;
            let mut scores: HashMap<usize, f64> = HashMap::new();

            for term in query_terms {
                let Some(posting_list) = self.postings.get(&term) else {
                    continue;
                };
                let df = posting_list.len() as f64;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();

                for &(doc_idx, tf) in posting_list {
                    if let Some(ref doc_filter) = params.document_id
                        && self.entries[doc_idx].chunk.document_id != *doc_filter
                    {
                        continue;
                    }
                    let dl = self.doc_lengths[doc_idx];
                    let tf_f = f64::from(tf);
                    let denom = tf_f + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    let bm25 = idf * ((tf_f * (k1 + 1.0)) / denom);
                    *scores.entry(doc_idx).or_insert(0.0) += bm25;
                }
            }

            let mut ranked: Vec<(f64, usize)> = scores
                .into_iter()
                .map(|(doc_idx, score)| (score, doc_idx))
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ranked.truncate(params.limit);

            Ok(ranked
                .into_iter()
                .map(|(score, idx)| {
                    let mut chunk = self.entries[idx].chunk.clone();
                    chunk.score = score;
                    chunk
                })
                .collect())
        })
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut terms: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(str::to_string)
        .collect();

    let cjk_chars: Vec<char> = lower.chars().filter(|&c| is_cjk(c)).collect();
    for pair in cjk_chars.windows(2) {
        let mut bigram = String::with_capacity(6);
        bigram.push(pair[0]);
        bigram.push(pair[1]);
        terms.push(bigram);
    }
    terms
}

/// Execute retrieval evaluation across `strategies` against an in-memory [`CorpusIndex`].
pub async fn run_evaluation(
    index: &CorpusIndex,
    dataset: &EvalDataset,
    dataset_path: &Path,
    strategies: &[EvalStrategy],
    top_k: usize,
    rrf_k: usize,
) -> Result<EvalReport> {
    if strategies.is_empty() {
        bail!("at least one evaluation strategy must be specified");
    }
    let effective_rrf_k = if rrf_k == 0 { DEFAULT_RRF_K } else { rrf_k };
    let channel_limit = top_k.saturating_mul(4).max(20);

    let mut strategy_reports = Vec::with_capacity(strategies.len());

    for &strategy in strategies {
        let service = index.hybrid_service(strategy == EvalStrategy::HybridRerank);
        let mut case_records = Vec::with_capacity(dataset.cases.len());
        let mut case_metrics = Vec::with_capacity(dataset.cases.len());

        for case in &dataset.cases {
            let started = Instant::now();
            let req = match strategy {
                EvalStrategy::Vector => {
                    HybridSearchRequest::new(&case.query).with_limits(channel_limit, 0)
                }
                EvalStrategy::Keyword => {
                    HybridSearchRequest::new(&case.query).with_limits(0, channel_limit)
                }
                EvalStrategy::Hybrid | EvalStrategy::HybridRerank => {
                    HybridSearchRequest::new(&case.query).with_limits(channel_limit, channel_limit)
                }
            };

            let res = service
                .search_rrf_with_rerank(
                    req,
                    effective_rrf_k,
                    top_k,
                    strategy == EvalStrategy::HybridRerank,
                )
                .await?;
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

            let retrieved_doc_ids: Vec<String> = res
                .hits
                .iter()
                .map(|hit| hit.chunk.document_id.clone())
                .collect();
            let retrieved_contents: Vec<String> = res
                .hits
                .iter()
                .map(|hit| hit.chunk.content.clone())
                .collect();

            let metrics = evaluate_case(
                &retrieved_doc_ids,
                &retrieved_contents,
                &case.expected_doc_ids,
                &case.expected_keywords,
                top_k,
                latency_ms,
            );
            case_metrics.push(metrics.clone());
            case_records.push(CaseEvalRecord {
                id: case.id.clone(),
                query: case.query.clone(),
                expected_doc_ids: case.expected_doc_ids.clone(),
                retrieved_doc_ids,
                metrics,
            });
        }

        strategy_reports.push(StrategyEvalReport {
            strategy: strategy.as_str().to_string(),
            metrics: aggregate_metrics(&case_metrics, top_k),
            mean_faithfulness: None,
            mean_answer_relevance: None,
            case_results: case_records,
        });
    }

    Ok(EvalReport {
        dataset_path: normalize_doc_id(&dataset_path.to_string_lossy()),
        corpus_files: index.file_count(),
        corpus_chunks: index.chunk_count(),
        top_k,
        strategies: strategy_reports,
    })
}
