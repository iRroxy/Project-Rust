use crate::embedding::{EmbeddingError, EmbeddingProvider};
use crate::provider::BoxFuture;
use crate::reranker::Reranker;
use crate::rrf::{FusedChunk, rrf_merge};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use tracing::{Instrument, debug, warn};

/// Default number of candidates recalled per channel before RRF reranking.
pub const DEFAULT_CHANNEL_LIMIT: usize = 20;

/// Errors returned by [`HybridSearchService`] and retriever implementations.
#[derive(Debug, Error)]
pub enum HybridSearchError {
    #[error("invalid hybrid search query: {0}")]
    InvalidQuery(String),

    #[error("embedding error during vector recall: {0}")]
    Embedding(#[from] EmbeddingError),

    #[error("vector search channel failed: {0}")]
    VectorChannel(String),

    #[error("keyword search channel failed: {0}")]
    KeywordChannel(String),

    #[error("both hybrid search channels failed (vector: {vector}; keyword: {keyword})")]
    BothChannelsFailed { vector: String, keyword: String },
}

/// Unified candidate chunk returned by either the vector or keyword retrieval channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievedChunk {
    /// Stable unique chunk identifier (e.g. UUID string from `document_chunks.id`).
    pub id: String,
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: serde_json::Value,
    pub content_hash: String,
    pub token_count: i32,
    /// Raw channel-specific relevance score (cosine similarity for vector, `ts_rank_cd` for keyword).
    pub score: f64,
}

/// Parameters forwarded to a [`VectorRetriever`] backend.
#[derive(Debug, Clone)]
pub struct VectorSearchParams {
    pub query_vector: Vec<f32>,
    pub limit: usize,
    pub min_similarity: f32,
    pub document_id: Option<String>,
    pub embedding_identity: Option<String>,
}

/// Parameters forwarded to a [`KeywordRetriever`] backend.
#[derive(Debug, Clone)]
pub struct KeywordSearchParams {
    pub query_text: String,
    pub limit: usize,
    pub document_id: Option<String>,
}

/// Object-safe dense vector retrieval backend (e.g. PostgreSQL `pgvector` HNSW).
pub trait VectorRetriever: Send + Sync {
    fn search_vectors<'a>(
        &'a self,
        params: VectorSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>>;
}

/// Object-safe full-text / BM25 keyword retrieval backend (e.g. PostgreSQL `tsvector` + GIN).
pub trait KeywordRetriever: Send + Sync {
    fn search_keywords<'a>(
        &'a self,
        params: KeywordSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>>;
}

/// Request options for dual-channel concurrent recall via [`HybridSearchService`].
#[derive(Debug, Clone)]
pub struct HybridSearchRequest {
    pub query: String,
    pub vector_limit: usize,
    pub keyword_limit: usize,
    pub min_similarity: f32,
    pub document_id: Option<String>,
}

impl HybridSearchRequest {
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            vector_limit: DEFAULT_CHANNEL_LIMIT,
            keyword_limit: DEFAULT_CHANNEL_LIMIT,
            min_similarity: 0.0,
            document_id: None,
        }
    }

    pub fn with_limits(mut self, vector_limit: usize, keyword_limit: usize) -> Self {
        self.vector_limit = vector_limit;
        self.keyword_limit = keyword_limit;
        self
    }

    pub fn with_min_similarity(mut self, min_similarity: f32) -> Self {
        self.min_similarity = min_similarity;
        self
    }

    pub fn with_document_id(mut self, document_id: impl Into<String>) -> Self {
        self.document_id = Some(document_id.into());
        self
    }
}

/// Dual-channel recall output containing both ranked candidate lists and per-channel telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridRecallResult {
    pub query: String,
    pub vector_hits: Vec<RetrievedChunk>,
    pub keyword_hits: Vec<RetrievedChunk>,
    /// Non-empty if the vector channel degraded under `allow_partial_results = true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_error: Option<String>,
    /// Non-empty if the keyword channel degraded under `allow_partial_results = true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_error: Option<String>,
    /// Wall-clock milliseconds spent on embedding + dense vector search.
    pub vector_channel_ms: f64,
    /// Wall-clock milliseconds spent on full-text keyword search.
    pub keyword_channel_ms: f64,
    /// Total end-to-end wall-clock milliseconds (`≈ max(vector_channel_ms, keyword_channel_ms)`).
    pub total_time_ms: f64,
}

/// End-to-end hybrid search output after dual-channel recall and Reciprocal Rank Fusion (RRF).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSearchResult {
    pub query: String,
    pub rrf_k: usize,
    pub vector_candidate_count: usize,
    pub keyword_candidate_count: usize,
    pub hits: Vec<FusedChunk>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_error: Option<String>,
    pub vector_channel_ms: f64,
    pub keyword_channel_ms: f64,
    pub rrf_time_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_time_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_error: Option<String>,
    pub total_time_ms: f64,
}

/// Dual-channel concurrent RAG retrieval service powered by `tokio::join!`.
///
/// Launches dense vector recall (`embed_one` + vector index query) and full-text keyword
/// recall simultaneously so end-to-end latency is bounded by the slowest single channel
/// rather than the sequential sum of both channels.
#[derive(Clone)]
pub struct HybridSearchService {
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_retriever: Arc<dyn VectorRetriever>,
    keyword_retriever: Arc<dyn KeywordRetriever>,
    reranker: Option<Arc<dyn Reranker>>,
    allow_partial_results: bool,
}

impl std::fmt::Debug for HybridSearchService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridSearchService")
            .field("embedding_provider", &self.embeddings.provider_name())
            .field("embedding_model", &self.embeddings.model_name())
            .field("reranker", &self.reranker.as_ref().map(|r| r.model_name()))
            .field("allow_partial_results", &self.allow_partial_results)
            .finish()
    }
}

impl HybridSearchService {
    /// Create a dual-channel hybrid search service.
    ///
    /// By default `allow_partial_results` is `true`, meaning if one channel fails transiently
    /// (for instance, upstream embedding API rate-limiting) the other channel's hits are still
    /// returned alongside the degraded channel error note.
    pub fn new(
        embeddings: Arc<dyn EmbeddingProvider>,
        vector_retriever: Arc<dyn VectorRetriever>,
        keyword_retriever: Arc<dyn KeywordRetriever>,
    ) -> Self {
        Self {
            embeddings,
            vector_retriever,
            keyword_retriever,
            reranker: None,
            allow_partial_results: true,
        }
    }

    /// Attach an optional second-stage [`Reranker`] to refine RRF-merged candidates.
    pub fn with_reranker(mut self, reranker: Arc<dyn Reranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    /// Control whether a single channel failure degrades gracefully (`true`) or fails fast (`false`).
    pub fn with_partial_results(mut self, allow_partial_results: bool) -> Self {
        self.allow_partial_results = allow_partial_results;
        self
    }

    /// Execute dense vector recall and keyword recall concurrently using `tokio::join!`.
    pub async fn recall(
        &self,
        request: HybridSearchRequest,
    ) -> Result<HybridRecallResult, HybridSearchError> {
        let query = request.query.trim().to_string();
        if query.is_empty() {
            return Err(HybridSearchError::InvalidQuery(
                "query cannot be empty".to_string(),
            ));
        }
        if !request.min_similarity.is_finite() || !(-1.0..=1.0).contains(&request.min_similarity) {
            return Err(HybridSearchError::InvalidQuery(format!(
                "min_similarity must be finite and within [-1.0, 1.0], got {}",
                request.min_similarity
            )));
        }
        if request.vector_limit == 0 && request.keyword_limit == 0 {
            return Err(HybridSearchError::InvalidQuery(
                "at least one of vector_limit or keyword_limit must be greater than 0".to_string(),
            ));
        }

        let document_id = request
            .document_id
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty());

        let total_started = Instant::now();

        let vector_future = {
            let embeddings = Arc::clone(&self.embeddings);
            let retriever = Arc::clone(&self.vector_retriever);
            let query_for_vec = query.clone();
            let doc_for_vec = document_id.clone();
            let limit = request.vector_limit;
            let min_similarity = request.min_similarity;
            let span = tracing::info_span!(
                "rag.vector_channel",
                rag.vector_limit = limit,
                rag.has_document_filter = doc_for_vec.is_some(),
            );

            async move {
                let started = Instant::now();
                if limit == 0 {
                    return (Ok(Vec::new()), 0.0);
                }
                let result = async {
                    let query_vector = embeddings.embed_one(&query_for_vec).await?;
                    retriever
                        .search_vectors(VectorSearchParams {
                            query_vector,
                            limit,
                            min_similarity,
                            document_id: doc_for_vec,
                            embedding_identity: Some(embeddings.embedding_identity()),
                        })
                        .await
                }
                .await;
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                (result, elapsed_ms)
            }
            .instrument(span)
        };

        let keyword_future = {
            let retriever = Arc::clone(&self.keyword_retriever);
            let query_for_kw = query.clone();
            let doc_for_kw = document_id;
            let limit = request.keyword_limit;
            let span = tracing::info_span!(
                "rag.keyword_channel",
                rag.keyword_limit = limit,
                rag.has_document_filter = doc_for_kw.is_some(),
            );

            async move {
                let started = Instant::now();
                if limit == 0 {
                    return (Ok(Vec::new()), 0.0);
                }
                let result = retriever
                    .search_keywords(KeywordSearchParams {
                        query_text: query_for_kw,
                        limit,
                        document_id: doc_for_kw,
                    })
                    .await;
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                (result, elapsed_ms)
            }
            .instrument(span)
        };

        // True concurrent execution: keyword recall runs immediately alongside embedding + vector search.
        let ((vector_res, vector_channel_ms), (keyword_res, keyword_channel_ms)) =
            tokio::join!(vector_future, keyword_future);

        let total_time_ms = total_started.elapsed().as_secs_f64() * 1000.0;

        let (vector_hits, vector_error, keyword_hits, keyword_error) =
            match (vector_res, keyword_res) {
                (Ok(v), Ok(k)) => (v, None, k, None),
                (Err(v_err), Err(k_err)) => {
                    return Err(HybridSearchError::BothChannelsFailed {
                        vector: v_err.to_string(),
                        keyword: k_err.to_string(),
                    });
                }
                (Err(v_err), Ok(k)) => {
                    if !self.allow_partial_results {
                        return Err(v_err);
                    }
                    warn!(error = %v_err, "Vector channel failed; returning keyword-only recall");
                    (Vec::new(), Some(v_err.to_string()), k, None)
                }
                (Ok(v), Err(k_err)) => {
                    if !self.allow_partial_results {
                        return Err(k_err);
                    }
                    warn!(error = %k_err, "Keyword channel failed; returning vector-only recall");
                    (v, None, Vec::new(), Some(k_err.to_string()))
                }
            };

        debug!(
            vector_hits = vector_hits.len(),
            keyword_hits = keyword_hits.len(),
            vector_channel_ms,
            keyword_channel_ms,
            total_time_ms,
            "Completed concurrent dual-channel hybrid recall"
        );

        Ok(HybridRecallResult {
            query,
            vector_hits,
            keyword_hits,
            vector_error,
            keyword_error,
            vector_channel_ms,
            keyword_channel_ms,
            total_time_ms,
        })
    }

    /// Execute concurrent dual-channel recall and fuse both candidate lists via RRF.
    pub async fn search_rrf(
        &self,
        request: HybridSearchRequest,
        rrf_k: usize,
        top_n: usize,
    ) -> Result<HybridSearchResult, HybridSearchError> {
        self.search_rrf_with_rerank(request, rrf_k, top_n, false)
            .await
    }

    /// Execute concurrent dual-channel recall, fuse via RRF, and optionally run second-stage reranking.
    pub async fn search_rrf_with_rerank(
        &self,
        request: HybridSearchRequest,
        rrf_k: usize,
        top_n: usize,
        rerank: bool,
    ) -> Result<HybridSearchResult, HybridSearchError> {
        let rerank_enabled = rerank && self.reranker.is_some();
        let span = tracing::info_span!(
            "rag.hybrid_search",
            rag.top_k = top_n,
            rag.rrf_k = rrf_k,
            rag.rerank = rerank_enabled,
            rag.vector_limit = request.vector_limit,
            rag.keyword_limit = request.keyword_limit,
        );
        async move {
            let recall = self.recall(request).await?;
            let rrf_started = Instant::now();
            let reranker = rerank.then_some(self.reranker.as_ref()).flatten();
            let coarse_limit = if reranker.is_some() {
                top_n.saturating_mul(2).clamp(top_n, 32)
            } else {
                top_n
            };
            let rrf_span = tracing::info_span!(
                "rag.rrf_fusion",
                rag.rrf_k = rrf_k,
                rag.coarse_limit = coarse_limit,
                rag.vector_candidates = recall.vector_hits.len(),
                rag.keyword_candidates = recall.keyword_hits.len(),
            );
            let mut hits = rrf_span.in_scope(|| {
                rrf_merge(
                    &recall.vector_hits,
                    &recall.keyword_hits,
                    rrf_k,
                    coarse_limit,
                )
            });
            let rrf_time_ms = rrf_started.elapsed().as_secs_f64() * 1000.0;

            let mut rerank_time_ms = None;
            let mut rerank_error = None;
            if let Some(reranker) = reranker
                && hits.len() > 1
                && top_n > 0
            {
                let rerank_started = Instant::now();
                let docs: Vec<String> = hits.iter().map(|h| h.chunk.content.clone()).collect();
                match reranker.rerank(&recall.query, &docs, top_n).await {
                    Ok(ranked) => {
                        rerank_time_ms = Some(rerank_started.elapsed().as_secs_f64() * 1000.0);
                        if ranked.is_empty() {
                            hits.truncate(top_n);
                        } else {
                            let mut slots: Vec<Option<FusedChunk>> =
                                hits.into_iter().map(Some).collect();
                            let mut reordered = Vec::with_capacity(ranked.len().min(top_n));
                            for item in ranked.into_iter().take(top_n) {
                                if let Some(mut chunk) =
                                    slots.get_mut(item.index).and_then(Option::take)
                                {
                                    chunk.rerank_score = Some(item.score);
                                    reordered.push(chunk);
                                }
                            }
                            hits = reordered;
                        }
                    }
                    Err(err) => {
                        rerank_time_ms = Some(rerank_started.elapsed().as_secs_f64() * 1000.0);
                        warn!(error = %err, "Reranker failed; degrading gracefully to RRF ranking");
                        rerank_error = Some(err.to_string());
                        hits.truncate(top_n);
                    }
                }
            } else {
                hits.truncate(top_n);
            }

            let total_time_ms =
                recall.total_time_ms + rrf_time_ms + rerank_time_ms.unwrap_or_default();

            Ok(HybridSearchResult {
                query: recall.query,
                rrf_k,
                vector_candidate_count: recall.vector_hits.len(),
                keyword_candidate_count: recall.keyword_hits.len(),
                hits,
                vector_error: recall.vector_error,
                keyword_error: recall.keyword_error,
                vector_channel_ms: recall.vector_channel_ms,
                keyword_channel_ms: recall.keyword_channel_ms,
                rrf_time_ms,
                rerank_time_ms,
                rerank_error,
                total_time_ms,
            })
        }
        .instrument(span)
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::MockEmbeddingProvider;
    use serde_json::json;
    use std::time::Duration;

    fn make_chunk(id: &str, doc: &str, content: &str, score: f64) -> RetrievedChunk {
        RetrievedChunk {
            id: id.to_string(),
            document_id: doc.to_string(),
            chunk_index: 0,
            content: content.to_string(),
            metadata: json!({ "file_path": doc }),
            content_hash: format!("hash-{id}"),
            token_count: 20,
            score,
        }
    }

    struct DelayedVectorRetriever {
        delay: Duration,
        fail: bool,
    }

    impl VectorRetriever for DelayedVectorRetriever {
        fn search_vectors<'a>(
            &'a self,
            params: VectorSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            Box::pin(async move {
                tokio::time::sleep(self.delay).await;
                if self.fail {
                    return Err(HybridSearchError::VectorChannel(
                        "simulated pgvector timeout".to_string(),
                    ));
                }
                assert!(!params.query_vector.is_empty());
                Ok(vec![
                    make_chunk("v-1", "docs/vector.md", "semantic cosine match", 0.92),
                    make_chunk("shared-1", "docs/hybrid.md", "dual hit chunk", 0.85),
                ])
            })
        }
    }

    struct DelayedKeywordRetriever {
        delay: Duration,
        fail: bool,
    }

    impl KeywordRetriever for DelayedKeywordRetriever {
        fn search_keywords<'a>(
            &'a self,
            params: KeywordSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            Box::pin(async move {
                tokio::time::sleep(self.delay).await;
                if self.fail {
                    return Err(HybridSearchError::KeywordChannel(
                        "simulated GIN query failure".to_string(),
                    ));
                }
                assert!(!params.query_text.is_empty());
                Ok(vec![
                    make_chunk("k-1", "docs/errors.md", "SQLSTATE 21000 exact code", 0.77),
                    make_chunk("shared-1", "docs/hybrid.md", "dual hit chunk", 0.61),
                ])
            })
        }
    }

    #[tokio::test]
    async fn tokio_join_runs_vector_and_keyword_channels_concurrently() {
        let service = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(80),
                fail: false,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(80),
                fail: false,
            }),
        );

        let started = Instant::now();
        let res = service
            .recall(HybridSearchRequest::new("SQLSTATE 21000 pgvector"))
            .await
            .unwrap();
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(res.vector_hits.len(), 2);
        assert_eq!(res.keyword_hits.len(), 2);
        assert!(res.vector_error.is_none());
        assert!(res.keyword_error.is_none());
        assert!(res.vector_channel_ms >= 70.0);
        assert!(res.keyword_channel_ms >= 70.0);
        // Sequential sum would be >= 160ms; concurrent tokio::join! stays near max(80ms, 80ms).
        assert!(
            wall_ms < 145.0,
            "expected concurrent tokio::join! execution (<145ms), got {wall_ms:.1}ms"
        );
    }

    #[tokio::test]
    async fn partial_degradation_and_strict_failure_modes_behave_correctly() {
        // 1. Degraded mode: vector fails, keyword still returns hits.
        let degraded = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(5),
                fail: true,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(5),
                fail: false,
            }),
        );
        let res = degraded
            .recall(HybridSearchRequest::new("exact error code"))
            .await
            .unwrap();
        assert!(res.vector_hits.is_empty());
        assert!(res.vector_error.is_some());
        assert_eq!(res.keyword_hits.len(), 2);
        assert!(res.keyword_error.is_none());

        // 2. Strict mode: single channel failure propagates immediately.
        let strict = degraded.with_partial_results(false);
        let err = strict
            .recall(HybridSearchRequest::new("exact error code"))
            .await
            .expect_err("strict mode should propagate vector failure");
        assert!(matches!(err, HybridSearchError::VectorChannel(_)));

        // 3. Both channels fail -> BothChannelsFailed error even when partial results enabled.
        let both_fail = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(5),
                fail: true,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(5),
                fail: true,
            }),
        );
        let err = both_fail
            .recall(HybridSearchRequest::new("both down"))
            .await
            .expect_err("both channels failing must return error");
        assert!(matches!(err, HybridSearchError::BothChannelsFailed { .. }));
    }

    #[tokio::test]
    async fn validates_query_similarity_and_limits_before_calling_channels() {
        let service = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(1),
                fail: true,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(1),
                fail: true,
            }),
        );

        assert!(matches!(
            service.recall(HybridSearchRequest::new("   ")).await,
            Err(HybridSearchError::InvalidQuery(_))
        ));
        assert!(matches!(
            service
                .recall(HybridSearchRequest::new("rust").with_min_similarity(1.5))
                .await,
            Err(HybridSearchError::InvalidQuery(_))
        ));
        assert!(matches!(
            service
                .recall(HybridSearchRequest::new("rust").with_limits(0, 0))
                .await,
            Err(HybridSearchError::InvalidQuery(_))
        ));
    }

    #[tokio::test]
    async fn search_rrf_ranks_dual_hit_chunk_first() {
        let service = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(5),
                fail: false,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(5),
                fail: false,
            }),
        );

        let res = service
            .search_rrf(
                HybridSearchRequest::new("hybrid rag"),
                crate::rrf::DEFAULT_RRF_K,
                3,
            )
            .await
            .unwrap();

        assert_eq!(res.vector_candidate_count, 2);
        assert_eq!(res.keyword_candidate_count, 2);
        assert_eq!(res.hits.len(), 3);
        // "shared-1" appears at rank 2 in both channels -> highest RRF score.
        assert_eq!(res.hits[0].chunk.id, "shared-1");
        assert_eq!(res.hits[0].vector_rank, Some(2));
        assert_eq!(res.hits[0].keyword_rank, Some(2));
    }

    #[tokio::test]
    async fn search_rrf_with_rerank_reorders_candidates_and_records_score() {
        use crate::reranker::{RerankHit, Reranker, RerankerError};

        struct ReverseReranker;
        impl Reranker for ReverseReranker {
            fn provider_name(&self) -> &str {
                "stub"
            }
            fn model_name(&self) -> &str {
                "stub-reranker"
            }
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                documents: &'a [String],
                top_n: usize,
            ) -> BoxFuture<'a, Result<Vec<RerankHit>, RerankerError>> {
                Box::pin(async move {
                    let mut hits: Vec<RerankHit> = (0..documents.len())
                        .rev()
                        .enumerate()
                        .map(|(rank, index)| RerankHit {
                            index,
                            score: 0.95 - (rank as f64) * 0.1,
                        })
                        .collect();
                    hits.truncate(top_n);
                    Ok(hits)
                })
            }
        }

        let service = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(1),
                fail: false,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(1),
                fail: false,
            }),
        )
        .with_reranker(Arc::new(ReverseReranker));

        let res = service
            .search_rrf_with_rerank(
                HybridSearchRequest::new("hybrid rag"),
                crate::rrf::DEFAULT_RRF_K,
                2,
                true,
            )
            .await
            .unwrap();

        assert_eq!(res.hits.len(), 2);
        assert!(res.rerank_time_ms.is_some());
        assert!(res.rerank_error.is_none());
        // Coarse pool has 3 chunks (shared-1, k-1, v-1); ReverseReranker promotes the 3rd to #1.
        assert_ne!(res.hits[0].chunk.id, "shared-1");
        assert_eq!(res.hits[0].rerank_score, Some(0.95));
    }

    #[tokio::test]
    async fn search_rrf_with_rerank_falls_back_to_rrf_order_on_reranker_error() {
        use crate::reranker::{RerankHit, Reranker, RerankerError};

        struct FailingReranker;
        impl Reranker for FailingReranker {
            fn provider_name(&self) -> &str {
                "stub"
            }
            fn model_name(&self) -> &str {
                "failing-reranker"
            }
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                _documents: &'a [String],
                _top_n: usize,
            ) -> BoxFuture<'a, Result<Vec<RerankHit>, RerankerError>> {
                Box::pin(async { Err(RerankerError::Network("upstream unreachable".to_string())) })
            }
        }

        let service = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(16)),
            Arc::new(DelayedVectorRetriever {
                delay: Duration::from_millis(1),
                fail: false,
            }),
            Arc::new(DelayedKeywordRetriever {
                delay: Duration::from_millis(1),
                fail: false,
            }),
        )
        .with_reranker(Arc::new(FailingReranker));

        let res = service
            .search_rrf_with_rerank(
                HybridSearchRequest::new("hybrid rag"),
                crate::rrf::DEFAULT_RRF_K,
                2,
                true,
            )
            .await
            .unwrap();

        assert_eq!(res.hits.len(), 2);
        assert_eq!(res.hits[0].chunk.id, "shared-1");
        assert!(res.hits[0].rerank_score.is_none());
        assert!(res.rerank_time_ms.is_some());
        assert!(
            res.rerank_error
                .as_deref()
                .is_some_and(|msg| msg.contains("upstream unreachable"))
        );
    }
}
