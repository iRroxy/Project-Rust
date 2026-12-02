use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
    state::AppState,
};
use ai_core::{DEFAULT_RRF_K, HybridSearchRequest, HybridSearchResult};
use ai_db::{ChunkRepository, EMBEDDING_DIMENSIONS, MAX_SEARCH_LIMIT, SimilarChunk};
use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};
use std::time::Instant;

const DEFAULT_TOP_K: usize = 5;
const DEFAULT_MIN_SIMILARITY: f32 = 0.0;
const MAX_QUERY_BYTES: usize = 8 * 1024;

fn default_top_k() -> usize {
    DEFAULT_TOP_K
}

fn default_min_similarity() -> f32 {
    DEFAULT_MIN_SIMILARITY
}

#[derive(Debug, Deserialize)]
pub struct VectorSearchRequest {
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f32,
    #[serde(default)]
    pub document_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VectorSearchResponse {
    pub query: String,
    pub provider: String,
    pub model: String,
    pub dimensions: usize,
    pub top_k: usize,
    pub min_similarity: f32,
    pub total_hits: usize,
    pub embed_time_ms: f64,
    pub search_time_ms: f64,
    pub total_time_ms: f64,
    pub hits: Vec<SimilarChunk>,
}

/// POST /api/search/vector
///
/// Embeds a natural-language query using the configured [`ai_core::EmbeddingProvider`]
/// and performs Top-K cosine similarity retrieval against PostgreSQL `pgvector` HNSW index.
pub async fn vector_search(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<VectorSearchRequest>,
) -> AppResult<Json<VectorSearchResponse>> {
    let query = payload.query.trim();
    if query.is_empty() {
        return Err(AppError::BadRequest("query cannot be empty".to_string()));
    }
    if query.len() > MAX_QUERY_BYTES {
        return Err(AppError::BadRequest(format!(
            "query exceeds maximum length of {MAX_QUERY_BYTES} bytes"
        )));
    }
    if payload.top_k == 0 || payload.top_k > MAX_SEARCH_LIMIT {
        return Err(AppError::BadRequest(format!(
            "top_k must be between 1 and {MAX_SEARCH_LIMIT}"
        )));
    }
    if !payload.min_similarity.is_finite() || !(-1.0..=1.0).contains(&payload.min_similarity) {
        return Err(AppError::BadRequest(
            "min_similarity must be finite and within [-1.0, 1.0]".to_string(),
        ));
    }

    let provider_dims = state.embeddings.dimensions();
    if provider_dims != EMBEDDING_DIMENSIONS {
        return Err(AppError::BadRequest(format!(
            "configured embedding provider '{}' outputs {provider_dims} dimensions, \
             but document_chunks pgvector index requires {EMBEDDING_DIMENSIONS}",
            state.embeddings.model_name()
        )));
    }

    let total_started = Instant::now();

    let embed_started = Instant::now();
    let query_vector = state.embeddings.embed_one(query).await?;
    let embed_time_ms = embed_started.elapsed().as_secs_f64() * 1000.0;

    let search_started = Instant::now();
    let embedding_identity = state.embeddings.embedding_identity();
    let hits = ChunkRepository::search_similar_chunks_filtered(
        &state.db,
        ctx.tenant_id,
        &query_vector,
        payload.top_k,
        payload.min_similarity,
        payload.document_id.as_deref(),
        Some(embedding_identity.as_str()),
    )
    .await?;
    let search_time_ms = search_started.elapsed().as_secs_f64() * 1000.0;
    let total_time_ms = total_started.elapsed().as_secs_f64() * 1000.0;

    tracing::debug!(
        provider = state.embeddings.provider_name(),
        model = state.embeddings.model_name(),
        top_k = payload.top_k,
        hits = hits.len(),
        embed_time_ms,
        search_time_ms,
        "Completed vector semantic search"
    );

    Ok(Json(VectorSearchResponse {
        query: query.to_string(),
        provider: state.embeddings.provider_name().to_string(),
        model: state.embeddings.model_name().to_string(),
        dimensions: provider_dims,
        top_k: payload.top_k,
        min_similarity: payload.min_similarity,
        total_hits: hits.len(),
        embed_time_ms,
        search_time_ms,
        total_time_ms,
        hits,
    }))
}

fn default_rrf_k() -> usize {
    DEFAULT_RRF_K
}

#[derive(Debug, Deserialize)]
pub struct HybridSearchApiRequest {
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub vector_limit: Option<usize>,
    #[serde(default)]
    pub keyword_limit: Option<usize>,
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f32,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: usize,
    #[serde(default)]
    pub document_id: Option<String>,
    #[serde(default)]
    pub rerank: bool,
}

/// POST /api/search/hybrid
///
/// Runs concurrent dual-channel recall (pgvector semantic + tsvector/GIN keyword)
/// and fuses candidates using Reciprocal Rank Fusion (RRF).
pub async fn hybrid_search(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<HybridSearchApiRequest>,
) -> AppResult<Json<HybridSearchResult>> {
    let query = payload.query.trim();
    if query.is_empty() {
        return Err(AppError::BadRequest("query cannot be empty".to_string()));
    }
    if query.len() > MAX_QUERY_BYTES {
        return Err(AppError::BadRequest(format!(
            "query exceeds maximum length of {MAX_QUERY_BYTES} bytes"
        )));
    }
    if payload.top_k == 0 || payload.top_k > MAX_SEARCH_LIMIT {
        return Err(AppError::BadRequest(format!(
            "top_k must be between 1 and {MAX_SEARCH_LIMIT}"
        )));
    }
    if payload.rrf_k == 0 {
        return Err(AppError::BadRequest(
            "rrf_k must be greater than 0".to_string(),
        ));
    }
    if !payload.min_similarity.is_finite() || !(-1.0..=1.0).contains(&payload.min_similarity) {
        return Err(AppError::BadRequest(
            "min_similarity must be finite and within [-1.0, 1.0]".to_string(),
        ));
    }

    let default_channel = payload
        .top_k
        .saturating_mul(2)
        .clamp(ai_core::DEFAULT_CHANNEL_LIMIT, MAX_SEARCH_LIMIT);
    let vector_limit = payload.vector_limit.unwrap_or(default_channel);
    let keyword_limit = payload.keyword_limit.unwrap_or(default_channel);
    if vector_limit == 0 || vector_limit > MAX_SEARCH_LIMIT {
        return Err(AppError::BadRequest(format!(
            "vector_limit must be between 1 and {MAX_SEARCH_LIMIT}"
        )));
    }
    if keyword_limit == 0 || keyword_limit > MAX_SEARCH_LIMIT {
        return Err(AppError::BadRequest(format!(
            "keyword_limit must be between 1 and {MAX_SEARCH_LIMIT}"
        )));
    }

    let mut req = HybridSearchRequest::new(query)
        .with_limits(vector_limit, keyword_limit)
        .with_min_similarity(payload.min_similarity);
    if let Some(doc_id) = payload
        .document_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        req = req.with_document_id(doc_id);
    }

    let result = state
        .hybrid_search_for_tenant(ctx.tenant_id)
        .search_rrf_with_rerank(req, payload.rrf_k, payload.top_k, payload.rerank)
        .await?;
    state.telemetry.observe_rag(&result);

    Ok(Json(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{AppConfig, EmbeddingConfig};
    use ai_core::{EmbeddingProvider, MockEmbeddingProvider, OpenAiEmbeddingProvider};
    use ai_db::NewDocumentChunk;
    use axum::{
        Router,
        body::Body,
        http::{Method, Request, StatusCode, header},
        routing::post,
    };
    use http_body_util::BodyExt;
    use serde_json::json;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::Arc;
    use tower::ServiceExt;

    fn test_config() -> AppConfig {
        AppConfig {
            app_env: "test".to_string(),
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: String::new(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            jwt_secret: None,
            jwt_ttl_secs: 3600,
            auth_required: false,
            embedding: EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
            config_errors: Vec::new(),
        }
    }

    fn search_router(state: AppState) -> Router {
        Router::new()
            .route("/api/search/vector", post(vector_search))
            .route("/api/search/hybrid", post(hybrid_search))
            .with_state(state)
    }

    #[tokio::test]
    async fn vector_search_validates_request_fields_and_provider_dimensions() {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let app = search_router(AppState::new(test_config(), db.clone()));

        for invalid_payload in [
            r#"{"query": "   ", "top_k": 5}"#,
            r#"{"query": "rust rag", "top_k": 0}"#,
            r#"{"query": "rust rag", "top_k": 101}"#,
            r#"{"query": "rust rag", "min_similarity": 1.5}"#,
            r#"{"query": "rust rag", "min_similarity": -1.5}"#,
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/api/search/vector")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(invalid_payload))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "expected 400 for {invalid_payload}"
            );
        }

        // Dimension mismatch (768 vs 1536) fails cleanly with 400 before touching Postgres.
        let wrong_dim_state = AppState::new(test_config(), db.clone())
            .with_embedding_provider(Arc::new(MockEmbeddingProvider::new(768)));
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/vector")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"query": "pgvector HNSW", "top_k": 5}"#))
            .unwrap();
        let resp = search_router(wrong_dim_state).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            json["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("768")
        );

        // Missing API key maps cleanly to 503 ServiceUnavailable.
        let missing_key_state = AppState::new(test_config(), db).with_embedding_provider(Arc::new(
            OpenAiEmbeddingProvider::new(
                "http://127.0.0.1:9",
                "",
                "text-embedding-3-small",
                EMBEDDING_DIMENSIONS,
            ),
        ));
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/vector")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"query": "pgvector HNSW", "top_k": 5}"#))
            .unwrap();
        let resp = search_router(missing_key_state).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn vector_search_endpoint_returns_ranked_similar_chunks(pool: ai_db::PgPool) {
        let provider = Arc::new(MockEmbeddingProvider::new(EMBEDDING_DIMENSIONS));
        let state =
            AppState::new(test_config(), pool.clone()).with_embedding_provider(provider.clone());

        let docs = [
            (
                "docs/pgvector.md",
                0,
                "h-pgvector",
                "PostgreSQL pgvector HNSW cosine similarity index accelerates vector search",
            ),
            (
                "docs/cooking.md",
                0,
                "h-cooking",
                "Homemade sourdough bread baking temperature and hydration recipe",
            ),
        ];

        let mut chunks = Vec::new();
        for (doc_id, idx, hash, text) in docs {
            let embedding = provider.embed_one(text).await.unwrap();
            chunks.push(NewDocumentChunk {
                document_id: doc_id.to_string(),
                chunk_index: idx,
                content: text.to_string(),
                metadata: json!({ "path": doc_id }),
                content_hash: hash.to_string(),
                token_count: 16,
                embedding,
            });
        }
        let identity = provider.embedding_identity();
        ChunkRepository::batch_insert_chunks_with_identity(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            &chunks,
            Some(&identity),
        )
        .await
        .unwrap();

        let mismatched_text = "pgvector HNSW cosine vector search from stale embedding model";
        let mismatched_chunk = NewDocumentChunk {
            document_id: "docs/stale_model.md".to_string(),
            chunk_index: 0,
            content: mismatched_text.to_string(),
            metadata: json!({ "path": "docs/stale_model.md" }),
            content_hash: "h-stale-model".to_string(),
            token_count: 16,
            embedding: provider.embed_one(mismatched_text).await.unwrap(),
        };
        ChunkRepository::batch_insert_chunks_with_identity(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            &[mismatched_chunk],
            Some("other-model-identity"),
        )
        .await
        .unwrap();

        let app = search_router(state);
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/vector")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"query": "pgvector HNSW cosine vector search", "top_k": 5, "min_similarity": 0.1}"#,
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let parsed: VectorSearchResponse = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed.provider, "mock");
        assert_eq!(parsed.dimensions, EMBEDDING_DIMENSIONS);
        assert!(parsed.total_hits >= 1);
        assert_eq!(parsed.hits[0].document_id, "docs/pgvector.md");
        assert!(parsed.hits[0].similarity > 0.5);
        assert!(
            parsed
                .hits
                .iter()
                .all(|hit| hit.document_id != "docs/stale_model.md")
        );
    }

    #[tokio::test]
    async fn hybrid_search_validates_inputs_and_returns_rrf_fused_hits() {
        use ai_core::{
            HybridSearchError, HybridSearchService, KeywordRetriever, KeywordSearchParams,
            RetrievedChunk, VectorRetriever, VectorSearchParams, provider::BoxFuture,
        };

        struct StubVector(Vec<RetrievedChunk>);
        impl VectorRetriever for StubVector {
            fn search_vectors<'a>(
                &'a self,
                _params: VectorSearchParams,
            ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
                let hits = self.0.clone();
                Box::pin(async move { Ok(hits) })
            }
        }
        struct StubKeyword(Vec<RetrievedChunk>);
        impl KeywordRetriever for StubKeyword {
            fn search_keywords<'a>(
                &'a self,
                _params: KeywordSearchParams,
            ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
                let hits = self.0.clone();
                Box::pin(async move { Ok(hits) })
            }
        }

        let both = RetrievedChunk {
            id: "c-both".to_string(),
            document_id: "docs/rag.md".to_string(),
            chunk_index: 0,
            content: "RRF merges pgvector and tsvector hits.".to_string(),
            metadata: json!({}),
            content_hash: "h-both".to_string(),
            token_count: 10,
            score: 0.9,
        };
        let vec_only = RetrievedChunk {
            id: "c-vec".to_string(),
            document_id: "docs/vec.md".to_string(),
            chunk_index: 0,
            content: "Dense embedding vector index.".to_string(),
            metadata: json!({}),
            content_hash: "h-vec".to_string(),
            token_count: 8,
            score: 0.95,
        };

        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let hybrid = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(EMBEDDING_DIMENSIONS)),
            Arc::new(StubVector(vec![vec_only, both.clone()])),
            Arc::new(StubKeyword(vec![both])),
        )
        .with_reranker(Arc::new(ai_core::LocalLexicalReranker::new()));
        let app = search_router(AppState::new(test_config(), db).with_hybrid_search(hybrid));

        let bad_req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/hybrid")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"query": "rrf", "rrf_k": 0}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(bad_req).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );

        let ok_req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/hybrid")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"query": "RRF pgvector", "top_k": 2}"#))
            .unwrap();
        let resp = app.clone().oneshot(ok_req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let parsed: HybridSearchResult = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed.hits.len(), 2);
        assert_eq!(parsed.hits[0].chunk.id, "c-both");
        assert!(parsed.hits[0].vector_score.is_some());
        assert!(parsed.hits[0].keyword_score.is_some());
        assert!(parsed.rerank_time_ms.is_none());

        let reranked_req = Request::builder()
            .method(Method::POST)
            .uri("/api/search/hybrid")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"query": "Dense embedding vector index", "top_k": 2, "rerank": true}"#,
            ))
            .unwrap();
        let resp = app.oneshot(reranked_req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let reranked: HybridSearchResult = serde_json::from_slice(&body).unwrap();
        assert_eq!(reranked.hits.len(), 2);
        assert_eq!(reranked.hits[0].chunk.id, "c-vec");
        assert!(reranked.hits[0].rerank_score.is_some());
        assert!(reranked.rerank_time_ms.is_some());
        assert!(reranked.rerank_error.is_none());
    }
}
