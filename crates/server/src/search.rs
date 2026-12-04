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
    use crate::tests::test_config;
    use axum::{
        Router,
        body::Body,
        http::{Method, Request, StatusCode, header},
        routing::post,
    };
    use tower::ServiceExt;

    #[tokio::test]
    async fn vector_search_validates_request_fields() {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let app = Router::new()
            .route("/api/search/vector", post(vector_search))
            .with_state(AppState::new(test_config(None), db));
        for payload in [
            r#"{"query": "   ", "top_k": 5}"#,
            r#"{"query": "rust", "top_k": 0}"#,
            r#"{"query": "rust", "min_similarity": 1.5}"#,
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/api/search/vector")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(req).await.unwrap().status(),
                StatusCode::BAD_REQUEST
            );
        }
    }
}
