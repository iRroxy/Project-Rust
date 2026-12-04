use std::{convert::Infallible, time::Duration};

use ai_core::ModelSelection;
use ai_db::{NewSemanticCacheEntry, SemanticCacheHit, SemanticCacheQuery, TenantRepository};
use axum::{
    http::{HeaderMap, HeaderName, HeaderValue},
    response::{IntoResponse, Response, Sse, sse::Event},
};
use serde::Serialize;
use tokio::time::timeout;
use uuid::Uuid;

use crate::{
    error::AppResult,
    rag::{RagOptions, StreamCitations},
    state::AppState,
    stream::delta_event,
    telemetry::LlmEndpoint,
};

pub(crate) const X_CACHE: HeaderName = HeaderName::from_static("x-cache");
pub(crate) const X_CACHE_SAVED_TOKENS: HeaderName = HeaderName::from_static("x-cache-saved-tokens");
pub(crate) const X_CACHE_SIMILARITY: HeaderName = HeaderName::from_static("x-cache-similarity");

// Keep optional cache I/O bounded even when the pool or embedding service is unavailable.
const CACHE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
pub(crate) enum CacheStatus {
    Hit,
    Miss,
    Bypass,
}

impl CacheStatus {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss => "miss",
            Self::Bypass => "bypass",
        }
    }
}

pub(crate) fn cache_headers(status: CacheStatus, hit: Option<&SemanticCacheHit>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        X_CACHE,
        HeaderValue::from_static(match status {
            CacheStatus::Hit => "HIT",
            CacheStatus::Miss => "MISS",
            CacheStatus::Bypass => "BYPASS",
        }),
    );
    headers.insert(
        X_CACHE_SAVED_TOKENS,
        HeaderValue::from(hit.map_or(0, saved_tokens)),
    );
    if let Some(hit) = hit {
        headers.insert(
            X_CACHE_SIMILARITY,
            format!("{:.4}", hit.similarity)
                .parse()
                .expect("numeric similarity header"),
        );
    }
    headers
}

pub(crate) fn saved_tokens(hit: &SemanticCacheHit) -> u64 {
    (i64::from(hit.record.saved_prompt_tokens) + i64::from(hit.record.saved_completion_tokens))
        as u64
}

pub(crate) fn is_false(value: &bool) -> bool {
    !value
}

pub(crate) fn is_zero(value: &u64) -> bool {
    *value == 0
}

fn normalize_query(prompt: &str) -> String {
    prompt.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn query_hash(normalized_prompt: &str) -> String {
    blake3::hash(normalized_prompt.as_bytes())
        .to_hex()
        .to_string()
}

fn model_identity(state: &AppState, selection: ModelSelection<'_>) -> anyhow::Result<String> {
    let model = state.llm.resolve_model(selection)?;
    Ok(format!("{}:{model}", state.model_tier(selection)))
}

fn scope_key(endpoint: LlmEndpoint, rag: Option<&RagOptions>) -> String {
    // The structured key keeps document filters and every request-level RAG option distinct.
    serde_json::json!(["gateway-v1", endpoint.as_str(), rag.is_some(), rag]).to_string()
}

pub(crate) struct CacheRequest<'a> {
    pub tenant_id: Uuid,
    pub endpoint: LlmEndpoint,
    pub selection: ModelSelection<'a>,
    pub prompt: &'a str,
    pub rag: Option<&'a RagOptions>,
    pub use_cache: Option<bool>,
    pub has_prior_history: bool,
}

pub(crate) struct PreparedCacheWrite {
    query: SemanticCacheQuery,
    query_hash: String,
    query_text: String,
}

pub(crate) enum CacheLookupResult {
    Hit(SemanticCacheHit),
    Miss(Option<PreparedCacheWrite>),
    Bypass,
}

pub(crate) async fn try_lookup(state: &AppState, request: CacheRequest<'_>) -> CacheLookupResult {
    let config = &state.config.semantic_cache;
    if !config.enabled
        || request.use_cache == Some(false)
        || request.has_prior_history
        || state.embeddings.dimensions() != ai_db::EMBEDDING_DIMENSIONS
    {
        return CacheLookupResult::Bypass;
    }

    let lookup = async {
        let query_text = normalize_query(request.prompt);
        let kb_epoch = TenantRepository::new(state.db.clone())
            .get_kb_epoch(request.tenant_id)
            .await?;
        let query = SemanticCacheQuery {
            tenant_id: request.tenant_id,
            embedding: state.embeddings.embed_one(&query_text).await?,
            embedding_identity: state.embeddings.embedding_identity(),
            model_identity: model_identity(state, request.selection)?,
            scope_key: scope_key(request.endpoint, request.rag),
            kb_epoch,
            min_similarity: Some(config.similarity_threshold),
        };
        let result = match state.semantic_cache.lookup(&query).await? {
            Some(hit) => CacheLookupResult::Hit(hit),
            None => CacheLookupResult::Miss(Some(PreparedCacheWrite {
                query,
                query_hash: query_hash(&query_text),
                query_text,
            })),
        };
        Ok::<_, anyhow::Error>(result)
    };
    match timeout(CACHE_TIMEOUT, lookup).await {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            tracing::warn!(%error, endpoint = request.endpoint.as_str(), "Semantic cache lookup failed");
            CacheLookupResult::Miss(None)
        }
        Err(error) => {
            tracing::warn!(%error, endpoint = request.endpoint.as_str(), "Semantic cache lookup timed out");
            CacheLookupResult::Miss(None)
        }
    }
}

pub(crate) async fn store_best_effort(
    state: &AppState,
    prepared: Option<PreparedCacheWrite>,
    response_text: &str,
    citations: Option<&StreamCitations>,
    saved_prompt_tokens: i64,
    saved_completion_tokens: i64,
) {
    let Some(prepared) = prepared.filter(|_| !response_text.trim().is_empty()) else {
        return;
    };
    let store = async {
        let entry = NewSemanticCacheEntry {
            tenant_id: prepared.query.tenant_id,
            query_hash: prepared.query_hash,
            query_text: prepared.query_text,
            embedding: prepared.query.embedding,
            embedding_identity: prepared.query.embedding_identity,
            model_identity: prepared.query.model_identity,
            scope_key: prepared.query.scope_key,
            kb_epoch: prepared.query.kb_epoch,
            response_text: response_text.to_owned(),
            citations: serde_json::to_value(citations)?,
            saved_prompt_tokens: i32::try_from(saved_prompt_tokens)?,
            saved_completion_tokens: i32::try_from(saved_completion_tokens)?,
            ttl_secs: state.config.semantic_cache.ttl_secs,
        };
        state.semantic_cache.store(&entry).await?;
        Ok::<_, anyhow::Error>(())
    };
    match timeout(CACHE_TIMEOUT, store).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::warn!(%error, "Semantic cache write failed"),
        Err(error) => tracing::warn!(%error, "Semantic cache write timed out"),
    }
}

pub(crate) fn cached_citations(hit: &SemanticCacheHit) -> AppResult<Option<StreamCitations>> {
    serde_json::from_value(hit.record.citations.clone())
        .map_err(|error| anyhow::Error::from(error).into())
}

pub(crate) fn stream_cached_reply(
    hit: &SemanticCacheHit,
    citations: Option<&StreamCitations>,
    done: impl Serialize,
) -> AppResult<Response> {
    let citations = citations
        .filter(|packet| !packet.citations.is_empty())
        .map(|packet| Event::default().event("citations").json_data(packet))
        .transpose()
        .map_err(anyhow::Error::from)?;
    let delta = delta_event(&hit.record.response_text).map_err(anyhow::Error::from)?;
    let done = Event::default()
        .event("done")
        .json_data(done)
        .map_err(anyhow::Error::from)?;
    let events = citations
        .into_iter()
        .chain([delta, done])
        .map(Ok::<_, Infallible>);
    let stream = Sse::new(tokio_stream::iter(events));
    Ok((cache_headers(CacheStatus::Hit, Some(hit)), stream).into_response())
}
