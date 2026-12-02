use crate::{
    auth::TenantContext,
    billing::{TokenReservationGuard, count_tokens},
    error::{AppError, AppResult},
    semantic_cache::{self, CacheLookupResult, CacheRequest, CacheStatus, is_false, is_zero},
    state::AppState,
    stream::{send_reply_error, stream_reply},
    telemetry::{LlmEndpoint, LlmOutcome},
};
use ai_core::{
    CitationMeta, ContextAssembler, DEFAULT_RRF_K, EmbeddingProvider, HybridSearchError,
    HybridSearchRequest, HybridSearchService, KeywordRetriever, KeywordSearchParams,
    ModelSelection, ModelTier, QueryRewriter, QueryRewriterConfig, RetrievalIntent, RetrievedChunk,
    VectorRetriever, VectorSearchParams, llm::ChatMessage, provider::BoxFuture,
};
use ai_db::{ChunkRepository, KeywordChunk, PgPool, SimilarChunk};
use axum::{
    Json,
    extract::State,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{convert::Infallible, sync::Arc, time::Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{Instrument as _, Span, field::Empty};
use uuid::Uuid;

/// Default number of RRF-fused candidate chunks passed to [`ContextAssembler`].
pub const DEFAULT_RAG_TOP_K: usize = 8;
/// Maximum allowed `top_k` for RAG context retrieval.
pub const MAX_RAG_TOP_K: usize = 50;
/// Minimum per-channel recall fanout before RRF fusion.
pub const DEFAULT_RAG_CHANNEL_LIMIT: usize = 20;
/// Maximum allowed query byte length for RAG endpoints.
pub const MAX_RAG_QUERY_BYTES: usize = 8 * 1024;
/// Maximum number of inline history turns accepted by stateless RAG chat.
pub const MAX_RAG_HISTORY_MESSAGES: usize = 40;

fn default_rag_top_k() -> usize {
    DEFAULT_RAG_TOP_K
}

fn default_rag_rrf_k() -> usize {
    DEFAULT_RRF_K
}

/// PostgreSQL `pgvector` HNSW implementation of [`VectorRetriever`].
#[derive(Clone)]
pub struct PgVectorRetriever {
    db: PgPool,
    tenant_id: Uuid,
}

impl PgVectorRetriever {
    pub fn new_for_tenant(db: PgPool, tenant_id: Uuid) -> Self {
        Self { db, tenant_id }
    }
}

impl VectorRetriever for PgVectorRetriever {
    fn search_vectors<'a>(
        &'a self,
        params: VectorSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let hits = ChunkRepository::search_similar_chunks_filtered(
                &self.db,
                self.tenant_id,
                &params.query_vector,
                params.limit,
                params.min_similarity,
                params.document_id.as_deref(),
                params.embedding_identity.as_deref(),
            )
            .await
            .map_err(|err| HybridSearchError::VectorChannel(err.to_string()))?;

            Ok(hits.into_iter().map(similar_chunk_to_retrieved).collect())
        })
    }
}

/// PostgreSQL `tsvector` + GIN full-text implementation of [`KeywordRetriever`].
#[derive(Clone)]
pub struct PgKeywordRetriever {
    db: PgPool,
    tenant_id: Uuid,
}

impl PgKeywordRetriever {
    pub fn new_for_tenant(db: PgPool, tenant_id: Uuid) -> Self {
        Self { db, tenant_id }
    }
}

impl KeywordRetriever for PgKeywordRetriever {
    fn search_keywords<'a>(
        &'a self,
        params: KeywordSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let hits = ChunkRepository::search_keyword_chunks_filtered(
                &self.db,
                self.tenant_id,
                &params.query_text,
                params.limit,
                params.document_id.as_deref(),
            )
            .await
            .map_err(|err| HybridSearchError::KeywordChannel(err.to_string()))?;

            Ok(hits.into_iter().map(keyword_chunk_to_retrieved).collect())
        })
    }
}

fn similar_chunk_to_retrieved(chunk: SimilarChunk) -> RetrievedChunk {
    RetrievedChunk {
        id: chunk.id.to_string(),
        document_id: chunk.document_id,
        chunk_index: chunk.chunk_index,
        content: chunk.content,
        metadata: chunk.metadata,
        content_hash: chunk.content_hash,
        token_count: chunk.token_count,
        score: chunk.similarity,
    }
}

fn keyword_chunk_to_retrieved(chunk: KeywordChunk) -> RetrievedChunk {
    RetrievedChunk {
        id: chunk.id.to_string(),
        document_id: chunk.document_id,
        chunk_index: chunk.chunk_index,
        content: chunk.content,
        metadata: chunk.metadata,
        content_hash: chunk.content_hash,
        token_count: chunk.token_count,
        score: chunk.keyword_score,
    }
}

/// Build the default PostgreSQL-backed [`HybridSearchService`] with partial-degradation resilience.
pub fn build_pg_hybrid_search(
    db: PgPool,
    embeddings: Arc<dyn EmbeddingProvider>,
) -> HybridSearchService {
    build_pg_hybrid_search_for_tenant(db, ai_db::DEFAULT_TENANT_ID, embeddings)
}

/// Build a tenant-scoped PostgreSQL [`HybridSearchService`] with partial-degradation resilience.
pub fn build_pg_hybrid_search_for_tenant(
    db: PgPool,
    tenant_id: Uuid,
    embeddings: Arc<dyn EmbeddingProvider>,
) -> HybridSearchService {
    HybridSearchService::new(
        embeddings,
        Arc::new(PgVectorRetriever::new_for_tenant(db.clone(), tenant_id)),
        Arc::new(PgKeywordRetriever::new_for_tenant(db, tenant_id)),
    )
    .with_partial_results(true)
}

/// Tuning parameters for RAG hybrid retrieval and context assembly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagOptions {
    #[serde(default = "default_rag_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub min_similarity: f32,
    #[serde(default)]
    pub document_id: Option<String>,
    #[serde(default)]
    pub max_context_tokens: Option<usize>,
    #[serde(default = "default_rag_rrf_k")]
    pub rrf_k: usize,
    /// When true, rewrites multi-turn follow-up prompts into standalone search queries before retrieval.
    #[serde(default)]
    pub rewrite_query: bool,
    /// When true, classifies retrieval intent and skips knowledge-base search for pure chitchat.
    #[serde(default)]
    pub auto_route: bool,
    /// When true, executes second-stage reranking on RRF candidates via the configured `Reranker`.
    #[serde(default)]
    pub rerank: bool,
}

impl Default for RagOptions {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_RAG_TOP_K,
            min_similarity: 0.0,
            document_id: None,
            max_context_tokens: None,
            rrf_k: DEFAULT_RRF_K,
            rewrite_query: false,
            auto_route: false,
            rerank: false,
        }
    }
}

impl RagOptions {
    pub fn validate(&self) -> AppResult<()> {
        if self.top_k == 0 || self.top_k > MAX_RAG_TOP_K {
            return Err(AppError::BadRequest(format!(
                "rag.top_k must be between 1 and {MAX_RAG_TOP_K}"
            )));
        }
        if !self.min_similarity.is_finite() || !(-1.0..=1.0).contains(&self.min_similarity) {
            return Err(AppError::BadRequest(
                "rag.min_similarity must be finite and within [-1.0, 1.0]".to_string(),
            ));
        }
        if self.rrf_k == 0 {
            return Err(AppError::BadRequest(
                "rag.rrf_k must be greater than 0".to_string(),
            ));
        }
        if let Some(max_tokens) = self.max_context_tokens
            && max_tokens == 0
        {
            return Err(AppError::BadRequest(
                "rag.max_context_tokens must be greater than 0 when provided".to_string(),
            ));
        }
        Ok(())
    }
}

/// First-packet SSE payload (`event: citations`) carrying all injected RAG sources.
///
/// Emitted before `event: delta` so clients can render clickable `[^1]` / `[^2]` badges
/// immediately as tokens stream in, and open the source drawer without waiting for stream end.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamCitations {
    pub citations: Vec<CitationMeta>,
    #[serde(flatten)]
    pub retrieval_meta: RagRetrievalMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RagRetrievalMeta {
    pub total_context_tokens: usize,
    pub available_context_budget: usize,
    pub dropped_chunks: usize,
    pub truncated_chunks: usize,
    pub vector_candidates: usize,
    pub keyword_candidates: usize,
    pub retrieval_time_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_time_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewritten_query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrieval_skipped: Option<bool>,
}

fn prompt_budget_error() -> AppError {
    AppError::BadRequest("prompt exceeds the available model context window".to_string())
}

pub fn validate_rag_prompt(state: &AppState, prompt: &str) -> AppResult<()> {
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }
    if prompt.len() > MAX_RAG_QUERY_BYTES {
        return Err(AppError::BadRequest(format!(
            "prompt exceeds maximum length of {MAX_RAG_QUERY_BYTES} bytes"
        )));
    }
    state
        .context_assembler
        .fit_history(prompt, &[])
        .ok_or_else(prompt_budget_error)?;
    Ok(())
}

/// Execute dual-channel hybrid retrieval + RRF fusion and budget both history and references.
#[tracing::instrument(
    name = "rag.pipeline",
    skip_all,
    fields(rag.top_k = options.top_k, rag.rerank = options.rerank,
        rag.route = Empty, rag.chunk_count = Empty)
)]
pub async fn retrieve_and_assemble_context<'history, 'text>(
    state: &AppState,
    tenant_id: Uuid,
    query: &str,
    prior_history: &'history [ChatMessage<'text>],
    options: &RagOptions,
) -> AppResult<(String, &'history [ChatMessage<'text>], StreamCitations)> {
    options.validate()?;
    let tuned_assembler = options.max_context_tokens.map(|limit| {
        ContextAssembler::new(
            state
                .context_assembler
                .config()
                .clone()
                .with_max_context_tokens(limit),
        )
    });
    let assembler = tuned_assembler.as_ref().unwrap_or(&state.context_assembler);
    assembler
        .fit_history(query, &[])
        .ok_or_else(prompt_budget_error)?;

    let mut effective_query = query.to_string();
    let mut rewritten_query = None;

    if options.rewrite_query || options.auto_route {
        let rewriter = QueryRewriter::new(
            Arc::clone(&state.llm),
            QueryRewriterConfig::default().with_skip_when_no_history(!options.auto_route),
        );
        let outcome = rewriter
            .rewrite(query, prior_history, ModelSelection::Default)
            .await;

        if options.auto_route && outcome.intent == RetrievalIntent::DirectAnswer {
            let span = Span::current();
            span.record("rag.route", "direct");
            span.record("rag.chunk_count", 0);
            let (history, assembled) = assembler
                .assemble_with_history(query, prior_history, &[])
                .ok_or_else(prompt_budget_error)?;
            let packet = StreamCitations {
                citations: assembled.citations,
                retrieval_meta: RagRetrievalMeta {
                    total_context_tokens: assembled.total_context_tokens,
                    available_context_budget: assembled.available_context_budget,
                    dropped_chunks: assembled.dropped_chunks,
                    truncated_chunks: assembled.truncated_chunks,
                    vector_candidates: 0,
                    keyword_candidates: 0,
                    retrieval_time_ms: outcome.elapsed_ms,
                    rerank_time_ms: None,
                    rewritten_query: None,
                    retrieval_skipped: Some(true),
                },
            };
            return Ok((assembled.system_prompt, history, packet));
        }

        if options.rewrite_query && outcome.rewritten {
            rewritten_query = Some(outcome.effective_query.clone());
            effective_query = outcome.effective_query;
        }
    }

    let channel_limit = options
        .top_k
        .saturating_mul(2)
        .clamp(DEFAULT_RAG_CHANNEL_LIMIT, ai_db::MAX_SEARCH_LIMIT);

    let mut search_req = HybridSearchRequest::new(effective_query.as_str())
        .with_limits(channel_limit, channel_limit)
        .with_min_similarity(options.min_similarity);
    if let Some(doc_id) = options
        .document_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        search_req = search_req.with_document_id(doc_id);
    }

    Span::current().record("rag.route", "hybrid");
    let retrieve_span = tracing::info_span!(
        "rag.retrieve",
        rag.top_k = options.top_k,
        rag.channel_limit = channel_limit,
        rag.rerank = options.rerank,
        rag.hit_count = Empty,
    );
    let search_result = state
        .hybrid_search_for_tenant(tenant_id)
        .search_rrf_with_rerank(search_req, options.rrf_k, options.top_k, options.rerank)
        .instrument(retrieve_span.clone())
        .await?;
    retrieve_span.record("rag.hit_count", search_result.hits.len());
    drop(retrieve_span);
    state.telemetry.observe_rag(&search_result);

    let (history, assembled) = assembler
        .assemble_with_history(query, prior_history, &search_result.hits)
        .ok_or_else(prompt_budget_error)?;
    Span::current().record("rag.chunk_count", assembled.citations.len());

    tracing::debug!(
        vector_candidates = search_result.vector_candidate_count,
        keyword_candidates = search_result.keyword_candidate_count,
        citations = assembled.citations.len(),
        context_tokens = assembled.total_context_tokens,
        budget = assembled.available_context_budget,
        dropped_chunks = assembled.dropped_chunks,
        truncated_chunks = assembled.truncated_chunks,
        retrieval_time_ms = search_result.total_time_ms,
        rerank_time_ms = ?search_result.rerank_time_ms,
        rewritten = rewritten_query.is_some(),
        "Assembled RAG prompt context"
    );

    let packet = StreamCitations {
        citations: assembled.citations,
        retrieval_meta: RagRetrievalMeta {
            total_context_tokens: assembled.total_context_tokens,
            available_context_budget: assembled.available_context_budget,
            dropped_chunks: assembled.dropped_chunks,
            truncated_chunks: assembled.truncated_chunks,
            vector_candidates: search_result.vector_candidate_count,
            keyword_candidates: search_result.keyword_candidate_count,
            retrieval_time_ms: search_result.total_time_ms,
            rerank_time_ms: search_result.rerank_time_ms,
            rewritten_query,
            retrieval_skipped: None,
        },
    };
    Ok((assembled.system_prompt, history, packet))
}

pub fn rag_chat_messages<'a>(
    system_prompt: &'a str,
    history: &[ChatMessage<'a>],
    prompt: &'a str,
) -> Vec<ChatMessage<'a>> {
    let mut messages = Vec::with_capacity(history.len() + 2);
    messages.push(ChatMessage {
        role: "system",
        content: system_prompt,
    });
    messages.extend(history.iter().map(|message| ChatMessage {
        role: message.role,
        content: message.content,
    }));
    messages.push(ChatMessage {
        role: "user",
        content: prompt,
    });
    messages
}

pub fn count_chat_input(messages: &[ChatMessage<'_>]) -> i64 {
    messages
        .iter()
        .map(|message| count_tokens(message.content))
        .sum()
}

/// Extract unique 1-based inline footnote citation indices (`[^1]`, `[^2]`, ...) from text
/// in order of first appearance, ignoring malformed or out-of-range markers.
pub fn extract_citation_indices(text: &str, max_citation_index: usize) -> Vec<usize> {
    if max_citation_index == 0 || text.is_empty() {
        return Vec::new();
    }

    let bytes = text.as_bytes();
    let mut indices = Vec::new();
    let mut i = 0;

    while i + 3 < bytes.len() {
        if bytes[i] == b'[' && bytes[i + 1] == b'^' {
            let start = i + 2;
            let mut j = start;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b']' {
                if let Ok(num) = text[start..j].parse::<usize>()
                    && num >= 1
                    && num <= max_citation_index
                    && !indices.contains(&num)
                {
                    indices.push(num);
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    indices
}

#[derive(Debug, Clone, Deserialize)]
pub struct InlineChatTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct RagStreamRequest {
    pub prompt: String,
    #[serde(default)]
    pub history: Vec<InlineChatTurn>,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub rag: RagOptions,
    #[serde(default)]
    pub use_cache: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RagStreamDone {
    pub citations: Vec<CitationMeta>,
    pub referenced_citations: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cache_hit: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub saved_tokens: u64,
}

/// POST /api/chat/rag/stream
///
/// Stateless RAG SSE streaming endpoint that runs hybrid retrieval + RRF + token-budget
/// context assembly, injects `[Doc N: ...]` references into the system prompt, and emits:
/// 1. `event: citations` — structured [`StreamCitations`] metadata before tokens begin
/// 2. `event: delta` — streamed assistant text chunks containing inline `[^N]` markers
/// 3. `event: done` — terminal [`RagStreamDone`] summarizing citations and referenced indices
pub async fn rag_chat_stream(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<RagStreamRequest>,
) -> AppResult<Response> {
    let started = Instant::now();
    let endpoint = LlmEndpoint::RagChatStream;
    let prompt = payload.prompt.trim();
    validate_rag_prompt(&state, prompt)?;
    payload.rag.validate()?;
    if payload.history.len() > MAX_RAG_HISTORY_MESSAGES {
        return Err(AppError::BadRequest(format!(
            "history exceeds maximum of {MAX_RAG_HISTORY_MESSAGES} messages"
        )));
    }
    for turn in &payload.history {
        if !matches!(turn.role.as_str(), "user" | "assistant") {
            return Err(AppError::BadRequest(
                "history message role must be 'user' or 'assistant'".to_string(),
            ));
        }
    }

    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let mut usage = crate::analytics::Usage::start_at(&state, &ctx, endpoint, selection, started);
    let prior_history: Vec<ChatMessage<'_>> = payload
        .history
        .iter()
        .map(|turn| ChatMessage {
            role: turn.role.as_str(),
            content: turn.content.as_str(),
        })
        .collect();
    let estimate = count_tokens(prompt).saturating_add(count_chat_input(&prior_history));
    let guard = TokenReservationGuard::reserve_chat(&state, &ctx, endpoint, estimate).await?;
    let span = tracing::info_span!(
        "llm.stream",
        llm.route = endpoint.as_str(),
        rag.chunk_count = Empty,
        cache.status = Empty,
        cache.saved_tokens = Empty,
    )
    .or_current();
    let lookup = semantic_cache::try_lookup(
        &state,
        CacheRequest {
            tenant_id: ctx.tenant_id,
            endpoint,
            selection,
            prompt,
            rag: Some(&payload.rag),
            use_cache: payload.use_cache,
            has_prior_history: !payload.history.is_empty(),
        },
    )
    .instrument(span.clone())
    .await;
    let (cache_status, prepared) = match lookup {
        CacheLookupResult::Hit(hit) => {
            let packet = semantic_cache::cached_citations(&hit)?;
            let citations = packet
                .as_ref()
                .map_or_else(Vec::new, |p| p.citations.clone());
            let saved_tokens = semantic_cache::saved_tokens(&hit);
            guard.refund(json!({ "reason": "semantic_cache_hit", "endpoint": endpoint.as_str(), "saved_tokens": saved_tokens })).await?;
            state
                .telemetry
                .observe_semantic_cache(&span, endpoint, CacheStatus::Hit, saved_tokens);
            usage.record_hit(&state, &hit);
            let done = RagStreamDone {
                referenced_citations: extract_citation_indices(
                    &hit.record.response_text,
                    citations.len(),
                ),
                citations,
                cache_hit: true,
                saved_tokens,
            };
            return semantic_cache::stream_cached_reply(&hit, packet.as_ref(), done);
        }
        CacheLookupResult::Miss(prepared) => (CacheStatus::Miss, prepared),
        CacheLookupResult::Bypass => (CacheStatus::Bypass, None),
    };
    usage.cache_status(cache_status);
    state
        .telemetry
        .observe_semantic_cache(&span, endpoint, cache_status, 0);
    let retrieval =
        retrieve_and_assemble_context(&state, ctx.tenant_id, prompt, &prior_history, &payload.rag)
            .instrument(span.clone())
            .await;
    let (system_prompt, history, packet) = match retrieval {
        Ok(context) => context,
        Err(error) => {
            guard
                .refund_best_effort(json!({"reason": "retrieval_failed"}))
                .await;
            usage.record(&state, LlmOutcome::Error, 0, 0);
            return Err(error);
        }
    };
    let llm_messages = rag_chat_messages(&system_prompt, history, prompt);
    let input_tokens = count_chat_input(&llm_messages);
    let mut metrics = state.start_llm_request(endpoint, selection);
    let stream = match state
        .llm
        .chat_stream(&llm_messages, selection)
        .instrument(span.clone())
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            guard
                .refund_best_effort(json!({"reason": "stream_setup_failed"}))
                .await;
            metrics.finish(LlmOutcome::Error, input_tokens, 0);
            usage.record(&state, LlmOutcome::Error, input_tokens, 0);
            return Err(error.into());
        }
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);

    let tasks = state.background_tasks.clone();
    let stream_task = async move {
        let result: anyhow::Result<()> = async {
            let mut full_response = String::new();
            let streamed = async {
                let event = Event::default().event("citations").json_data(&packet)?;
                stream_reply(&tx, stream, Some(event), &mut full_response, || {
                    metrics.first_token();
                })
                .await
            }
            .await;
            let output_tokens = count_tokens(&full_response);
            let settlement = guard.settle_stream(&streamed, input_tokens, output_tokens, json!({
                "endpoint": endpoint.as_str(), "interrupted": matches!(&streamed, Ok(false)),
                "input_tokens": input_tokens, "output_tokens": output_tokens,
            })).await;
            if matches!(&streamed, Ok(true)) && settlement.is_ok() {
                semantic_cache::store_best_effort(
                    &state,
                    prepared,
                    &full_response,
                    Some(&packet),
                    input_tokens,
                    output_tokens,
                )
                .await;
            }
            let outcome = if settlement.is_ok() {
                LlmOutcome::from_stream(&streamed)
            } else {
                LlmOutcome::Error
            };
            metrics.finish(outcome, input_tokens, output_tokens);
            usage.record(&state, outcome, input_tokens, output_tokens);
            settlement?;
            if !streamed? {
                return Ok(());
            }
            let citations = packet.citations;
            let referenced_citations = extract_citation_indices(&full_response, citations.len());
            let done = Event::default().event("done").json_data(RagStreamDone {
                citations,
                referenced_citations,
                cache_hit: false,
                saved_tokens: 0,
            })?;
            let _ = tx.send(Ok(done)).await;
            Ok(())
        }
        .await;

        if let Err(error) = result {
            tracing::error!(error = ?error, "Streaming RAG chat failed");
            send_reply_error(&tx).await;
        }
    };
    tasks.spawn(stream_task.instrument(span));

    let sse = Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default());
    Ok((semantic_cache::cache_headers(cache_status, None), sse).into_response())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        build_app,
        state::{AppConfig, EmbeddingConfig},
    };
    use ai_core::MockEmbeddingProvider;
    use axum::{
        Router,
        body::Body,
        http::{Method, Request, StatusCode, header},
        routing::post,
    };
    use eventsource_stream::Eventsource;
    use http_body_util::BodyDataStream;
    use serde_json::json;
    use std::{
        net::{IpAddr, Ipv4Addr},
        sync::{Arc, Mutex},
    };
    use tokio_stream::StreamExt;
    use tower::ServiceExt;

    struct StaticVectorRetriever {
        hits: Vec<RetrievedChunk>,
    }

    impl VectorRetriever for StaticVectorRetriever {
        fn search_vectors<'a>(
            &'a self,
            _params: VectorSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            let hits = self.hits.clone();
            Box::pin(async move { Ok(hits) })
        }
    }

    struct StaticKeywordRetriever {
        hits: Vec<RetrievedChunk>,
    }

    impl KeywordRetriever for StaticKeywordRetriever {
        fn search_keywords<'a>(
            &'a self,
            _params: KeywordSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            let hits = self.hits.clone();
            Box::pin(async move { Ok(hits) })
        }
    }

    pub(crate) fn sample_chunk(
        id: &str,
        doc: &str,
        chunk_index: i32,
        content: &str,
        score: f64,
        metadata: serde_json::Value,
    ) -> RetrievedChunk {
        RetrievedChunk {
            id: id.to_string(),
            document_id: doc.to_string(),
            chunk_index,
            content: content.to_string(),
            metadata,
            content_hash: format!("hash-{id}"),
            token_count: 24,
            score,
        }
    }

    fn test_config(llm_api_base: String, llm_api_key: String) -> AppConfig {
        AppConfig {
            app_env: "test".to_string(),
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base,
            llm_api_key,
            llm_model: "test-rag-model".to_string(),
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

    #[test]
    fn extract_citation_indices_parses_deduplicates_and_bounds_checks() {
        let text = "HNSW speeds up search [^2], while RRF fuses dual recall [^1][^2]. \
                    Out of bounds [^9] and zero [^0] or invalid [^abc] or unclosed [^1 \
                    must be ignored; 中文引用[^3]也能正确解析。";
        assert_eq!(extract_citation_indices(text, 3), vec![2, 1, 3]);
        assert_eq!(extract_citation_indices(text, 2), vec![2, 1]);
        assert!(extract_citation_indices(text, 0).is_empty());
        assert!(extract_citation_indices("No markers here", 5).is_empty());
    }

    #[test]
    fn rag_options_validation_rejects_invalid_values() {
        assert!(RagOptions::default().validate().is_ok());

        for bad in [
            RagOptions {
                top_k: 0,
                ..Default::default()
            },
            RagOptions {
                top_k: MAX_RAG_TOP_K + 1,
                ..Default::default()
            },
            RagOptions {
                min_similarity: 1.5,
                ..Default::default()
            },
            RagOptions {
                min_similarity: f32::NAN,
                ..Default::default()
            },
            RagOptions {
                rrf_k: 0,
                ..Default::default()
            },
            RagOptions {
                max_context_tokens: Some(0),
                ..Default::default()
            },
        ] {
            assert!(
                bad.validate().is_err(),
                "expected validation failure for {bad:?}"
            );
        }
    }

    pub(crate) async fn spawn_rag_test_app(
        db: ai_db::PgPool,
        sse_body: &'static str,
        vector_hits: Vec<RetrievedChunk>,
        keyword_hits: Vec<RetrievedChunk>,
        budget: ai_core::ContextBudgetConfig,
    ) -> (
        Router,
        Arc<Mutex<Option<serde_json::Value>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let captured = Arc::new(Mutex::new(None::<serde_json::Value>));
        let capture_clone = Arc::clone(&captured);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let capture = Arc::clone(&capture_clone);
                async move {
                    *capture.lock().unwrap() = Some(body);
                    ([("content-type", "text/event-stream")], sse_body)
                }
            }),
        );
        let server_task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });

        let hybrid = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(ai_db::EMBEDDING_DIMENSIONS)),
            Arc::new(StaticVectorRetriever { hits: vector_hits }),
            Arc::new(StaticKeywordRetriever { hits: keyword_hits }),
        )
        .with_reranker(Arc::new(ai_core::LocalLexicalReranker::new()));
        let mut state = AppState::new(
            test_config(format!("http://{addr}"), "test-rag-key".to_string()),
            db,
        )
        .with_hybrid_search(hybrid);
        state.context_assembler = ContextAssembler::new(budget);
        (build_app(state), captured, server_task)
    }

    fn assert_messages_within_budget(
        messages: &[serde_json::Value],
        budget: &ai_core::ContextBudgetConfig,
    ) {
        let counter = ContextAssembler::new(budget.clone()).token_counter();
        let prompt_tokens: usize = messages
            .iter()
            .map(|m| {
                counter.count(m["content"].as_str().unwrap()) + ai_core::CHAT_MESSAGE_FRAMING_TOKENS
            })
            .sum();
        assert!(prompt_tokens + budget.reserved_response_tokens <= budget.context_window_tokens);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_chat_stream_emits_citations_first_injects_doc_tags_and_tracks_inline_markers(
        db: ai_db::PgPool,
    ) {
        let chunk_rrf = sample_chunk(
            "chunk-rrf",
            "crates/core/src/rrf.rs",
            0,
            "pub fn rrf_merge fuses ranked vector and keyword hits with k=60.",
            0.91,
            json!({
                "file_path": "crates/core/src/rrf.rs",
                "symbol_name": "rrf_merge",
                "language": "rust",
                "line_range": { "start": 42, "end": 88 }
            }),
        );
        let chunk_hnsw = sample_chunk(
            "chunk-hnsw",
            "docs/pgvector.md",
            1,
            "PostgreSQL pgvector HNSW index uses cosine operator <=> for millisecond ANN recall.",
            0.84,
            json!({
                "file_path": "docs/pgvector.md",
                "breadcrumbs": ["Architecture", "pgvector HNSW"]
            }),
        );
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"RRF merges vector and keyword ranks [^1] \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"while pgvector HNSW accelerates ANN lookup [^2].\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let budget = ai_core::ContextBudgetConfig::default()
            .with_context_window(512)
            .with_reserved_response(128);
        let (app, captured_request, server_task) = spawn_rag_test_app(
            db,
            sse_body,
            vec![chunk_rrf.clone(), chunk_hnsw],
            vec![chunk_rrf],
            budget.clone(),
        )
        .await;

        let oversized = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({ "prompt": " x".repeat(600) }).to_string(),
            ))
            .unwrap();
        let rejected = app.clone().oneshot(oversized).await.unwrap();
        assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
        assert!(captured_request.lock().unwrap().is_none());

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "How do RRF and pgvector HNSW work together?",
                    "history": [
                        {"role": "user", "content": " x".repeat(600)},
                        {"role": "assistant", "content": "Orphaned reply"},
                        {"role": "user", "content": "Recent question"},
                        {"role": "assistant", "content": "Recent answer"}
                    ],
                    "rag": { "top_k": 4 }
                })
                .to_string(),
            ))
            .unwrap();

        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let events = BodyDataStream::new(response.into_body()).eventsource();
        tokio::pin!(events);

        let first = events.next().await.unwrap().unwrap();
        assert_eq!(first.event, "citations");
        let citations_payload: StreamCitations = serde_json::from_str(&first.data).unwrap();
        assert_eq!(citations_payload.citations.len(), 2);
        assert_eq!(citations_payload.citations[0].index, 1);
        assert_eq!(citations_payload.citations[0].chunk_id, "chunk-rrf");
        assert_eq!(citations_payload.citations[0].line_start, Some(42));
        assert_eq!(citations_payload.citations[0].line_end, Some(88));
        assert_eq!(
            citations_payload.citations[0].language.as_deref(),
            Some("rust")
        );
        assert!(citations_payload.citations[0].vector_score.is_some());
        assert!(citations_payload.citations[0].keyword_score.is_some());
        assert_eq!(citations_payload.citations[1].index, 2);
        assert_eq!(citations_payload.citations[1].chunk_id, "chunk-hnsw");
        assert!(
            citations_payload.citations[1]
                .title
                .contains("pgvector HNSW")
        );

        let mut streamed_text = String::new();
        let mut done_payload: Option<RagStreamDone> = None;

        while let Some(ev) = events.next().await {
            let ev = ev.unwrap();
            match ev.event.as_str() {
                "delta" => {
                    let piece: String = serde_json::from_str(&ev.data).unwrap();
                    streamed_text.push_str(&piece);
                }
                "done" => {
                    done_payload = Some(serde_json::from_str(&ev.data).unwrap());
                }
                other => panic!("unexpected SSE event: {other}"),
            }
        }

        assert!(streamed_text.contains("[^1]"));
        assert!(streamed_text.contains("[^2]"));

        let done = done_payload.expect("stream must emit terminal done event");
        assert_eq!(done.citations, citations_payload.citations);
        assert_eq!(done.referenced_citations, vec![1, 2]);
        for idx in &done.referenced_citations {
            assert!(
                done.citations.iter().any(|c| c.index == *idx),
                "referenced marker [^{idx}] must resolve to a CitationMeta entry"
            );
        }

        let upstream_body = captured_request
            .lock()
            .unwrap()
            .clone()
            .expect("upstream LLM must have been called");
        let messages = upstream_body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        let system_prompt = messages[0]["content"].as_str().unwrap();
        assert!(system_prompt.contains("[Doc 1:"));
        assert!(system_prompt.contains("[Doc 2:"));
        assert!(system_prompt.contains("[^1]"));
        let contents: Vec<_> = messages
            .iter()
            .skip(1)
            .map(|message| message["content"].as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [
                "Recent question",
                "Recent answer",
                "How do RRF and pgvector HNSW work together?",
            ]
        );
        assert_messages_within_budget(messages, &budget);

        server_task.abort();
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_chat_stream_preserves_citations_even_with_long_history(db: ai_db::PgPool) {
        let chunk = sample_chunk(
            "chunk-long-hist",
            "docs/rag.md",
            0,
            "RRF k=60 fuses dense vector similarity and sparse keyword matches.",
            0.9,
            json!({ "file_path": "docs/rag.md" }),
        );
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Grounded answer [^1].\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let budget = ai_core::ContextBudgetConfig::default()
            .with_context_window(512)
            .with_reserved_response(128);
        let (app, captured_request, server_task) = spawn_rag_test_app(
            db,
            sse_body,
            vec![chunk.clone()],
            vec![chunk],
            budget.clone(),
        )
        .await;

        let long_history: Vec<_> = (0..10)
            .map(|i| {
                json!({
                    "role": if i % 2 == 0 { "user" } else { "assistant" },
                    "content": format!("History turn {i}: {}", "contextual filler ".repeat(14)),
                })
            })
            .collect();

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "How does RRF work?",
                    "history": long_history,
                    "rag": { "top_k": 2 }
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let events = BodyDataStream::new(resp.into_body()).eventsource();
        tokio::pin!(events);
        let first = events.next().await.unwrap().unwrap();
        assert_eq!(first.event, "citations");
        let citations_payload: StreamCitations = serde_json::from_str(&first.data).unwrap();
        assert_eq!(citations_payload.citations.len(), 1);

        while events.next().await.is_some() {}

        let upstream_body = captured_request.lock().unwrap().clone().unwrap();
        let messages = upstream_body["messages"].as_array().unwrap();
        assert!(messages[0]["content"].as_str().unwrap().contains("[Doc 1:"));
        assert_messages_within_budget(messages, &budget);

        server_task.abort();
    }

    struct RecordingKeywordRetriever {
        hits: Vec<RetrievedChunk>,
        queries: Arc<Mutex<Vec<String>>>,
    }

    impl KeywordRetriever for RecordingKeywordRetriever {
        fn search_keywords<'a>(
            &'a self,
            params: KeywordSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            let hits = self.hits.clone();
            let queries = Arc::clone(&self.queries);
            Box::pin(async move {
                queries.lock().unwrap().push(params.query_text);
                Ok(hits)
            })
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_chat_stream_supports_query_rewrite_and_auto_route_skip(db: ai_db::PgPool) {
        use axum::response::IntoResponse;

        let rewrite_decision = Arc::new(Mutex::new(json!({
            "result": {
                "intent": "retrieve",
                "standalone_query": "pgvector HNSW m and ef_construction parameters",
                "reason": "Resolved follow-up reference"
            }
        })));
        let decision_clone = Arc::clone(&rewrite_decision);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let decision_clone = Arc::clone(&decision_clone);
                async move {
                    if body["stream"].as_bool() != Some(true) {
                        let content = decision_clone.lock().unwrap().to_string();
                        return Json(json!({
                            "choices": [{
                                "finish_reason": "stop",
                                "message": { "content": content }
                            }]
                        }))
                        .into_response();
                    }
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Answer [^1].\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    ([("content-type", "text/event-stream")], sse).into_response()
                }
            }),
        );
        let server_task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });

        let recorded_queries = Arc::new(Mutex::new(Vec::new()));
        let chunk = sample_chunk(
            "chunk-hnsw-params",
            "docs/pgvector.md",
            0,
            "pgvector HNSW defaults to m=16 and ef_construction=64.",
            0.92,
            json!({ "file_path": "docs/pgvector.md" }),
        );
        let hybrid = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(ai_db::EMBEDDING_DIMENSIONS)),
            Arc::new(StaticVectorRetriever {
                hits: vec![chunk.clone()],
            }),
            Arc::new(RecordingKeywordRetriever {
                hits: vec![chunk],
                queries: Arc::clone(&recorded_queries),
            }),
        );
        let state = AppState::new(
            test_config(format!("http://{addr}"), "test-rag-key".to_string()),
            db,
        )
        .with_hybrid_search(hybrid);
        let app = build_app(state);

        // 1. `rewrite_query: true` rewrites follow-up query for retrieval and exposes `rewritten_query`.
        let rewrite_req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "它的默认参数是多少？",
                    "history": [
                        {"role": "user", "content": "介绍一下 pgvector HNSW"},
                        {"role": "assistant", "content": "HNSW 是一种图近邻索引。"}
                    ],
                    "rag": { "rewrite_query": true, "top_k": 2 }
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(rewrite_req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let events = BodyDataStream::new(resp.into_body()).eventsource();
        tokio::pin!(events);
        let first = events.next().await.unwrap().unwrap();
        let citations: StreamCitations = serde_json::from_str(&first.data).unwrap();
        assert_eq!(
            citations.retrieval_meta.rewritten_query.as_deref(),
            Some("pgvector HNSW m and ef_construction parameters")
        );
        assert_eq!(citations.retrieval_meta.retrieval_skipped, None);
        assert_eq!(
            recorded_queries.lock().unwrap().as_slice(),
            ["pgvector HNSW m and ef_construction parameters"]
        );

        // 2. `auto_route: true` with DirectAnswer skips retrieval completely.
        *rewrite_decision.lock().unwrap() = json!({
            "result": {
                "intent": "direct_answer",
                "standalone_query": "谢谢",
                "reason": "Pure greeting"
            }
        });
        let route_req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "谢谢",
                    "rag": { "auto_route": true }
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(route_req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let events = BodyDataStream::new(resp.into_body()).eventsource();
        tokio::pin!(events);
        let first = events.next().await.unwrap().unwrap();
        let citations: StreamCitations = serde_json::from_str(&first.data).unwrap();
        assert!(citations.citations.is_empty());
        assert_eq!(citations.retrieval_meta.retrieval_skipped, Some(true));
        assert_eq!(recorded_queries.lock().unwrap().len(), 1);

        server_task.abort();
    }
}
