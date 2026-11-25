use crate::{
    error::{AppError, AppResult},
    state::AppState,
};
use ai_core::{
    AssembledContext, CitationMeta, ContextAssembler, DEFAULT_RRF_K, EmbeddingProvider,
    HybridSearchError, HybridSearchRequest, HybridSearchResult, HybridSearchService,
    KeywordRetriever, KeywordSearchParams, ModelTier, RetrievedChunk, VectorRetriever,
    VectorSearchParams, llm::ChatMessage, provider::BoxFuture,
};
use ai_db::{ChunkRepository, KeywordChunk, PgPool, SimilarChunk};
use axum::{
    Json,
    extract::State,
    response::{
        Sse,
        sse::{Event, KeepAlive},
    },
};
use serde::{Deserialize, Serialize};
use std::{convert::Infallible, sync::Arc};
use tokio::sync::mpsc;
use tokio_stream::{Stream, StreamExt, wrappers::ReceiverStream};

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
}

impl PgVectorRetriever {
    pub fn new(db: PgPool) -> Self {
        Self { db }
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
                &params.query_vector,
                params.limit,
                params.min_similarity,
                params.document_id.as_deref(),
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
}

impl PgKeywordRetriever {
    pub fn new(db: PgPool) -> Self {
        Self { db }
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
    HybridSearchService::new(
        embeddings,
        Arc::new(PgVectorRetriever::new(db.clone())),
        Arc::new(PgKeywordRetriever::new(db)),
    )
    .with_partial_results(true)
}

/// Tuning parameters for RAG hybrid retrieval and context assembly.
#[derive(Debug, Clone, Deserialize)]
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
}

impl Default for RagOptions {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_RAG_TOP_K,
            min_similarity: 0.0,
            document_id: None,
            max_context_tokens: None,
            rrf_k: DEFAULT_RRF_K,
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
    pub total_context_tokens: usize,
    pub available_context_budget: usize,
    pub dropped_chunks: usize,
    pub truncated_chunks: usize,
    pub vector_candidates: usize,
    pub keyword_candidates: usize,
    pub retrieval_time_ms: f64,
}

impl StreamCitations {
    pub fn from_rag(search: &HybridSearchResult, assembled: &AssembledContext) -> Self {
        Self {
            citations: assembled.citations.clone(),
            total_context_tokens: assembled.total_context_tokens,
            available_context_budget: assembled.available_context_budget,
            dropped_chunks: assembled.dropped_chunks,
            truncated_chunks: assembled.truncated_chunks,
            vector_candidates: search.vector_candidate_count,
            keyword_candidates: search.keyword_candidate_count,
            retrieval_time_ms: search.total_time_ms,
        }
    }
}

/// Execute dual-channel hybrid retrieval + RRF fusion + token-budget aware context assembly.
pub async fn retrieve_and_assemble_context(
    state: &AppState,
    query: &str,
    prior_history: &[ChatMessage<'_>],
    options: &RagOptions,
) -> AppResult<(HybridSearchResult, AssembledContext)> {
    options.validate()?;

    let channel_limit = options
        .top_k
        .saturating_mul(2)
        .clamp(DEFAULT_RAG_CHANNEL_LIMIT, ai_db::MAX_SEARCH_LIMIT);

    let mut search_req = HybridSearchRequest::new(query)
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

    let search_result = state
        .hybrid_search
        .search_rrf(search_req, options.rrf_k, options.top_k)
        .await?;

    let assembled = if let Some(max_context_tokens) = options.max_context_tokens {
        let mut config = state.context_assembler.config().clone();
        config.max_context_tokens = Some(max_context_tokens);
        let assembler = ContextAssembler::new(config);
        let history_tokens = assembler.count_messages_tokens(prior_history);
        assembler.assemble(query, history_tokens, &search_result.hits)
    } else {
        let history_tokens = state.context_assembler.count_messages_tokens(prior_history);
        state
            .context_assembler
            .assemble(query, history_tokens, &search_result.hits)
    };

    tracing::debug!(
        vector_candidates = search_result.vector_candidate_count,
        keyword_candidates = search_result.keyword_candidate_count,
        citations = assembled.citations.len(),
        context_tokens = assembled.total_context_tokens,
        budget = assembled.available_context_budget,
        dropped_chunks = assembled.dropped_chunks,
        truncated_chunks = assembled.truncated_chunks,
        retrieval_time_ms = search_result.total_time_ms,
        "Assembled RAG prompt context"
    );

    Ok((search_result, assembled))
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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RagStreamDone {
    pub citations: Vec<CitationMeta>,
    pub referenced_citations: Vec<usize>,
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
    Json(payload): Json<RagStreamRequest>,
) -> AppResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    let prompt = payload.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }
    if prompt.len() > MAX_RAG_QUERY_BYTES {
        return Err(AppError::BadRequest(format!(
            "prompt exceeds maximum length of {MAX_RAG_QUERY_BYTES} bytes"
        )));
    }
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
    let prior_history: Vec<ChatMessage<'_>> = payload
        .history
        .iter()
        .map(|turn| ChatMessage {
            role: turn.role.as_str(),
            content: turn.content.as_str(),
        })
        .collect();

    let (search_result, assembled) =
        retrieve_and_assemble_context(&state, prompt, &prior_history, &payload.rag).await?;

    let mut llm_messages = Vec::with_capacity(prior_history.len() + 2);
    llm_messages.push(ChatMessage {
        role: "system",
        content: assembled.system_prompt.as_str(),
    });
    llm_messages.extend(prior_history);
    llm_messages.push(ChatMessage {
        role: "user",
        content: prompt,
    });

    let citations_event_payload = StreamCitations::from_rag(&search_result, &assembled);
    let citations = assembled.citations;
    let stream = state.llm.chat_stream(&llm_messages, selection).await?;

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);

    tokio::spawn(async move {
        let result: anyhow::Result<()> = async {
            let citations_event = Event::default()
                .event("citations")
                .json_data(&citations_event_payload)?;
            if tx.send(Ok(citations_event)).await.is_err() {
                return Ok(());
            }

            let mut full_response = String::new();
            let completed = {
                let mut stream = stream;
                loop {
                    let next = tokio::select! {
                        biased;
                        _ = tx.closed() => break false,
                        next = stream.next() => next,
                    };
                    let Some(chunk) = next else {
                        break true;
                    };
                    let chunk = chunk?;
                    full_response.push_str(&chunk);
                    let event = Event::default().event("delta").json_data(&chunk)?;
                    if tx.send(Ok(event)).await.is_err() {
                        break false;
                    }
                }
            };

            if !completed {
                return Ok(());
            }

            let referenced_citations = extract_citation_indices(&full_response, citations.len());
            let done = Event::default().event("done").json_data(RagStreamDone {
                citations,
                referenced_citations,
            })?;
            let _ = tx.send(Ok(done)).await;
            Ok(())
        }
        .await;

        if let Err(error) = result {
            tracing::error!(error = ?error, "Streaming RAG chat failed");
            let error = Event::default().event("error").data(
                r#"{"error":{"code":"INTERNAL_ERROR","message":"Unable to complete streaming reply"}}"#,
            );
            let _ = tx.send(Ok(error)).await;
        }
    });

    Ok(Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()))
}

#[cfg(test)]
mod tests {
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

    fn sample_chunk(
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
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base,
            llm_api_key,
            llm_model: "test-rag-model".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            embedding: EmbeddingConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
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

    #[tokio::test]
    async fn rag_chat_stream_emits_citations_first_injects_doc_tags_and_tracks_inline_markers() {
        let captured_request = Arc::new(Mutex::new(None::<serde_json::Value>));
        let capture_clone = Arc::clone(&captured_request);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let upstream = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let capture = Arc::clone(&capture_clone);
                async move {
                    *capture.lock().unwrap() = Some(body);
                    let sse_body = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"RRF merges vector and keyword ranks [^1] \"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"while pgvector HNSW accelerates ANN lookup [^2].\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    ([("content-type", "text/event-stream")], sse_body)
                }
            }),
        );
        let server_task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });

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

        let hybrid = HybridSearchService::new(
            Arc::new(MockEmbeddingProvider::new(ai_db::EMBEDDING_DIMENSIONS)),
            Arc::new(StaticVectorRetriever {
                hits: vec![chunk_rrf.clone(), chunk_hnsw.clone()],
            }),
            Arc::new(StaticKeywordRetriever {
                hits: vec![chunk_rrf.clone()],
            }),
        );

        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let state = AppState::new(
            test_config(format!("http://{addr}"), "test-rag-key".to_string()),
            db,
        )
        .with_hybrid_search(hybrid);

        let app = build_app(state);

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "How do RRF and pgvector HNSW work together?",
                    "rag": { "top_k": 4 }
                })
                .to_string(),
            ))
            .unwrap();

        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let events = BodyDataStream::new(response.into_body()).eventsource();
        tokio::pin!(events);

        // 1. First SSE packet MUST be `event: citations` with structured CitationMeta items.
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

        // 2. Subsequent packets are `event: delta`.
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

        // 3. Terminal `event: done` confirms both citations and inline referenced_citations.
        let done = done_payload.expect("stream must emit terminal done event");
        assert_eq!(done.citations, citations_payload.citations);
        assert_eq!(done.referenced_citations, vec![1, 2]);
        for idx in &done.referenced_citations {
            assert!(
                done.citations.iter().any(|c| c.index == *idx),
                "referenced marker [^{idx}] must resolve to a CitationMeta entry"
            );
        }

        // 4. Verify the upstream LLM actually received the injected `[Doc 1: ...]` & `[Doc 2: ...]` system prompt.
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
        assert_eq!(messages[1]["role"], "user");

        server_task.abort();
    }
}
