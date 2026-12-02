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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{auth::generate_api_key, build_app, tests::test_config};
    use ai_db::{DEFAULT_TENANT_ID, PgPool};
    use axum::{
        Router,
        body::Body,
        http::{Method, Request, StatusCode, header},
        routing::post,
    };
    use eventsource_stream::{Event as SseEvent, Eventsource};
    use http_body_util::{BodyDataStream, BodyExt};
    use serde_json::{Value, json};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio_stream::StreamExt;
    use tower::ServiceExt;

    const RAG_STREAM: &str = "/api/chat/rag/stream";
    const INGEST: &str = "/api/documents/ingest";
    const DOCUMENT: &str = "/api/documents/guide.md";
    const PROMPT: &str = "How does the gateway index documents?";
    const FIRST_REPLY: &str = "Guide reply 1 [^1].";

    #[derive(Default, Clone, Copy)]
    struct GatewayOptions {
        upstream_ttft_ms: u64,
        upstream_chunk_delay_ms: u64,
        echo_requested_model: bool,
        enable_reasoning: bool,
    }

    struct Gateway {
        app: Router,
        calls: Arc<AtomicUsize>,
        upstream: tokio::task::JoinHandle<()>,
    }

    impl Drop for Gateway {
        fn drop(&mut self) {
            self.upstream.abort();
        }
    }

    impl Gateway {
        async fn start(pool: PgPool) -> Self {
            Self::start_with(pool, GatewayOptions::default()).await
        }

        async fn start_with(pool: PgPool, options: GatewayOptions) -> Self {
            let calls = Arc::new(AtomicUsize::new(0));
            let upstream_calls = calls.clone();
            let upstream = Router::new().route(
                "/chat/completions",
                post(move |axum::Json(payload): axum::Json<Value>| {
                    let calls = upstream_calls.clone();
                    async move {
                        let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
                        let req_model = payload
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or("deepseek-chat")
                            .to_owned();
                        let (tx, rx) =
                            tokio::sync::mpsc::channel::<Result<axum::body::Bytes, Infallible>>(8);
                        tokio::spawn(async move {
                            if options.upstream_ttft_ms > 0 {
                                tokio::time::sleep(Duration::from_millis(options.upstream_ttft_ms))
                                    .await;
                            }
                            let chunks: Vec<String> = if options.echo_requested_model {
                                vec![format!("Reply from {req_model} #{n} [^1].")]
                            } else if options.upstream_chunk_delay_ms > 0 {
                                vec![
                                    "Guide ".to_owned(),
                                    format!("reply {n} "),
                                    "with cached ".to_owned(),
                                    "citations [^1].".to_owned(),
                                ]
                            } else {
                                vec![format!("Guide reply {n} [^1].")]
                            };
                            for (idx, piece) in chunks.into_iter().enumerate() {
                                if idx > 0 && options.upstream_chunk_delay_ms > 0 {
                                    tokio::time::sleep(Duration::from_millis(
                                        options.upstream_chunk_delay_ms,
                                    ))
                                    .await;
                                }
                                let frame = json!({
                                    "choices": [{ "delta": { "content": piece } }]
                                });
                                let line = format!("data: {frame}\n\n");
                                if tx.send(Ok(axum::body::Bytes::from(line))).await.is_err() {
                                    return;
                                }
                            }
                            let _ = tx
                                .send(Ok(axum::body::Bytes::from("data: [DONE]\n\n")))
                                .await;
                        });
                        (
                            [("content-type", "text/event-stream")],
                            Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx)),
                        )
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let mut config = test_config(None);
            config.llm_api_base = base.clone();
            config.llm_api_key = "cache-test-key".into();
            config.embedding.provider = Some("mock".into());
            if options.enable_reasoning {
                config.llm_reasoning_model = Some("deepseek-reasoner".into());
                config.llm_reasoning_api_base = Some(base);
                config.llm_reasoning_api_key = Some("cache-test-key".into());
            }
            let app = build_app(AppState::new(config, pool));
            let upstream =
                tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
            Self {
                app,
                calls,
                upstream,
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }

        async fn request(
            &self,
            method: Method,
            path: &str,
            body: Value,
            key: Option<&str>,
        ) -> Response {
            let empty_body = matches!(method, Method::GET | Method::DELETE);
            let mut request = Request::builder()
                .method(method)
                .uri(path)
                .header(header::ORIGIN, "http://localhost:3000")
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(key) = key {
                request = request.header("x-api-key", key);
            }
            let body = if empty_body {
                Body::empty()
            } else {
                Body::from(body.to_string())
            };
            self.app
                .clone()
                .oneshot(request.body(body).unwrap())
                .await
                .unwrap()
        }

        async fn ingest(&self) -> Value {
            self.ingest_doc(
                "guide.md",
                "# Gateway index\n\nThe gateway indexes documents with vector and keyword search before assembling citations.",
                None,
            )
            .await
        }

        async fn ingest_doc(&self, filename: &str, content: &str, key: Option<&str>) -> Value {
            let response = self
                .request(
                    Method::POST,
                    INGEST,
                    json!({
                        "filename": filename,
                        "content": content,
                    }),
                    key,
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap()
        }

        async fn reply(&self, path: &str, request: Value, key: Option<&str>) -> Reply {
            let response = self.request(Method::POST, path, request, key).await;
            assert_eq!(response.status(), StatusCode::OK);
            let (parts, body) = response.into_parts();
            let events: Vec<_> = BodyDataStream::new(body).eventsource().collect().await;
            Reply {
                headers: parts.headers,
                events: events.into_iter().map(Result::unwrap).collect(),
            }
        }
    }

    struct Reply {
        headers: HeaderMap,
        events: Vec<SseEvent>,
    }

    impl Reply {
        fn assert_uncached(&self, status: &str) {
            assert_eq!(self.headers[X_CACHE], status);
            assert_eq!(self.headers[X_CACHE_SAVED_TOKENS], "0");
            assert!(!self.headers.contains_key(X_CACHE_SIMILARITY));
            assert!(self.done().get("cache_hit").is_none());
            assert!(self.done().get("saved_tokens").is_none());
        }

        fn assert_hit(&self) -> u64 {
            assert_eq!(self.headers[X_CACHE], "HIT");
            assert_eq!(self.headers[X_CACHE_SIMILARITY], "1.0000");
            let saved = self.headers[X_CACHE_SAVED_TOKENS]
                .to_str()
                .unwrap()
                .parse::<u64>()
                .unwrap();
            assert!(saved > 0);
            assert_eq!(self.done()["cache_hit"], true);
            assert_eq!(self.done()["saved_tokens"], saved);
            saved
        }

        fn done(&self) -> Value {
            let event = self.events.last().unwrap();
            assert_eq!(event.event, "done");
            serde_json::from_str(&event.data).unwrap()
        }

        fn text(&self) -> String {
            self.events
                .iter()
                .filter(|event| event.event == "delta")
                .map(|event| serde_json::from_str::<String>(&event.data).unwrap())
                .collect()
        }

        fn assert_citation_replay(&self, original: &Self) {
            let names: Vec<_> = self
                .events
                .iter()
                .map(|event| event.event.as_str())
                .collect();
            assert_eq!(names, ["citations", "delta", "done"]);
            let packet: StreamCitations = serde_json::from_str(&self.events[0].data).unwrap();
            let original_packet: StreamCitations =
                serde_json::from_str(&original.events[0].data).unwrap();
            assert_eq!(packet, original_packet);
            assert_eq!(packet.citations[0].document_id, "guide.md");
            assert_eq!(self.text(), original.text());
            assert_eq!(self.done()["citations"], original.done()["citations"]);
            assert_eq!(self.done()["referenced_citations"], json!([1]));
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_replays_sse_and_exposes_cache_headers_without_upstream_http(pool: PgPool) {
        let postgres_version: String = sqlx::query_scalar("SHOW server_version")
            .fetch_one(&pool)
            .await
            .unwrap();
        let gateway = Gateway::start(pool).await;
        gateway.ingest().await;
        let miss = gateway
            .reply(RAG_STREAM, json!({ "prompt": PROMPT }), None)
            .await;
        miss.assert_uncached("MISS");
        assert_eq!(miss.text(), FIRST_REPLY);
        assert_eq!(gateway.calls(), 1);

        let replay_started = std::time::Instant::now();
        let hit = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": "  How  does the gateway\tindex documents? " }),
                None,
            )
            .await;
        eprintln!(
            "PostgreSQL {postgres_version}, local cache replay {:?}",
            replay_started.elapsed()
        );
        let saved = hit.assert_hit();
        hit.assert_citation_replay(&miss);
        assert_eq!(gateway.calls(), 1);
        let exposed = hit.headers[header::ACCESS_CONTROL_EXPOSE_HEADERS]
            .to_str()
            .unwrap();
        for name in [X_CACHE, X_CACHE_SAVED_TOKENS, X_CACHE_SIMILARITY] {
            assert!(
                exposed
                    .split(',')
                    .any(|value| value.trim() == name.as_str())
            );
        }

        let metrics = gateway
            .request(Method::GET, "/metrics", Value::Null, None)
            .await;
        assert_eq!(metrics.status(), StatusCode::OK);
        let metrics = metrics.into_body().collect().await.unwrap().to_bytes();
        let metrics = std::str::from_utf8(&metrics).unwrap();
        for status in ["hit", "miss"] {
            assert!(metrics.contains(&format!("ai_semantic_cache_requests_total{{endpoint=\"rag_chat_stream\",status=\"{status}\"}} 1\n")));
        }
        assert!(metrics.contains(&format!(
            "ai_semantic_cache_saved_tokens_total{{endpoint=\"rag_chat_stream\"}} {saved}\n"
        )));
        assert!(metrics.contains("ai_saas_llm_requests_total{endpoint=\"rag_chat_stream\",tier=\"fast\",outcome=\"ok\"} 1\n"));
        assert!(metrics.contains("ai_saas_rag_stage_duration_seconds_count{stage=\"total\"} 1\n"));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_bypasses_on_opt_out_and_prior_history_without_populating_cache(pool: PgPool) {
        let gateway = Gateway::start(pool).await;
        let opt_out = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "use_cache": false }),
                None,
            )
            .await;
        opt_out.assert_uncached("BYPASS");
        assert_eq!(gateway.calls(), 1);
        let with_history = gateway
            .reply(
                RAG_STREAM,
                json!({
                    "prompt": PROMPT, "history": [{ "role": "user", "content": "Can you help?" }]
                }),
                None,
            )
            .await;
        with_history.assert_uncached("BYPASS");
        assert_eq!(gateway.calls(), 2);
        gateway
            .reply(RAG_STREAM, json!({ "prompt": PROMPT }), None)
            .await
            .assert_uncached("MISS");
        assert_eq!(gateway.calls(), 3);
    }

    async fn new_conversation(pool: &PgPool) -> (Uuid, String) {
        let id = ai_db::conversations::create_conversation(pool, DEFAULT_TENANT_ID, None)
            .await
            .unwrap()
            .id;
        (id, format!("/api/conversations/{id}/chat/stream"))
    }

    async fn default_balance(pool: &PgPool) -> i64 {
        TenantRepository::get_tenant(pool, DEFAULT_TENANT_ID)
            .await
            .unwrap()
            .unwrap()
            .token_balance
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn first_conversation_turn_replays_and_persists_reply_with_full_refund(pool: PgPool) {
        let gateway = Gateway::start(pool.clone()).await;
        gateway.ingest().await;
        let before = default_balance(&pool).await;
        let (_, first_path) = new_conversation(&pool).await;
        let request = json!({ "prompt": PROMPT, "use_rag": true });
        let miss = gateway.reply(&first_path, request.clone(), None).await;
        miss.assert_uncached("MISS");
        assert_eq!(gateway.calls(), 1);
        let after_miss = default_balance(&pool).await;
        assert!(after_miss < before);

        let (id, second_path) = new_conversation(&pool).await;
        let hit = gateway.reply(&second_path, request.clone(), None).await;
        let saved = hit.assert_hit();
        hit.assert_citation_replay(&miss);
        assert_eq!(gateway.calls(), 1);
        assert_eq!(default_balance(&pool).await, after_miss);
        assert_eq!(i64::try_from(saved).unwrap(), before - after_miss);
        let messages = ai_db::message::get_recent_messages(&pool, id, 10)
            .await
            .unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, PROMPT);
        let assistant = &messages[1];
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.content, FIRST_REPLY);
        assert_eq!(hit.done()["message_id"], json!(assistant.id));
        let metadata = assistant.rag_metadata.as_ref().unwrap();
        assert_eq!(metadata["citations"], hit.done()["citations"]);
        assert_eq!(metadata["referenced_citations"], json!([1]));
        let ledger = TenantRepository::list_ledger(&pool, DEFAULT_TENANT_ID, 20)
            .await
            .unwrap();
        assert!(
            ledger
                .iter()
                .any(|entry| entry.metadata["reason"] == "semantic_cache_hit"
                    && entry.metadata["conversation_id"] == json!(id)
                    && entry.metadata["saved_tokens"] == saved)
        );
        gateway
            .reply(&second_path, request, None)
            .await
            .assert_uncached("BYPASS");
        assert_eq!(gateway.calls(), 2);

        let plain_request = json!({ "prompt": PROMPT });
        let (_, plain_miss_path) = new_conversation(&pool).await;
        let plain_miss = gateway
            .reply(&plain_miss_path, plain_request.clone(), None)
            .await;
        plain_miss.assert_uncached("MISS");
        assert_eq!(gateway.calls(), 3);
        let (plain_id, plain_hit_path) = new_conversation(&pool).await;
        let plain_hit = gateway.reply(&plain_hit_path, plain_request, None).await;
        plain_hit.assert_hit();
        assert_eq!(plain_hit.text(), plain_miss.text());
        assert_eq!(plain_hit.events[0].event, "delta");
        assert!(plain_hit.done().get("citations").is_none());
        assert_eq!(gateway.calls(), 3);
        let messages = ai_db::message::get_recent_messages(&pool, plain_id, 10)
            .await
            .unwrap();
        assert!(messages[1].rag_metadata.is_none());
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn document_mutations_bump_epoch_and_invalidate_cached_replies(pool: PgPool) {
        let gateway = Gateway::start(pool.clone()).await;
        let tenants = TenantRepository::new(pool);
        let initial_epoch = tenants.get_kb_epoch(DEFAULT_TENANT_ID).await.unwrap();
        let request = json!({ "prompt": PROMPT });
        gateway
            .reply(RAG_STREAM, request.clone(), None)
            .await
            .assert_uncached("MISS");
        gateway
            .reply(RAG_STREAM, request.clone(), None)
            .await
            .assert_hit();
        assert_eq!(gateway.calls(), 1);

        let ingested = gateway.ingest().await;
        assert_eq!(ingested["kb_epoch"], initial_epoch + 1);
        assert_eq!(
            tenants.get_kb_epoch(DEFAULT_TENANT_ID).await.unwrap(),
            initial_epoch + 1
        );
        let miss = gateway.reply(RAG_STREAM, request.clone(), None).await;
        miss.assert_uncached("MISS");
        assert_eq!(miss.done()["citations"][0]["document_id"], "guide.md");
        gateway
            .reply(RAG_STREAM, request.clone(), None)
            .await
            .assert_hit();
        assert_eq!(gateway.calls(), 2);

        let deleted = gateway
            .request(Method::DELETE, DOCUMENT, Value::Null, None)
            .await;
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            tenants.get_kb_epoch(DEFAULT_TENANT_ID).await.unwrap(),
            initial_epoch + 2
        );
        let miss = gateway.reply(RAG_STREAM, request, None).await;
        miss.assert_uncached("MISS");
        assert_eq!(miss.done()["citations"], json!([]));
        assert_eq!(gateway.calls(), 3);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn identical_queries_cannot_replay_another_tenants_reply_or_citations(pool: PgPool) {
        let gateway = Gateway::start(pool.clone()).await;
        let tenant_b = TenantRepository::create_tenant_with_owner(
            &pool,
            "Second tenant",
            "second-tenant",
            "owner@second.test",
            "unused-password-hash",
            100_000,
        )
        .await
        .unwrap();
        let (key, prefix, hash) = generate_api_key();
        TenantRepository::create_api_key(
            &pool,
            tenant_b.tenant.id,
            tenant_b.user.id,
            "test",
            &prefix,
            &hash,
        )
        .await
        .unwrap();
        gateway.ingest().await;
        // Both tenants must have the same epoch so that tenant isolation alone prevents the hit.
        let tenants = TenantRepository::new(pool);
        let epoch_b = tenants.bump_kb_epoch(tenant_b.tenant.id).await.unwrap();
        assert_eq!(
            tenants.get_kb_epoch(DEFAULT_TENANT_ID).await.unwrap(),
            epoch_b
        );
        let request = json!({ "prompt": PROMPT });
        gateway
            .reply(RAG_STREAM, request.clone(), None)
            .await
            .assert_uncached("MISS");
        let a = gateway.reply(RAG_STREAM, request.clone(), None).await;
        a.assert_hit();
        assert_eq!(a.text(), FIRST_REPLY);
        assert_eq!(a.done()["citations"][0]["document_id"], "guide.md");
        assert_eq!(gateway.calls(), 1);

        let b = gateway.reply(RAG_STREAM, request, Some(&key)).await;
        b.assert_uncached("MISS");
        assert_eq!(b.text(), "Guide reply 2 [^1].");
        assert_eq!(b.done()["citations"], json!([]));
        assert_eq!(gateway.calls(), 2);
    }

    fn percentile_nearest_rank(samples: &[f64], percentile: f64) -> f64 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let rank = ((percentile / 100.0) * sorted.len() as f64).ceil() as usize;
        let idx = rank.saturating_sub(1).min(sorted.len() - 1);
        sorted[idx]
    }

    async fn create_isolated_tenant_with_key(
        pool: &PgPool,
        slug: &str,
        email: &str,
    ) -> (Uuid, String) {
        let signup = TenantRepository::create_tenant_with_owner(
            pool,
            slug,
            slug,
            email,
            "unused-password-hash",
            100_000,
        )
        .await
        .unwrap();
        let (key, prefix, hash) = generate_api_key();
        TenantRepository::create_api_key(
            pool,
            signup.tenant.id,
            signup.user.id,
            "day111-bench",
            &prefix,
            &hash,
        )
        .await
        .unwrap();
        (signup.tenant.id, key)
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn semantic_cache_speedup_p50_p99_and_token_savings_baseline(pool: PgPool) {
        let gateway = Gateway::start_with(
            pool,
            GatewayOptions {
                upstream_ttft_ms: 100,
                upstream_chunk_delay_ms: 15,
                ..Default::default()
            },
        )
        .await;
        gateway.ingest().await;

        let mut llm_latencies_ms = Vec::with_capacity(10);
        for _ in 0..10 {
            let started = std::time::Instant::now();
            let reply = gateway
                .reply(
                    RAG_STREAM,
                    json!({ "prompt": PROMPT, "use_cache": false }),
                    None,
                )
                .await;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            reply.assert_uncached("BYPASS");
            llm_latencies_ms.push(elapsed_ms);
        }
        assert_eq!(gateway.calls(), 10);

        let miss = gateway
            .reply(RAG_STREAM, json!({ "prompt": PROMPT }), None)
            .await;
        miss.assert_uncached("MISS");
        assert_eq!(gateway.calls(), 11);

        let mut hit_latencies_ms = Vec::with_capacity(20);
        let mut saved_per_hit = 0_u64;
        for _ in 0..20 {
            let started = std::time::Instant::now();
            let hit = gateway
                .reply(RAG_STREAM, json!({ "prompt": PROMPT }), None)
                .await;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            saved_per_hit = hit.assert_hit();
            hit.assert_citation_replay(&miss);
            hit_latencies_ms.push(elapsed_ms);
        }
        assert_eq!(gateway.calls(), 11);

        let llm_p50 = percentile_nearest_rank(&llm_latencies_ms, 50.0);
        let llm_p99 = percentile_nearest_rank(&llm_latencies_ms, 99.0);
        let hit_p50 = percentile_nearest_rank(&hit_latencies_ms, 50.0);
        let hit_p99 = percentile_nearest_rank(&hit_latencies_ms, 99.0);
        let p50_speedup = llm_p50 / hit_p50.max(0.001);
        let p99_speedup = llm_p99 / hit_p99.max(0.001);
        eprintln!(
            "DAY111_BASELINE llm_p50_ms={llm_p50:.2} llm_p99_ms={llm_p99:.2} \
             hit_p50_ms={hit_p50:.2} hit_p99_ms={hit_p99:.2} \
             p50_speedup={p50_speedup:.2}x p99_speedup={p99_speedup:.2}x \
             saved_per_hit={saved_per_hit} upstream_calls={}",
            gateway.calls()
        );
        assert!(hit_p50 < llm_p50);
        assert!(
            p50_speedup >= 3.0,
            "expected >=3x P50 speedup, got {p50_speedup:.2}x"
        );
        assert!(hit_p99 < llm_p99);
        assert!(
            p99_speedup >= 2.0,
            "expected >=2x P99 speedup, got {p99_speedup:.2}x"
        );

        let overview_resp = gateway
            .request(
                Method::GET,
                "/api/analytics/overview?days=30",
                Value::Null,
                None,
            )
            .await;
        assert_eq!(overview_resp.status(), StatusCode::OK);
        let overview: Value = serde_json::from_slice(
            &overview_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        assert_eq!(overview["cache_hits"], 20);
        assert_eq!(overview["cache_misses"], 1);
        assert_eq!(overview["cache_bypasses"], 10);
        assert_eq!(overview["saved_tokens"], 20 * saved_per_hit);
        assert!(overview["estimated_saved_cost_micros"].as_i64().unwrap() > 0);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn zero_cross_model_tier_and_rag_scope_pollution(pool: PgPool) {
        let gateway = Gateway::start_with(
            pool,
            GatewayOptions {
                echo_requested_model: true,
                enable_reasoning: true,
                ..Default::default()
            },
        )
        .await;
        gateway.ingest().await;

        let fast_miss = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "tier": "fast" }),
                None,
            )
            .await;
        fast_miss.assert_uncached("MISS");
        assert_eq!(fast_miss.text(), "Reply from deepseek-chat #1 [^1].");
        assert_eq!(gateway.calls(), 1);

        let fast_hit = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "tier": "fast" }),
                None,
            )
            .await;
        fast_hit.assert_hit();
        assert_eq!(fast_hit.text(), "Reply from deepseek-chat #1 [^1].");
        assert_eq!(gateway.calls(), 1);

        // Reasoning tier with identical prompt MUST miss and never reuse fast tier output.
        let reasoning_miss = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "tier": "reasoning" }),
                None,
            )
            .await;
        reasoning_miss.assert_uncached("MISS");
        assert_eq!(
            reasoning_miss.text(),
            "Reply from deepseek-reasoner #2 [^1]."
        );
        assert_eq!(gateway.calls(), 2);

        let reasoning_hit = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "tier": "reasoning" }),
                None,
            )
            .await;
        reasoning_hit.assert_hit();
        assert_eq!(
            reasoning_hit.text(),
            "Reply from deepseek-reasoner #2 [^1]."
        );
        assert_eq!(gateway.calls(), 2);

        // Explicit model name hits fast tier cleanly without calling upstream.
        let explicit_fast = gateway
            .reply(
                RAG_STREAM,
                json!({ "prompt": PROMPT, "model": "deepseek-chat" }),
                None,
            )
            .await;
        explicit_fast.assert_hit();
        assert_eq!(explicit_fast.text(), "Reply from deepseek-chat #1 [^1].");
        assert_eq!(gateway.calls(), 2);

        // Changing RAG scope (document filter / top_k) MUST miss cleanly.
        let scoped_miss = gateway
            .reply(
                RAG_STREAM,
                json!({
                    "prompt": PROMPT,
                    "tier": "fast",
                    "rag": { "document_id": "guide.md", "top_k": 2 }
                }),
                None,
            )
            .await;
        scoped_miss.assert_uncached("MISS");
        assert_eq!(scoped_miss.text(), "Reply from deepseek-chat #3 [^1].");
        assert_eq!(gateway.calls(), 3);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn zero_cross_tenant_and_document_update_pollution_matrix(pool: PgPool) {
        let gateway = Gateway::start(pool.clone()).await;
        let (_tenant_a, key_a) =
            create_isolated_tenant_with_key(&pool, "bench-a", "bench-a@test.local").await;
        let (_tenant_b, key_b) =
            create_isolated_tenant_with_key(&pool, "bench-b", "bench-b@test.local").await;
        let (_tenant_c, key_c) =
            create_isolated_tenant_with_key(&pool, "bench-c", "bench-c@test.local").await;

        gateway
            .ingest_doc(
                "doc-a.md",
                "# Tenant A\n\nHow does the gateway index documents for tenant A alpha corpus?",
                Some(&key_a),
            )
            .await;
        gateway
            .ingest_doc(
                "doc-b.md",
                "# Tenant B\n\nHow does the gateway index documents for tenant B beta corpus?",
                Some(&key_b),
            )
            .await;

        let req = json!({ "prompt": PROMPT });
        let a_miss = gateway.reply(RAG_STREAM, req.clone(), Some(&key_a)).await;
        a_miss.assert_uncached("MISS");
        assert_eq!(a_miss.done()["citations"][0]["document_id"], "doc-a.md");

        let b_miss = gateway.reply(RAG_STREAM, req.clone(), Some(&key_b)).await;
        b_miss.assert_uncached("MISS");
        assert_eq!(b_miss.done()["citations"][0]["document_id"], "doc-b.md");

        let c_miss = gateway.reply(RAG_STREAM, req.clone(), Some(&key_c)).await;
        c_miss.assert_uncached("MISS");
        assert_eq!(c_miss.done()["citations"], json!([]));
        assert_eq!(gateway.calls(), 3);

        // Interleave 16 concurrent HIT requests across Tenant A and Tenant B.
        let mut joins = tokio::task::JoinSet::new();
        for idx in 0..16 {
            let app = gateway.app.clone();
            let key = if idx % 2 == 0 {
                key_a.clone()
            } else {
                key_b.clone()
            };
            let expected_doc = if idx % 2 == 0 { "doc-a.md" } else { "doc-b.md" };
            let expected_text = if idx % 2 == 0 {
                a_miss.text()
            } else {
                b_miss.text()
            };
            joins.spawn(async move {
                let request = Request::builder()
                    .method(Method::POST)
                    .uri(RAG_STREAM)
                    .header(header::ORIGIN, "http://localhost:3000")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("x-api-key", &key)
                    .body(Body::from(json!({ "prompt": PROMPT }).to_string()))
                    .unwrap();
                let resp = app.oneshot(request).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let (parts, body) = resp.into_parts();
                let events: Vec<_> = BodyDataStream::new(body)
                    .eventsource()
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .map(Result::unwrap)
                    .collect();
                let reply = Reply {
                    headers: parts.headers,
                    events,
                };
                reply.assert_hit();
                assert_eq!(reply.text(), expected_text);
                assert_eq!(reply.done()["citations"][0]["document_id"], expected_doc);
            });
        }
        while let Some(res) = joins.join_next().await {
            res.unwrap();
        }
        assert_eq!(gateway.calls(), 3);

        // Update Tenant A's document -> invalidates ONLY Tenant A while Tenant B keeps hitting.
        gateway
            .ingest_doc(
                "doc-a.md",
                "# Tenant A v2\n\nHow does the gateway index documents after epoch bump?",
                Some(&key_a),
            )
            .await;

        let a_after = gateway.reply(RAG_STREAM, req.clone(), Some(&key_a)).await;
        a_after.assert_uncached("MISS");
        assert_eq!(gateway.calls(), 4);

        let b_after = gateway.reply(RAG_STREAM, req, Some(&key_b)).await;
        b_after.assert_hit();
        assert_eq!(b_after.text(), b_miss.text());
        assert_eq!(b_after.done()["citations"][0]["document_id"], "doc-b.md");
        assert_eq!(gateway.calls(), 4);
    }
}
