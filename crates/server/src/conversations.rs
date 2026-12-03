use crate::{
    auth::TenantContext,
    billing::{TokenReservationGuard, count_tokens, estimate_chat_reserve},
    error::{AppError, AppResult},
    rag::{
        RagOptions, StreamCitations, count_chat_input, extract_citation_indices, rag_chat_messages,
        retrieve_and_assemble_context, validate_rag_prompt,
    },
    semantic_cache::{self, CacheLookupResult, CacheRequest, CacheStatus, is_false, is_zero},
    state::AppState,
    stream::{send_reply_error, stream_reply},
    telemetry::{LlmEndpoint, LlmOutcome},
};
use ai_core::{CitationMeta, ModelSelection, ModelTier, llm::ChatMessage};
use ai_db::models::{ChatHistoryMessage, Conversation, Message};
use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{convert::Infallible, time::Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::Instrument as _;
use uuid::Uuid;

const DEFAULT_LIMIT: i64 = 50;
const MAX_LIMIT: i64 = 200;

#[derive(Deserialize)]
pub struct CreateConversationRequest {
    pub title: Option<String>,
}

/// POST /api/conversations
pub async fn create_conversation(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<CreateConversationRequest>,
) -> AppResult<(StatusCode, Json<Conversation>)> {
    let title = payload
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty());
    let conversation =
        ai_db::conversations::create_conversation(&state.db, ctx.tenant_id, title).await?;
    Ok((StatusCode::CREATED, Json(conversation)))
}

/// GET /api/conversations
pub async fn list_conversations(
    State(state): State<AppState>,
    ctx: TenantContext,
) -> AppResult<Json<Vec<Conversation>>> {
    let conversations = ai_db::conversations::list_conversations(&state.db, ctx.tenant_id).await?;
    Ok(Json(conversations))
}

/// DELETE /api/conversations/{id}
pub async fn delete_conversation(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
) -> AppResult<StatusCode> {
    if ai_db::conversations::delete_conversation(&state.db, ctx.tenant_id, id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("conversation {id} not found")))
    }
}

#[derive(Deserialize)]
pub struct MessagesQuery {
    pub limit: Option<i64>,
}

/// GET /api/conversations/{id}/messages?limit=50
pub async fn list_messages(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
    Query(query): Query<MessagesQuery>,
) -> AppResult<Json<Vec<Message>>> {
    // 会话不存在或属于其他租户要返回 404,而不是 200 + 空数组
    if ai_db::conversations::get_conversation(&state.db, ctx.tenant_id, id)
        .await?
        .is_none()
    {
        return Err(AppError::NotFound(format!("conversation {id} not found")));
    }

    let limit = query.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
    let messages = ai_db::message::get_recent_messages(&state.db, id, limit).await?;
    Ok(Json(messages))
}

#[derive(Deserialize)]
pub struct ConversationChatRequest {
    pub prompt: String,
    /// Client-generated ID for deduplicating submission of this user message.
    pub client_message_id: Option<Uuid>,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    #[serde(default)]
    pub model: Option<String>,
    /// When true, retrieves hybrid RAG context and injects `[Doc N: ...]` citations.
    #[serde(default)]
    pub use_rag: bool,
    /// Optional tuning options for RAG retrieval and context assembly.
    #[serde(default)]
    pub rag: Option<RagOptions>,
    #[serde(default)]
    pub use_cache: Option<bool>,
}

fn history_to_chat_messages(history: &[ChatHistoryMessage]) -> Vec<ChatMessage<'_>> {
    history
        .iter()
        .map(|message| ChatMessage {
            role: &message.role,
            content: &message.content,
        })
        .collect()
}

struct PreparedChat<'request> {
    selection: ModelSelection<'request>,
    history: Vec<ChatHistoryMessage>,
    has_prior_history: bool,
    rag_options: RagOptions,
    guard: TokenReservationGuard,
    reply_claim: Option<ReplyClaim>,
}

enum ChatPreparation<'request> {
    Generate(PreparedChat<'request>),
    Replay(Message),
}

struct ReplyClaim {
    db: ai_db::PgPool,
    tasks: tokio_util::task::TaskTracker,
    user_message_id: Uuid,
    client_message_id: Uuid,
    attempt_id: Uuid,
    active: bool,
}

fn reply_in_progress() -> AppError {
    AppError::Conflict("reply is already being generated; retry with the same message ID".into())
}

impl ReplyClaim {
    async fn acquire(
        state: &AppState,
        user_message_id: Uuid,
        client_message_id: Uuid,
    ) -> AppResult<Self> {
        let db = state.db.clone();
        let tasks = state.background_tasks.clone();
        // If the HTTP request ends during acquisition, the task's output still
        // owns the claim and releases it on drop.
        state
            .background_tasks
            .spawn(async move {
                let attempt_id = Uuid::new_v4();
                if !ai_db::message::claim_chat_reply(&db, user_message_id, attempt_id).await? {
                    return Err(reply_in_progress());
                }
                Ok(Self {
                    db,
                    tasks,
                    user_message_id,
                    client_message_id,
                    attempt_id,
                    active: true,
                })
            })
            .await
            .map_err(|err| AppError::Internal(err.into()))?
    }

    async fn release(&mut self) {
        if ai_db::message::release_chat_reply(&self.db, self.user_message_id, self.attempt_id)
            .await
            .is_ok()
        {
            self.active = false;
        }
    }
}

impl Drop for ReplyClaim {
    fn drop(&mut self) {
        if self.active {
            let db = self.db.clone();
            let user_message_id = self.user_message_id;
            let attempt_id = self.attempt_id;
            self.tasks.spawn(async move {
                if let Err(error) =
                    ai_db::message::release_chat_reply(&db, user_message_id, attempt_id).await
                {
                    tracing::warn!(%user_message_id, %error, "Could not release chat reply claim");
                }
            });
        }
    }
}

async fn prepare_chat<'request>(
    state: &AppState,
    ctx: &TenantContext,
    id: Uuid,
    request: &'request ConversationChatRequest,
    endpoint: LlmEndpoint,
) -> AppResult<ChatPreparation<'request>> {
    let selection = state.resolve_model_selection(request.tier, request.model.as_deref())?;
    let rag_options = request.rag.clone().unwrap_or_default();
    if request.use_rag || request.rag.is_some() {
        rag_options.validate()?;
    }

    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }
    if ai_db::conversations::get_conversation(&state.db, ctx.tenant_id, id)
        .await?
        .is_none()
    {
        return Err(AppError::NotFound(format!("conversation {id} not found")));
    }

    if request.use_rag {
        validate_rag_prompt(state, prompt)?;
    }
    let resumable_id = request
        .client_message_id
        .filter(|_| matches!(endpoint, LlmEndpoint::ConversationChat));
    let existing_user_id = if let Some(client_id) = resumable_id
        && let Some(turn) = ai_db::message::get_client_chat_turn(&state.db, id, client_id).await?
    {
        if turn.content != prompt {
            return Err(AppError::Conflict(
                "message ID was already used for a different prompt".into(),
            ));
        }
        if let Some(reply_id) = turn.reply_message_id {
            return Ok(ChatPreparation::Replay(
                ai_db::message::get_message(&state.db, reply_id).await?,
            ));
        }
        if turn.in_progress {
            return Err(reply_in_progress());
        }
        Some(turn.id)
    } else {
        None
    };
    let history_limit = DEFAULT_LIMIT - 1 + i64::from(existing_user_id.is_some());
    let mut history = ai_db::message::get_recent_chat_history(&state.db, id, history_limit).await?;
    if let Some(user_id) = existing_user_id {
        history.retain(|message| message.id != user_id);
        if history.len() == history_limit as usize {
            history.remove(0);
        }
    }
    let has_prior_history = !history.is_empty();
    let input_tokens = count_tokens(prompt)
        + history
            .iter()
            .map(|message| count_tokens(&message.content))
            .sum::<i64>();
    let guard = TokenReservationGuard::reserve(
        state,
        ctx,
        estimate_chat_reserve(input_tokens),
        Uuid::new_v4().to_string(),
        json!({ "endpoint": endpoint.as_str(), "conversation_id": id }),
    )
    .await?;
    let prepare_user = async {
        let user_id = match (existing_user_id, request.client_message_id) {
            (Some(user_id), _) => user_id,
            (None, Some(client_id)) => {
                ai_db::message::insert_user_message_once(&state.db, id, client_id, prompt)
                    .await?
                    .ok_or_else(|| AppError::Conflict("message ID already submitted".into()))?
                    .id
            }
            (None, None) => {
                ai_db::message::save_message(&state.db, id, "user", prompt, None)
                    .await?
                    .id
            }
        };
        let reply_claim = match resumable_id {
            Some(client_id) => Some(ReplyClaim::acquire(state, user_id, client_id).await?),
            None => None,
        };
        Ok((user_id, reply_claim))
    };
    let (user_id, reply_claim) = match prepare_user.await {
        Ok(prepared) => prepared,
        Err(error) => {
            guard
                .refund_best_effort(json!({ "reason": "user_message_save_failed" }))
                .await;
            return Err(error);
        }
    };
    // The RAG prompt builder appends the current user message after budgeting the history.
    if !request.use_rag {
        history.push(ChatHistoryMessage {
            id: user_id,
            role: "user".to_string(),
            content: prompt.to_string(),
        });
    }
    Ok(ChatPreparation::Generate(PreparedChat {
        selection,
        history,
        has_prior_history,
        rag_options,
        guard,
        reply_claim,
    }))
}

async fn save_assistant_reply(
    state: &AppState,
    id: Uuid,
    text: &str,
    packet: Option<&StreamCitations>,
    claim: Option<&mut ReplyClaim>,
) -> AppResult<(Message, Vec<usize>)> {
    let citation_count = packet.map_or(0, |packet| packet.citations.len());
    let referenced = extract_citation_indices(text, citation_count);
    let metadata = packet.map(|packet| {
        serde_json::json!({
            "citations": packet.citations,
            "referenced_citations": &referenced,
            "retrieval_meta": packet.retrieval_meta,
        })
    });
    let saved = if let Some(claim) = claim {
        let mut metadata = metadata.unwrap_or_else(|| json!({}));
        metadata["client_message_id"] = json!(claim.client_message_id);
        let saved = ai_db::message::save_claimed_chat_reply(
            &state.db,
            claim.user_message_id,
            claim.attempt_id,
            text,
            &metadata,
        )
        .await?
        .ok_or_else(reply_in_progress)?;
        claim.active = false;
        saved
    } else {
        ai_db::message::save_message_with_metadata(
            &state.db,
            id,
            "assistant",
            text,
            None,
            metadata.as_ref(),
        )
        .await?
    };
    Ok((saved, referenced))
}

/// POST /api/conversations/{id}/chat
#[tracing::instrument(name = "conversation.chat", skip_all, fields(rag.enabled = payload.use_rag))]
pub async fn chat(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
    Json(payload): Json<ConversationChatRequest>,
) -> AppResult<Json<Message>> {
    let started = Instant::now();
    let endpoint = LlmEndpoint::ConversationChat;
    let PreparedChat {
        selection,
        history,
        rag_options,
        guard,
        mut reply_claim,
        ..
    } = match prepare_chat(&state, &ctx, id, &payload, endpoint).await? {
        ChatPreparation::Generate(prepared) => prepared,
        ChatPreparation::Replay(reply) => return Ok(Json(reply)),
    };
    let prompt = payload.prompt.trim();
    let history_messages = history_to_chat_messages(&history);

    let usage = crate::analytics::Usage::start_at(&state, &ctx, endpoint, selection, started);
    let metrics = state.start_llm_request(endpoint, selection);
    let mut input_tokens = 0;
    let mut output_tokens = 0;
    let reply_result: AppResult<_> = async {
        let system_prompt;
        let (messages, packet) = if payload.use_rag {
            let (rag_prompt, prior_history, packet) = retrieve_and_assemble_context(
                &state,
                ctx.tenant_id,
                prompt,
                &history_messages,
                &rag_options,
            )
            .await?;
            system_prompt = rag_prompt;
            (
                rag_chat_messages(&system_prompt, prior_history, prompt),
                Some(packet),
            )
        } else {
            (history_messages, None)
        };
        input_tokens = count_chat_input(&messages);
        let reply = state.llm.chat_completion(&messages, selection).await?;
        output_tokens = count_tokens(&reply);
        let (saved, _) =
            save_assistant_reply(&state, id, &reply, packet.as_ref(), reply_claim.as_mut()).await?;
        Ok(saved)
    }
    .await;
    let result = match reply_result {
        Ok(saved) => guard
            .commit(
                input_tokens.saturating_add(output_tokens),
                json!({ "endpoint": endpoint.as_str(), "conversation_id": id,
                "input_tokens": input_tokens, "output_tokens": output_tokens }),
            )
            .await
            .map(|_| saved),
        Err(error) => {
            guard
                .refund_best_effort(json!({ "reason": "chat_failed" }))
                .await;
            if let Some(claim) = &mut reply_claim {
                claim.release().await;
            }
            Err(error)
        }
    };
    let outcome = if result.is_ok() {
        LlmOutcome::Ok
    } else {
        LlmOutcome::Error
    };
    metrics.finish(outcome, input_tokens, output_tokens);
    usage.record(&state, outcome, input_tokens, output_tokens);
    Ok(Json(result?))
}

#[derive(Serialize, Deserialize)]
struct StreamDone {
    message_id: Uuid,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    citations: Vec<CitationMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    referenced_citations: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    cache_hit: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    saved_tokens: u64,
}

/// POST /api/conversations/{id}/chat/stream
pub async fn chat_stream(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
    Json(payload): Json<ConversationChatRequest>,
) -> AppResult<Response> {
    let started = Instant::now();
    let endpoint = LlmEndpoint::ConversationChatStream;
    let ChatPreparation::Generate(PreparedChat {
        selection,
        history,
        has_prior_history,
        rag_options,
        guard,
        ..
    }) = prepare_chat(&state, &ctx, id, &payload, endpoint).await?
    else {
        unreachable!("streaming chat does not replay saved replies");
    };
    let prompt = payload.prompt.trim();
    let history_messages = history_to_chat_messages(&history);
    let mut usage = crate::analytics::Usage::start_at(&state, &ctx, endpoint, selection, started);

    let span = tracing::info_span!(
        "llm.stream",
        llm.route = endpoint.as_str(),
        rag.enabled = payload.use_rag,
        rag.chunk_count = tracing::field::Empty,
        cache.status = tracing::field::Empty,
        cache.saved_tokens = tracing::field::Empty,
    )
    .or_current();
    let lookup = semantic_cache::try_lookup(
        &state,
        CacheRequest {
            tenant_id: ctx.tenant_id,
            endpoint,
            selection,
            prompt,
            rag: payload.use_rag.then_some(&rag_options),
            use_cache: payload.use_cache,
            has_prior_history,
        },
    )
    .instrument(span.clone())
    .await;
    let (cache_status, prepared) = match lookup {
        CacheLookupResult::Hit(hit) => {
            usage.cache_status(CacheStatus::Hit);
            let packet = semantic_cache::cached_citations(&hit)?;
            let (saved, referenced_citations) = match save_assistant_reply(
                &state,
                id,
                &hit.record.response_text,
                packet.as_ref(),
                None,
            )
            .await
            {
                Ok(reply) => reply,
                Err(error) => {
                    guard
                        .refund_best_effort(json!({ "reason": "assistant_message_save_failed" }))
                        .await;
                    usage.record(&state, LlmOutcome::Error, 0, 0);
                    return Err(error);
                }
            };
            let saved_tokens = semantic_cache::saved_tokens(&hit);
            if let Err(error) = guard
                .refund(json!({
                    "reason": "semantic_cache_hit", "endpoint": endpoint.as_str(),
                    "conversation_id": id, "saved_tokens": saved_tokens,
                }))
                .await
            {
                usage.record(&state, LlmOutcome::Error, 0, 0);
                return Err(error);
            }
            state
                .telemetry
                .observe_semantic_cache(&span, endpoint, CacheStatus::Hit, saved_tokens);
            usage.record_hit(&state, &hit);
            let done = StreamDone {
                message_id: saved.id,
                citations: packet
                    .as_ref()
                    .map_or_else(Vec::new, |p| p.citations.clone()),
                referenced_citations,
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
    let setup: AppResult<_> = async {
        let system_prompt;
        let (messages, packet) = if payload.use_rag {
            let (rag_prompt, prior_history, packet) = retrieve_and_assemble_context(
                &state,
                ctx.tenant_id,
                prompt,
                &history_messages,
                &rag_options,
            )
            .await?;
            system_prompt = rag_prompt;
            (
                rag_chat_messages(&system_prompt, prior_history, prompt),
                Some(packet),
            )
        } else {
            (history_messages, None)
        };
        tracing::Span::current().record(
            "rag.chunk_count",
            packet.as_ref().map_or(0, |packet| packet.citations.len()),
        );
        let input_tokens = count_chat_input(&messages);
        let metrics = state.start_llm_request(endpoint, selection);
        match state.llm.chat_stream(&messages, selection).await {
            Ok(stream) => Ok((packet, stream, input_tokens, metrics)),
            Err(error) => {
                metrics.finish(LlmOutcome::Error, input_tokens, 0);
                Err(error.into())
            }
        }
    }
    .instrument(span.clone())
    .await;
    let (citations_packet, stream, input_tokens, mut metrics) = match setup {
        Ok(setup) => setup,
        Err(error) => {
            guard
                .refund_best_effort(json!({ "reason": "stream_setup_failed" }))
                .await;
            usage.record(&state, LlmOutcome::Error, 0, 0);
            return Err(error);
        }
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);

    let tasks = state.background_tasks.clone();
    let stream_task = async move {
        let mut output_tokens = 0;
        let mut outcome = LlmOutcome::Error;
        let reply_result: anyhow::Result<_> = async {
            let mut full_response = String::new();
            let streamed = async {
                let first_event = citations_packet
                    .as_ref()
                    .map(|packet| Event::default().event("citations").json_data(packet))
                    .transpose()?;
                stream_reply(&tx, stream, first_event, &mut full_response, || {
                    metrics.first_token();
                })
                .await
            }
            .await;
            output_tokens = count_tokens(&full_response);
            outcome = LlmOutcome::from_stream(&streamed);
            let completed = streamed?;
            if !completed {
                if !full_response.is_empty() && !full_response.ends_with('\n') {
                    full_response.push('\n');
                }
                full_response.push_str("[Interrupted]");
            }

            let (saved, referenced_citations) =
                save_assistant_reply(&state, id, &full_response, citations_packet.as_ref(), None)
                    .await?;
            Ok((saved, referenced_citations, completed))
        }
        .await;
        let result: anyhow::Result<Option<Event>> = async {
            let (saved, referenced_citations, completed) = match reply_result {
                Ok(reply) => reply,
                Err(error) => {
                    guard
                        .refund_best_effort(json!({ "reason": "stream_reply_failed" }))
                        .await;
                    return Err(error);
                }
            };
            guard
                .settle_stream(
                    &Ok(completed), input_tokens, output_tokens,
                    json!({
                        "endpoint": endpoint.as_str(), "conversation_id": id, "interrupted": !completed,
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                    }),
                )
                .await?;
            if !completed {
                return Ok(None);
            }
            semantic_cache::store_best_effort(
                &state, prepared, &saved.content, citations_packet.as_ref(), input_tokens, output_tokens,
            )
            .await;
            let citations = citations_packet.map_or_else(Vec::new, |packet| packet.citations);
            let done = Event::default().event("done").json_data(StreamDone {
                message_id: saved.id,
                citations,
                referenced_citations,
                cache_hit: false,
                saved_tokens: 0,
            })?;
            Ok(Some(done))
        }
        .await;

        if result.is_err() {
            outcome = LlmOutcome::Error;
        }
        metrics.finish(outcome, input_tokens, output_tokens);
        usage.record(&state, outcome, input_tokens, output_tokens);
        match result {
            Ok(Some(done)) => {
                let _ = tx.send(Ok(done)).await;
            }
            Ok(None) => {}
            Err(error) => {
                tracing::error!(conversation_id = %id, error = ?error, "Streaming conversation failed");
                send_reply_error(&tx).await;
            }
        }
    };
    tasks.spawn(stream_task.instrument(span));

    let sse = Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default());
    Ok((semantic_cache::cache_headers(cache_status, None), sse).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, state::AppConfig};
    use axum::{Router, body::Body, http::Request, routing::post};
    use eventsource_stream::Eventsource;
    use http_body_util::{BodyDataStream, BodyExt};
    use std::{sync::Arc, time::Duration};
    use tokio::sync::Notify;
    use tokio_stream::StreamExt;
    use tower::ServiceExt;

    fn test_app(pool: ai_db::PgPool, api_base: String, api_key: String) -> Router {
        let config = AppConfig {
            app_env: "test".to_string(),
            host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: api_base,
            llm_api_key: api_key,
            llm_model: "test".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            jwt_secret: None,
            jwt_ttl_secs: 3600,
            auth_required: false,
            embedding: crate::state::EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: String::new(),
            config_errors: Vec::new(),
        };
        build_app(AppState::new(config, pool))
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn chat_rejects_invalid_input_without_writes(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("invalid input"),
        )
        .await
        .unwrap();
        let app = test_app(pool.clone(), String::new(), String::new());
        for (path, body, expected) in [
            (
                format!("/api/conversations/{}/chat", conv.id),
                serde_json::json!({ "prompt": "   " }),
                StatusCode::BAD_REQUEST,
            ),
            (
                format!("/api/conversations/{}/chat", Uuid::nil()),
                serde_json::json!({ "prompt": "hello" }),
                StatusCode::NOT_FOUND,
            ),
            (
                format!("/api/conversations/{}/chat", conv.id),
                serde_json::json!({ "prompt": "hello", "tier": "reasoning" }),
                StatusCode::BAD_REQUEST,
            ),
            (
                format!("/api/conversations/{}/chat", conv.id),
                serde_json::json!({ "prompt": "hello", "model": "unknown-model" }),
                StatusCode::BAD_REQUEST,
            ),
            (
                format!("/api/conversations/{}/chat/stream", conv.id),
                serde_json::json!({ "prompt": "hello", "tier": "fast", "model": "test" }),
                StatusCode::BAD_REQUEST,
            ),
            (
                format!("/api/conversations/{}/chat/stream", conv.id),
                serde_json::json!({ "prompt": "hello", "use_rag": true, "rag": { "top_k": 0 } }),
                StatusCode::BAD_REQUEST,
            ),
            (
                format!("/api/conversations/{}/chat/stream", conv.id),
                serde_json::json!({ "prompt": "a".repeat(9000), "use_rag": true }),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), expected);
        }
        assert!(
            ai_db::message::get_recent_messages(&pool, conv.id, 50)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn chat_routes_reasoning_tier_to_dedicated_provider(pool: ai_db::PgPool) {
        let fast_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fast_addr = fast_listener.local_addr().unwrap();
        let fast_app = Router::new().route(
            "/chat/completions",
            post(|Json(body): Json<serde_json::Value>| async move {
                let model = body["model"].as_str().unwrap_or_default();
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "content": format!("fast-upstream:{model}") }
                    }]
                }))
            }),
        );
        let fast_task = tokio::spawn(async move {
            axum::serve(fast_listener, fast_app).await.unwrap();
        });

        let reasoning_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let reasoning_addr = reasoning_listener.local_addr().unwrap();
        let reasoning_app = Router::new().route(
            "/chat/completions",
            post(|Json(body): Json<serde_json::Value>| async move {
                let model = body["model"].as_str().unwrap_or_default();
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "content": format!("reasoning-upstream:{model}") }
                    }]
                }))
            }),
        );
        let reasoning_task = tokio::spawn(async move {
            axum::serve(reasoning_listener, reasoning_app)
                .await
                .unwrap();
        });

        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("routing"),
        )
        .await
        .unwrap();
        let config = AppConfig {
            app_env: "test".to_string(),
            host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: format!("http://{fast_addr}"),
            llm_api_key: "fast-key".to_string(),
            llm_model: "fast-model".to_string(),
            llm_reasoning_model: Some("flagship-model".to_string()),
            llm_reasoning_api_base: Some(format!("http://{reasoning_addr}")),
            llm_reasoning_api_key: Some("reasoning-key".to_string()),
            mcp_auth_token: None,
            jwt_secret: None,
            jwt_ttl_secs: 3600,
            auth_required: false,
            embedding: crate::state::EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: String::new(),
            config_errors: Vec::new(),
        };
        let app = build_app(AppState::new(config, pool.clone()));

        for (body, expected) in [
            (r#"{"prompt":"daily question"}"#, "fast-upstream:fast-model"),
            (
                r#"{"prompt":"hard problem","tier":"reasoning"}"#,
                "reasoning-upstream:flagship-model",
            ),
            (
                r#"{"prompt":"explicit model","model":"flagship-model"}"#,
                "reasoning-upstream:flagship-model",
            ),
        ] {
            let req = Request::builder()
                .method("POST")
                .uri(format!("/api/conversations/{}/chat", conv.id))
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{body}");
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let message: Message = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(message.content, expected);
        }

        fast_task.abort();
        reasoning_task.abort();
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_chat_retries_failed_turn_and_replays_reply_without_duplicate(pool: ai_db::PgPool) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let finish = Arc::new(Notify::new());
        let upstream = (calls.clone(), entered.clone(), finish.clone());
        let provider = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let (calls, entered, finish) = upstream.clone();
                async move {
                    let call = calls.fetch_add(1, Ordering::SeqCst);
                    let user_count = body["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|message| {
                            message["role"] == "user" && message["content"] == "keep this question"
                        })
                        .count();
                    if user_count != 1 || call == 0 {
                        return StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    if call == 1 {
                        entered.notify_one();
                        finish.notified().await;
                    }
                    Json(json!({ "choices": [{ "finish_reason": "stop",
                        "message": { "content": "provider recovered" } }] }))
                    .into_response()
                }
            }),
        );
        let provider_task = tokio::spawn(async move {
            axum::serve(listener, provider).await.unwrap();
        });

        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("provider failure"),
        )
        .await
        .unwrap();
        let app = test_app(
            pool.clone(),
            format!("http://{address}"),
            "local-test-only".to_string(),
        );
        let client_message_id = Uuid::new_v4();
        let request = |prompt| {
            Request::builder()
                .method("POST")
                .uri(format!("/api/conversations/{}/chat", conv.id))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"prompt": prompt, "use_rag": true, "client_message_id": client_message_id})
                        .to_string(),
                ))
                .unwrap()
        };
        let prompt = "  keep this question  ";
        let first = app.clone().oneshot(request(prompt)).await.unwrap();
        assert_eq!(first.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let after_error = ai_db::message::get_recent_messages(&pool, conv.id, 50)
            .await
            .unwrap();
        assert_eq!(after_error.len(), 1);

        let retry = tokio::spawn(app.clone().oneshot(request(prompt)));
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        let concurrent = app.clone().oneshot(request(prompt)).await.unwrap();
        assert_eq!(concurrent.status(), StatusCode::CONFLICT);
        finish.notify_one();
        let reply = retry.await.unwrap().unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        let replied: Message =
            serde_json::from_slice(&reply.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(replied.content, "provider recovered");

        let replay = app.clone().oneshot(request(prompt)).await.unwrap();
        assert_eq!(replay.status(), StatusCode::OK);
        let replayed: Message =
            serde_json::from_slice(&replay.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(replayed.id, replied.id);
        let mismatch = app.oneshot(request("a different question")).await.unwrap();
        assert_eq!(mismatch.status(), StatusCode::CONFLICT);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        provider_task.abort();

        let messages = ai_db::message::get_recent_messages(&pool, conv.id, 50)
            .await
            .unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].id, after_error[0].id);
        assert_eq!(messages[1].id, replied.id);
        assert_eq!(
            serde_json::to_value(&messages[0]).unwrap()["client_message_id"],
            json!(client_message_id)
        );
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "keep this question");
        assert_eq!(
            serde_json::to_value(&messages[1]).unwrap()["client_message_id"],
            json!(client_message_id)
        );
        let commits: i64 =
            sqlx::query_scalar("SELECT count(*) FROM token_ledger WHERE entry_type = 'commit'")
                .fetch_one(&pool)
                .await
                .unwrap();
        assert_eq!(commits, 1);
        let other_conv =
            ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
                .await
                .unwrap();
        let other = ai_db::message::insert_user_message_once(
            &pool,
            other_conv.id,
            client_message_id,
            "same client key",
        )
        .await
        .unwrap()
        .unwrap();
        assert_ne!(messages[0].id, other.id);
    }

    const FIRST_CHUNK: &str =
        "data: {\"choices\":[{\"delta\":{\"content\":\"你\\n好\\r\\n\"}}]}\n\n";
    const LAST_CHUNKS: &str =
        "data: {\"choices\":[{\"delta\":{\"content\":\"，Rust🦀\"}}]}\n\ndata: [DONE]\n\n";

    struct Provider {
        task: tokio::task::JoinHandle<()>,
        closed: Arc<Notify>,
    }

    impl Drop for Provider {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    struct BodyDropped(Arc<Notify>);

    impl Drop for BodyDropped {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }

    async fn streaming_app(
        pool: ai_db::PgPool,
        first: &'static str,
        tail: &'static str,
        gate: Option<Arc<Notify>>,
    ) -> (Router, Provider) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let closed = Arc::new(Notify::new());
        let body_closed = closed.clone();
        let provider = Router::new().route(
            "/chat/completions",
            post(move || {
                let gate = gate.clone();
                let closed = body_closed.clone();
                async move {
                    let chunks = futures_util::stream::unfold(
                        (
                            [first, tail].into_iter().enumerate(),
                            gate,
                            BodyDropped(closed),
                        ),
                        |(mut chunks, gate, dropped)| async move {
                            let (index, chunk) = chunks.next()?;
                            if index == 1
                                && let Some(gate) = &gate
                            {
                                gate.notified().await;
                            }
                            Some((Ok::<_, Infallible>(chunk), (chunks, gate, dropped)))
                        },
                    );
                    (
                        [("content-type", "text/event-stream")],
                        Body::from_stream(chunks),
                    )
                }
            }),
        );
        let task = tokio::spawn(async move {
            axum::serve(listener, provider).await.unwrap();
        });
        (
            test_app(pool, format!("http://{address}"), "local-test-only".into()),
            Provider { task, closed },
        )
    }

    fn stream_request(id: Uuid) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(format!("/api/conversations/{id}/chat/stream"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt":"  stream question  "}"#))
            .unwrap()
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn stream_emits_before_completion_and_done_confirms_saved_reply(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
            .await
            .unwrap();
        let gate = Arc::new(Notify::new());
        let (app, _provider) =
            streaming_app(pool.clone(), FIRST_CHUNK, LAST_CHUNKS, Some(gate.clone())).await;

        tokio::time::timeout(Duration::from_secs(10), async {
            let response = app.oneshot(stream_request(conv.id)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let events = BodyDataStream::new(response.into_body()).eventsource();
            tokio::pin!(events);

            let first = events.next().await.unwrap().unwrap();
            assert_eq!(first.event, "delta");
            assert_eq!(
                serde_json::from_str::<String>(&first.data).unwrap(),
                "你\n好\r\n"
            );
            let pending = ai_db::message::get_recent_messages(&pool, conv.id, 50)
                .await
                .unwrap();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].role, "user");
            assert_eq!(pending[0].content, "stream question");

            gate.notify_one();
            let second = events.next().await.unwrap().unwrap();
            assert_eq!(second.event, "delta");
            assert_eq!(
                serde_json::from_str::<String>(&second.data).unwrap(),
                "，Rust🦀"
            );
            let done = events.next().await.unwrap().unwrap();
            assert_eq!(done.event, "done");
            let done: serde_json::Value = serde_json::from_str(&done.data).unwrap();
            let saved = ai_db::message::get_recent_messages(&pool, conv.id, 50)
                .await
                .unwrap();
            assert_eq!(saved.len(), 2);
            let assistant = saved
                .iter()
                .find(|message| message.role == "assistant")
                .unwrap();
            assert_eq!(assistant.content, "你\n好\r\n，Rust🦀");
            assert_eq!(done["message_id"], assistant.id.to_string());
            assert!(events.next().await.is_none());
        })
        .await
        .expect("stream must emit before the upstream finishes");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn stream_failure_does_not_persist_partial_reply(pool: ai_db::PgPool) {
        for tail in ["", "data: not-json\n\n"] {
            let conv =
                ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
                    .await
                    .unwrap();
            let (app, _provider) = streaming_app(pool.clone(), FIRST_CHUNK, tail, None).await;
            tokio::time::timeout(Duration::from_secs(10), async {
                let response = app.oneshot(stream_request(conv.id)).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let events = BodyDataStream::new(response.into_body()).eventsource();
                tokio::pin!(events);
                let first = events.next().await.unwrap().unwrap();
                assert_eq!(first.event, "delta");
                let error = events.next().await.unwrap().unwrap();
                assert_eq!(error.event, "error");
                let error: serde_json::Value = serde_json::from_str(&error.data).unwrap();
                assert_eq!(error["error"]["code"], "INTERNAL_ERROR");
                assert!(events.next().await.is_none());
                let saved = ai_db::message::get_recent_messages(&pool, conv.id, 50)
                    .await
                    .unwrap();
                assert_eq!(saved.len(), 1);
                assert_eq!(saved[0].role, "user");
            })
            .await
            .expect("upstream failure must terminate the SSE response");
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn stream_persistence_failure_never_reports_done(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
            .await
            .unwrap();
        let gate = Arc::new(Notify::new());
        let (app, _provider) =
            streaming_app(pool.clone(), FIRST_CHUNK, LAST_CHUNKS, Some(gate.clone())).await;

        tokio::time::timeout(Duration::from_secs(10), async {
            let response = app.clone().oneshot(stream_request(conv.id)).await.unwrap();
            let events = BodyDataStream::new(response.into_body()).eventsource();
            tokio::pin!(events);
            assert_eq!(events.next().await.unwrap().unwrap().event, "delta");
            assert!(
                ai_db::conversations::delete_conversation(&pool, ai_db::DEFAULT_TENANT_ID, conv.id)
                    .await
                    .unwrap()
            );
            gate.notify_one();
            assert_eq!(events.next().await.unwrap().unwrap().event, "delta");
            let error = events.next().await.unwrap().unwrap();
            assert_eq!(error.event, "error");
            assert!(events.next().await.is_none());
        })
        .await
        .expect("failed persistence must terminate without a done event");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/analytics/overview")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let usage: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(usage["total_requests"], 1);
        assert_eq!(usage["successful_requests"], 0);
        assert_eq!(usage["error_requests"], 1);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn disconnect_drops_idle_upstream_before_persisting_interrupted_reply(
        pool: ai_db::PgPool,
    ) {
        for (first, expected, read_first) in [
            (FIRST_CHUNK, "你\n好\r\n[Interrupted]", true),
            (
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "[Interrupted]",
                false,
            ),
        ] {
            let conv =
                ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
                    .await
                    .unwrap();
            let gate = Arc::new(Notify::new());
            let (app, provider) = streaming_app(pool.clone(), first, LAST_CHUNKS, Some(gate)).await;

            tokio::time::timeout(Duration::from_secs(10), async {
                let held_connections = {
                    let response = app.oneshot(stream_request(conv.id)).await.unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let events = BodyDataStream::new(response.into_body()).eventsource();
                    tokio::pin!(events);
                    if read_first {
                        let event = events.next().await.unwrap().unwrap();
                        assert_eq!(event.event, "delta");
                        assert_eq!(
                            serde_json::from_str::<String>(&event.data).unwrap(),
                            "你\n好\r\n"
                        );
                    }

                    // Block persistence to prove upstream is dropped first.
                    let mut held =
                        Vec::with_capacity(pool.options().get_max_connections() as usize);
                    for _ in 0..pool.options().get_max_connections() {
                        held.push(pool.acquire().await.unwrap());
                    }
                    held
                };

                tokio::time::timeout(Duration::from_secs(5), provider.closed.notified())
                    .await
                    .expect("disconnect must close the idle upstream before database access");
                drop(held_connections);

                loop {
                    let history = ai_db::message::get_recent_messages(&pool, conv.id, 50)
                        .await
                        .unwrap();
                    if let Some(reply) = history.iter().find(|message| message.role == "assistant")
                    {
                        assert_eq!(history.len(), 2);
                        assert_eq!(reply.content, expected);
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("disconnect must cancel and persist without another upstream token");
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn disconnect_after_upstream_completion_keeps_full_reply(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(&pool, ai_db::DEFAULT_TENANT_ID, None)
            .await
            .unwrap();
        let gate = Arc::new(Notify::new());
        let (app, _provider) =
            streaming_app(pool.clone(), FIRST_CHUNK, LAST_CHUNKS, Some(gate.clone())).await;

        tokio::time::timeout(Duration::from_secs(10), async {
            let transaction = {
                let response = app.oneshot(stream_request(conv.id)).await.unwrap();
                let events = BodyDataStream::new(response.into_body()).eventsource();
                tokio::pin!(events);
                assert_eq!(events.next().await.unwrap().unwrap().event, "delta");

                let mut transaction = pool.begin().await.unwrap();
                sqlx::query("LOCK TABLE messages IN SHARE MODE")
                    .execute(&mut *transaction)
                    .await
                    .unwrap();
                gate.notify_one();

                // Wait until [DONE] has been consumed and the final INSERT is blocked.
                loop {
                    let waiting: bool = sqlx::query_scalar(
                        "SELECT EXISTS (SELECT 1 FROM pg_locks \
                         WHERE relation = 'messages'::regclass AND NOT granted \
                         AND database = (SELECT oid FROM pg_database \
                         WHERE datname = current_database()))",
                    )
                    .fetch_one(&pool)
                    .await
                    .unwrap();
                    if waiting {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                transaction
            };
            transaction.commit().await.unwrap();

            loop {
                let history = ai_db::message::get_recent_messages(&pool, conv.id, 50)
                    .await
                    .unwrap();
                if let Some(reply) = history.iter().find(|message| message.role == "assistant") {
                    assert_eq!(history.len(), 2);
                    assert_eq!(reply.content, "你\n好\r\n，Rust🦀");
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("a completed upstream reply must remain complete after the client disconnects");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rag_conversation_stream_emits_citations_and_persists_cited_reply(pool: ai_db::PgPool) {
        use ai_core::{
            ContextAssembler, ContextBudgetConfig, EmbeddingProvider, MockEmbeddingProvider,
        };
        use ai_db::{ChunkRepository, EMBEDDING_DIMENSIONS, NewDocumentChunk};
        use axum::response::IntoResponse;

        let provider = Arc::new(MockEmbeddingProvider::new(EMBEDDING_DIMENSIONS));
        let text = "PostgreSQL pgvector HNSW and tsvector GIN combine via RRF k=60.";
        let embedding = provider.embed_one(text).await.unwrap();
        let identity = provider.embedding_identity();
        ChunkRepository::batch_insert_chunks_with_identity(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            &[NewDocumentChunk {
                document_id: "docs/hybrid_rag.md".to_string(),
                chunk_index: 0,
                content: text.to_string(),
                metadata: serde_json::json!({
                    "file_path": "docs/hybrid_rag.md",
                    "breadcrumbs": ["RAG", "Hybrid Search"]
                }),
                content_hash: "hash-hybrid-rag".to_string(),
                token_count: 20,
                embedding,
            }],
            Some(&identity),
        )
        .await
        .unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream = Router::new().route(
            "/chat/completions",
            post(|Json(body): Json<serde_json::Value>| async move {
                let system_msg = body["messages"][0]["content"].as_str().unwrap_or_default();
                assert!(system_msg.contains("[Doc 1:"));
                let messages = body["messages"].as_array().unwrap();
                assert!(messages.iter().all(|message| message["content"].as_str().unwrap().len() < 1000));
                assert_eq!(messages.last().unwrap()["role"], "user");
                if body["stream"].as_bool() != Some(true) {
                    return Json(serde_json::json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": { "content": "Non-streamed reply [^1]." },
                        }]
                    })).into_response();
                }
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Hybrid search fuses pgvector and GIN via RRF [^1].\"}}]}\n\n",
                    "data: [DONE]\n\n"
                );
                ([("content-type", "text/event-stream")], sse).into_response()
            }),
        );
        let upstream_task = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });

        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("rag stream"),
        )
        .await
        .unwrap();
        let config = AppConfig {
            app_env: "test".to_string(),
            host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: format!("http://{addr}"),
            llm_api_key: "local-test-only".to_string(),
            llm_model: "test".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            jwt_secret: None,
            jwt_ttl_secs: 3600,
            auth_required: false,
            embedding: crate::state::EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: String::new(),
            config_errors: Vec::new(),
        };
        ai_db::message::save_message(&pool, conv.id, "user", &" x".repeat(600), None)
            .await
            .unwrap();

        let mut state = AppState::new(config, pool.clone()).with_embedding_provider(provider);
        state.context_assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(512)
                .with_reserved_response(128),
        );
        let app = build_app(state);

        let req = Request::builder()
            .method("POST")
            .uri(format!("/api/conversations/{}/chat/stream", conv.id))
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "prompt": "How does hybrid search combine pgvector and tsvector?",
                    "use_rag": true,
                    "rag": { "top_k": 3 }
                })
                .to_string(),
            ))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let events = BodyDataStream::new(resp.into_body()).eventsource();
        tokio::pin!(events);

        let first = events.next().await.unwrap().unwrap();
        assert_eq!(first.event, "citations");
        let citations_pkt: StreamCitations = serde_json::from_str(&first.data).unwrap();
        assert_eq!(citations_pkt.citations.len(), 1);
        assert_eq!(citations_pkt.citations[0].index, 1);
        assert_eq!(citations_pkt.citations[0].file_path, "docs/hybrid_rag.md");

        let delta = events.next().await.unwrap().unwrap();
        assert_eq!(delta.event, "delta");
        let text: String = serde_json::from_str(&delta.data).unwrap();
        assert!(text.contains("[^1]"));

        let done = events.next().await.unwrap().unwrap();
        assert_eq!(done.event, "done");
        let done_pkt: StreamDone = serde_json::from_str(&done.data).unwrap();
        assert_eq!(done_pkt.citations, citations_pkt.citations);
        assert_eq!(done_pkt.referenced_citations, vec![1]);

        let non_streaming = Request::builder()
            .method("POST")
            .uri(format!("/api/conversations/{}/chat", conv.id))
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "prompt": "How does hybrid search combine pgvector and tsvector?",
                    "use_rag": true
                })
                .to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(non_streaming).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(body["referenced_citations"], serde_json::json!([1]));
        assert_eq!(
            body["citations"][0]["content"],
            citations_pkt.citations[0].content
        );

        ChunkRepository::delete_chunks_by_document(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            "docs/hybrid_rag.md",
        )
        .await
        .unwrap();
        let history_request = Request::builder()
            .uri(format!("/api/conversations/{}/messages", conv.id))
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(history_request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let saved: Vec<serde_json::Value> =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(
            saved
                .iter()
                .filter(|message| message["role"] == "user")
                .all(|message| message.get("citations").is_none())
        );
        let reply = saved
            .iter()
            .find(|message| message["id"] == done_pkt.message_id.to_string())
            .unwrap();
        assert!(reply["content"].as_str().unwrap().contains("[^1]"));
        assert_eq!(
            reply["citations"][0]["chunk_id"],
            citations_pkt.citations[0].chunk_id
        );
        assert_eq!(
            reply["citations"][0]["content"],
            citations_pkt.citations[0].content
        );
        assert_eq!(reply["referenced_citations"], serde_json::json!([1]));
        assert_eq!(
            reply["retrieval_meta"]["total_context_tokens"],
            citations_pkt.retrieval_meta.total_context_tokens,
        );

        upstream_task.abort();
    }
}
