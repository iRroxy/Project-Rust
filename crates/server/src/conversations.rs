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
