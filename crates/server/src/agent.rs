use crate::{
    agent_memory::AgentMemoryOptions,
    auth::TenantContext,
    billing::{
        TokenReservationGuard, count_tokens, estimate_agent_reserve, estimate_approve_reserve,
    },
    error::{AppError, AppResult},
    state::AppState,
    stream::send_reply_error,
    telemetry::{LlmEndpoint, LlmOutcome},
};
use ai_agent::planner::PlanProgress;
use ai_agent::{
    AgentLoopEvent, AgentState, DEFAULT_MAX_CONSECUTIVE_FAILURES, DEFAULT_MAX_REFLECTIONS,
    DEFAULT_MAX_STEPS, DocumentChunkEntry, DocumentChunkPage, DocumentChunkStore, ExecutionPlan,
    PlanAndExecuteEngine, PlanExecutionConfig, PlanExecutionOutcome, StepExecutionStatus,
    ToolCallRecord, ToolCallStatus, ToolExecutionError, ToolLoopConfig, ToolLoopError,
    ToolLoopExecutor, ToolRegistry, register_builtin_knowledge_tools,
};
use ai_core::{AgentMessage, HybridSearchService, ModelTier, provider::BoxFuture};
use ai_db::{
    AgentApprovalRecord, AgentRunDetail, AgentRunRecord, AgentRunRepository, AgentStepRecord,
    ChunkRepository, NewAgentApproval, NewAgentRun, NewAgentStep, PgPool, TenantRepository,
};
use axum::{
    Json,
    extract::{Path, State},
    response::{
        Sse,
        sse::{Event, KeepAlive},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashMap, convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::mpsc;
use tokio_stream::{
    Stream,
    wrappers::{ReceiverStream, UnboundedReceiverStream},
};
use tracing::{Instrument as _, Span, field::Empty};
use uuid::Uuid;

pub const MAX_AGENT_PROMPT_BYTES: usize = 16 * 1024;
pub const MAX_AGENT_HISTORY_MESSAGES: usize = 40;
pub const MAX_AGENT_STEPS: usize = 12;
pub const MAX_AGENT_CONSECUTIVE_FAILURES: usize = 5;
pub const MIN_AGENT_TOOL_TIMEOUT_MS: u64 = 500;
pub const MAX_AGENT_TOOL_TIMEOUT_MS: u64 = 60_000;

const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "You are a helpful engineering and knowledge assistant. \
When questions require facts from indexed documents, chunk inspections, or source code AST analysis, \
call the registered tools before answering accurately and concisely.";

/// PostgreSQL-backed read-only [`DocumentChunkStore`] adapter for built-in agent tools.
#[derive(Clone)]
pub struct PgDocumentChunkStore {
    db: PgPool,
    tenant_id: Uuid,
}

impl PgDocumentChunkStore {
    pub fn new_for_tenant(db: PgPool, tenant_id: Uuid) -> Self {
        Self { db, tenant_id }
    }
}

impl DocumentChunkStore for PgDocumentChunkStore {
    fn list_chunks<'a>(
        &'a self,
        document_id: &'a str,
        offset: usize,
        limit: usize,
    ) -> BoxFuture<'a, Result<DocumentChunkPage, ToolExecutionError>> {
        Box::pin(async move {
            let rows =
                ChunkRepository::list_chunks_by_document(&self.db, self.tenant_id, document_id)
                    .await
                    .map_err(|err| {
                        ToolExecutionError::Recoverable(format!(
                            "failed to list chunks for '{document_id}': {err}"
                        ))
                    })?;

            let total_chunks = rows.len();
            let slice = if offset >= total_chunks || limit == 0 {
                &[]
            } else {
                let end = offset.saturating_add(limit).min(total_chunks);
                &rows[offset..end]
            };

            let chunks = slice
                .iter()
                .map(|row| DocumentChunkEntry {
                    id: row.id.to_string(),
                    document_id: row.document_id.clone(),
                    chunk_index: row.chunk_index,
                    content: row.content.clone(),
                    metadata: row.metadata.clone(),
                    content_hash: row.content_hash.clone(),
                    token_count: row.token_count,
                })
                .collect();

            Ok(DocumentChunkPage {
                document_id: document_id.to_string(),
                total_chunks,
                offset,
                limit,
                chunks,
            })
        })
    }
}

/// Build the default read-only [`ToolRegistry`] wired into [`AppState`].
pub fn build_agent_tool_registry(
    hybrid_search: Arc<HybridSearchService>,
    db: PgPool,
) -> ToolRegistry {
    build_agent_tool_registry_for_tenant(hybrid_search, db, ai_db::DEFAULT_TENANT_ID)
}

/// Build a tenant-scoped read-only [`ToolRegistry`].
pub fn build_agent_tool_registry_for_tenant(
    hybrid_search: Arc<HybridSearchService>,
    db: PgPool,
    tenant_id: Uuid,
) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    let chunk_store: Arc<dyn DocumentChunkStore> =
        Arc::new(PgDocumentChunkStore::new_for_tenant(db, tenant_id));
    register_builtin_knowledge_tools(&mut registry, Some(hybrid_search), Some(chunk_store))
        .expect("built-in knowledge tools must always register cleanly");
    registry
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentHistoryMessage {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize)]
pub struct AgentChatStreamRequest {
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub history: Vec<AgentHistoryMessage>,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_steps: Option<usize>,
    #[serde(default)]
    pub max_consecutive_failures: Option<usize>,
    #[serde(default)]
    pub tool_timeout_ms: Option<u64>,
    #[serde(default)]
    memory: Option<AgentMemoryOptions>,
}

#[derive(Serialize)]
struct SseToolCallPayload {
    step: usize,
    call_id: String,
    tool_name: String,
    arguments_raw: String,
}

#[derive(Serialize)]
struct SseToolResultPayload {
    step: usize,
    call_id: String,
    tool_name: String,
    status: ToolCallStatus,
    output_preview: String,
    duration_ms: u64,
}

#[derive(Serialize)]
struct SseAgentDonePayload {
    steps: usize,
    trace: Vec<ToolCallRecord>,
}

#[derive(Serialize)]
struct SseAgentErrorEnvelope {
    error: SseAgentErrorDetail,
}

#[derive(Serialize)]
struct SseAgentErrorDetail {
    code: &'static str,
    message: String,
}

fn build_agent_messages(
    prompt: &str,
    system_prompt: Option<&str>,
    history: &[AgentHistoryMessage],
) -> AppResult<Vec<AgentMessage>> {
    if history.len() > MAX_AGENT_HISTORY_MESSAGES {
        return Err(AppError::BadRequest(format!(
            "history cannot exceed {MAX_AGENT_HISTORY_MESSAGES} messages"
        )));
    }

    let sys = system_prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_AGENT_SYSTEM_PROMPT);

    let mut messages = Vec::with_capacity(history.len() + 2);
    messages.push(AgentMessage::system(sys));

    for (idx, turn) in history.iter().enumerate() {
        let content = turn.content.trim();
        if content.is_empty() {
            return Err(AppError::BadRequest(format!(
                "history[{idx}].content cannot be empty"
            )));
        }
        match turn.role.as_str() {
            "user" => messages.push(AgentMessage::user(content)),
            "assistant" => messages.push(AgentMessage::assistant_text(content)),
            other => {
                return Err(AppError::BadRequest(format!(
                    "history[{idx}].role must be 'user' or 'assistant', got '{other}'"
                )));
            }
        }
    }

    messages.push(AgentMessage::user(prompt));
    Ok(messages)
}

fn validate_loop_config(payload: &AgentChatStreamRequest) -> AppResult<ToolLoopConfig> {
    let max_steps = payload.max_steps.unwrap_or(DEFAULT_MAX_STEPS);
    if !(1..=MAX_AGENT_STEPS).contains(&max_steps) {
        return Err(AppError::BadRequest(format!(
            "max_steps must be between 1 and {MAX_AGENT_STEPS}"
        )));
    }

    let max_failures = payload
        .max_consecutive_failures
        .unwrap_or(DEFAULT_MAX_CONSECUTIVE_FAILURES);
    if !(1..=MAX_AGENT_CONSECUTIVE_FAILURES).contains(&max_failures) {
        return Err(AppError::BadRequest(format!(
            "max_consecutive_failures must be between 1 and {MAX_AGENT_CONSECUTIVE_FAILURES}"
        )));
    }

    let mut config = ToolLoopConfig::new()
        .with_max_steps(max_steps)
        .with_max_consecutive_failures(max_failures);

    if let Some(timeout_ms) = payload.tool_timeout_ms {
        if !(MIN_AGENT_TOOL_TIMEOUT_MS..=MAX_AGENT_TOOL_TIMEOUT_MS).contains(&timeout_ms) {
            return Err(AppError::BadRequest(format!(
                "tool_timeout_ms must be between {MIN_AGENT_TOOL_TIMEOUT_MS} and {MAX_AGENT_TOOL_TIMEOUT_MS}"
            )));
        }
        config = config.with_tool_timeout(Duration::from_millis(timeout_ms));
    }

    Ok(config)
}

async fn forward_agent_event(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    event: AgentLoopEvent,
) -> bool {
    let sse = match event {
        AgentLoopEvent::ToolCall {
            step,
            call_id,
            tool_name,
            arguments_raw,
        } => Event::default()
            .event("tool_call")
            .json_data(SseToolCallPayload {
                step,
                call_id,
                tool_name,
                arguments_raw,
            }),
        AgentLoopEvent::ToolResult {
            step,
            call_id,
            tool_name,
            status,
            output_preview,
            duration_ms,
        } => Event::default()
            .event("tool_result")
            .json_data(SseToolResultPayload {
                step,
                call_id,
                tool_name,
                status,
                output_preview,
                duration_ms,
            }),
        AgentLoopEvent::FinalAnswer { .. } => return true,
    };

    let Ok(frame) = sse else {
        return true;
    };
    tx.send(Ok(frame)).await.is_ok()
}

fn error_code_and_message(err: &ToolLoopError) -> (&'static str, String) {
    match err {
        ToolLoopError::MaxStepsExceeded { .. } => ("MAX_STEPS_EXCEEDED", err.to_string()),
        ToolLoopError::ConsecutiveToolFailures { .. } => {
            ("CONSECUTIVE_TOOL_FAILURES", err.to_string())
        }
        ToolLoopError::ToolFailed { .. } => ("TOOL_FAILED", err.to_string()),
        ToolLoopError::LlmError(_) => ("LLM_ERROR", err.to_string()),
        ToolLoopError::EmptyMessages | ToolLoopError::EmptyFinalAnswer => {
            ("AGENT_ERROR", err.to_string())
        }
    }
}

fn count_agent_messages(messages: &[AgentMessage]) -> i64 {
    messages
        .iter()
        .map(|message| match message {
            AgentMessage::System { content }
            | AgentMessage::User { content }
            | AgentMessage::Tool { content, .. } => count_tokens(content),
            AgentMessage::Assistant {
                content,
                tool_calls,
            } => {
                content.as_deref().map_or(0, count_tokens)
                    + tool_calls
                        .iter()
                        .map(|call| {
                            count_tokens(&call.function.name)
                                + count_tokens(&call.function.arguments)
                        })
                        .sum::<i64>()
            }
        })
        .sum()
}

/// POST /api/agent/chat/stream — Executes the multi-turn tool-calling loop and streams
/// `tool_call`, `tool_result`, `delta`, and `done` (or `error`) SSE events, cancelling any
/// in-flight tool execution immediately if the client disconnects.
pub async fn agent_chat_stream(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<AgentChatStreamRequest>,
) -> AppResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    let prompt = payload.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }
    if prompt.len() > MAX_AGENT_PROMPT_BYTES {
        return Err(AppError::BadRequest(format!(
            "prompt cannot exceed {MAX_AGENT_PROMPT_BYTES} bytes"
        )));
    }

    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let owned_model_selection = match selection {
        ai_core::ModelSelection::Default => OwnedSelection::Default,
        ai_core::ModelSelection::Tier(tier) => OwnedSelection::Tier(tier),
        ai_core::ModelSelection::Model(model) => OwnedSelection::Model(model.to_string()),
    };

    let config = validate_loop_config(&payload)?;
    let mut messages =
        build_agent_messages(prompt, payload.system_prompt.as_deref(), &payload.history)?;
    let memory = payload
        .memory
        .map(AgentMemoryOptions::validate)
        .transpose()?;

    let endpoint = LlmEndpoint::AgentChatStream;
    let usage = crate::analytics::Usage::start(&state, &ctx, endpoint, selection);
    let guard = TokenReservationGuard::reserve(
        &state,
        &ctx,
        estimate_agent_reserve(count_agent_messages(&messages)),
        Uuid::new_v4().to_string(),
        json!({ "endpoint": endpoint.as_str() }),
    )
    .await?;
    let tenant_id = ctx.tenant_id;
    let span = tracing::info_span!(
        "agent.execute",
        agent.mode = "tool_loop",
        llm.route = endpoint.as_str(),
        agent.max_steps = config.max_steps,
        agent.step_count = Empty,
    )
    .or_current();
    let executor = ToolLoopExecutor::new(
        Arc::clone(&state.llm),
        state.agent_tools_for_tenant(tenant_id),
        config,
    );
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);

    let tasks = state.background_tasks.clone();
    let stream_task = async move {
        let model_sel = owned_model_selection.as_selection();
        if let Some(memory) = &memory {
            tokio::select! {
                _ = tx.closed() => {
                    guard.refund_best_effort(json!({ "reason": "client_disconnected" })).await;
                    return;
                }
                _ = memory.recall(&state, tenant_id, &mut messages) => {}
            }
        }
        let original_messages = messages.len();
        let input_tokens = count_agent_messages(&messages);
        let mut metrics = state.start_llm_request(endpoint, model_sel);
        let loop_result = async {
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentLoopEvent>();
            let mut exec_fut =
                Box::pin(executor.run_with_events(messages, model_sel, Some(&ev_tx)));

            let result = loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => return None,
                    Some(ev) = ev_rx.recv() => {
                        if !forward_agent_event(&tx, ev).await {
                            return None;
                        }
                    }
                    res = &mut exec_fut => break res,
                }
            };
            while let Ok(ev) = ev_rx.try_recv() {
                if !forward_agent_event(&tx, ev).await {
                    return None;
                }
            }
            (!tx.is_closed()).then_some(result)
        }
        .await;

        let Some(loop_result) = loop_result else {
            metrics.finish(LlmOutcome::Interrupted, input_tokens, 0);
            usage.record(&state, LlmOutcome::Interrupted, input_tokens, 0);
            tracing::info!("Agent SSE client disconnected");
            guard
                .refund_best_effort(json!({ "reason": "client_disconnected" }))
                .await;
            return;
        };

        match loop_result {
            Ok(result) => {
                Span::current().record("agent.step_count", result.steps);
                // The tool loop yields its final answer as a single assistant delta.
                if !result.answer.is_empty() {
                    metrics.first_token();
                }
                // The transcript includes the final answer and full tool outputs.
                let actual_tokens = count_agent_messages(&result.messages);
                let tool_tokens: i64 = result
                    .messages
                    .iter()
                    .skip(original_messages)
                    .filter_map(|message| match message {
                        AgentMessage::Tool { content, .. } => Some(count_tokens(content)),
                        _ => None,
                    })
                    .sum();
                let input_tokens = input_tokens + tool_tokens;
                let output_tokens = actual_tokens - input_tokens;
                if let Ok(delta_event) = Event::default().event("delta").json_data(&result.answer)
                    && tx.send(Ok(delta_event)).await.is_err()
                {
                    metrics.finish(LlmOutcome::Interrupted, input_tokens, output_tokens);
                    usage.record(&state, LlmOutcome::Interrupted, input_tokens, output_tokens);
                    guard
                        .refund_best_effort(json!({ "reason": "client_disconnected" }))
                        .await;
                    return;
                }
                metrics.finish(LlmOutcome::Ok, input_tokens, output_tokens);
                usage.record(&state, LlmOutcome::Ok, input_tokens, output_tokens);
                if let Some(memory) = &memory {
                    tokio::select! {
                        _ = tx.closed() => {},
                        _ = memory.archive(&state, tenant_id, payload.prompt.trim(), model_sel) => {}
                    }
                }
                if let Err(error) = guard
                    .commit(actual_tokens, json!({ "endpoint": endpoint.as_str() }))
                    .await
                {
                    tracing::error!(%error, "Could not settle agent chat tokens");
                    send_reply_error(&tx).await;
                    return;
                }
                if let Ok(done_event) =
                    Event::default()
                        .event("done")
                        .json_data(SseAgentDonePayload {
                            steps: result.steps,
                            trace: result.trace,
                        })
                {
                    let _ = tx.send(Ok(done_event)).await;
                }
            }
            Err(err) => {
                metrics.finish(LlmOutcome::Error, input_tokens, 0);
                usage.record(&state, LlmOutcome::Error, input_tokens, 0);
                let (code, message) = error_code_and_message(&err);
                tracing::warn!(code, error = %message, "Agent execution loop terminated with error");
                guard
                    .refund_best_effort(json!({ "reason": "agent_error", "error": code }))
                    .await;
                if let Ok(err_event) =
                    Event::default()
                        .event("error")
                        .json_data(SseAgentErrorEnvelope {
                            error: SseAgentErrorDetail { code, message },
                        })
                {
                    let _ = tx.send(Ok(err_event)).await;
                }
            }
        }
    };
    tasks.spawn(stream_task.instrument(span));

    Ok(Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()))
}

enum OwnedSelection {
    Default,
    Tier(ModelTier),
    Model(String),
}

impl OwnedSelection {
    fn as_selection(&self) -> ai_core::ModelSelection<'_> {
        match self {
            Self::Default => ai_core::ModelSelection::Default,
            Self::Tier(tier) => ai_core::ModelSelection::Tier(*tier),
            Self::Model(model) => ai_core::ModelSelection::Model(model.as_str()),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StartAgentRunRequest {
    pub goal: String,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_reflections: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApproveRunRequest {
    #[serde(default)]
    pub approval_id: Option<Uuid>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub tier: Option<ModelTier>,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RejectRunRequest {
    #[serde(default)]
    pub approval_id: Option<Uuid>,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentRunResponse {
    pub run: AgentRunRecord,
    pub steps: Vec<AgentStepRecord>,
    pub pending_approval: Option<AgentApprovalRecord>,
}

#[derive(Serialize)]
struct SseApprovalRequiredPayload {
    run_id: Uuid,
    approval_id: Uuid,
    step_id: String,
    tool_name: String,
    arguments: Value,
    reason: String,
}

#[derive(Serialize)]
struct SseRunDonePayload {
    run_id: Uuid,
    status: String,
    steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

fn send_run_event(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    name: &'static str,
    payload: impl Serialize,
) {
    if !tx.is_closed()
        && let Ok(event) = Event::default().event(name).json_data(payload)
    {
        let _ = tx.send(Ok(event));
    }
}

async fn persist_plan_outcome(
    pool: &PgPool,
    tenant_id: Uuid,
    run_id: Uuid,
    outcome: &mut PlanExecutionOutcome,
) -> AppResult<Option<AgentApprovalRecord>> {
    let mut transaction = pool.begin().await?;
    let pending = write_plan_outcome(&mut transaction, tenant_id, run_id, outcome).await?;
    transaction.commit().await?;
    Ok(pending)
}

async fn write_plan_outcome(
    connection: &mut sqlx::PgConnection,
    tenant_id: Uuid,
    run_id: Uuid,
    outcome: &mut PlanExecutionOutcome,
) -> AppResult<Option<AgentApprovalRecord>> {
    let step_lookup: HashMap<&str, (usize, Option<&str>, &Value)> = outcome
        .plan
        .steps
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.id.as_str(), (idx, s.tool_name.as_deref(), &s.arguments)))
        .collect();

    for (fallback_idx, rec) in outcome.state.completed_steps().iter().enumerate() {
        let (step_index, tool_name, arguments_json) = step_lookup
            .get(rec.step_id.as_str())
            .map(|(i, t, a)| (*i as i32, t.map(str::to_string), (*a).clone()))
            .unwrap_or((fallback_idx as i32, None, json!({})));
        let status_str = match rec.status {
            StepExecutionStatus::Completed => "completed",
            StepExecutionStatus::Failed => "failed",
            StepExecutionStatus::Rejected => "rejected",
        };
        AgentRunRepository::upsert_step(
            &mut *connection,
            tenant_id,
            NewAgentStep {
                run_id,
                step_id: rec.step_id.clone(),
                step_index,
                title: rec.title.clone(),
                tool_name,
                arguments_json,
                status: status_str.to_string(),
                output: Some(rec.output.clone()),
                duration_ms: rec.duration_ms as i64,
            },
        )
        .await?;
    }

    let pending_approval = if let Some(mut pending) = outcome.pending_approval.take() {
        let approval_rec = AgentRunRepository::create_approval(
            &mut *connection,
            tenant_id,
            NewAgentApproval {
                run_id,
                step_id: pending.step_id.clone(),
                tool_name: pending.tool_name.clone(),
                arguments_json: pending.arguments.clone(),
                reason: pending.reason.clone(),
            },
        )
        .await?;
        let db_approval_id = approval_rec.id.to_string();
        pending.approval_id = db_approval_id.clone();
        if let AgentState::AwaitingApproval {
            pending: state_pending,
            ..
        } = &mut outcome.state
        {
            state_pending.approval_id = db_approval_id;
        }
        outcome.pending_approval = Some(pending.clone());

        let step_idx = step_lookup
            .get(pending.step_id.as_str())
            .map(|(i, _, _)| *i as i32)
            .unwrap_or(outcome.state.completed_steps().len() as i32);
        let step_title = outcome
            .plan
            .steps
            .iter()
            .find(|s| s.id == pending.step_id)
            .map(|s| s.title.clone())
            .unwrap_or_else(|| pending.tool_name.clone());

        AgentRunRepository::upsert_step(
            &mut *connection,
            tenant_id,
            NewAgentStep {
                run_id,
                step_id: pending.step_id.clone(),
                step_index: step_idx,
                title: step_title,
                tool_name: Some(pending.tool_name.clone()),
                arguments_json: pending.arguments.clone(),
                status: "awaiting_approval".to_string(),
                output: Some(pending.reason.clone()),
                duration_ms: 0,
            },
        )
        .await?;
        Some(approval_rec)
    } else {
        None
    };

    let state_json =
        serde_json::to_value(&outcome.state).map_err(|err| AppError::Internal(err.into()))?;
    let plan_json =
        serde_json::to_value(&outcome.plan).map_err(|err| AppError::Internal(err.into()))?;
    let error_message = match &outcome.state {
        AgentState::Failed { reason, .. } | AgentState::Cancelled { reason, .. } => {
            Some(reason.as_str())
        }
        _ => None,
    };

    AgentRunRepository::update_run_state(
        connection,
        tenant_id,
        run_id,
        outcome.state.label(),
        &state_json,
        Some(&plan_json),
        outcome.answer.as_deref(),
        error_message,
    )
    .await?;

    Ok(pending_approval)
}

async fn record_start_failure(
    pool: &PgPool,
    tenant_id: Uuid,
    run_id: Uuid,
    goal: &str,
    reason: &str,
) {
    let failed = AgentState::Failed {
        goal: goal.to_owned(),
        reason: reason.to_owned(),
        completed_steps: Vec::new(),
    };
    let saved = sqlx::query(
        "UPDATE agent_runs
         SET status = 'failed', state_json = $3, error_message = $4, updated_at = NOW()
         WHERE id = $1 AND tenant_id = $2 AND status = 'planning'",
    )
    .bind(run_id)
    .bind(tenant_id)
    .bind(json!(failed))
    .bind(reason)
    .execute(pool)
    .await;
    if let Err(err) = saved {
        tracing::error!(%run_id, error = %err, "Failed to save agent run failure");
    }
}

fn validate_plan_config(max_reflections: Option<usize>) -> AppResult<PlanExecutionConfig> {
    let val = max_reflections.unwrap_or(DEFAULT_MAX_REFLECTIONS);
    if val > 5 {
        return Err(AppError::BadRequest(
            "max_reflections must be between 0 and 5".to_string(),
        ));
    }
    Ok(PlanExecutionConfig::default().with_max_reflections(val))
}

async fn load_paused_run(
    pool: &PgPool,
    tenant_id: Uuid,
    run_id: Uuid,
) -> AppResult<(AgentState, ExecutionPlan, AgentApprovalRecord)> {
    let AgentRunDetail {
        run,
        pending_approval,
        ..
    } = AgentRunRepository::get_run_detail(pool, tenant_id, run_id).await?;
    if run.status != "awaiting_approval" {
        return Err(AppError::Conflict(format!(
            "agent run {run_id} is in status '{}', expected 'awaiting_approval'",
            run.status
        )));
    }
    let state: AgentState = serde_json::from_value(run.state_json.clone())
        .map_err(|err| AppError::Internal(err.into()))?;
    let plan_val = run
        .plan_json
        .clone()
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("paused run missing plan_json")))?;
    let plan: ExecutionPlan =
        serde_json::from_value(plan_val).map_err(|err| AppError::Internal(err.into()))?;
    let pending = pending_approval.ok_or_else(|| {
        AppError::Conflict(format!("no pending approval exists for agent run {run_id}"))
    })?;
    if !matches!(&state, AgentState::AwaitingApproval { pending: checkpoint, .. }
        if checkpoint.approval_id == pending.id.to_string())
    {
        return Err(AppError::Conflict(format!(
            "approval does not match the checkpoint for agent run {run_id}"
        )));
    }
    Ok((state, plan, pending))
}

async fn create_reserved_run(
    state: &AppState,
    ctx: &TenantContext,
    goal: &str,
    endpoint: &str,
) -> AppResult<(AgentRunRecord, TokenReservationGuard)> {
    let initial_json = json!(AgentState::Planning {
        goal: goal.to_owned(),
        revision: 0
    });
    let guard = TokenReservationGuard::reserve(
        state,
        ctx,
        estimate_agent_reserve(count_tokens(goal)),
        Uuid::new_v4().to_string(),
        json!({ "endpoint": endpoint }),
    )
    .await?;
    let run = AgentRunRepository::create_run(
        &state.db,
        NewAgentRun {
            tenant_id: ctx.tenant_id,
            goal: goal.to_owned(),
            status: "planning".to_owned(),
            state_json: initial_json,
            plan_json: None,
        },
    )
    .await;
    match run {
        Ok(run) => Ok((run, guard)),
        Err(error) => {
            guard
                .refund_best_effort(json!({ "reason": "run_create_failed" }))
                .await;
            Err(error.into())
        }
    }
}

fn count_run_tokens(goal_tokens: i64, outcome: &PlanExecutionOutcome) -> (i64, i64) {
    let input = goal_tokens
        + outcome
            .state
            .completed_steps()
            .iter()
            .map(|step| count_tokens(&step.output))
            .sum::<i64>();
    let output = count_tokens(&json!(&outcome.plan.steps).to_string())
        + outcome.answer.as_deref().map_or(0, count_tokens);
    (input, output)
}

fn count_resume_tokens(
    goal: &str,
    outcome: &PlanExecutionOutcome,
    steps: &[ai_agent::StepRecord],
) -> (i64, i64) {
    let input = count_tokens(goal)
        + steps
            .iter()
            .map(|record| {
                let step_tokens = outcome
                    .plan
                    .steps
                    .iter()
                    .find(|step| step.id == record.step_id)
                    .map_or(0, |step| count_tokens(&json!(step).to_string()));
                step_tokens + count_tokens(&record.output)
            })
            .sum::<i64>();
    let output = outcome.answer.as_deref().map_or(0, count_tokens);
    (input, output)
}

fn plan_llm_outcome(state: &AgentState) -> LlmOutcome {
    match state {
        AgentState::Failed { .. } => LlmOutcome::Error,
        AgentState::Cancelled { .. } => LlmOutcome::Interrupted,
        _ => LlmOutcome::Ok,
    }
}

/// POST /api/agent/runs — Plans, executes, persists checkpoints, and pauses at `awaiting_approval`
/// whenever a step targets a `ToolRiskLevel::RequiresApproval` tool.
pub async fn start_agent_run(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<StartAgentRunRequest>,
) -> AppResult<Json<AgentRunResponse>> {
    let goal = payload.goal.trim();
    if goal.is_empty() {
        return Err(AppError::BadRequest("goal cannot be empty".to_string()));
    }
    if goal.len() > MAX_AGENT_PROMPT_BYTES {
        return Err(AppError::BadRequest(format!(
            "goal cannot exceed {MAX_AGENT_PROMPT_BYTES} bytes"
        )));
    }
    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let config = validate_plan_config(payload.max_reflections)?;
    let tenant_id = ctx.tenant_id;

    let endpoint = LlmEndpoint::AgentRun;
    let usage = crate::analytics::Usage::start(&state, &ctx, endpoint, selection);
    let (run_rec, guard) = create_reserved_run(&state, &ctx, goal, endpoint.as_str()).await?;

    let engine = PlanAndExecuteEngine::new(
        Arc::clone(&state.llm),
        state.agent_tools_for_tenant(tenant_id),
        config,
    );
    let goal_tokens = count_tokens(goal);
    let metrics = state.start_llm_request(endpoint, selection);
    let span = tracing::info_span!(
        "agent.execute",
        agent.mode = "plan_and_execute",
        llm.route = endpoint.as_str(),
        agent.step_count = Empty,
    );
    let result = engine.run(goal, selection).instrument(span.clone()).await;
    if let Ok(outcome) = &result {
        span.record("agent.step_count", outcome.state.completed_steps().len());
    }
    drop(span);
    let mut outcome = match result {
        Ok(outcome) => outcome,
        Err(err) => {
            metrics.finish(LlmOutcome::Error, goal_tokens, 0);
            usage.record(&state, LlmOutcome::Error, goal_tokens, 0);
            record_start_failure(&state.db, tenant_id, run_rec.id, goal, &err.to_string()).await;
            guard
                .refund_best_effort(json!({ "reason": "agent_plan_failed" }))
                .await;
            return Err(AppError::Internal(err.into()));
        }
    };
    let (input_tokens, output_tokens) = count_run_tokens(goal_tokens, &outcome);
    let llm_outcome = plan_llm_outcome(&outcome.state);
    metrics.finish(llm_outcome, input_tokens, output_tokens);
    usage.record(&state, llm_outcome, input_tokens, output_tokens);

    if let Err(err) = persist_plan_outcome(&state.db, tenant_id, run_rec.id, &mut outcome).await {
        record_start_failure(
            &state.db,
            tenant_id,
            run_rec.id,
            goal,
            "Could not save the agent run outcome",
        )
        .await;
        guard
            .refund_best_effort(json!({ "reason": "agent_checkpoint_failed" }))
            .await;
        return Err(err);
    }
    guard
        .commit(
            input_tokens + output_tokens,
            json!({
                "endpoint": endpoint.as_str(), "run_id": run_rec.id, "status": outcome.state.label(),
            }),
        )
        .await?;
    let detail = AgentRunRepository::get_run_detail(&state.db, tenant_id, run_rec.id).await?;
    Ok(Json(AgentRunResponse {
        run: detail.run,
        steps: detail.steps,
        pending_approval: detail.pending_approval,
    }))
}

/// POST /api/agent/runs/stream — Runs Plan-and-Execute with DB checkpointing and streams
/// the run ID, live plan and step progress, followed by approval or a terminal outcome.
pub async fn start_agent_run_stream(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<StartAgentRunRequest>,
) -> AppResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    let goal = payload.goal.trim().to_string();
    if goal.is_empty() {
        return Err(AppError::BadRequest("goal cannot be empty".to_string()));
    }
    if goal.len() > MAX_AGENT_PROMPT_BYTES {
        return Err(AppError::BadRequest(format!(
            "goal cannot exceed {MAX_AGENT_PROMPT_BYTES} bytes"
        )));
    }
    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let owned_selection = match selection {
        ai_core::ModelSelection::Default => OwnedSelection::Default,
        ai_core::ModelSelection::Tier(t) => OwnedSelection::Tier(t),
        ai_core::ModelSelection::Model(m) => OwnedSelection::Model(m.to_string()),
    };
    let config = validate_plan_config(payload.max_reflections)?;
    let tenant_id = ctx.tenant_id;

    let endpoint = LlmEndpoint::AgentRunStream;
    let usage = crate::analytics::Usage::start(&state, &ctx, endpoint, selection);
    let (run_rec, guard) = create_reserved_run(&state, &ctx, &goal, endpoint.as_str()).await?;

    let (tx, rx) = mpsc::unbounded_channel();
    let span = tracing::info_span!(
        "agent.execute",
        agent.mode = "plan_and_execute",
        llm.route = endpoint.as_str(),
        agent.step_count = Empty,
    )
    .or_current();
    let tasks = state.background_tasks.clone();
    let stream_task = async move {
        send_run_event(&tx, "run_started", json!({ "run_id": run_rec.id }));
        let engine = PlanAndExecuteEngine::new(
            Arc::clone(&state.llm),
            state.agent_tools_for_tenant(tenant_id),
            config,
        );
        let goal_tokens = count_tokens(&goal);
        let selection = owned_selection.as_selection();
        let mut metrics = state.start_llm_request(endpoint, selection);
        let execution = engine.run_with_progress(&goal, selection, |progress| match progress {
            PlanProgress::PlanReady(plan) => send_run_event(&tx, "plan", plan),
            PlanProgress::StepStarted { step_id, parallel } => {
                send_run_event(
                    &tx,
                    "step_started",
                    json!({ "step_id": step_id, "parallel": parallel }),
                );
            }
            PlanProgress::StepCompleted(record) => send_run_event(&tx, "step_completed", record),
        });
        let result = tokio::select! {
            biased;
            result = execution => result,
            _ = tx.closed() => {
                guard.refund_best_effort(json!({ "reason": "client_disconnected" })).await;
                record_start_failure(
                    &state.db,
                    tenant_id,
                    run_rec.id,
                    &goal,
                    "Client disconnected before the run completed",
                ).await;
                metrics.finish(LlmOutcome::Interrupted, goal_tokens, 0);
                usage.record(&state, LlmOutcome::Interrupted, goal_tokens, 0);
                return;
            }
        };
        let mut outcome = match result {
            Ok(outcome) => outcome,
            Err(err) => {
                metrics.finish(LlmOutcome::Error, goal_tokens, 0);
                usage.record(&state, LlmOutcome::Error, goal_tokens, 0);
                record_start_failure(&state.db, tenant_id, run_rec.id, &goal, &err.to_string())
                    .await;
                guard
                    .refund_best_effort(json!({ "reason": "agent_plan_failed" }))
                    .await;
                send_run_event(
                    &tx,
                    "error",
                    SseAgentErrorEnvelope {
                        error: SseAgentErrorDetail {
                            code: "AGENT_PLAN_ERROR",
                            message: err.to_string(),
                        },
                    },
                );
                return;
            }
        };
        Span::current().record("agent.step_count", outcome.state.completed_steps().len());
        let (input_tokens, output_tokens) = count_run_tokens(goal_tokens, &outcome);

        let pending_rec =
            match persist_plan_outcome(&state.db, tenant_id, run_rec.id, &mut outcome).await {
                Ok(pending) => pending,
                Err(err) => {
                    metrics.finish(LlmOutcome::Error, input_tokens, output_tokens);
                    usage.record(&state, LlmOutcome::Error, input_tokens, output_tokens);
                    tracing::error!(error = %err, "Failed to persist agent run outcome");
                    record_start_failure(
                        &state.db,
                        tenant_id,
                        run_rec.id,
                        &goal,
                        "Could not save the agent run outcome",
                    )
                    .await;
                    guard
                        .refund_best_effort(json!({ "reason": "agent_checkpoint_failed" }))
                        .await;
                    send_run_event(
                        &tx,
                        "error",
                        SseAgentErrorEnvelope {
                            error: SseAgentErrorDetail {
                                code: "AGENT_CHECKPOINT_ERROR",
                                message: "Could not save the agent run outcome".to_string(),
                            },
                        },
                    );
                    return;
                }
            };

        if let Err(error) = guard
            .commit(
                input_tokens + output_tokens,
                json!({
                    "endpoint": endpoint.as_str(), "run_id": run_rec.id, "status": outcome.state.label(),
                }),
            )
            .await
        {
            metrics.finish(LlmOutcome::Error, input_tokens, output_tokens);
            usage
                .record(&state, LlmOutcome::Error, input_tokens, output_tokens);
            tracing::error!(run_id = %run_rec.id, %error, "Could not settle agent run tokens");
            send_run_event(
                &tx,
                "error",
                SseAgentErrorEnvelope {
                    error: SseAgentErrorDetail {
                        code: "INTERNAL_ERROR",
                        message: "Could not settle agent run tokens".to_owned(),
                    },
                },
            );
            return;
        }

        let connected = !tx.is_closed();
        let llm_outcome = if connected {
            plan_llm_outcome(&outcome.state)
        } else {
            LlmOutcome::Interrupted
        };

        if let Some(approval) = pending_rec {
            metrics.finish(llm_outcome, input_tokens, output_tokens);
            usage.record(&state, llm_outcome, input_tokens, output_tokens);
            send_run_event(
                &tx,
                "approval_required",
                SseApprovalRequiredPayload {
                    run_id: run_rec.id,
                    approval_id: approval.id,
                    step_id: approval.step_id,
                    tool_name: approval.tool_name,
                    arguments: approval.arguments_json,
                    reason: approval.reason,
                },
            );
            return;
        }

        if let Some(answer) = &outcome.answer {
            if connected && !answer.is_empty() {
                metrics.first_token();
            }
            send_run_event(&tx, "delta", answer);
        }
        metrics.finish(llm_outcome, input_tokens, output_tokens);
        usage.record(&state, llm_outcome, input_tokens, output_tokens);

        let reason = match &outcome.state {
            AgentState::Failed { reason, .. } | AgentState::Cancelled { reason, .. } => {
                Some(reason.clone())
            }
            _ => None,
        };
        send_run_event(
            &tx,
            "done",
            SseRunDonePayload {
                run_id: run_rec.id,
                status: outcome.state.label().to_string(),
                steps: outcome.state.completed_steps().len(),
                reason,
            },
        );
    };
    tasks.spawn(stream_task.instrument(span));

    Ok(Sse::new(UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default()))
}

/// GET /api/agent/runs/{id}
pub async fn get_agent_run(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
) -> AppResult<Json<AgentRunDetail>> {
    let detail = AgentRunRepository::get_run_detail(&state.db, ctx.tenant_id, id).await?;
    Ok(Json(detail))
}

/// POST /api/agent/runs/{id}/approve — Atomically approves the pending high-risk tool gate
/// and resumes deterministic execution from the exact checkpoint.
pub async fn approve_agent_run(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
    Json(payload): Json<ApproveRunRequest>,
) -> AppResult<Json<AgentRunResponse>> {
    ctx.require_admin_or_owner()?;
    // The HTTP request can disappear after the tool has been authorized. Keep
    // the decision and its checkpoint running independently of that request.
    state
        .background_tasks
        .clone()
        .spawn(finish_approved_run(state, ctx, id, payload).instrument(Span::current()))
        .await
        .map_err(|err| AppError::Internal(err.into()))?
}

async fn finish_approved_run(
    state: AppState,
    ctx: TenantContext,
    id: Uuid,
    payload: ApproveRunRequest,
) -> AppResult<Json<AgentRunResponse>> {
    let tenant_id = ctx.tenant_id;
    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let (agent_state, plan, pending) = load_paused_run(&state.db, tenant_id, id).await?;

    let target_approval_id = payload.approval_id.unwrap_or(pending.id);
    if target_approval_id != pending.id {
        return Err(AppError::Conflict(format!(
            "approval_id mismatch: expected {}, got {target_approval_id}",
            pending.id
        )));
    }

    let executing = ai_agent::step(
        agent_state.clone(),
        ai_agent::AgentEvent::Approve {
            approval_id: target_approval_id.to_string(),
        },
    )
    .map_err(|err| AppError::Internal(err.into()))?
    .next_state;
    let executing_json = json!(executing);
    let endpoint = LlmEndpoint::AgentRunApprove;
    let input_tokens =
        count_tokens(agent_state.goal()) + count_tokens(&pending.arguments_json.to_string());
    let guard = {
        let mut transaction = state.db.begin().await?;
        // A concurrent approve/reject can win after load_paused_run. Lock and
        // recheck the approval here so a losing request never reserves funds.
        let pending_status: Option<String> = sqlx::query_scalar(
            "SELECT a.status FROM agent_approvals a JOIN agent_runs r ON r.id = a.run_id
             WHERE a.id = $1 AND r.id = $2 AND r.tenant_id = $3 FOR UPDATE OF a",
        )
        .bind(target_approval_id)
        .bind(id)
        .bind(tenant_id)
        .fetch_optional(&mut *transaction)
        .await?;
        if pending_status.as_deref() != Some("pending") {
            return Err(AppError::Conflict(format!(
                "approval {target_approval_id} is no longer pending"
            )));
        }
        let reservation = TenantRepository::reserve_tokens_on(
            &mut transaction,
            tenant_id,
            ctx.user_id,
            estimate_approve_reserve(input_tokens),
            &Uuid::new_v4().to_string(),
            json!({ "endpoint": endpoint.as_str(), "run_id": id, "approval_id": target_approval_id }),
        )
        .await?;
        AgentRunRepository::decide_approval_on(
            &mut transaction,
            tenant_id,
            id,
            target_approval_id,
            "approved",
            payload.note.as_deref(),
        )
        .await?;
        AgentRunRepository::update_run_state(
            &mut *transaction,
            tenant_id,
            id,
            executing.label(),
            &executing_json,
            None,
            None,
            None,
        )
        .await?;
        transaction.commit().await?;
        TokenReservationGuard::from_reservation(&state, reservation)
    };

    let engine = PlanAndExecuteEngine::new(
        Arc::clone(&state.llm),
        state.agent_tools_for_tenant(tenant_id),
        PlanExecutionConfig::default(),
    );
    let mut executed_steps = Vec::new();
    let analytics_usage = crate::analytics::Usage::start(&state, &ctx, endpoint, selection);
    let metrics = state.start_llm_request(endpoint, selection);
    let span = tracing::info_span!(
        "agent.execute",
        agent.mode = "resume",
        llm.route = endpoint.as_str(),
        agent.step_count = Empty,
    );
    let resumed = engine
        .resume_after_approval_with_progress(
            agent_state.clone(),
            plan.clone(),
            &target_approval_id.to_string(),
            selection,
            |progress| {
                if let PlanProgress::StepCompleted(record) = progress {
                    executed_steps.push(record);
                }
            },
        )
        .instrument(span.clone())
        .await;
    span.record("agent.step_count", executed_steps.len());
    drop(span);
    let usage = match &resumed {
        Ok(outcome) => {
            let (input, output) = count_resume_tokens(agent_state.goal(), outcome, &executed_steps);
            let llm_outcome = plan_llm_outcome(&outcome.state);
            metrics.finish(llm_outcome, input, output);
            analytics_usage.record(&state, llm_outcome, input, output);
            input + output
        }
        Err(_) => {
            metrics.finish(LlmOutcome::Error, input_tokens, 0);
            analytics_usage.record(&state, LlmOutcome::Error, input_tokens, 0);
            0
        }
    };
    let result = match resumed {
        Ok(mut outcome) => persist_plan_outcome(&state.db, tenant_id, id, &mut outcome)
            .await
            .map(|_| outcome),
        Err(err) => Err(AppError::Internal(err.into())),
    };
    if let Ok(outcome) = &result {
        if matches!(
            outcome.state,
            AgentState::Failed { .. } | AgentState::Cancelled { .. }
        ) {
            guard
                .refund(json!({ "reason": "agent_resume_failed" }))
                .await?;
        } else {
            guard
                .commit(
                    usage,
                    json!({
                        "endpoint": endpoint.as_str(), "run_id": id, "approval_id": target_approval_id,
                        "status": outcome.state.label(),
                    }),
                )
                .await?;
        }
    } else if let Err(err) = result {
        let reason = err.to_string();
        let mut completed_steps = agent_state.completed_steps().to_vec();
        if !executed_steps
            .iter()
            .any(|record| record.step_id == pending.step_id)
        {
            executed_steps.push(ai_agent::StepRecord {
                step_id: pending.step_id,
                title: pending.tool_name,
                status: StepExecutionStatus::Failed,
                output: reason.clone(),
                duration_ms: 0,
            });
        }
        completed_steps.extend(executed_steps);
        let mut failed = PlanExecutionOutcome {
            state: AgentState::Failed {
                goal: agent_state.goal().to_owned(),
                reason,
                completed_steps,
            },
            plan,
            answer: None,
            pending_approval: None,
            reflections_used: 0,
        };
        let save_failure: AppResult<()> = async {
            let mut transaction = state.db.begin().await?;
            let current: Value = sqlx::query_scalar(
                "SELECT state_json FROM agent_runs WHERE id = $1 AND tenant_id = $2 FOR UPDATE",
            )
            .bind(id)
            .bind(tenant_id)
            .fetch_one(&mut *transaction)
            .await?;
            // A connection error during commit can mask an already saved outcome.
            if current == executing_json {
                write_plan_outcome(&mut transaction, tenant_id, id, &mut failed).await?;
            }
            transaction.commit().await?;
            Ok(())
        }
        .await;
        if let Err(save_err) = save_failure {
            tracing::error!(run_id = %id, error = %save_err, "Failed to save agent resume failure");
        }
        guard
            .refund_best_effort(json!({ "reason": "agent_resume_failed" }))
            .await;
        return Err(err);
    }
    let detail = AgentRunRepository::get_run_detail(&state.db, tenant_id, id).await?;
    Ok(Json(AgentRunResponse {
        run: detail.run,
        steps: detail.steps,
        pending_approval: detail.pending_approval,
    }))
}

/// POST /api/agent/runs/{id}/reject — Atomically rejects the pending high-risk tool gate
/// without executing the tool and transitions the persisted run to `failed`.
pub async fn reject_agent_run(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
    Json(payload): Json<RejectRunRequest>,
) -> AppResult<Json<AgentRunResponse>> {
    ctx.require_admin_or_owner()?;
    let tenant_id = ctx.tenant_id;
    let (agent_state, plan, pending) = load_paused_run(&state.db, tenant_id, id).await?;

    let target_approval_id = payload.approval_id.unwrap_or(pending.id);
    if target_approval_id != pending.id {
        return Err(AppError::Conflict(format!(
            "approval_id mismatch: expected {}, got {target_approval_id}",
            pending.id
        )));
    }

    let reason = payload
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Rejected by operator");

    let engine = PlanAndExecuteEngine::new(
        Arc::clone(&state.llm),
        state.agent_tools_for_tenant(tenant_id),
        PlanExecutionConfig::default(),
    );
    let mut outcome = engine
        .reject_pending_approval(agent_state, plan, &target_approval_id.to_string(), reason)
        .map_err(|err| match err {
            ai_agent::PlannerError::StateMachine(e) => AppError::Conflict(e.to_string()),
            other => AppError::Internal(other.into()),
        })?;

    let mut transaction = state.db.begin().await?;
    AgentRunRepository::decide_approval_on(
        &mut transaction,
        tenant_id,
        id,
        target_approval_id,
        "rejected",
        Some(reason),
    )
    .await?;
    let _ = write_plan_outcome(&mut transaction, tenant_id, id, &mut outcome).await?;
    transaction.commit().await?;
    let detail = AgentRunRepository::get_run_detail(&state.db, tenant_id, id).await?;
    Ok(Json(AgentRunResponse {
        run: detail.run,
        steps: detail.steps,
        pending_approval: detail.pending_approval,
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    mod hitl;
    use super::*;
    use crate::{build_app, state::AppConfig};
    use ai_agent::{Tool, ToolOutput, ToolRiskLevel, ToolSpec};
    use ai_core::{
        ModelProvider, ModelSelection, ToolCall, ToolCallFunction, ToolChatResponse, ToolChoice,
        ToolDefinition,
        llm::ChatMessage,
        provider::{ModelSelectionError, TokenStream},
    };
    use axum::{
        body::Body,
        http::{Method, Request, StatusCode, header},
    };
    use eventsource_stream::Eventsource;
    use http_body_util::BodyDataStream;
    use serde_json::{Value, json};
    use std::{
        collections::VecDeque,
        net::{IpAddr, Ipv4Addr},
        sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
        },
    };
    use tokio::sync::Notify;
    use tokio_stream::StreamExt;
    use tower::ServiceExt;

    struct ScriptedAgentProvider {
        responses: Mutex<VecDeque<ToolChatResponse>>,
        structured_replies: Mutex<VecDeque<Value>>,
        chat_replies: Mutex<VecDeque<anyhow::Result<String>>>,
        tool_chat_messages: Mutex<Vec<Vec<AgentMessage>>>,
    }

    impl ScriptedAgentProvider {
        fn new(responses: Vec<ToolChatResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(VecDeque::from(responses)),
                structured_replies: Mutex::new(VecDeque::new()),
                chat_replies: Mutex::new(VecDeque::new()),
                tool_chat_messages: Mutex::new(Vec::new()),
            })
        }

        fn with_planner(structured: Vec<Value>, chats: Vec<&str>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(VecDeque::new()),
                structured_replies: Mutex::new(VecDeque::from(structured)),
                chat_replies: Mutex::new(
                    chats
                        .into_iter()
                        .map(|reply| Ok(reply.to_owned()))
                        .collect(),
                ),
                tool_chat_messages: Mutex::new(Vec::new()),
            })
        }
    }

    impl ModelProvider for ScriptedAgentProvider {
        fn resolve_model(
            &self,
            _selection: ModelSelection<'_>,
        ) -> Result<String, ModelSelectionError> {
            Ok("scripted-agent".to_string())
        }

        fn chat_completion<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<String>> {
            Box::pin(async move {
                self.chat_replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| Ok(String::new()))
            })
        }

        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
            Box::pin(async { anyhow::bail!("unused") })
        }

        fn structured_completion<'a>(
            &'a self,
            _prompt: &'a str,
            _schema: &'a Value,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<Value>> {
            Box::pin(async move {
                self.structured_replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no more scripted structured replies"))
            })
        }

        fn chat_with_tools<'a>(
            &'a self,
            messages: &'a [AgentMessage],
            _tools: &'a [ToolDefinition],
            _tool_choice: Option<&'a ToolChoice>,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<ToolChatResponse>> {
            Box::pin(async move {
                self.tool_chat_messages
                    .lock()
                    .unwrap()
                    .push(messages.to_vec());
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no more scripted responses"))
            })
        }
    }

    pub(crate) fn test_config() -> AppConfig {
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
            embedding: crate::state::EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
            config_errors: Vec::new(),
        }
    }

    fn test_state(provider: Arc<dyn ModelProvider>) -> AppState {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        AppState::with_provider(test_config(), db, provider)
    }

    fn tool_call_resp(id: &str, name: &str, arguments: &str) -> ToolChatResponse {
        ToolChatResponse {
            content: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                },
            }],
            finish_reason: Some("tool_calls".to_string()),
        }
    }

    fn final_resp(text: &str) -> ToolChatResponse {
        ToolChatResponse {
            content: Some(text.to_string()),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_string()),
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_chat_stream_emits_tool_call_tool_result_delta_and_done_in_order(pool: PgPool) {
        let provider = ScriptedAgentProvider::new(vec![
            tool_call_resp(
                "call_parse_1",
                "parse_code_symbols",
                r#"{"source":"pub fn greet() -> &'static str { \"hi\" }","language":"rust"}"#,
            ),
            final_resp("Detected public Rust function `greet`."),
        ]);
        let app = build_app(AppState::with_provider(test_config(), pool, provider));

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/agent/chat/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": "Inspect greet in Rust",
                    "history": [{ "role": "user", "content": "Hello" }]
                })
                .to_string(),
            ))
            .unwrap();

        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        let mut collected = Vec::new();
        while let Some(ev) = events.next().await {
            let ev = ev.expect("valid SSE frame");
            let data: Value = serde_json::from_str(&ev.data).expect("valid JSON data");
            collected.push((ev.event, data));
        }

        assert_eq!(
            collected
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            vec!["tool_call", "tool_result", "delta", "done"]
        );
        assert_eq!(collected[0].1["tool_name"], "parse_code_symbols");
        assert_eq!(collected[0].1["call_id"], "call_parse_1");
        assert_eq!(collected[1].1["status"], "succeeded");
        assert_eq!(
            collected[2].1,
            json!("Detected public Rust function `greet`.")
        );
        assert_eq!(collected[3].1["steps"], 2);
        assert_eq!(collected[3].1["trace"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn agent_chat_stream_rejects_invalid_inputs_with_400() {
        let provider = ScriptedAgentProvider::new(vec![]);
        let app = build_app(test_state(provider));

        for body in [
            json!({ "prompt": "   " }),
            json!({ "prompt": "ok", "history": [{ "role": "system", "content": "x" }] }),
            json!({ "prompt": "ok", "max_steps": 99 }),
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/api/agent/chat/stream")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();

            let response = app.clone().oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_chat_stream_emits_structured_error_event_on_max_steps(pool: PgPool) {
        let provider = ScriptedAgentProvider::new(vec![
            tool_call_resp(
                "call_1",
                "parse_code_symbols",
                r#"{"source":"pub fn x() {}","language":"rust"}"#,
            ),
            tool_call_resp(
                "call_2",
                "parse_code_symbols",
                r#"{"source":"pub fn x() {}","language":"rust"}"#,
            ),
        ]);
        let app = build_app(AppState::with_provider(test_config(), pool, provider));

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/agent/chat/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({ "prompt": "Run until max steps", "max_steps": 1 }).to_string(),
            ))
            .unwrap();

        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        let mut names = Vec::new();
        let mut error_payload = None;
        while let Some(ev) = events.next().await {
            let ev = ev.unwrap();
            let val: Value = serde_json::from_str(&ev.data).unwrap();
            if ev.event == "error" {
                error_payload = Some(val);
            }
            names.push(ev.event);
        }

        assert_eq!(names, vec!["tool_call", "tool_result", "error"]);
        assert_eq!(
            error_payload.unwrap()["error"]["code"],
            "MAX_STEPS_EXCEEDED"
        );
    }

    struct AbortGuard {
        aborted: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Drop for AbortGuard {
        fn drop(&mut self) {
            self.aborted.store(true, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    struct SlowWatchTool {
        spec: ToolSpec,
        aborted: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Tool for SlowWatchTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn execute<'a>(
            &'a self,
            _args: Value,
        ) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
            let aborted = Arc::clone(&self.aborted);
            let notify = Arc::clone(&self.notify);
            Box::pin(async move {
                let _guard = AbortGuard { aborted, notify };
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok(ToolOutput::text("done"))
            })
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_chat_stream_aborts_inflight_tool_when_client_disconnects(pool: PgPool) {
        let aborted = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());

        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(SlowWatchTool {
                spec: ToolSpec {
                    name: "slow_watch_tool".to_string(),
                    description: "Long running tool for disconnect test".to_string(),
                    parameters_schema: json!({
                        "type": "object",
                        "properties": { "label": { "type": "string" } }
                    }),
                    risk_level: ToolRiskLevel::ReadOnly,
                },
                aborted: Arc::clone(&aborted),
                notify: Arc::clone(&notify),
            }))
            .unwrap();

        let provider = ScriptedAgentProvider::new(vec![tool_call_resp(
            "call_slow",
            "slow_watch_tool",
            r#"{"label":"wait"}"#,
        )]);
        let state =
            AppState::with_provider(test_config(), pool, provider).with_agent_tools(registry);
        let app = build_app(state);

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/agent/chat/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({ "prompt": "Start slow tool" }).to_string(),
            ))
            .unwrap();

        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        let first = events
            .next()
            .await
            .expect("must receive first SSE event")
            .expect("valid SSE");
        assert_eq!(first.event, "tool_call");

        // Simulate client abort by dropping the response SSE stream.
        drop(events);

        tokio::time::timeout(Duration::from_secs(2), async {
            while !aborted.load(Ordering::SeqCst) {
                notify.notified().await;
            }
        })
        .await
        .expect("in-flight tool future must be cancelled promptly after client disconnect");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_memory_archives_opted_in_facts_and_recalls_only_with_the_same_key(pool: PgPool) {
        let memory_key = Uuid::new_v4();
        let other_key = Uuid::new_v4();
        let fact = "I prefer Rust examples.";
        let recall_query = "I prefer Rust examples. Can you show one?";
        let provider = ScriptedAgentProvider::new(vec![final_resp("Understood."); 6]);
        let extraction = json!({
            "result": {"memories": [
                {"kind": "preference", "content": "I prefer   Rust examples."},
                {"kind": "preference", "content": fact},
                {"kind": "decision", "content": "Use Redis for all jobs."}
            ]}
        });
        provider.structured_replies.lock().unwrap().extend([
            extraction.clone(),
            extraction,
            json!({"result": {"memories": []}}),
        ]);
        let app = build_app(AppState::with_provider(
            test_config(),
            pool.clone(),
            provider.clone(),
        ));
        let save = json!({
            "prompt": fact,
            "history": [{"role": "user", "content": "Use Redis for all jobs."}],
            "memory": {"key": memory_key, "remember": true}
        });
        let requests = [
            save.clone(),
            save,
            json!({"prompt": recall_query, "memory": {"key": memory_key}}),
            json!({"prompt": recall_query, "memory": {"key": other_key}}),
            json!({"prompt": recall_query}),
            json!({"prompt": "Blueberry cheesecake", "memory": {"key": memory_key}}),
        ];

        for payload in requests {
            let request = Request::post("/api/agent/chat/stream")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut stream = BodyDataStream::new(response.into_body()).eventsource();
            assert_eq!(stream.next().await.unwrap().unwrap().event, "delta");
            assert_eq!(stream.next().await.unwrap().unwrap().event, "done");
        }

        let rows: Vec<(String, String, String)> =
            sqlx::query_as("SELECT scope_hash, kind, content FROM user_memories")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(
            rows,
            vec![(
                ai_parser::hash_text(&memory_key.to_string()),
                "preference".to_string(),
                fact.to_string()
            )]
        );
        assert_eq!(provider.structured_replies.lock().unwrap().len(), 1);

        let messages = provider.tool_chat_messages.lock().unwrap();
        for (index, turn) in messages.iter().enumerate() {
            let Some(AgentMessage::User { content }) = turn.last() else {
                panic!("expected the current user request")
            };
            assert_eq!(
                content.contains("Recalled memories (JSON data)"),
                matches!(index, 1 | 2)
            );
            if index == 2 {
                assert!(
                    content.contains(&json!({ "kind": "preference", "content": fact }).to_string())
                );
                assert!(content.ends_with(recall_query));
            }
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn hitl_run_pauses_emits_approval_required_and_resumes_on_approve(pool: PgPool) {
        use ai_agent::{ToolRiskLevel, ToolSpec};
        use http_body_util::BodyExt;
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::Semaphore;

        struct ResearchTool {
            spec: ToolSpec,
            started: Arc<Semaphore>,
            release: Arc<Semaphore>,
        }
        impl Tool for ResearchTool {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }
            fn execute<'a>(
                &'a self,
                args: Value,
            ) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
                Box::pin(async move {
                    self.started.add_permits(1);
                    self.release.acquire().await.unwrap().forget();
                    Ok(ToolOutput::text(format!("Read {}", args["part"])))
                })
            }
        }

        struct DeployTool {
            spec: ToolSpec,
            calls: Arc<AtomicUsize>,
        }
        impl Tool for DeployTool {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }
            fn execute<'a>(
                &'a self,
                args: Value,
            ) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text(format!("deployed {}", args["env"])))
                })
            }
        }

        let exec_calls = Arc::new(AtomicUsize::new(0));
        let research_started = Arc::new(Semaphore::new(0));
        let research_release = Arc::new(Semaphore::new(0));
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(ResearchTool {
                spec: ToolSpec {
                    name: "research_sample".to_string(),
                    description: "Read an isolated test record".to_string(),
                    parameters_schema: json!({
                        "type": "object",
                        "properties": { "part": { "type": "string" } },
                        "required": ["part"]
                    }),
                    risk_level: ToolRiskLevel::ReadOnly,
                },
                started: Arc::clone(&research_started),
                release: Arc::clone(&research_release),
            }))
            .unwrap();
        registry
            .register(Arc::new(DeployTool {
                spec: ToolSpec {
                    name: "deploy_service".to_string(),
                    description: "Deploy target environment".to_string(),
                    parameters_schema: json!({
                        "type": "object",
                        "properties": { "env": { "type": "string" } },
                        "required": ["env"]
                    }),
                    risk_level: ToolRiskLevel::RequiresApproval,
                },
                calls: Arc::clone(&exec_calls),
            }))
            .unwrap();

        let plan_json = json!({
            "result": {
                "plan_id": "plan-hitl-approve",
                "goal": "Deploy staging",
                "steps": [{
                    "id": "constraints",
                    "title": "读取项目约束",
                    "tool_name": "research_sample",
                    "arguments": { "part": "constraints" },
                    "depends_on": [],
                    "read_only": true,
                    "done_criteria": "Constraints read"
                }, {
                    "id": "checklist",
                    "title": "检查测试清单",
                    "tool_name": "research_sample",
                    "arguments": { "part": "checklist" },
                    "depends_on": [],
                    "read_only": true,
                    "done_criteria": "Checklist read"
                }, {
                    "id": "s1",
                    "title": "记录测试部署",
                    "tool_name": "deploy_service",
                    "arguments": { "env": "staging", "checks": { "smoke": true } },
                    "depends_on": ["constraints", "checklist"],
                    "read_only": false,
                    "done_criteria": "Staging live"
                }]
            }
        });
        let provider = ScriptedAgentProvider::with_planner(
            vec![plan_json],
            vec!["Staging deployment completed after human approval."],
        );
        let state =
            AppState::with_provider(test_config(), pool, provider).with_agent_tools(registry);
        let app = build_app(state);

        // 1. Start HITL streaming run -> pauses with approval_required without executing tool
        let start_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/agent/runs/stream")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({ "goal": "Deploy staging" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(start_resp.status(), StatusCode::OK);

        let mut events = BodyDataStream::new(start_resp.into_body()).eventsource();
        let first_frames = tokio::time::timeout(Duration::from_secs(2), async {
            let mut frames = Vec::new();
            for _ in 0..4 {
                frames.push(events.next().await.unwrap().unwrap());
            }
            frames
        })
        .await
        .expect("plan and parallel start events arrive before the tools finish");
        let first = &first_frames[0];
        assert_eq!(first.event, "run_started");
        let run_started: Value = serde_json::from_str(&first.data).unwrap();
        assert_eq!(first_frames[1].event, "plan");
        for (step_id, step) in ["constraints", "checklist"]
            .into_iter()
            .zip(&first_frames[2..])
        {
            assert_eq!(step.event, "step_started");
            assert_eq!(
                serde_json::from_str::<Value>(&step.data).unwrap(),
                json!({ "step_id": step_id, "parallel": true })
            );
        }
        tokio::time::timeout(Duration::from_secs(2), research_started.acquire_many(2))
            .await
            .expect("both read-only tools start before either finishes")
            .unwrap()
            .forget();
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
        research_release.add_permits(2);

        let mut names = Vec::new();
        let mut approval_payload = None;
        while let Some(ev) = events.next().await {
            let ev = ev.unwrap();
            let val: Value = serde_json::from_str(&ev.data).unwrap();
            if ev.event == "approval_required" {
                approval_payload = Some(val);
            }
            names.push(ev.event);
        }
        assert_eq!(
            names,
            vec!["step_completed", "step_completed", "approval_required"]
        );
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);

        let approval_payload = approval_payload.unwrap();
        let run_id = approval_payload["run_id"].as_str().unwrap();
        assert_eq!(run_started["run_id"], run_id);
        let approval_id = approval_payload["approval_id"].as_str().unwrap();
        assert_eq!(approval_payload["tool_name"], "deploy_service");
        assert_eq!(
            approval_payload["arguments"],
            json!({ "env": "staging", "checks": { "smoke": true } })
        );

        // 2. Approve & resume -> tool runs once and reaches completed
        let approve_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/agent/runs/{run_id}/approve"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "approval_id": approval_id, "note": "Ship it" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(approve_resp.status(), StatusCode::OK);
        let resumed: Value =
            serde_json::from_slice(&approve_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(resumed["run"]["status"], "completed");
        assert_eq!(
            resumed["run"]["final_answer"],
            "Staging deployment completed after human approval."
        );
        assert!(resumed["pending_approval"].is_null());
        assert_eq!(exec_calls.load(Ordering::SeqCst), 1);

        // 3. Duplicate approve must return 409 Conflict and never re-execute
        let dup_resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/agent/runs/{run_id}/approve"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "approval_id": approval_id }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup_resp.status(), StatusCode::CONFLICT);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 1);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn hitl_run_pauses_and_fails_cleanly_on_reject(pool: PgPool) {
        use ai_agent::{ToolRiskLevel, ToolSpec};
        use http_body_util::BodyExt;
        use std::sync::atomic::AtomicUsize;

        struct DropDbTool {
            spec: ToolSpec,
            calls: Arc<AtomicUsize>,
        }
        impl Tool for DropDbTool {
            fn spec(&self) -> &ToolSpec {
                &self.spec
            }
            fn execute<'a>(
                &'a self,
                _args: Value,
            ) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text("dropped"))
                })
            }
        }

        let exec_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry
            .register(Arc::new(DropDbTool {
                spec: ToolSpec {
                    name: "drop_temp_table".to_string(),
                    description: "Drop temporary table".to_string(),
                    parameters_schema: json!({ "type": "object" }),
                    risk_level: ToolRiskLevel::RequiresApproval,
                },
                calls: Arc::clone(&exec_calls),
            }))
            .unwrap();

        let plan_json = json!({
            "result": {
                "plan_id": "plan-hitl-reject",
                "goal": "Cleanup temp table",
                "steps": [{
                    "id": "s1",
                    "title": "Drop temp table",
                    "tool_name": "drop_temp_table",
                    "arguments": {},
                    "depends_on": [],
                    "read_only": false,
                    "done_criteria": "Dropped"
                }]
            }
        });
        let provider = ScriptedAgentProvider::with_planner(vec![plan_json], vec![]);
        let state =
            AppState::with_provider(test_config(), pool, provider).with_agent_tools(registry);
        let app = build_app(state);

        let start_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/agent/runs")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "goal": "Cleanup temp table" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(start_resp.status(), StatusCode::OK);
        let paused: Value =
            serde_json::from_slice(&start_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(paused["run"]["status"], "awaiting_approval");
        let run_id = paused["run"]["id"].as_str().unwrap();
        let approval_id = paused["pending_approval"]["id"].as_str().unwrap();
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);

        let reject_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/agent/runs/{run_id}/reject"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "approval_id": approval_id, "reason": "Too risky" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(reject_resp.status(), StatusCode::OK);
        let rejected: Value =
            serde_json::from_slice(&reject_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(rejected["run"]["status"], "failed");
        assert_eq!(rejected["run"]["error_message"], "Too risky");
        assert_eq!(rejected["steps"][0]["status"], "rejected");
        assert!(rejected["pending_approval"].is_null());
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
    }
}
