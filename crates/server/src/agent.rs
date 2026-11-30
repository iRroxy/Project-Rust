use crate::{
    error::{AppError, AppResult},
    state::AppState,
};
use ai_agent::{
    AgentLoopEvent, DEFAULT_MAX_CONSECUTIVE_FAILURES, DEFAULT_MAX_STEPS, DocumentChunkEntry,
    DocumentChunkPage, DocumentChunkStore, ToolCallRecord, ToolCallStatus, ToolExecutionError,
    ToolLoopConfig, ToolLoopError, ToolLoopExecutor, ToolRegistry,
    register_builtin_knowledge_tools,
};
use ai_core::{AgentMessage, HybridSearchService, ModelTier, provider::BoxFuture};
use ai_db::{ChunkRepository, PgPool};
use axum::{
    Json,
    extract::State,
    response::{
        Sse,
        sse::{Event, KeepAlive},
    },
};
use serde::{Deserialize, Serialize};
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::mpsc;
use tokio_stream::{Stream, wrappers::ReceiverStream};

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
}

impl PgDocumentChunkStore {
    pub fn new(db: PgPool) -> Self {
        Self { db }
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
            let rows = ChunkRepository::list_chunks_by_document(&self.db, document_id)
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
    let mut registry = ToolRegistry::new();
    let chunk_store: Arc<dyn DocumentChunkStore> = Arc::new(PgDocumentChunkStore::new(db));
    register_builtin_knowledge_tools(&mut registry, Some(hybrid_search), Some(chunk_store))
        .expect("built-in knowledge tools must always register cleanly");
    registry
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentHistoryMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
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

/// POST /api/agent/chat/stream — Executes the multi-turn tool-calling loop and streams
/// `tool_call`, `tool_result`, `delta`, and `done` (or `error`) SSE events, cancelling any
/// in-flight tool execution immediately if the client disconnects.
pub async fn agent_chat_stream(
    State(state): State<AppState>,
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
    let messages =
        build_agent_messages(prompt, payload.system_prompt.as_deref(), &payload.history)?;

    let executor = ToolLoopExecutor::new(Arc::clone(&state.llm), state.agent_tools.clone(), config);
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);

    tokio::spawn(async move {
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentLoopEvent>();
        let model_sel = owned_model_selection.as_selection();
        let mut exec_fut = Box::pin(executor.run_with_events(messages, model_sel, Some(&ev_tx)));

        let loop_result = loop {
            tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Agent SSE client disconnected; aborting in-flight tool loop");
                    return;
                }
                maybe_ev = ev_rx.recv() => {
                    match maybe_ev {
                        Some(ev) => {
                            if !forward_agent_event(&tx, ev).await {
                                tracing::info!("Agent SSE receiver dropped while sending event");
                                return;
                            }
                        }
                        None => continue,
                    }
                }
                res = &mut exec_fut => {
                    break res;
                }
            }
        };

        while let Ok(ev) = ev_rx.try_recv() {
            if !forward_agent_event(&tx, ev).await {
                return;
            }
        }

        if tx.is_closed() {
            return;
        }

        match loop_result {
            Ok(result) => {
                if let Ok(delta_event) = Event::default().event("delta").json_data(&result.answer)
                    && tx.send(Ok(delta_event)).await.is_err()
                {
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
                let (code, message) = error_code_and_message(&err);
                tracing::warn!(code, error = %message, "Agent execution loop terminated with error");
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
    });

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

#[cfg(test)]
mod tests {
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
    }

    impl ScriptedAgentProvider {
        fn new(responses: Vec<ToolChatResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(VecDeque::from(responses)),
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
            Box::pin(async { Ok(String::new()) })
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
            Box::pin(async { anyhow::bail!("unused") })
        }

        fn chat_with_tools<'a>(
            &'a self,
            _messages: &'a [AgentMessage],
            _tools: &'a [ToolDefinition],
            _tool_choice: Option<&'a ToolChoice>,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<ToolChatResponse>> {
            Box::pin(async move {
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no more scripted responses"))
            })
        }
    }

    fn test_config() -> AppConfig {
        AppConfig {
            app_env: "test".to_string(),
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: String::new(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            embedding: crate::state::EmbeddingConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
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

    #[tokio::test]
    async fn agent_chat_stream_emits_tool_call_tool_result_delta_and_done_in_order() {
        let provider = ScriptedAgentProvider::new(vec![
            tool_call_resp(
                "call_parse_1",
                "parse_code_symbols",
                r#"{"source":"pub fn greet() -> &'static str { \"hi\" }","language":"rust"}"#,
            ),
            final_resp("Detected public Rust function `greet`."),
        ]);
        let app = build_app(test_state(provider));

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

    #[tokio::test]
    async fn agent_chat_stream_emits_structured_error_event_on_max_steps() {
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
        let app = build_app(test_state(provider));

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

    #[tokio::test]
    async fn agent_chat_stream_aborts_inflight_tool_when_client_disconnects() {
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
        let state = test_state(provider).with_agent_tools(registry);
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
}
