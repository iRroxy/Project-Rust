use crate::registry::ToolRegistry;
use crate::tool::ToolExecutionError;
use ai_core::{AgentMessage, ModelProvider, ModelSelection, ToolChoice};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::mpsc::UnboundedSender;
use tracing::{Instrument, debug, warn};

/// Default upper bound on LLM-tool reasoning iterations per agent turn.
pub const DEFAULT_MAX_STEPS: usize = 6;

/// Default maximum consecutive recoverable failures tolerated per tool before aborting.
pub const DEFAULT_MAX_CONSECUTIVE_FAILURES: usize = 2;

const MAX_PREVIEW_CHARS: usize = 512;

/// Safety & orchestration parameters governing [`ToolLoopExecutor`].
#[derive(Debug, Clone)]
pub struct ToolLoopConfig {
    pub max_steps: usize,
    pub max_consecutive_failures_per_tool: usize,
    pub tool_timeout: Option<Duration>,
    pub tool_choice: Option<ToolChoice>,
}

impl Default for ToolLoopConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolLoopConfig {
    pub fn new() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_consecutive_failures_per_tool: DEFAULT_MAX_CONSECUTIVE_FAILURES,
            tool_timeout: None,
            tool_choice: Some(ToolChoice::auto()),
        }
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_max_consecutive_failures(mut self, max_failures: usize) -> Self {
        self.max_consecutive_failures_per_tool = max_failures;
        self
    }

    pub fn with_tool_timeout(mut self, timeout: Duration) -> Self {
        self.tool_timeout = Some(timeout);
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: Option<ToolChoice>) -> Self {
        self.tool_choice = tool_choice;
        self
    }
}

/// Execution status recorded for a single tool invocation step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallStatus {
    Succeeded,
    Retrying,
    Failed,
}

/// Audit trace record captured for every tool call dispatched during [`ToolLoopExecutor::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub step: usize,
    pub call_id: String,
    pub tool_name: String,
    pub arguments_raw: String,
    pub status: ToolCallStatus,
    pub output_preview: String,
    pub duration_ms: u64,
    pub consecutive_failures: usize,
}

/// Real-time execution lifecycle events emitted by [`ToolLoopExecutor::run_with_events`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AgentLoopEvent {
    ToolCall {
        step: usize,
        call_id: String,
        tool_name: String,
        arguments_raw: String,
    },
    ToolResult {
        step: usize,
        call_id: String,
        tool_name: String,
        status: ToolCallStatus,
        output_preview: String,
        duration_ms: u64,
    },
    FinalAnswer {
        step: usize,
        content: String,
    },
}

/// Successful completion payload from [`ToolLoopExecutor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolLoopResult {
    pub answer: String,
    pub steps: usize,
    pub messages: Vec<AgentMessage>,
    pub trace: Vec<ToolCallRecord>,
}

/// Errors terminating the agent execution loop.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ToolLoopError {
    #[error("agent loop requires at least one initial message")]
    EmptyMessages,

    #[error("LLM provider error: {0}")]
    LlmError(String),

    #[error("agent exceeded max_steps ({max_steps}) without producing a final answer")]
    MaxStepsExceeded { max_steps: usize },

    #[error(
        "tool '{tool}' failed {failures} consecutive times without recovery (last error: {last_error})"
    )]
    ConsecutiveToolFailures {
        tool: String,
        failures: usize,
        last_error: String,
    },

    #[error("tool '{tool}' failed fatally: {error}")]
    ToolFailed {
        tool: String,
        error: ToolExecutionError,
    },

    #[error("model returned an empty final answer without tool calls")]
    EmptyFinalAnswer,
}

/// Multi-turn tool-calling execution loop with structured self-correction retries and loop guards.
#[derive(Clone)]
pub struct ToolLoopExecutor {
    provider: Arc<dyn ModelProvider>,
    registry: ToolRegistry,
    config: ToolLoopConfig,
}

impl ToolLoopExecutor {
    pub fn new(
        provider: Arc<dyn ModelProvider>,
        registry: ToolRegistry,
        config: ToolLoopConfig,
    ) -> Self {
        Self {
            provider,
            registry,
            config,
        }
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    pub fn config(&self) -> &ToolLoopConfig {
        &self.config
    }

    /// Execute the agent loop until the model emits a final text answer or hits a safety limit.
    pub async fn run(
        &self,
        initial_messages: Vec<AgentMessage>,
        selection: ModelSelection<'_>,
    ) -> Result<ToolLoopResult, ToolLoopError> {
        self.run_with_events(initial_messages, selection, None)
            .await
    }

    /// Execute the agent loop while forwarding structured [`AgentLoopEvent`] milestones to
    /// `event_tx`.
    pub async fn run_with_events(
        &self,
        initial_messages: Vec<AgentMessage>,
        selection: ModelSelection<'_>,
        event_tx: Option<&UnboundedSender<AgentLoopEvent>>,
    ) -> Result<ToolLoopResult, ToolLoopError> {
        if initial_messages.is_empty() {
            return Err(ToolLoopError::EmptyMessages);
        }

        let max_steps = self.config.max_steps.max(1);
        let max_failures = self.config.max_consecutive_failures_per_tool.max(1);
        let tools = self.registry.tool_definitions();

        let mut messages = initial_messages;
        let mut trace = Vec::new();
        let mut consecutive_failures: HashMap<String, usize> = HashMap::new();

        for step in 1..=max_steps {
            let turn_span = tracing::info_span!(
                "agent.loop.turn",
                agent.turn = step,
                agent.max_turns = max_steps,
                agent.tools_count = tools.len(),
            );
            let turn_result: Option<Result<ToolLoopResult, ToolLoopError>> = async {
                debug!(step, max_steps, "Starting ToolLoopExecutor reasoning step");

                let response = match self
                    .provider
                    .chat_with_tools(
                        &messages,
                        &tools,
                        self.config.tool_choice.as_ref(),
                        selection,
                    )
                    .await
                {
                    Ok(resp) => resp,
                    Err(err) => return Some(Err(ToolLoopError::LlmError(err.to_string()))),
                };

                if !response.has_tool_calls() {
                    let answer = response.content.unwrap_or_default();
                    if answer.trim().is_empty() {
                        return Some(Err(ToolLoopError::EmptyFinalAnswer));
                    }
                    messages.push(AgentMessage::assistant_text(answer.clone()));
                    emit_event(
                        event_tx,
                        AgentLoopEvent::FinalAnswer {
                            step,
                            content: answer.clone(),
                        },
                    );
                    return Some(Ok(ToolLoopResult {
                        answer,
                        steps: step,
                        messages: std::mem::take(&mut messages),
                        trace: std::mem::take(&mut trace),
                    }));
                }

                let tool_calls = response.tool_calls.clone();
                messages.push(response.into_assistant_message());

                for call in tool_calls {
                    let call_id = call.id.clone();
                    let tool_name = call.function.name.clone();
                    let arguments_raw = call.function.arguments.clone();

                    emit_event(
                        event_tx,
                        AgentLoopEvent::ToolCall {
                            step,
                            call_id: call_id.clone(),
                            tool_name: tool_name.clone(),
                            arguments_raw: arguments_raw.clone(),
                        },
                    );

                    let tool_span = tracing::info_span!(
                        "agent.tool.execute",
                        agent.tool.name = %tool_name,
                        agent.tool.call_id = %call_id,
                    );
                    let started = Instant::now();
                    let exec_result = self
                        .dispatch_call(&tool_name, &arguments_raw)
                        .instrument(tool_span)
                        .await;
                    let duration_ms = started.elapsed().as_millis() as u64;

                    match exec_result {
                        Ok(output) => {
                            consecutive_failures.insert(tool_name.clone(), 0);
                            let preview = truncate_preview(&output.content, MAX_PREVIEW_CHARS);
                            trace.push(ToolCallRecord {
                                step,
                                call_id: call_id.clone(),
                                tool_name: tool_name.clone(),
                                arguments_raw,
                                status: ToolCallStatus::Succeeded,
                                output_preview: preview.clone(),
                                duration_ms,
                                consecutive_failures: 0,
                            });
                            emit_event(
                                event_tx,
                                AgentLoopEvent::ToolResult {
                                    step,
                                    call_id: call_id.clone(),
                                    tool_name: tool_name.clone(),
                                    status: ToolCallStatus::Succeeded,
                                    output_preview: preview,
                                    duration_ms,
                                },
                            );
                            messages.push(AgentMessage::tool_result(
                                call_id,
                                Some(tool_name),
                                output.content,
                            ));
                        }
                        Err(err) if err.is_recoverable() => {
                            let count = consecutive_failures
                                .entry(tool_name.clone())
                                .and_modify(|c| *c += 1)
                                .or_insert(1);
                            let failure_count = *count;
                            let feedback = err.to_model_feedback();
                            let preview = truncate_preview(&feedback, MAX_PREVIEW_CHARS);

                            if failure_count >= max_failures {
                                warn!(
                                    step,
                                    tool = %tool_name,
                                    failures = failure_count,
                                    error = %err,
                                    "Tool consecutive failure threshold reached"
                                );
                                trace.push(ToolCallRecord {
                                    step,
                                    call_id: call_id.clone(),
                                    tool_name: tool_name.clone(),
                                    arguments_raw,
                                    status: ToolCallStatus::Failed,
                                    output_preview: preview.clone(),
                                    duration_ms,
                                    consecutive_failures: failure_count,
                                });
                                emit_event(
                                    event_tx,
                                    AgentLoopEvent::ToolResult {
                                        step,
                                        call_id,
                                        tool_name: tool_name.clone(),
                                        status: ToolCallStatus::Failed,
                                        output_preview: preview,
                                        duration_ms,
                                    },
                                );
                                return Some(Err(ToolLoopError::ConsecutiveToolFailures {
                                    tool: tool_name,
                                    failures: failure_count,
                                    last_error: err.to_string(),
                                }));
                            }

                            warn!(
                                step,
                                tool = %tool_name,
                                failures = failure_count,
                                error = %err,
                                "Recoverable tool error; returning structured feedback for self-correction"
                            );
                            trace.push(ToolCallRecord {
                                step,
                                call_id: call_id.clone(),
                                tool_name: tool_name.clone(),
                                arguments_raw,
                                status: ToolCallStatus::Retrying,
                                output_preview: preview.clone(),
                                duration_ms,
                                consecutive_failures: failure_count,
                            });
                            emit_event(
                                event_tx,
                                AgentLoopEvent::ToolResult {
                                    step,
                                    call_id: call_id.clone(),
                                    tool_name: tool_name.clone(),
                                    status: ToolCallStatus::Retrying,
                                    output_preview: preview,
                                    duration_ms,
                                },
                            );
                            messages.push(AgentMessage::tool_result(
                                call_id,
                                Some(tool_name),
                                feedback,
                            ));
                        }
                        Err(err) => {
                            let feedback = err.to_model_feedback();
                            let preview = truncate_preview(&feedback, MAX_PREVIEW_CHARS);
                            let prior_failures =
                                consecutive_failures.get(&tool_name).copied().unwrap_or(0);
                            trace.push(ToolCallRecord {
                                step,
                                call_id: call_id.clone(),
                                tool_name: tool_name.clone(),
                                arguments_raw,
                                status: ToolCallStatus::Failed,
                                output_preview: preview.clone(),
                                duration_ms,
                                consecutive_failures: prior_failures + 1,
                            });
                            emit_event(
                                event_tx,
                                AgentLoopEvent::ToolResult {
                                    step,
                                    call_id,
                                    tool_name: tool_name.clone(),
                                    status: ToolCallStatus::Failed,
                                    output_preview: preview,
                                    duration_ms,
                                },
                            );
                            return Some(Err(ToolLoopError::ToolFailed {
                                tool: tool_name,
                                error: err,
                            }));
                        }
                    }
                }

                None
            }
            .instrument(turn_span)
            .await;

            if let Some(result) = turn_result {
                return result;
            }
        }

        Err(ToolLoopError::MaxStepsExceeded { max_steps })
    }

    async fn dispatch_call(
        &self,
        tool_name: &str,
        arguments_raw: &str,
    ) -> Result<crate::tool::ToolOutput, ToolExecutionError> {
        if !self.registry.contains(tool_name) {
            return Err(ToolExecutionError::NotFound(tool_name.to_string()));
        }

        let parsed_args = parse_tool_arguments(arguments_raw)?;
        match self.config.tool_timeout {
            Some(timeout) => {
                let timeout_ms = timeout.as_millis() as u64;
                tokio::time::timeout(timeout, self.registry.execute(tool_name, parsed_args))
                    .await
                    .map_err(|_| ToolExecutionError::Timeout {
                        tool: tool_name.to_string(),
                        timeout_ms,
                    })?
            }
            None => self.registry.execute(tool_name, parsed_args).await,
        }
    }
}

fn parse_tool_arguments(raw: &str) -> Result<Value, ToolExecutionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    serde_json::from_str::<Value>(trimmed).map_err(|err| {
        ToolExecutionError::Validation(format!(
            "invalid JSON in tool arguments ({err}); provide a single valid JSON object"
        ))
    })
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let cut_byte = text
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(text.len());
    format!("{}...", &text[..cut_byte])
}

fn emit_event(tx: Option<&UnboundedSender<AgentLoopEvent>>, event: AgentLoopEvent) {
    if let Some(sender) = tx {
        let _ = sender.send(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::register_builtin_knowledge_tools;
    use crate::tool::{ToolOutput, ToolRiskLevel};
    use ai_core::llm::ChatMessage;
    use ai_core::provider::{BoxFuture, ModelSelectionError, TokenStream};
    use ai_core::{ToolCall, ToolCallFunction, ToolChatResponse, ToolDefinition};
    use anyhow::Result;
    use schemars::JsonSchema;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    struct ScriptedToolLlm {
        responses: Mutex<VecDeque<ToolChatResponse>>,
        seen_messages: Mutex<Vec<Vec<AgentMessage>>>,
    }

    impl ScriptedToolLlm {
        fn new(responses: Vec<ToolChatResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(VecDeque::from(responses)),
                seen_messages: Mutex::new(Vec::new()),
            })
        }

        fn recorded_turns(&self) -> Vec<Vec<AgentMessage>> {
            self.seen_messages.lock().unwrap().clone()
        }
    }

    impl ModelProvider for ScriptedToolLlm {
        fn resolve_model(
            &self,
            _selection: ModelSelection<'_>,
        ) -> std::result::Result<String, ModelSelectionError> {
            Ok("scripted-tool-llm".to_string())
        }

        fn chat_completion<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, Result<String>> {
            Box::pin(async { Ok(String::new()) })
        }

        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, Result<TokenStream>> {
            Box::pin(async { anyhow::bail!("unused in test") })
        }

        fn structured_completion<'a>(
            &'a self,
            _prompt: &'a str,
            _schema: &'a Value,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, Result<Value>> {
            Box::pin(async { anyhow::bail!("unused in test") })
        }

        fn chat_with_tools<'a>(
            &'a self,
            messages: &'a [AgentMessage],
            _tools: &'a [ToolDefinition],
            _tool_choice: Option<&'a ToolChoice>,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, Result<ToolChatResponse>> {
            Box::pin(async move {
                self.seen_messages.lock().unwrap().push(messages.to_vec());
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no more scripted responses"))
            })
        }
    }

    fn tool_call_response(id: &str, name: &str, args: &str) -> ToolChatResponse {
        ToolChatResponse {
            content: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: name.to_string(),
                    arguments: args.to_string(),
                },
            }],
            finish_reason: Some("tool_calls".to_string()),
        }
    }

    fn final_answer_response(content: &str) -> ToolChatResponse {
        ToolChatResponse {
            content: Some(content.to_string()),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_string()),
        }
    }

    #[tokio::test]
    async fn happy_path_executes_builtin_tool_and_emits_events() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let llm = ScriptedToolLlm::new(vec![
            tool_call_response(
                "call_1",
                "parse_code_symbols",
                r#"{"source":"pub fn add(a: i32, b: i32) -> i32 { a + b }","language":"rust"}"#,
            ),
            final_answer_response("Parsed function `add` successfully."),
        ]);

        let executor = ToolLoopExecutor::new(llm.clone(), registry, ToolLoopConfig::default());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let result = executor
            .run_with_events(
                vec![AgentMessage::user("Parse `add` in Rust")],
                ModelSelection::Default,
                Some(&tx),
            )
            .await
            .expect("happy path should succeed");

        assert_eq!(result.answer, "Parsed function `add` successfully.");
        assert_eq!(result.steps, 2);
        assert_eq!(result.trace.len(), 1);
        assert_eq!(result.trace[0].status, ToolCallStatus::Succeeded);
        assert!(result.trace[0].output_preview.contains("\"add\""));

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(events.len(), 3);
        assert!(matches!(
            events[0],
            AgentLoopEvent::ToolCall { step: 1, .. }
        ));
        assert!(matches!(
            events[1],
            AgentLoopEvent::ToolResult {
                step: 1,
                status: ToolCallStatus::Succeeded,
                ..
            }
        ));
        assert!(matches!(
            events[2],
            AgentLoopEvent::FinalAnswer { step: 2, .. }
        ));
    }

    #[tokio::test]
    async fn self_correction_recovers_from_malformed_json_and_schema_errors() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let llm = ScriptedToolLlm::new(vec![
            // Step 1: malformed JSON
            tool_call_response("call_bad_json", "parse_code_symbols", "{bad json"),
            // Step 2: valid JSON, missing required `source`
            tool_call_response(
                "call_missing_src",
                "parse_code_symbols",
                r#"{"language":"rust"}"#,
            ),
            // Step 3: corrected call succeeds
            tool_call_response(
                "call_ok",
                "parse_code_symbols",
                r#"{"source":"pub struct Engine;","language":"rust"}"#,
            ),
            // Step 4: final response
            final_answer_response("Found struct `Engine` after correcting arguments."),
        ]);

        let executor = ToolLoopExecutor::new(
            llm.clone(),
            registry,
            ToolLoopConfig::default().with_max_consecutive_failures(3),
        );

        let result = executor
            .run(
                vec![AgentMessage::user("Inspect struct Engine")],
                ModelSelection::Default,
            )
            .await
            .expect("loop should self-correct and succeed");

        assert_eq!(result.steps, 4);
        assert_eq!(result.trace.len(), 3);
        assert_eq!(result.trace[0].status, ToolCallStatus::Retrying);
        assert_eq!(result.trace[0].consecutive_failures, 1);
        assert_eq!(result.trace[1].status, ToolCallStatus::Retrying);
        assert_eq!(result.trace[1].consecutive_failures, 2);
        assert_eq!(result.trace[2].status, ToolCallStatus::Succeeded);
        assert_eq!(result.trace[2].consecutive_failures, 0);

        let turns = llm.recorded_turns();
        assert_eq!(turns.len(), 4);
        match &turns[1][2] {
            AgentMessage::Tool {
                tool_call_id,
                content,
                ..
            } => {
                assert_eq!(tool_call_id, "call_bad_json");
                assert!(content.contains("VALIDATION_ERROR"));
            }
            other => panic!("expected tool feedback message, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn aborts_when_consecutive_failures_reach_limit() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let llm = ScriptedToolLlm::new(vec![
            tool_call_response("c1", "parse_code_symbols", r#"{"language":"rust"}"#),
            tool_call_response("c2", "parse_code_symbols", r#"{"language":"rust"}"#),
        ]);

        let executor = ToolLoopExecutor::new(
            llm,
            registry,
            ToolLoopConfig::default().with_max_consecutive_failures(2),
        );

        let err = executor
            .run(
                vec![AgentMessage::user("Trigger consecutive failure guard")],
                ModelSelection::Default,
            )
            .await
            .expect_err("consecutive failure cap must trip");

        assert!(matches!(
            err,
            ToolLoopError::ConsecutiveToolFailures {
                ref tool,
                failures: 2,
                ..
            } if tool == "parse_code_symbols"
        ));
    }

    #[tokio::test]
    async fn aborts_when_max_steps_exceeded() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let valid_args = r#"{"source":"pub fn x() {}","language":"rust"}"#;
        let llm = ScriptedToolLlm::new(vec![
            tool_call_response("c1", "parse_code_symbols", valid_args),
            tool_call_response("c2", "parse_code_symbols", valid_args),
            tool_call_response("c3", "parse_code_symbols", valid_args),
        ]);

        let executor =
            ToolLoopExecutor::new(llm, registry, ToolLoopConfig::default().with_max_steps(2));

        let err = executor
            .run(
                vec![AgentMessage::user("Loop indefinitely")],
                ModelSelection::Default,
            )
            .await
            .expect_err("max_steps guard must trip");

        assert_eq!(err, ToolLoopError::MaxStepsExceeded { max_steps: 2 });
    }

    #[derive(Debug, Deserialize, JsonSchema)]
    #[serde(deny_unknown_fields)]
    struct SlowArgs {
        delay_ms: u64,
    }

    #[tokio::test]
    async fn aborts_when_executor_tool_timeout_expires() {
        let mut registry = ToolRegistry::new();
        registry
            .register_typed(
                "slow_probe",
                "Sleep for delay_ms milliseconds",
                ToolRiskLevel::ReadOnly,
                |args: SlowArgs| async move {
                    tokio::time::sleep(Duration::from_millis(args.delay_ms)).await;
                    Ok(ToolOutput::text("ok"))
                },
            )
            .unwrap();

        let llm = ScriptedToolLlm::new(vec![tool_call_response(
            "c_slow",
            "slow_probe",
            r#"{"delay_ms":200}"#,
        )]);

        let executor = ToolLoopExecutor::new(
            llm,
            registry,
            ToolLoopConfig::default().with_tool_timeout(Duration::from_millis(30)),
        );

        let err = executor
            .run(
                vec![AgentMessage::user("Run slow probe")],
                ModelSelection::Default,
            )
            .await
            .expect_err("executor tool_timeout must fail loop");

        assert!(matches!(
            err,
            ToolLoopError::ToolFailed {
                ref tool,
                error: ToolExecutionError::Timeout { .. }
            } if tool == "slow_probe"
        ));
    }
}
