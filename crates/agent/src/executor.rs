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
