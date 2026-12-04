use crate::provider::{BoxFuture, ModelProvider, ModelSelection, ModelSelectionError, TokenStream};
use crate::trace_context::inject_current_context_into_reqwest;
use anyhow::{Context, Result, bail};
use eventsource_stream::Eventsource;
use futures_util::{Stream, StreamExt};
use reqwest::Client;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::time::Duration;
use tracing::Instrument;

const NON_STREAM_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_ERROR_BODY_BYTES: usize = 1024;

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    api_base: String,
    api_key: String,
    model: String,
    allow_mock: bool,
}

#[derive(Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage<'a>],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
}

#[derive(Serialize)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// JSON Schema definition of a callable function exposed to OpenAI-compatible models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// Tool definition entry passed in the `tools` array of `/chat/completions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

impl ToolDefinition {
    /// Construct an OpenAI `"function"` tool definition.
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            function: FunctionDefinition {
                name: name.into(),
                description: description.into(),
                parameters,
            },
        }
    }
}

/// Standard OpenAI `tool_choice` string modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoiceMode {
    Auto,
    None,
    Required,
}

/// Named function selector inside [`ToolChoice::Named`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedToolChoice {
    pub name: String,
}

/// OpenAI `tool_choice` directive controlling whether and which tool the model invokes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(ToolChoiceMode),
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: NamedToolChoice,
    },
}

impl ToolChoice {
    pub fn auto() -> Self {
        Self::Mode(ToolChoiceMode::Auto)
    }

    pub fn none() -> Self {
        Self::Mode(ToolChoiceMode::None)
    }

    pub fn required() -> Self {
        Self::Mode(ToolChoiceMode::Required)
    }

    pub fn function(name: impl Into<String>) -> Self {
        Self::Named {
            kind: "function".to_string(),
            function: NamedToolChoice { name: name.into() },
        }
    }
}

fn default_function_type() -> String {
    "function".to_string()
}

/// Function name and raw JSON arguments string emitted inside an assistant `tool_call`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// Single tool invocation requested by an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// Polymorphic OpenAI-compatible conversation message supporting `system`, `user`,
/// `assistant` (text and/or `tool_calls`), and `tool` execution result turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum AgentMessage {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        content: String,
    },
}

impl AgentMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self::System {
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::User {
            content: content.into(),
        }
    }

    pub fn assistant_text(content: impl Into<String>) -> Self {
        Self::Assistant {
            content: Some(content.into()),
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self::Assistant {
            content,
            tool_calls,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: Option<String>,
        content: impl Into<String>,
    ) -> Self {
        Self::Tool {
            tool_call_id: tool_call_id.into(),
            name,
            content: content.into(),
        }
    }
}

/// Parsed single-turn response from a tool-aware chat completion request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolChatResponse {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
}

impl ToolChatResponse {
    /// Returns `true` if the assistant requested one or more tool invocations.
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// Convert this response into an [`AgentMessage::Assistant`] turn ready to append to history.
    pub fn into_assistant_message(self) -> AgentMessage {
        AgentMessage::Assistant {
            content: self.content,
            tool_calls: self.tool_calls,
        }
    }
}

#[derive(Serialize)]
struct ToolChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [AgentMessage],
    stream: bool,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    tools: &'a [ToolDefinition],
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat {
    JsonObject,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    finish_reason: Option<String>,
    message: ChatMessageResponse,
}

#[derive(Deserialize)]
struct ChatMessageResponse {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    refusal: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Deserialize)]
struct ChatStreamResponse {
    choices: Vec<ChatStreamChoice>,
}

#[derive(Deserialize)]
struct ChatStreamChoice {
    delta: ChatStreamDelta,
}

#[derive(Deserialize)]
struct ChatStreamDelta {
    content: Option<String>,
}

fn is_placeholder_key(api_key: &str) -> bool {
    api_key.is_empty() || api_key == "sk-your-key-here"
}

fn trace_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    inject_current_context_into_reqwest(&mut headers);
    headers
}

fn truncate_error_body(body: &str) -> &str {
    if body.len() <= MAX_ERROR_BODY_BYTES {
        return body;
    }
    let mut end = MAX_ERROR_BODY_BYTES;
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    &body[..end]
}

impl LlmClient {
    pub fn new(api_base: String, api_key: String, model: String) -> Self {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(10)
            .build()
            .expect("Failed to build reqwest client");

        Self {
            http,
            api_base: api_base.trim().trim_end_matches('/').to_string(),
            api_key: api_key.trim().to_string(),
            model: model.trim().to_string(),
            allow_mock: true,
        }
    }

    /// Control whether non-streaming `chat_completion` may fall back to a mock reply
    /// when `LLM_API_KEY` is missing or placeholder (should be `false` in production).
    pub fn with_mock_fallback(mut self, allow_mock: bool) -> Self {
        self.allow_mock = allow_mock;
        self
    }

    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub async fn chat_completion(&self, messages: &[ChatMessage<'_>]) -> Result<String> {
        let model = self.resolve_model(ModelSelection::Default)?;
        self.chat_completion_with_model(messages, &model).await
    }

    async fn chat_completion_with_model(
        &self,
        messages: &[ChatMessage<'_>],
        model: &str,
    ) -> Result<String> {
        let span = tracing::info_span!(
            "llm.chat_completion",
            gen_ai.operation.name = "chat",
            gen_ai.request.model = %model,
            llm.message_count = messages.len(),
        );
        async move {
            if is_placeholder_key(&self.api_key) {
                if !self.allow_mock {
                    bail!("LLM_API_KEY is required in production mode");
                }
                tracing::warn!("LLM_API_KEY not configured, returning mock response");

                let prompt = messages
                    .iter()
                    .rev()
                    .find(|message| message.role == "user")
                    .map(|message| message.content)
                    .unwrap_or_default();

                return Ok(format!("[Mock LLM ({model})] You said: {prompt}"));
            }

            let url = format!("{}/chat/completions", self.api_base);
            let req_body = ChatCompletionRequest {
                model,
                messages,
                stream: false,
                response_format: None,
            };

            let resp = self
                .http
                .post(&url)
                .timeout(NON_STREAM_TIMEOUT)
                .bearer_auth(&self.api_key)
                .headers(trace_headers())
                .json(&req_body)
                .send()
                .await
                .context("Failed to send request to LLM API")?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_text = resp.text().await.unwrap_or_default();
                bail!(
                    "LLM API returned error {}: {}",
                    status,
                    truncate_error_body(&err_text)
                );
            }

            let data: ChatCompletionResponse = resp
                .json()
                .await
                .context("Failed to parse LLM response JSON")?;

            let choice = data
                .choices
                .into_iter()
                .next()
                .context("LLM returned no completion choices")?;

            if let Some(refusal) = choice.message.refusal {
                bail!("LLM refused the request: {refusal}");
            }

            let reply = choice
                .message
                .content
                .context("LLM returned null completion content")?;

            Ok(reply)
        }
        .instrument(span)
        .await
    }

    /// Perform a single-turn OpenAI-compatible chat completion with optional function `tools`
    /// definitions and `tool_choice` control, returning either text content or `tool_calls`.
    pub async fn chat_with_tools(
        &self,
        messages: &[AgentMessage],
        tools: &[ToolDefinition],
        tool_choice: Option<&ToolChoice>,
    ) -> Result<ToolChatResponse> {
        let model = self.resolve_model(ModelSelection::Default)?;
        self.chat_with_tools_with_model(messages, tools, tool_choice, &model)
            .await
    }

    async fn chat_with_tools_with_model(
        &self,
        messages: &[AgentMessage],
        tools: &[ToolDefinition],
        tool_choice: Option<&ToolChoice>,
        model: &str,
    ) -> Result<ToolChatResponse> {
        let span = tracing::info_span!(
            "llm.chat_with_tools",
            gen_ai.operation.name = "chat",
            gen_ai.request.model = %model,
            llm.message_count = messages.len(),
            llm.tools_count = tools.len(),
        );
        async move {
            if messages.is_empty() {
                bail!("messages cannot be empty");
            }
            if is_placeholder_key(&self.api_key) {
                bail!("LLM_API_KEY is required for tool calling");
            }

            let effective_tool_choice = if tools.is_empty() { None } else { tool_choice };
            let url = format!("{}/chat/completions", self.api_base);
            let req_body = ToolChatCompletionRequest {
                model,
                messages,
                stream: false,
                tools,
                tool_choice: effective_tool_choice,
            };

            let resp = self
                .http
                .post(&url)
                .timeout(NON_STREAM_TIMEOUT)
                .bearer_auth(&self.api_key)
                .headers(trace_headers())
                .json(&req_body)
                .send()
                .await
                .context("Failed to send tool-calling request to LLM API")?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_text = resp.text().await.unwrap_or_default();
                bail!(
                    "LLM API returned error {}: {}",
                    status,
                    truncate_error_body(&err_text)
                );
            }

            let data: ChatCompletionResponse = resp
                .json()
                .await
                .context("Failed to parse tool-calling LLM response JSON")?;

            let choice = data
                .choices
                .into_iter()
                .next()
                .context("LLM returned no completion choices")?;

            if let Some(refusal) = choice.message.refusal {
                bail!("LLM refused the request: {refusal}");
            }

            let tool_calls = choice.message.tool_calls.unwrap_or_default();
            if choice.message.content.is_none() && tool_calls.is_empty() {
                bail!("LLM returned null content and no tool calls");
            }

            Ok(ToolChatResponse {
                content: choice.message.content,
                tool_calls,
                finish_reason: choice.finish_reason,
            })
        }
        .instrument(span)
        .await
    }

    /// Generate a JSON value guided by `T`'s schema, validate it, and decode it into `T`.
    pub async fn generate_structured<T>(&self, prompt: &str) -> Result<T>
    where
        T: JsonSchema + DeserializeOwned + 'static,
    {
        crate::provider::generate_structured(self, prompt, ModelSelection::Default).await
    }

    async fn structured_completion_with_model(
        &self,
        prompt: &str,
        schema: &serde_json::Value,
        model: &str,
    ) -> Result<serde_json::Value> {
        let span = tracing::info_span!(
            "llm.structured_completion",
            gen_ai.operation.name = "chat",
            gen_ai.request.model = %model,
            llm.structured = true,
        );
        async move {
            let prompt = prompt.trim();
            if prompt.is_empty() {
                bail!("Structured output prompt cannot be empty");
            }
            if is_placeholder_key(&self.api_key) {
                bail!("LLM_API_KEY is required for structured output");
            }

            let instruction = format!(
                "Return only valid JSON matching this JSON Schema. \
                 Put the requested value in the result field. \
                 Do not include Markdown or commentary.\nJSON Schema:\n{schema}"
            );
            let messages = [
                ChatMessage {
                    role: "system",
                    content: &instruction,
                },
                ChatMessage {
                    role: "user",
                    content: prompt,
                },
            ];
            let response = self
                .http
                .post(format!("{}/chat/completions", self.api_base))
                .timeout(NON_STREAM_TIMEOUT)
                .bearer_auth(&self.api_key)
                .headers(trace_headers())
                .json(&ChatCompletionRequest {
                    model,
                    messages: &messages,
                    stream: false,
                    response_format: Some(ResponseFormat::JsonObject),
                })
                .send()
                .await
                .context("Failed to request structured output")?;

            if !response.status().is_success() {
                let status = response.status();
                let err_text = response.text().await.unwrap_or_default();
                bail!(
                    "LLM rejected structured output request ({status}): {}",
                    truncate_error_body(&err_text)
                );
            }

            let data: ChatCompletionResponse = response
                .json()
                .await
                .context("Failed to parse structured output response")?;
            let choice = data
                .choices
                .into_iter()
                .next()
                .context("LLM returned no structured output choices")?;
            if let Some(refusal) = choice.message.refusal {
                bail!("LLM refused the structured output request: {refusal}");
            }
            if choice.finish_reason.as_deref() != Some("stop") {
                bail!("LLM structured output did not finish normally");
            }
            let content = choice
                .message
                .content
                .context("LLM returned null structured output")?;
            if content.trim().is_empty() {
                bail!("LLM returned empty structured output");
            }

            serde_json::from_str(&content).context("Invalid structured output JSON")
        }
        .instrument(span)
        .await
    }

    pub async fn chat_stream(
        &self,
        messages: &[ChatMessage<'_>],
    ) -> Result<impl Stream<Item = Result<String>> + Send + 'static + use<>> {
        let model = self.resolve_model(ModelSelection::Default)?;
        self.chat_stream_with_model(messages, &model).await
    }

    async fn chat_stream_with_model(
        &self,
        messages: &[ChatMessage<'_>],
        model: &str,
    ) -> Result<impl Stream<Item = Result<String>> + Send + 'static + use<>> {
        let span = tracing::info_span!(
            "llm.chat_stream",
            gen_ai.operation.name = "chat",
            gen_ai.request.model = %model,
            llm.message_count = messages.len(),
            llm.stream = true,
        );
        async move {
            if is_placeholder_key(&self.api_key) {
                bail!("LLM_API_KEY is required for real token streaming");
            }

            let response = self
                .http
                .post(format!("{}/chat/completions", self.api_base))
                .bearer_auth(&self.api_key)
                .headers(trace_headers())
                .json(&ChatCompletionRequest {
                    model,
                    messages,
                    stream: true,
                    response_format: None,
                })
                .send()
                .await
                .context("Failed to start LLM stream")?;

            if !response.status().is_success() {
                let status = response.status();
                let err_text = response.text().await.unwrap_or_default();
                bail!(
                    "LLM rejected streaming request ({status}): {}",
                    truncate_error_body(&err_text)
                );
            }

            let body = response.bytes_stream();

            Ok(async_stream::try_stream! {
                let events = body.eventsource();
                futures_util::pin_mut!(events);

                let mut done = false;

                while let Some(event) = events.next().await {
                    let event = event.context("Failed to read LLM SSE event")?;
                    let payload = event.data.trim();

                    // Skip empty SSE keep-alive frames
                    if payload.is_empty() {
                        continue;
                    }

                    if payload == "[DONE]" {
                        done = true;
                        break;
                    }

                    let chunk: ChatStreamResponse =
                        serde_json::from_str(payload)
                            .context("Invalid LLM stream JSON")?;

                    if let Some(choice) = chunk.choices.into_iter().next()
                        && let Some(content) = choice.delta.content
                        && !content.is_empty()
                    {
                        yield content;
                    }
                }

                if !done {
                    Err(anyhow::anyhow!("LLM stream ended before [DONE]"))?;
                }
            })
        }
        .instrument(span)
        .await
    }
}

impl ModelProvider for LlmClient {
    fn resolve_model(&self, selection: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
        match selection {
            ModelSelection::Default => {
                let trimmed = self.model.trim();
                if trimmed.is_empty() {
                    Err(ModelSelectionError::EmptyModel)
                } else {
                    Ok(trimmed.to_string())
                }
            }
            ModelSelection::Model(model) => {
                let trimmed = model.trim();
                if trimmed.is_empty() {
                    Err(ModelSelectionError::EmptyModel)
                } else {
                    Ok(trimmed.to_string())
                }
            }
            ModelSelection::Tier(tier) => Err(ModelSelectionError::UnconfiguredTier(tier)),
        }
    }

    fn chat_completion<'a>(
        &'a self,
        messages: &'a [ChatMessage<'a>],
        selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move {
            let model = self.resolve_model(selection)?;
            self.chat_completion_with_model(messages, &model).await
        })
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage<'a>],
        selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, Result<TokenStream>> {
        Box::pin(async move {
            let model = self.resolve_model(selection)?;
            let stream = self.chat_stream_with_model(messages, &model).await?;
            Ok(Box::pin(stream) as TokenStream)
        })
    }

    fn structured_completion<'a>(
        &'a self,
        prompt: &'a str,
        schema: &'a serde_json::Value,
        selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, Result<serde_json::Value>> {
        Box::pin(async move {
            let model = self.resolve_model(selection)?;
            self.structured_completion_with_model(prompt, schema, &model)
                .await
        })
    }

    fn chat_with_tools<'a>(
        &'a self,
        messages: &'a [AgentMessage],
        tools: &'a [ToolDefinition],
        tool_choice: Option<&'a ToolChoice>,
        selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, Result<ToolChatResponse>> {
        Box::pin(async move {
            let model = self.resolve_model(selection)?;
            self.chat_with_tools_with_model(messages, tools, tool_choice, &model)
                .await
        })
    }
}
