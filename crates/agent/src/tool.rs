use ai_core::provider::BoxFuture;
use jsonschema::Validator;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::future::Future;
use std::marker::PhantomData;
use thiserror::Error;

/// Default maximum character count retained per tool output payload.
pub const DEFAULT_MAX_TOOL_OUTPUT_CHARS: usize = 8_000;

/// Maximum length allowed for a registered tool name (aligned with OpenAI function limits).
pub const MAX_TOOL_NAME_LEN: usize = 64;

/// Validate that a tool name is non-empty, <= 64 chars, starts with ASCII alphanumeric or `_`,
/// and contains only ASCII alphanumeric, `_`, or `-`.
pub fn is_valid_tool_name(name: &str) -> bool {
    if name.is_empty() || name.len() > MAX_TOOL_NAME_LEN {
        return false;
    }
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Risk classification used to gate write/side-effecting tools behind HITL approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRiskLevel {
    ReadOnly,
    RequiresApproval,
}

/// Declarative metadata and JSON Schema describing an executable tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
    pub risk_level: ToolRiskLevel,
}

impl ToolSpec {
    /// Export this tool specification in OpenAI Chat Completions `tools[]` JSON format.
    pub fn to_openai_tool_json(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            }
        })
    }

    /// Convert this tool specification into a typed [`ai_core::ToolDefinition`].
    pub fn to_tool_definition(&self) -> ai_core::ToolDefinition {
        ai_core::ToolDefinition::function(
            self.name.clone(),
            self.description.clone(),
            self.parameters_schema.clone(),
        )
    }
}

/// Result returned by executing a [`Tool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolOutput {
    pub content: String,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

impl ToolOutput {
    /// Construct a plain-text [`ToolOutput`].
    pub fn text(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            truncated: false,
            metadata: None,
        }
    }

    /// Serialize any `Serialize` value into compact JSON as the tool output content.
    pub fn json<T: Serialize>(value: &T) -> Result<Self, ToolExecutionError> {
        let content = serde_json::to_string(value).map_err(|err| {
            ToolExecutionError::Fatal(format!("failed to serialize output: {err}"))
        })?;
        Ok(Self {
            content,
            truncated: false,
            metadata: None,
        })
    }

    /// Attach optional structured metadata alongside the text content.
    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Truncate `content` to at most `max_chars` Unicode scalar values without splitting UTF-8
    /// code points, appending a clear truncation notice when trimming occurs.
    pub fn truncate_chars(mut self, max_chars: usize) -> Self {
        let total_chars = self.content.chars().count();
        if total_chars <= max_chars {
            return self;
        }

        let cut_byte = if max_chars == 0 {
            0
        } else {
            self.content
                .char_indices()
                .nth(max_chars)
                .map(|(idx, _)| idx)
                .unwrap_or(self.content.len())
        };

        self.content.truncate(cut_byte);
        self.content
            .push_str(&format!("\n...[truncated to {max_chars} chars]"));
        self.truncated = true;
        self
    }
}

/// Errors encountered when constructing or registering a tool.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ToolRegistrationError {
    #[error("invalid tool name '{0}': must be 1..=64 chars matching ^[a-zA-Z0-9_][a-zA-Z0-9_-]*$")]
    InvalidToolName(String),

    #[error("duplicate tool registration: '{0}'")]
    DuplicateTool(String),

    #[error("failed to compile JSON Schema for tool '{tool}': {message}")]
    SchemaCompilation { tool: String, message: String },
}

/// Errors returned while dispatching or running a tool call.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ToolExecutionError {
    #[error("tool not found: '{0}'")]
    NotFound(String),

    #[error("invalid tool arguments: {0}")]
    Validation(String),

    #[error("recoverable tool execution error: {0}")]
    Recoverable(String),

    #[error("tool '{tool}' timed out after {timeout_ms} ms")]
    Timeout { tool: String, timeout_ms: u64 },

    #[error("fatal tool execution error: {0}")]
    Fatal(String),
}

impl ToolExecutionError {
    /// Whether the LLM can reasonably self-correct and retry based on this error.
    pub fn is_recoverable(&self) -> bool {
        matches!(self, Self::Validation(_) | Self::Recoverable(_))
    }

    /// Format the error into structured guidance for feeding back to the LLM in `role: "tool"`.
    pub fn to_model_feedback(&self) -> String {
        match self {
            Self::Validation(msg) => format!(
                "VALIDATION_ERROR (recoverable): {msg}. Check parameter names, types, and required fields, then retry."
            ),
            Self::Recoverable(msg) => {
                format!("RECOVERABLE_ERROR: {msg}. Adjust parameters or try another query.")
            }
            Self::NotFound(name) => format!("TOOL_NOT_FOUND: '{name}' is not registered."),
            Self::Timeout { tool, timeout_ms } => {
                format!("TIMEOUT_ERROR: tool '{tool}' exceeded {timeout_ms} ms.")
            }
            Self::Fatal(msg) => format!("FATAL_ERROR: {msg}"),
        }
    }
}

/// Object-safe async tool interface stored in registries and invoked by agent loops.
pub trait Tool: Send + Sync {
    /// Static declarative specification and parameter JSON Schema for this tool.
    fn spec(&self) -> &ToolSpec;

    /// Validate JSON arguments and execute the tool asynchronously.
    fn execute<'a>(&'a self, args: Value) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>>;
}

/// Generic adapter turning a strongly-typed async Rust handler `Fn(Args) -> Fut` into an
/// object-safe [`Tool`] with precompiled JSON Schema validation.
pub struct TypedTool<Args, F, Fut> {
    spec: ToolSpec,
    validator: Validator,
    handler: F,
    _marker: PhantomData<fn(Args) -> Fut>,
}

impl<Args, F, Fut> TypedTool<Args, F, Fut>
where
    Args: JsonSchema + DeserializeOwned + Send + 'static,
    F: Fn(Args) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
{
    /// Build a [`TypedTool`] by generating and compiling `Args`'s JSON Schema once upfront.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        risk_level: ToolRiskLevel,
        handler: F,
    ) -> Result<Self, ToolRegistrationError> {
        let name = name.into();
        if !is_valid_tool_name(&name) {
            return Err(ToolRegistrationError::InvalidToolName(name));
        }

        let schema = serde_json::to_value(schemars::schema_for!(Args)).map_err(|err| {
            ToolRegistrationError::SchemaCompilation {
                tool: name.clone(),
                message: err.to_string(),
            }
        })?;

        let validator = jsonschema::options()
            .should_validate_formats(true)
            .build(&schema)
            .map_err(|err| ToolRegistrationError::SchemaCompilation {
                tool: name.clone(),
                message: err.to_string(),
            })?;

        Ok(Self {
            spec: ToolSpec {
                name,
                description: description.into(),
                parameters_schema: schema,
                risk_level,
            },
            validator,
            handler,
            _marker: PhantomData,
        })
    }
}

impl<Args, F, Fut> Tool for TypedTool<Args, F, Fut>
where
    Args: JsonSchema + DeserializeOwned + Send + 'static,
    F: Fn(Args) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
{
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn execute<'a>(&'a self, args: Value) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
        Box::pin(async move {
            let errors: Vec<String> = self
                .validator
                .iter_errors(&args)
                .take(5)
                .map(|err| {
                    let path = err.instance_path().to_string();
                    if path.is_empty() {
                        err.to_string()
                    } else {
                        format!("at '{path}': {err}")
                    }
                })
                .collect();

            if !errors.is_empty() {
                return Err(ToolExecutionError::Validation(errors.join("; ")));
            }

            let typed_args: Args = serde_json::from_value(args)
                .map_err(|err| ToolExecutionError::Validation(err.to_string()))?;

            (self.handler)(typed_args).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize, JsonSchema)]
    #[serde(deny_unknown_fields)]
    struct EchoArgs {
        message: String,
        #[serde(default)]
        repeat: Option<u8>,
    }

    fn make_echo_tool() -> std::sync::Arc<dyn Tool> {
        let tool = TypedTool::new(
            "echo_message",
            "Echo a text message one or more times",
            ToolRiskLevel::ReadOnly,
            |args: EchoArgs| async move {
                let count = args.repeat.unwrap_or(1).max(1) as usize;
                Ok(ToolOutput::text(args.message.repeat(count)))
            },
        )
        .expect("valid tool should construct");
        std::sync::Arc::new(tool)
    }

    #[tokio::test]
    async fn typed_tool_validates_executes_and_exports_openai_schema() {
        let tool = make_echo_tool();
        let openai = tool.spec().to_openai_tool_json();

        assert_eq!(openai["type"], "function");
        assert_eq!(openai["function"]["name"], "echo_message");
        assert_eq!(openai["function"]["parameters"]["type"], "object");
        assert!(openai["function"]["parameters"]["properties"]["message"].is_object());

        let out = tool
            .execute(json!({ "message": "hi", "repeat": 3 }))
            .await
            .expect("valid args should succeed");
        assert_eq!(out.content, "hihihi");
        assert!(!out.truncated);
    }

    #[tokio::test]
    async fn typed_tool_rejects_missing_wrong_type_and_unknown_fields() {
        let tool = make_echo_tool();

        let missing = tool
            .execute(json!({ "repeat": 2 }))
            .await
            .expect_err("missing required field must fail");
        assert!(matches!(missing, ToolExecutionError::Validation(_)));
        assert!(missing.is_recoverable());
        assert!(missing.to_model_feedback().contains("VALIDATION_ERROR"));

        let wrong_type = tool
            .execute(json!({ "message": 123 }))
            .await
            .expect_err("wrong type must fail");
        assert!(matches!(wrong_type, ToolExecutionError::Validation(_)));
        assert!(wrong_type.is_recoverable());

        let unknown = tool
            .execute(json!({ "message": "ok", "extra": true }))
            .await
            .expect_err("unknown field must fail under deny_unknown_fields");
        assert!(matches!(unknown, ToolExecutionError::Validation(_)));
        assert!(unknown.is_recoverable());
    }

    #[test]
    fn invalid_tool_names_are_rejected() {
        for bad in ["", "-starts_dash", "has space", "bad.dot", &"a".repeat(65)] {
            let err = TypedTool::new(
                bad,
                "invalid name test",
                ToolRiskLevel::ReadOnly,
                |_args: EchoArgs| async { Ok(ToolOutput::text("ok")) },
            )
            .err()
            .expect("invalid name should be rejected");
            assert!(matches!(err, ToolRegistrationError::InvalidToolName(_)));
        }

        assert!(is_valid_tool_name("search_knowledge_base"));
        assert!(is_valid_tool_name("v2-search_tool"));
    }

    #[test]
    fn truncate_chars_is_utf8_safe_with_multibyte_characters() {
        let text = "你好世界🚀Rust工具调用";
        let trimmed = ToolOutput::text(text).truncate_chars(5);
        assert!(trimmed.truncated);
        assert!(trimmed.content.starts_with("你好世界🚀"));
        assert!(trimmed.content.ends_with("...[truncated to 5 chars]"));

        let unchanged = ToolOutput::text("abc").truncate_chars(10);
        assert!(!unchanged.truncated);
        assert_eq!(unchanged.content, "abc");
    }
}
