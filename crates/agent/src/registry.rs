use crate::tool::{
    DEFAULT_MAX_TOOL_OUTPUT_CHARS, Tool, ToolExecutionError, ToolOutput, ToolRegistrationError,
    ToolRiskLevel, ToolSpec, TypedTool, is_valid_tool_name,
};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, warn};

/// Default per-tool execution timeout enforced by [`ToolRegistry::execute`].
pub const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(15);

/// Deterministic, timeout-bounded registry of named [`Tool`] implementations.
#[derive(Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    order: Vec<String>,
    max_output_chars: usize,
    execution_timeout: Duration,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    /// Create an empty registry with default output truncation and timeout limits.
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
            order: Vec::new(),
            max_output_chars: DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            execution_timeout: DEFAULT_TOOL_TIMEOUT,
        }
    }

    /// Override the maximum retained character count per tool output.
    pub fn with_max_output_chars(mut self, max_output_chars: usize) -> Self {
        self.max_output_chars = max_output_chars;
        self
    }

    /// Override the per-call execution timeout.
    pub fn with_execution_timeout(mut self, execution_timeout: Duration) -> Self {
        self.execution_timeout = execution_timeout;
        self
    }

    /// Register a boxed/shared [`Tool`], enforcing valid names and rejecting duplicates.
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> Result<(), ToolRegistrationError> {
        let name = tool.spec().name.clone();
        if !is_valid_tool_name(&name) {
            return Err(ToolRegistrationError::InvalidToolName(name));
        }
        if self.tools.contains_key(&name) {
            return Err(ToolRegistrationError::DuplicateTool(name));
        }
        self.order.push(name.clone());
        self.tools.insert(name, tool);
        Ok(())
    }

    /// Construct and register a [`TypedTool`] directly from an async handler.
    pub fn register_typed<Args, F, Fut>(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        risk_level: ToolRiskLevel,
        handler: F,
    ) -> Result<(), ToolRegistrationError>
    where
        Args: JsonSchema + DeserializeOwned + Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolExecutionError>> + Send + 'static,
    {
        let tool = TypedTool::new(name, description, risk_level, handler)?;
        self.register(Arc::new(tool))
    }

    /// Look up a registered tool by name.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Return `true` if a tool with `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether the registry contains no tools.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Return tool specifications in deterministic registration order.
    pub fn specs(&self) -> Vec<&ToolSpec> {
        self.order
            .iter()
            .filter_map(|name| self.tools.get(name).map(|t| t.spec()))
            .collect()
    }

    /// Export all registered tools in OpenAI `tools[]` JSON format in registration order.
    pub fn openai_tools_json(&self) -> Vec<Value> {
        self.specs()
            .into_iter()
            .map(ToolSpec::to_openai_tool_json)
            .collect()
    }

    /// Export all registered tools as typed [`ai_core::ToolDefinition`] items in registration
    /// order.
    pub fn tool_definitions(&self) -> Vec<ai_core::ToolDefinition> {
        self.specs()
            .into_iter()
            .map(ToolSpec::to_tool_definition)
            .collect()
    }

    /// Dispatch a tool invocation by name with schema validation, timeout protection, and output
    /// character truncation.
    pub async fn execute(&self, name: &str, args: Value) -> Result<ToolOutput, ToolExecutionError> {
        let tool = self
            .tools
            .get(name)
            .cloned()
            .ok_or_else(|| ToolExecutionError::NotFound(name.to_string()))?;

        debug!(tool = name, "Executing agent tool");
        let timeout_ms = self.execution_timeout.as_millis() as u64;

        let output = match tokio::time::timeout(self.execution_timeout, tool.execute(args)).await {
            Ok(result) => result?,
            Err(_) => {
                warn!(tool = name, timeout_ms, "Agent tool execution timed out");
                return Err(ToolExecutionError::Timeout {
                    tool: name.to_string(),
                    timeout_ms,
                });
            }
        };

        Ok(output.truncate_chars(self.max_output_chars))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use serde_json::json;

    #[derive(Debug, Deserialize, JsonSchema)]
    #[serde(deny_unknown_fields)]
    struct SimpleArgs {
        value: String,
    }

    #[test]
    fn registry_preserves_insertion_order_and_rejects_duplicates() {
        let mut registry = ToolRegistry::new();
        assert!(registry.is_empty());

        registry
            .register_typed(
                "alpha_tool",
                "First tool",
                ToolRiskLevel::ReadOnly,
                |args: SimpleArgs| async move { Ok(ToolOutput::text(args.value)) },
            )
            .expect("first registration should pass");

        registry
            .register_typed(
                "beta_tool",
                "Second tool",
                ToolRiskLevel::RequiresApproval,
                |args: SimpleArgs| async move { Ok(ToolOutput::text(args.value)) },
            )
            .expect("second registration should pass");

        assert_eq!(registry.len(), 2);
        assert!(registry.contains("alpha_tool"));
        assert!(registry.get("beta_tool").is_some());

        let exported = registry.openai_tools_json();
        assert_eq!(exported.len(), 2);
        assert_eq!(exported[0]["function"]["name"], "alpha_tool");
        assert_eq!(exported[1]["function"]["name"], "beta_tool");

        let dup = registry
            .register_typed(
                "alpha_tool",
                "Duplicate",
                ToolRiskLevel::ReadOnly,
                |args: SimpleArgs| async move { Ok(ToolOutput::text(args.value)) },
            )
            .expect_err("duplicate tool name must be rejected");
        assert_eq!(
            dup,
            ToolRegistrationError::DuplicateTool("alpha_tool".to_string())
        );
    }

    #[tokio::test]
    async fn execute_handles_unknown_timeout_and_truncation() {
        let mut registry = ToolRegistry::new()
            .with_max_output_chars(12)
            .with_execution_timeout(Duration::from_millis(40));

        registry
            .register_typed(
                "long_output",
                "Return long text",
                ToolRiskLevel::ReadOnly,
                |args: SimpleArgs| async move { Ok(ToolOutput::text(args.value)) },
            )
            .expect("register long_output");

        registry
            .register_typed(
                "slow_tool",
                "Sleep past timeout",
                ToolRiskLevel::ReadOnly,
                |_args: SimpleArgs| async move {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    Ok(ToolOutput::text("done"))
                },
            )
            .expect("register slow_tool");

        let not_found = registry
            .execute("missing_tool", json!({}))
            .await
            .expect_err("missing tool must fail");
        assert_eq!(
            not_found,
            ToolExecutionError::NotFound("missing_tool".to_string())
        );
        assert!(!not_found.is_recoverable());

        let truncated = registry
            .execute(
                "long_output",
                json!({ "value": "abcdefghijklmnopqrstuvwxyz" }),
            )
            .await
            .expect("long_output should succeed");
        assert!(truncated.truncated);
        assert!(truncated.content.starts_with("abcdefghijkl"));

        let timed_out = registry
            .execute("slow_tool", json!({ "value": "x" }))
            .await
            .expect_err("slow_tool must time out");
        assert!(matches!(
            timed_out,
            ToolExecutionError::Timeout { ref tool, .. } if tool == "slow_tool"
        ));
        assert!(!timed_out.is_recoverable());
    }
}
