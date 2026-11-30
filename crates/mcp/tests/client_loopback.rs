use ai_agent::{ToolCallStatus, ToolLoopConfig, ToolLoopExecutor, ToolRegistry, ToolRiskLevel};
use ai_core::llm::ChatMessage;
use ai_core::provider::{BoxFuture, ModelSelectionError, TokenStream};
use ai_core::{
    AgentMessage, ModelProvider, ModelSelection, ToolCall, ToolCallFunction, ToolChatResponse,
    ToolChoice, ToolDefinition,
};
use ai_mcp::{McpClient, StdioMcpClient, mount_mcp_tools};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

struct ScriptedLoopLlm {
    turns: Mutex<VecDeque<ToolChatResponse>>,
}

impl ScriptedLoopLlm {
    fn new(turns: Vec<ToolChatResponse>) -> Arc<Self> {
        Arc::new(Self {
            turns: Mutex::new(VecDeque::from(turns)),
        })
    }
}

impl ModelProvider for ScriptedLoopLlm {
    fn resolve_model(&self, _selection: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
        Ok("scripted-loop-llm".to_string())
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
            self.turns
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("unexpected extra LLM turn"))
        })
    }
}

fn call_turn(id: &str, name: &str, args: &str) -> ToolChatResponse {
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

#[tokio::test]
async fn agent_mounts_and_executes_ai_mcp_stdio_tools_with_self_correction_loopback() {
    let bin = env!("CARGO_BIN_EXE_ai-mcp-stdio");
    let client = Arc::new(
        StdioMcpClient::spawn(bin, std::iter::empty::<&str>())
            .await
            .expect("spawn ai-mcp-stdio client"),
    );

    client.ping().await.expect("ping should succeed");
    assert_eq!(client.server_info().unwrap().name, "ai-mcp-stdio");

    let mut registry = ToolRegistry::new();
    let mounted = mount_mcp_tools(
        &mut registry,
        client.clone(),
        Some("mcp_"),
        ToolRiskLevel::ReadOnly,
    )
    .await
    .expect("mount external MCP tools");
    assert_eq!(mounted, vec!["mcp_parse_code_ast", "mcp_chunk_document"]);

    let llm = ScriptedLoopLlm::new(vec![
        // Step 1: missing required `source` -> remote MCP -32602 -> Validation error -> Retrying
        call_turn("c1", "mcp_parse_code_ast", r#"{"language":"rust"}"#),
        // Step 2: corrected AST parse via MCP child process
        call_turn(
            "c2",
            "mcp_parse_code_ast",
            r#"{"source":"pub fn loopback_ok() -> i32 { 42 }","language":"rust"}"#,
        ),
        // Step 3: chunk document via MCP child process
        call_turn(
            "c3",
            "mcp_chunk_document",
            &serde_json::json!({
                "filename": "notes.md",
                "content": "# Loopback\n\nMounted external MCP tools work."
            })
            .to_string(),
        ),
        // Step 4: final answer
        ToolChatResponse {
            content: Some(
                "Verified loopback MCP tools: `loopback_ok` and chunking succeeded.".to_string(),
            ),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_string()),
        },
    ]);

    let executor = ToolLoopExecutor::new(llm, registry, ToolLoopConfig::default());
    let result = executor
        .run(
            vec![AgentMessage::user("Verify mounted MCP tools")],
            ModelSelection::Default,
        )
        .await
        .expect("agent loop over MCP stdio tools should succeed");

    assert_eq!(result.steps, 4);
    assert_eq!(result.trace.len(), 3);
    assert_eq!(result.trace[0].status, ToolCallStatus::Retrying);
    assert_eq!(result.trace[1].status, ToolCallStatus::Succeeded);
    assert!(result.trace[1].output_preview.contains("loopback_ok"));
    assert_eq!(result.trace[2].status, ToolCallStatus::Succeeded);
    assert!(result.trace[2].output_preview.contains("Loopback"));
    assert!(result.answer.contains("loopback_ok"));
}
