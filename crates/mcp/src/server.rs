use crate::jsonrpc::{JsonRpcError, JsonRpcRequest, JsonRpcResponse};
use crate::protocol::{
    CallToolParams, CallToolResult, ImplementationInfo, InitializeParams, InitializeResult,
    ListResourcesResult, ListToolsResult, MCP_PROTOCOL_VERSION, McpResourceDescriptor,
    McpToolDescriptor, ReadResourceParams, ReadResourceResult, ResourcesCapability,
    ServerCapabilities, ToolsCapability,
};
use ai_agent::{ToolExecutionError, ToolRegistry};
use ai_core::provider::BoxFuture;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::{debug, warn};

/// Object-safe MCP resource catalog & reader abstraction (`resources/list`, `resources/read`).
pub trait McpResourceProvider: Send + Sync {
    fn list_resources(&self) -> BoxFuture<'_, Result<Vec<McpResourceDescriptor>, JsonRpcError>>;

    fn read_resource<'a>(
        &'a self,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<ReadResourceResult, JsonRpcError>>;
}

/// Transport-agnostic JSON-RPC 2.0 dispatcher implementing the Model Context Protocol.
pub struct McpServer {
    server_info: ImplementationInfo,
    instructions: Option<String>,
    tools: ToolRegistry,
    resources: Option<Arc<dyn McpResourceProvider>>,
    initialized: Arc<AtomicBool>,
    require_initialized: bool,
}

impl McpServer {
    pub fn new(server_info: ImplementationInfo, tools: ToolRegistry) -> Self {
        Self {
            server_info,
            instructions: None,
            tools,
            resources: None,
            initialized: Arc::new(AtomicBool::new(false)),
            require_initialized: true,
        }
    }

    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    pub fn with_resources(mut self, provider: Arc<dyn McpResourceProvider>) -> Self {
        self.resources = Some(provider);
        self
    }

    pub fn with_require_initialized(mut self, require_initialized: bool) -> Self {
        self.require_initialized = require_initialized;
        self
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    /// Parse a single JSON-RPC 2.0 line frame and dispatch it, returning `None` for valid
    /// notifications that must remain silent on the wire.
    pub async fn handle_line(&self, line: &str) -> Option<JsonRpcResponse> {
        let req: JsonRpcRequest = match serde_json::from_str(line) {
            Ok(req) => req,
            Err(err) => {
                return Some(JsonRpcResponse::error(
                    None,
                    JsonRpcError::parse_error(format!("invalid JSON-RPC payload: {err}")),
                ));
            }
        };

        self.handle_request(req).await
    }

    /// Dispatch a parsed [`JsonRpcRequest`] according to MCP lifecycle and method rules.
    pub async fn handle_request(&self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
        if let Err(err) = req.validate_envelope() {
            if req.is_notification() {
                return None;
            }
            return Some(JsonRpcResponse::error(req.id, err));
        }

        let is_notification = req.is_notification();
        let id = req.id.clone();

        if is_notification {
            match req.method.as_str() {
                "notifications/initialized" => {
                    self.initialized.store(true, Ordering::Release);
                    debug!("MCP client sent notifications/initialized");
                }
                "notifications/cancelled" => {
                    debug!("MCP client sent notifications/cancelled");
                }
                other => {
                    debug!(method = other, "Ignoring unhandled MCP notification");
                }
            }
            return None;
        }

        let result = match req.method.as_str() {
            "initialize" => self.handle_initialize(req.params),
            "ping" => Ok(json!({})),
            "tools/list" => self
                .ensure_initialized()
                .and_then(|_| self.handle_tools_list()),
            "tools/call" => match self.ensure_initialized() {
                Ok(()) => self.handle_tools_call(req.params).await,
                Err(err) => Err(err),
            },
            "resources/list" => match self.ensure_initialized() {
                Ok(()) => self.handle_resources_list().await,
                Err(err) => Err(err),
            },
            "resources/read" => match self.ensure_initialized() {
                Ok(()) => self.handle_resources_read(req.params).await,
                Err(err) => Err(err),
            },
            other => Err(JsonRpcError::method_not_found(other)),
        };

        Some(match result {
            Ok(value) => JsonRpcResponse::success(id, value),
            Err(err) => JsonRpcResponse::error(id, err),
        })
    }

    fn ensure_initialized(&self) -> Result<(), JsonRpcError> {
        if self.require_initialized && !self.is_initialized() {
            return Err(JsonRpcError::not_initialized());
        }
        Ok(())
    }

    fn handle_initialize(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let _parsed: InitializeParams = match params {
            Some(val) if !val.is_null() => serde_json::from_value(val).map_err(|err| {
                JsonRpcError::invalid_params(format!("invalid initialize params: {err}"))
            })?,
            _ => InitializeParams::default(),
        };

        self.initialized.store(true, Ordering::Release);

        let capabilities = ServerCapabilities {
            tools: Some(ToolsCapability {
                list_changed: false,
            }),
            resources: self.resources.as_ref().map(|_| ResourcesCapability {
                subscribe: false,
                list_changed: false,
            }),
        };

        let result = InitializeResult {
            protocol_version: MCP_PROTOCOL_VERSION.to_string(),
            capabilities,
            server_info: self.server_info.clone(),
            instructions: self.instructions.clone(),
        };

        serde_json::to_value(result).map_err(|err| JsonRpcError::internal_error(err.to_string()))
    }

    fn handle_tools_list(&self) -> Result<Value, JsonRpcError> {
        let tools: Vec<McpToolDescriptor> = self
            .tools
            .specs()
            .into_iter()
            .map(|spec| McpToolDescriptor {
                name: spec.name.clone(),
                description: spec.description.clone(),
                input_schema: spec.parameters_schema.clone(),
            })
            .collect();

        serde_json::to_value(ListToolsResult { tools })
            .map_err(|err| JsonRpcError::internal_error(err.to_string()))
    }

    async fn handle_tools_call(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let Some(raw_params) = params else {
            return Err(JsonRpcError::invalid_params(
                "tools/call requires params object with 'name'",
            ));
        };

        let call: CallToolParams = serde_json::from_value(raw_params).map_err(|err| {
            JsonRpcError::invalid_params(format!("invalid tools/call params: {err}"))
        })?;

        if call.name.trim().is_empty() {
            return Err(JsonRpcError::invalid_params("tool 'name' cannot be empty"));
        }

        let args = if call.arguments.is_null() {
            json!({})
        } else {
            call.arguments
        };

        let tool_result = match self.tools.execute(&call.name, args).await {
            Ok(output) => CallToolResult::text(output.content),
            Err(ToolExecutionError::NotFound(name)) => {
                return Err(JsonRpcError::invalid_params(format!(
                    "unknown tool '{name}'"
                )));
            }
            Err(ToolExecutionError::Validation(msg)) => {
                return Err(JsonRpcError::invalid_params(format!(
                    "invalid arguments for tool '{}': {msg}",
                    call.name
                )));
            }
            Err(other) => {
                warn!(tool = %call.name, error = %other, "MCP tool execution returned error");
                CallToolResult::error(other.to_string())
            }
        };

        serde_json::to_value(tool_result)
            .map_err(|err| JsonRpcError::internal_error(err.to_string()))
    }

    async fn handle_resources_list(&self) -> Result<Value, JsonRpcError> {
        let resources = match &self.resources {
            Some(provider) => provider.list_resources().await?,
            None => Vec::new(),
        };

        serde_json::to_value(ListResourcesResult { resources })
            .map_err(|err| JsonRpcError::internal_error(err.to_string()))
    }

    async fn handle_resources_read(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let Some(raw_params) = params else {
            return Err(JsonRpcError::invalid_params(
                "resources/read requires params object with 'uri'",
            ));
        };
        let parsed: ReadResourceParams = serde_json::from_value(raw_params).map_err(|err| {
            JsonRpcError::invalid_params(format!("invalid resources/read params: {err}"))
        })?;

        if parsed.uri.trim().is_empty() {
            return Err(JsonRpcError::invalid_params(
                "resource 'uri' cannot be empty",
            ));
        }

        let Some(provider) = &self.resources else {
            return Err(JsonRpcError::invalid_params(format!(
                "resource not found: '{}'",
                parsed.uri
            )));
        };

        let result = provider.read_resource(parsed.uri.trim()).await?;
        serde_json::to_value(result).map_err(|err| JsonRpcError::internal_error(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jsonrpc::{
        INVALID_PARAMS, METHOD_NOT_FOUND, PARSE_ERROR, RequestId, SERVER_NOT_INITIALIZED,
    };
    use ai_agent::register_builtin_knowledge_tools;

    fn test_server() -> McpServer {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();
        McpServer::new(ImplementationInfo::new("ai-mcp-test", "0.2.0"), registry)
            .with_instructions("Test server")
    }

    #[tokio::test]
    async fn enforces_initialization_and_handles_standard_protocol_flow() {
        let server = test_server();

        // Ping succeeds pre-init, tools/list requires initialization
        let ping_pre = server
            .handle_request(JsonRpcRequest::request(RequestId::Number(1), "ping", None))
            .await
            .unwrap();
        assert_eq!(ping_pre.result, Some(json!({})));

        let uninit = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(2),
                "tools/list",
                None,
            ))
            .await
            .unwrap();
        assert_eq!(uninit.error.unwrap().code, SERVER_NOT_INITIALIZED);

        // Initialize
        let init = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(3),
                "initialize",
                Some(json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "clientInfo": { "name": "test-client", "version": "1.0" }
                })),
            ))
            .await
            .unwrap();
        let init_res = init.result.unwrap();
        assert_eq!(init_res["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init_res["serverInfo"]["name"], "ai-mcp-test");
        assert!(server.is_initialized());

        // Notification returns None (no response emitted)
        assert!(
            server
                .handle_request(JsonRpcRequest::notification(
                    "notifications/initialized",
                    None
                ))
                .await
                .is_none()
        );

        // List tools
        let list = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(4),
                "tools/list",
                None,
            ))
            .await
            .unwrap();
        let tools = list.result.unwrap()["tools"].as_array().unwrap().clone();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "parse_code_symbols");

        // Call tool
        let call = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(5),
                "tools/call",
                Some(json!({
                    "name": "parse_code_symbols",
                    "arguments": {
                        "source": "pub fn greet() {}",
                        "language": "rust"
                    }
                })),
            ))
            .await
            .unwrap();
        let call_res = call.result.unwrap();
        let text = call_res["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("greet"));
    }

    #[tokio::test]
    async fn returns_standard_jsonrpc_error_codes() {
        let server = test_server().with_require_initialized(false);

        let parse_err = server.handle_line("{bad json").await.unwrap();
        assert_eq!(parse_err.error.unwrap().code, PARSE_ERROR);
        assert!(parse_err.id.is_none());

        let not_found = server
            .handle_request(JsonRpcRequest::request(
                RequestId::String("m1".to_string()),
                "unknown/method",
                None,
            ))
            .await
            .unwrap();
        assert_eq!(not_found.error.unwrap().code, METHOD_NOT_FOUND);

        let bad_tool_args = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(10),
                "tools/call",
                Some(json!({
                    "name": "parse_code_symbols",
                    "arguments": {}
                })),
            ))
            .await
            .unwrap();
        assert_eq!(bad_tool_args.error.unwrap().code, INVALID_PARAMS);
    }
}
