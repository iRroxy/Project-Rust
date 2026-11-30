use crate::jsonrpc::{INVALID_PARAMS, JsonRpcRequest, JsonRpcResponse, RequestId};
use crate::protocol::{
    CallToolParams, CallToolResult, ImplementationInfo, InitializeParams, InitializeResult,
    ListToolsResult, MCP_PROTOCOL_VERSION, McpContent, McpToolDescriptor,
};
use ai_agent::{
    Tool, ToolExecutionError, ToolOutput, ToolRegistrationError, ToolRegistry, ToolRiskLevel,
    ToolSpec,
};
use ai_core::provider::BoxFuture;
use serde_json::{Value, json};
use std::ffi::OsStr;
use std::fmt;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

/// Errors raised by an [`McpClient`] transport or remote MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpClientError {
    Io(String),
    Protocol(String),
    RemoteError { code: i32, message: String },
    Closed,
}

impl fmt::Display for McpClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "MCP client I/O error: {msg}"),
            Self::Protocol(msg) => write!(f, "MCP protocol error: {msg}"),
            Self::RemoteError { code, message } => {
                write!(f, "MCP server error ({code}): {message}")
            }
            Self::Closed => write!(f, "MCP server closed connection"),
        }
    }
}

impl std::error::Error for McpClientError {}

/// Errors encountered while discovering and mounting remote MCP tools into a [`ToolRegistry`].
#[derive(Debug)]
pub enum McpMountError {
    Client(McpClientError),
    Registration(ToolRegistrationError),
}

impl fmt::Display for McpMountError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Client(err) => err.fmt(f),
            Self::Registration(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for McpMountError {}

impl From<McpClientError> for McpMountError {
    fn from(err: McpClientError) -> Self {
        Self::Client(err)
    }
}

impl From<ToolRegistrationError> for McpMountError {
    fn from(err: ToolRegistrationError) -> Self {
        Self::Registration(err)
    }
}

/// Object-safe lightweight MCP client abstraction.
pub trait McpClient: Send + Sync {
    fn ping(&self) -> BoxFuture<'_, Result<(), McpClientError>>;

    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<McpToolDescriptor>, McpClientError>>;

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Value,
    ) -> BoxFuture<'a, Result<CallToolResult, McpClientError>>;
}

struct StdioClientIo {
    _child: Child,
    stdin: ChildStdin,
    stdout_lines: Lines<BufReader<ChildStdout>>,
}

/// Subprocess Stdio MCP Client communicating over newline-delimited JSON-RPC 2.0 frames.
pub struct StdioMcpClient {
    io: Arc<Mutex<StdioClientIo>>,
    next_id: AtomicI64,
    child_pid: Option<u32>,
    server_info: Option<ImplementationInfo>,
}

impl StdioMcpClient {
    /// Spawn a child MCP stdio process and immediately complete the `initialize` ->
    /// `notifications/initialized` handshake.
    pub async fn spawn<S, I>(program: S, args: I) -> Result<Self, McpClientError>
    where
        S: AsRef<OsStr>,
        I: IntoIterator,
        I::Item: AsRef<OsStr>,
    {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        let child_pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpClientError::Io("failed to capture child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpClientError::Io("failed to capture child stdout".to_string()))?;

        let mut client = Self {
            io: Arc::new(Mutex::new(StdioClientIo {
                _child: child,
                stdin,
                stdout_lines: BufReader::new(stdout).lines(),
            })),
            next_id: AtomicI64::new(1),
            child_pid,
            server_info: None,
        };

        let init_params = InitializeParams {
            protocol_version: Some(MCP_PROTOCOL_VERSION.to_string()),
            capabilities: json!({}),
            client_info: Some(ImplementationInfo::new(
                "ai-mcp-client",
                env!("CARGO_PKG_VERSION"),
            )),
        };
        let init_val = client
            .request(
                "initialize",
                Some(
                    serde_json::to_value(init_params)
                        .map_err(|err| McpClientError::Protocol(err.to_string()))?,
                ),
            )
            .await?;
        let init_res: InitializeResult = serde_json::from_value(init_val)
            .map_err(|err| McpClientError::Protocol(format!("invalid initialize result: {err}")))?;
        client.server_info = Some(init_res.server_info);

        client.notify("notifications/initialized", None).await?;

        Ok(client)
    }

    pub fn child_pid(&self) -> Option<u32> {
        self.child_pid
    }

    pub fn server_info(&self) -> Option<&ImplementationInfo> {
        self.server_info.as_ref()
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpClientError> {
        let req = JsonRpcRequest::notification(method, params);
        let line =
            serde_json::to_string(&req).map_err(|err| McpClientError::Protocol(err.to_string()))?;
        let mut guard = self.io.lock().await;
        guard
            .stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        guard
            .stdin
            .write_all(b"\n")
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        guard
            .stdin
            .flush()
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Option<Value>) -> Result<Value, McpClientError> {
        let id_num = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req_id = RequestId::Number(id_num);
        let req = JsonRpcRequest::request(req_id.clone(), method, params);
        let line =
            serde_json::to_string(&req).map_err(|err| McpClientError::Protocol(err.to_string()))?;

        let mut guard = self.io.lock().await;
        guard
            .stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        guard
            .stdin
            .write_all(b"\n")
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;
        guard
            .stdin
            .flush()
            .await
            .map_err(|err| McpClientError::Io(err.to_string()))?;

        let raw_reply = loop {
            match guard
                .stdout_lines
                .next_line()
                .await
                .map_err(|err| McpClientError::Io(err.to_string()))?
            {
                Some(text) if text.trim().is_empty() => continue,
                Some(text) => break text,
                None => return Err(McpClientError::Closed),
            }
        };

        let resp: JsonRpcResponse = serde_json::from_str(&raw_reply).map_err(|err| {
            McpClientError::Protocol(format!("invalid JSON-RPC response '{raw_reply}': {err}"))
        })?;

        if resp.id.as_ref() != Some(&req_id) {
            return Err(McpClientError::Protocol(format!(
                "mismatched response id: expected {req_id:?}, got {:?}",
                resp.id
            )));
        }

        if let Some(err) = resp.error {
            return Err(McpClientError::RemoteError {
                code: err.code,
                message: err.message,
            });
        }

        resp.result
            .ok_or_else(|| McpClientError::Protocol("missing result in JSON-RPC response".into()))
    }
}

impl McpClient for StdioMcpClient {
    fn ping(&self) -> BoxFuture<'_, Result<(), McpClientError>> {
        Box::pin(async move {
            let _ = self.request("ping", None).await?;
            Ok(())
        })
    }

    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<McpToolDescriptor>, McpClientError>> {
        Box::pin(async move {
            let val = self.request("tools/list", None).await?;
            let list: ListToolsResult = serde_json::from_value(val).map_err(|err| {
                McpClientError::Protocol(format!("invalid tools/list response: {err}"))
            })?;
            Ok(list.tools)
        })
    }

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Value,
    ) -> BoxFuture<'a, Result<CallToolResult, McpClientError>> {
        Box::pin(async move {
            let params = CallToolParams {
                name: name.to_string(),
                arguments,
            };
            let params_val = serde_json::to_value(params)
                .map_err(|err| McpClientError::Protocol(err.to_string()))?;
            let val = self.request("tools/call", Some(params_val)).await?;
            serde_json::from_value(val).map_err(|err| {
                McpClientError::Protocol(format!("invalid tools/call response: {err}"))
            })
        })
    }
}

/// Adapter exposing a remote [`McpClient`] tool descriptor as a native [`ai_agent::Tool`].
pub struct McpToolAdapter {
    client: Arc<dyn McpClient>,
    remote_name: String,
    spec: ToolSpec,
}

impl McpToolAdapter {
    pub fn from_descriptor(
        client: Arc<dyn McpClient>,
        descriptor: McpToolDescriptor,
        local_name: Option<String>,
        risk_level: ToolRiskLevel,
    ) -> Self {
        let name = local_name.unwrap_or_else(|| descriptor.name.clone());
        Self {
            client,
            remote_name: descriptor.name,
            spec: ToolSpec {
                name,
                description: descriptor.description,
                parameters_schema: descriptor.input_schema,
                risk_level,
            },
        }
    }
}

fn flatten_mcp_content(content: Vec<McpContent>) -> String {
    content
        .into_iter()
        .map(|item| match item {
            McpContent::Text { text } => text,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

impl Tool for McpToolAdapter {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn execute<'a>(&'a self, args: Value) -> BoxFuture<'a, Result<ToolOutput, ToolExecutionError>> {
        Box::pin(async move {
            let res = self
                .client
                .call_tool(&self.remote_name, args)
                .await
                .map_err(|err| match err {
                    McpClientError::RemoteError {
                        code: INVALID_PARAMS,
                        message,
                    } => ToolExecutionError::Validation(message),
                    other => ToolExecutionError::Recoverable(other.to_string()),
                })?;

            let text = flatten_mcp_content(res.content);
            if res.is_error {
                return Err(ToolExecutionError::Recoverable(text));
            }
            Ok(ToolOutput::text(text))
        })
    }
}

/// Query `tools/list` on `client` and register every discovered tool into `registry`.
pub async fn mount_mcp_tools(
    registry: &mut ToolRegistry,
    client: Arc<dyn McpClient>,
    prefix: Option<&str>,
    risk_level: ToolRiskLevel,
) -> Result<Vec<String>, McpMountError> {
    let descriptors = client.list_tools().await?;
    let prefix = prefix.unwrap_or("");
    let mut mounted = Vec::with_capacity(descriptors.len());

    for desc in descriptors {
        let local_name = if prefix.is_empty() {
            desc.name.clone()
        } else {
            format!("{prefix}{}", desc.name)
        };
        let adapter = McpToolAdapter::from_descriptor(
            Arc::clone(&client),
            desc,
            Some(local_name.clone()),
            risk_level,
        );
        registry.register(Arc::new(adapter))?;
        mounted.push(local_name);
    }

    Ok(mounted)
}
