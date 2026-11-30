use crate::server::McpServer;
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;
use tracing::debug;

/// Asynchronous newline-delimited JSON-RPC 2.0 transport over `stdin` / `stdout`.
pub struct StdioTransport;

impl StdioTransport {
    pub async fn serve<R, W>(server: Arc<McpServer>, reader: R, writer: W) -> std::io::Result<()>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        serve_stdio(server, reader, writer).await
    }
}

/// Read newline-delimited JSON-RPC frames from `reader` and write serialized responses to
/// `writer` until EOF, keeping all writes serialized and flushed.
pub async fn serve_stdio<R, W>(server: Arc<McpServer>, reader: R, writer: W) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut lines = reader.lines();
    let writer = Arc::new(Mutex::new(writer));

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(response) = server.handle_line(trimmed).await {
            let encoded = serde_json::to_string(&response)
                .map_err(|err| std::io::Error::other(err.to_string()))?;
            let mut guard = writer.lock().await;
            guard.write_all(encoded.as_bytes()).await?;
            guard.write_all(b"\n").await?;
            guard.flush().await?;
        }
    }

    debug!("MCP stdio transport reached EOF");
    Ok(())
}

/// Convenience wrapper building a [`BufReader`] around `tokio::io::stdin()` /
/// `tokio::io::stdout()`.
pub async fn run_process_stdio(server: Arc<McpServer>) -> std::io::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    serve_stdio(server, stdin, stdout).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ImplementationInfo, MCP_PROTOCOL_VERSION};
    use ai_agent::{ToolRegistry, register_builtin_knowledge_tools};
    use serde_json::{Value, json};

    #[tokio::test]
    async fn stdio_transport_handles_handshake_silent_notification_and_tools_list() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();
        let server = Arc::new(McpServer::new(
            ImplementationInfo::new("ai-mcp", "0.2.0"),
            registry,
        ));

        let (client_in, server_in) = tokio::io::duplex(4096);
        let (server_out, client_out) = tokio::io::duplex(4096);

        let task = tokio::spawn(async move {
            serve_stdio(server, BufReader::new(server_in), server_out)
                .await
                .unwrap();
        });

        let mut writer = client_in;
        let frames = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": MCP_PROTOCOL_VERSION }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "ping"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/list"
            }),
        ];
        for frame in frames {
            writer
                .write_all(format!("{}\n", serde_json::to_string(&frame).unwrap()).as_bytes())
                .await
                .unwrap();
        }
        writer.flush().await.unwrap();
        drop(writer);

        let mut out_lines = BufReader::new(client_out).lines();
        let mut replies = Vec::new();
        while let Some(line) = out_lines.next_line().await.unwrap() {
            let parsed: Value = serde_json::from_str(&line).unwrap();
            replies.push(parsed);
        }

        task.await.unwrap();

        // Notification produced zero replies -> exactly 3 responses.
        assert_eq!(replies.len(), 3);
        assert_eq!(replies[0]["id"], 1);
        assert_eq!(
            replies[0]["result"]["protocolVersion"],
            MCP_PROTOCOL_VERSION
        );
        assert_eq!(replies[1]["id"], 2);
        assert_eq!(replies[1]["result"], json!({}));
        assert_eq!(replies[2]["id"], 3);
        assert_eq!(
            replies[2]["result"]["tools"][0]["name"],
            "parse_code_symbols"
        );
    }
}
