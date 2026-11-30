use ai_agent::{ToolRegistry, register_builtin_knowledge_tools};
use ai_mcp::{ImplementationInfo, McpServer, run_process_stdio};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Iron rule for stdio MCP servers: stdout is reserved exclusively for JSON-RPC frames;
    // all logs must be written strictly to stderr.
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    let mut registry = ToolRegistry::new();
    register_builtin_knowledge_tools(&mut registry, None, None)?;

    let server = Arc::new(
        McpServer::new(
            ImplementationInfo::new("ai-mcp-stdio", env!("CARGO_PKG_VERSION")),
            registry,
        )
        .with_instructions(
            "Rust AI knowledge & AST MCP server exposing code symbol analysis tools.",
        ),
    );

    run_process_stdio(server).await?;
    Ok(())
}
