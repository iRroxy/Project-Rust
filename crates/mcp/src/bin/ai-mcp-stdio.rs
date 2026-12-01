use ai_agent::ToolRegistry;
use ai_mcp::{ImplementationInfo, McpServer, register_mcp_knowledge_tools, run_process_stdio};
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Iron rule for stdio MCP servers: stdout is reserved exclusively for JSON-RPC frames;
    // all logs must be written strictly to stderr.
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    let mut registry = ToolRegistry::new();
    register_mcp_knowledge_tools(&mut registry, None)?;

    let server = Arc::new(
        McpServer::new(
            ImplementationInfo::new("ai-mcp-stdio", env!("CARGO_PKG_VERSION")),
            registry,
        )
        .with_instructions(
            "Rust AI knowledge & AST MCP server exposing code AST parsing and document chunking tools.",
        ),
    );

    run_process_stdio(server).await?;
    Ok(())
}
