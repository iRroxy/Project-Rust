pub mod client;
pub mod jsonrpc;
pub mod knowledge;
pub mod protocol;
pub mod server;
pub mod stdio;

pub use client::{
    McpClient, McpClientError, McpMountError, McpToolAdapter, StdioMcpClient, mount_mcp_tools,
};
pub use jsonrpc::{
    INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, JSONRPC_VERSION, JsonRpcError, JsonRpcRequest,
    JsonRpcResponse, METHOD_NOT_FOUND, PARSE_ERROR, RequestId, SERVER_NOT_INITIALIZED,
};
pub use knowledge::{
    ChunkDocumentArgs, DocumentCatalog, InMemoryDocumentCatalog, KB_DOCUMENT_URI_PREFIX,
    KbDocumentResourceProvider, ParseCodeAstArgs, RagHybridSearchArgs, chunk_document_tool,
    kb_document_uri, parse_code_ast_tool, parse_kb_document_uri, rag_hybrid_search_tool,
    register_mcp_knowledge_tools,
};
pub use protocol::{
    CallToolParams, CallToolResult, ImplementationInfo, InitializeParams, InitializeResult,
    ListResourcesResult, ListToolsResult, MCP_PROTOCOL_VERSION, McpContent, McpResourceDescriptor,
    McpToolDescriptor, ReadResourceParams, ReadResourceResult, ResourceContents,
    ResourcesCapability, ServerCapabilities, ToolsCapability,
};
pub use server::{McpResourceProvider, McpServer};
pub use stdio::{StdioTransport, run_process_stdio, serve_stdio};
