use crate::jsonrpc::JsonRpcError;
use crate::protocol::{McpResourceDescriptor, ReadResourceResult, ResourceContents};
use crate::server::McpResourceProvider;
use ai_agent::{
    DocumentChunkStore, Tool, ToolExecutionError, ToolOutput, ToolRegistrationError, ToolRegistry,
    ToolRiskLevel, TypedTool,
};
use ai_core::hybrid_search::{
    DEFAULT_CHANNEL_LIMIT, HybridSearchError, HybridSearchRequest, HybridSearchService,
};
use ai_core::provider::BoxFuture;
use ai_core::rrf::DEFAULT_RRF_K;
use ai_parser::{
    ChunkKind, CodeParser, DocumentChunker, DocumentChunkerConfig, SupportedLanguage, SymbolKind,
    TokenizerEncoding,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

pub const KB_DOCUMENT_URI_PREFIX: &str = "kb://documents/";

const DEFAULT_RAG_TOP_K: usize = 5;
const MAX_RAG_TOP_K: usize = 20;
const DEFAULT_CHUNK_MAX_TOKENS: usize = 256;
const MIN_CHUNK_MAX_TOKENS: usize = 32;
const MAX_CHUNK_MAX_TOKENS: usize = 4096;
const DEFAULT_CHUNK_OVERLAP_TOKENS: usize = 32;
const MAX_RESOURCE_CHUNK_READ: usize = 200;

/// Build canonical `kb://documents/{document_id}` URI for an indexed document.
pub fn kb_document_uri(document_id: &str) -> String {
    format!("{KB_DOCUMENT_URI_PREFIX}{document_id}")
}

/// Extract and validate `document_id` from a `kb://documents/{document_id}` URI.
pub fn parse_kb_document_uri(uri: &str) -> Result<&str, JsonRpcError> {
    let doc_id = uri.strip_prefix(KB_DOCUMENT_URI_PREFIX).ok_or_else(|| {
        JsonRpcError::invalid_params(format!(
            "unsupported resource URI '{uri}': expected '{KB_DOCUMENT_URI_PREFIX}{{document_id}}'"
        ))
    })?;
    let trimmed = doc_id.trim();
    if trimmed.is_empty() || trimmed.contains('/') {
        return Err(JsonRpcError::invalid_params(format!(
            "invalid kb document URI '{uri}': document_id must be a single non-empty segment"
        )));
    }
    Ok(trimmed)
}

/// Object-safe catalog listing available `document_id`s for `resources/list`.
pub trait DocumentCatalog: Send + Sync {
    fn list_document_ids(&self) -> BoxFuture<'_, Result<Vec<String>, JsonRpcError>>;
}

/// Static in-memory [`DocumentCatalog`] for offline servers and unit tests.
#[derive(Debug, Clone, Default)]
pub struct InMemoryDocumentCatalog {
    document_ids: Vec<String>,
}

impl InMemoryDocumentCatalog {
    pub fn new(mut document_ids: Vec<String>) -> Self {
        document_ids.sort();
        document_ids.dedup();
        Self { document_ids }
    }
}

impl DocumentCatalog for InMemoryDocumentCatalog {
    fn list_document_ids(&self) -> BoxFuture<'_, Result<Vec<String>, JsonRpcError>> {
        let ids = self.document_ids.clone();
        Box::pin(async move { Ok(ids) })
    }
}

/// MCP [`McpResourceProvider`] exposing indexed documents at `kb://documents/{document_id}`.
#[derive(Clone)]
pub struct KbDocumentResourceProvider {
    chunk_store: Arc<dyn DocumentChunkStore>,
    catalog: Option<Arc<dyn DocumentCatalog>>,
}

impl KbDocumentResourceProvider {
    pub fn new(chunk_store: Arc<dyn DocumentChunkStore>) -> Self {
        Self {
            chunk_store,
            catalog: None,
        }
    }

    pub fn with_catalog(mut self, catalog: Arc<dyn DocumentCatalog>) -> Self {
        self.catalog = Some(catalog);
        self
    }
}

impl McpResourceProvider for KbDocumentResourceProvider {
    fn list_resources(&self) -> BoxFuture<'_, Result<Vec<McpResourceDescriptor>, JsonRpcError>> {
        Box::pin(async move {
            let Some(catalog) = &self.catalog else {
                return Ok(Vec::new());
            };
            let ids = catalog.list_document_ids().await?;
            Ok(ids
                .into_iter()
                .map(|doc_id| McpResourceDescriptor {
                    uri: kb_document_uri(&doc_id),
                    name: doc_id.clone(),
                    description: Some(format!("Indexed document chunks for '{doc_id}'")),
                    mime_type: Some("application/json".to_string()),
                })
                .collect())
        })
    }

    fn read_resource<'a>(
        &'a self,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<ReadResourceResult, JsonRpcError>> {
        Box::pin(async move {
            let doc_id = parse_kb_document_uri(uri)?;
            let page = self
                .chunk_store
                .list_chunks(doc_id, 0, MAX_RESOURCE_CHUNK_READ)
                .await
                .map_err(|err| JsonRpcError::internal_error(err.to_string()))?;

            if page.total_chunks == 0 {
                return Err(JsonRpcError::invalid_params(format!(
                    "document resource not found: '{uri}'"
                )));
            }

            let text = serde_json::to_string_pretty(&page)
                .map_err(|err| JsonRpcError::internal_error(err.to_string()))?;

            Ok(ReadResourceResult {
                contents: vec![ResourceContents {
                    uri: kb_document_uri(doc_id),
                    mime_type: Some("application/json".to_string()),
                    text,
                }],
            })
        })
    }
}

/// Arguments for the MCP `parse_code_ast` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParseCodeAstArgs {
    /// Raw source code snippet to analyze via tree-sitter AST parsing.
    pub source: String,
    /// Optional explicit language (`rust`, `typescript`, `tsx`, `python`).
    #[serde(default)]
    pub language: Option<SupportedLanguage>,
    /// Optional filename used to infer language from extension when `language` is omitted.
    #[serde(default)]
    pub filename: Option<String>,
    /// Whether to include each symbol's raw source code slice (defaults to false).
    #[serde(default)]
    pub include_source: Option<bool>,
}

#[derive(Debug, Serialize)]
struct AstSymbolDto {
    name: String,
    kind: SymbolKind,
    start_line: usize,
    end_line: usize,
    signature: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    docstring: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
}

#[derive(Debug, Serialize)]
struct ParseCodeAstOutput {
    language: SupportedLanguage,
    total_lines: usize,
    total_chars: usize,
    symbol_count: usize,
    symbols: Vec<AstSymbolDto>,
}

fn resolve_ast_language(
    explicit: Option<SupportedLanguage>,
    filename: Option<&str>,
) -> Result<SupportedLanguage, ToolExecutionError> {
    if let Some(lang) = explicit {
        return Ok(lang);
    }
    if let Some(name) = filename.map(str::trim).filter(|s| !s.is_empty())
        && let Some(ext) = name.rsplit('.').next()
        && let Some(lang) = SupportedLanguage::from_extension(ext)
    {
        return Ok(lang);
    }
    Err(ToolExecutionError::Validation(
        "could not determine language: pass 'language' (rust, typescript, tsx, python) or 'filename' with .rs/.ts/.tsx/.py extension".to_string(),
    ))
}

/// Build the `parse_code_ast` MCP tool backed by [`ai_parser::CodeParser`].
pub fn parse_code_ast_tool() -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "parse_code_ast",
        "Parse Rust, TypeScript, TSX, or Python source code using tree-sitter and extract AST symbols, signatures, and line spans.",
        ToolRiskLevel::ReadOnly,
        |args: ParseCodeAstArgs| async move {
            let language = resolve_ast_language(args.language, args.filename.as_deref())?;
            let include_source = args.include_source.unwrap_or(false);
            let parsed = CodeParser::parse(&args.source, language)
                .map_err(|err| ToolExecutionError::Recoverable(err.to_string()))?;

            let symbols: Vec<AstSymbolDto> = parsed
                .symbols
                .into_iter()
                .map(|sym| AstSymbolDto {
                    name: sym.name,
                    kind: sym.kind,
                    start_line: sym.start_line,
                    end_line: sym.end_line,
                    signature: sym.signature,
                    docstring: sym.docstring,
                    source: include_source.then_some(sym.source),
                })
                .collect();

            let payload = ParseCodeAstOutput {
                language: parsed.language,
                total_lines: parsed.total_lines,
                total_chars: parsed.total_chars,
                symbol_count: symbols.len(),
                symbols,
            };
            ToolOutput::json(&payload)
        },
    )?;

    Ok(Arc::new(tool))
}

/// Arguments for the MCP `chunk_document` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChunkDocumentArgs {
    /// Filename (with extension, e.g. `README.md` or `src/lib.rs`) used for parser routing.
    pub filename: String,
    /// Full UTF-8 text content to chunk into RAG-ready slices.
    pub content: String,
    /// Maximum tokens per chunk (32..=4096, defaults to 256).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Token overlap across adjacent chunks (defaults to 32).
    #[serde(default)]
    pub overlap_tokens: Option<usize>,
    /// Whether to prepend markdown breadcrumbs / file module headers (defaults to true).
    #[serde(default)]
    pub include_context_headers: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ChunkItemDto {
    chunk_id: String,
    chunk_index: usize,
    kind: ChunkKind,
    token_count: usize,
    content_hash: String,
    breadcrumbs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    symbol_name: Option<String>,
    content: String,
}

#[derive(Debug, Serialize)]
struct ChunkDocumentOutput {
    filename: String,
    total_chunks: usize,
    total_tokens: usize,
    chunks: Vec<ChunkItemDto>,
}

/// Build the `chunk_document` MCP tool backed by [`ai_parser::DocumentChunker`].
pub fn chunk_document_tool() -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "chunk_document",
        "Split Markdown, source code, or plain text into token-bounded, Blake3-fingerprinted DocumentChunks.",
        ToolRiskLevel::ReadOnly,
        |args: ChunkDocumentArgs| async move {
            let filename = args.filename.trim();
            if filename.is_empty() {
                return Err(ToolExecutionError::Validation(
                    "filename must be a non-empty string".to_string(),
                ));
            }
            if args.content.trim().is_empty() {
                return Err(ToolExecutionError::Validation(
                    "content must not be empty".to_string(),
                ));
            }

            let max_tokens = args
                .max_tokens
                .unwrap_or(DEFAULT_CHUNK_MAX_TOKENS)
                .clamp(MIN_CHUNK_MAX_TOKENS, MAX_CHUNK_MAX_TOKENS);
            let overlap_tokens = args
                .overlap_tokens
                .unwrap_or(DEFAULT_CHUNK_OVERLAP_TOKENS)
                .min(max_tokens.saturating_sub(1));
            let include_context_headers = args.include_context_headers.unwrap_or(true);

            let chunker = DocumentChunker::new(DocumentChunkerConfig {
                max_tokens,
                overlap_tokens,
                min_chunk_tokens: 32.min(max_tokens),
                encoding: TokenizerEncoding::Cl100kBase,
                include_context_headers,
            });

            let chunks = chunker
                .chunk_file(filename, filename, &args.content)
                .map_err(|err| ToolExecutionError::Recoverable(err.to_string()))?;

            let total_tokens: usize = chunks.iter().map(|c| c.token_count).sum();
            let chunk_dtos: Vec<ChunkItemDto> = chunks
                .into_iter()
                .map(|c| ChunkItemDto {
                    chunk_id: c.chunk_id,
                    chunk_index: c.chunk_index,
                    kind: c.metadata.kind,
                    token_count: c.token_count,
                    content_hash: c.content_hash,
                    breadcrumbs: c.metadata.breadcrumbs,
                    symbol_name: c.metadata.symbol_name,
                    content: c.content,
                })
                .collect();

            let payload = ChunkDocumentOutput {
                filename: filename.to_string(),
                total_chunks: chunk_dtos.len(),
                total_tokens,
                chunks: chunk_dtos,
            };
            ToolOutput::json(&payload)
        },
    )?;

    Ok(Arc::new(tool))
}

/// Arguments for the MCP `rag_hybrid_search` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RagHybridSearchArgs {
    /// Natural-language or exact-identifier search query.
    pub query: String,
    /// Maximum number of top-ranked hits to return (1..=20, defaults to 5).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional document identifier filter (`document_id`).
    #[serde(default)]
    pub document_id: Option<String>,
    /// Whether to run second-stage reranking when configured (defaults to true).
    #[serde(default)]
    pub rerank: Option<bool>,
}

#[derive(Debug, Serialize)]
struct RagSearchHitDto {
    id: String,
    document_id: String,
    chunk_index: i32,
    rrf_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    rerank_score: Option<f64>,
    token_count: i32,
    metadata: Value,
    content: String,
}

#[derive(Debug, Serialize)]
struct RagHybridSearchOutput {
    query: String,
    total_hits: usize,
    reranked: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    degraded_channels: Vec<String>,
    hits: Vec<RagSearchHitDto>,
}

/// Build the `rag_hybrid_search` MCP tool backed by [`HybridSearchService`].
pub fn rag_hybrid_search_tool(
    hybrid_search: Arc<HybridSearchService>,
) -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "rag_hybrid_search",
        "Run dual-channel vector + full-text keyword hybrid search with RRF fusion and optional reranking over the indexed knowledge base.",
        ToolRiskLevel::ReadOnly,
        move |args: RagHybridSearchArgs| {
            let hybrid_search = Arc::clone(&hybrid_search);
            async move {
                let query = args.query.trim().to_string();
                if query.is_empty() {
                    return Err(ToolExecutionError::Validation(
                        "query must be a non-empty string".to_string(),
                    ));
                }

                let top_k = args
                    .top_k
                    .unwrap_or(DEFAULT_RAG_TOP_K)
                    .clamp(1, MAX_RAG_TOP_K);
                let rerank = args.rerank.unwrap_or(true);
                let channel_limit = top_k.saturating_mul(3).max(DEFAULT_CHANNEL_LIMIT);

                let mut request =
                    HybridSearchRequest::new(query).with_limits(channel_limit, channel_limit);
                if let Some(doc_id) = args
                    .document_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|d| !d.is_empty())
                {
                    request = request.with_document_id(doc_id);
                }

                let result = hybrid_search
                    .search_rrf_with_rerank(request, DEFAULT_RRF_K, top_k, rerank)
                    .await
                    .map_err(|err| match err {
                        HybridSearchError::InvalidQuery(msg) => ToolExecutionError::Validation(msg),
                        other => ToolExecutionError::Recoverable(other.to_string()),
                    })?;

                let mut degraded_channels = Vec::new();
                if let Some(err) = result.vector_error {
                    degraded_channels.push(format!("vector: {err}"));
                }
                if let Some(err) = result.keyword_error {
                    degraded_channels.push(format!("keyword: {err}"));
                }
                if let Some(err) = result.rerank_error {
                    degraded_channels.push(format!("rerank: {err}"));
                }

                let hits: Vec<RagSearchHitDto> = result
                    .hits
                    .into_iter()
                    .map(|h| RagSearchHitDto {
                        id: h.chunk.id,
                        document_id: h.chunk.document_id,
                        chunk_index: h.chunk.chunk_index,
                        rrf_score: h.rrf_score,
                        rerank_score: h.rerank_score,
                        token_count: h.chunk.token_count,
                        metadata: h.chunk.metadata,
                        content: h.chunk.content,
                    })
                    .collect();

                let payload = RagHybridSearchOutput {
                    query: result.query,
                    total_hits: hits.len(),
                    reranked: result.rerank_time_ms.is_some(),
                    degraded_channels,
                    hits,
                };
                ToolOutput::json(&payload)
            }
        },
    )?;

    Ok(Arc::new(tool))
}

/// Register the standard MCP knowledge tools (`parse_code_ast`, `chunk_document`, and optionally
/// `rag_hybrid_search`) into `registry`.
pub fn register_mcp_knowledge_tools(
    registry: &mut ToolRegistry,
    hybrid_search: Option<Arc<HybridSearchService>>,
) -> Result<(), ToolRegistrationError> {
    registry.register(parse_code_ast_tool()?)?;
    registry.register(chunk_document_tool()?)?;
    if let Some(search) = hybrid_search {
        registry.register(rag_hybrid_search_tool(search)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jsonrpc::{INVALID_PARAMS, JsonRpcRequest, RequestId};
    use crate::protocol::ImplementationInfo;
    use crate::server::McpServer;
    use ai_agent::{DocumentChunkEntry, InMemoryChunkStore};
    use ai_core::embedding::{EmbeddingProvider, MockEmbeddingProvider};
    use ai_core::hybrid_search::{
        KeywordRetriever, KeywordSearchParams, RetrievedChunk, VectorRetriever, VectorSearchParams,
    };
    use ai_core::reranker::LocalLexicalReranker;
    use serde_json::json;

    struct StubVec(Vec<RetrievedChunk>);
    impl VectorRetriever for StubVec {
        fn search_vectors<'a>(
            &'a self,
            params: VectorSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            Box::pin(async move {
                let mut hits = self.0.clone();
                hits.truncate(params.limit);
                Ok(hits)
            })
        }
    }

    struct StubKw(Vec<RetrievedChunk>);
    impl KeywordRetriever for StubKw {
        fn search_keywords<'a>(
            &'a self,
            params: KeywordSearchParams,
        ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
            Box::pin(async move {
                let mut hits = self.0.clone();
                hits.truncate(params.limit);
                Ok(hits)
            })
        }
    }

    fn build_test_server() -> McpServer {
        let embeddings: Arc<dyn EmbeddingProvider> = Arc::new(MockEmbeddingProvider::new(1536));
        let hit = RetrievedChunk {
            id: "chunk-1".to_string(),
            document_id: "doc-1".to_string(),
            chunk_index: 0,
            content: "MCP server exposes RAG search and AST parsing.".to_string(),
            metadata: json!({ "file_path": "docs/MCP.md" }),
            content_hash: "hash-1".to_string(),
            token_count: 14,
            score: 0.91,
        };
        let search = Arc::new(
            HybridSearchService::new(
                embeddings,
                Arc::new(StubVec(vec![hit.clone()])),
                Arc::new(StubKw(vec![hit])),
            )
            .with_reranker(Arc::new(LocalLexicalReranker::default())),
        );

        let mut registry = ToolRegistry::new();
        register_mcp_knowledge_tools(&mut registry, Some(search)).unwrap();

        let store = Arc::new(InMemoryChunkStore::from_entries(vec![DocumentChunkEntry {
            id: "chunk-1".to_string(),
            document_id: "doc-1".to_string(),
            chunk_index: 0,
            content: "Indexed content of doc-1".to_string(),
            metadata: json!({ "file_path": "doc-1.md" }),
            content_hash: "h1".to_string(),
            token_count: 8,
        }]));
        let catalog = Arc::new(InMemoryDocumentCatalog::new(vec!["doc-1".to_string()]));
        let resources = Arc::new(KbDocumentResourceProvider::new(store).with_catalog(catalog));

        McpServer::new(ImplementationInfo::new("ai-mcp", "0.2.0"), registry)
            .with_resources(resources)
            .with_require_initialized(false)
    }

    #[tokio::test]
    async fn mcp_exposes_three_knowledge_tools_and_executes_each() {
        let server = build_test_server();

        let list = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(1),
                "tools/list",
                None,
            ))
            .await
            .unwrap();
        let names: Vec<String> = list.result.unwrap()["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            vec!["parse_code_ast", "chunk_document", "rag_hybrid_search"]
        );

        let ast_resp = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(2),
                "tools/call",
                Some(json!({
                    "name": "parse_code_ast",
                    "arguments": { "source": "pub fn alpha() {}", "filename": "src/lib.rs" }
                })),
            ))
            .await
            .unwrap();
        let ast_text = ast_resp.result.unwrap()["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(ast_text.contains("alpha"));

        let chunk_resp = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(3),
                "tools/call",
                Some(json!({
                    "name": "chunk_document",
                    "arguments": {
                        "filename": "notes.md",
                        "content": "# Heading\n\nSome markdown content for chunking verification."
                    }
                })),
            ))
            .await
            .unwrap();
        let chunk_text = chunk_resp.result.unwrap()["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(chunk_text.contains("Heading"));

        let rag_resp = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(4),
                "tools/call",
                Some(json!({
                    "name": "rag_hybrid_search",
                    "arguments": { "query": "MCP RAG search", "top_k": 2 }
                })),
            ))
            .await
            .unwrap();
        let rag_text = rag_resp.result.unwrap()["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(rag_text.contains("doc-1"));
    }

    #[tokio::test]
    async fn mcp_lists_and_reads_kb_document_resources_and_rejects_bad_uris() {
        let server = build_test_server();

        let list = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(10),
                "resources/list",
                None,
            ))
            .await
            .unwrap();
        let resources = list.result.unwrap()["resources"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(resources.len(), 1);
        assert_eq!(resources[0]["uri"], "kb://documents/doc-1");

        let read_ok = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(11),
                "resources/read",
                Some(json!({ "uri": "kb://documents/doc-1" })),
            ))
            .await
            .unwrap();
        let contents = read_ok.result.unwrap()["contents"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(contents[0]["uri"], "kb://documents/doc-1");
        assert!(
            contents[0]["text"]
                .as_str()
                .unwrap()
                .contains("Indexed content of doc-1")
        );

        for bad_uri in [
            "kb://documents/missing-doc",
            "file:///etc/passwd",
            "kb://documents/a/b",
        ] {
            let err = server
                .handle_request(JsonRpcRequest::request(
                    RequestId::Number(12),
                    "resources/read",
                    Some(json!({ "uri": bad_uri })),
                ))
                .await
                .unwrap()
                .error
                .unwrap();
            assert_eq!(err.code, INVALID_PARAMS);
        }
    }
}
