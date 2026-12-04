use crate::registry::ToolRegistry;
use crate::tool::{
    Tool, ToolExecutionError, ToolOutput, ToolRegistrationError, ToolRiskLevel, TypedTool,
};
use ai_core::hybrid_search::{
    DEFAULT_CHANNEL_LIMIT, HybridSearchError, HybridSearchRequest, HybridSearchService,
};
use ai_core::provider::BoxFuture;
use ai_core::rrf::DEFAULT_RRF_K;
use ai_parser::{CodeParser, SupportedLanguage, SymbolKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

const DEFAULT_SEARCH_TOP_K: usize = 5;
const MAX_SEARCH_TOP_K: usize = 20;
const DEFAULT_CHUNK_LIST_LIMIT: usize = 10;
const MAX_CHUNK_LIST_LIMIT: usize = 50;

/// Storage-agnostic chunk entry returned by [`DocumentChunkStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentChunkEntry {
    pub id: String,
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: Value,
    pub content_hash: String,
    pub token_count: i32,
}

/// Paginated slice of chunks belonging to a single document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentChunkPage {
    pub document_id: String,
    pub total_chunks: usize,
    pub offset: usize,
    pub limit: usize,
    pub chunks: Vec<DocumentChunkEntry>,
}

/// Read-only abstraction over persisted or in-memory document chunks.
pub trait DocumentChunkStore: Send + Sync {
    fn list_chunks<'a>(
        &'a self,
        document_id: &'a str,
        offset: usize,
        limit: usize,
    ) -> BoxFuture<'a, Result<DocumentChunkPage, ToolExecutionError>>;
}

/// Lightweight in-memory [`DocumentChunkStore`] grouped by `document_id` and sorted by
/// `chunk_index` for offline workflows and unit tests.
#[derive(Debug, Clone, Default)]
pub struct InMemoryChunkStore {
    by_doc: HashMap<String, Vec<DocumentChunkEntry>>,
}

impl InMemoryChunkStore {
    pub fn from_entries(entries: Vec<DocumentChunkEntry>) -> Self {
        let mut by_doc: HashMap<String, Vec<DocumentChunkEntry>> = HashMap::new();
        for entry in entries {
            by_doc
                .entry(entry.document_id.clone())
                .or_default()
                .push(entry);
        }
        for chunks in by_doc.values_mut() {
            chunks.sort_by_key(|c| c.chunk_index);
        }
        Self { by_doc }
    }
}

impl DocumentChunkStore for InMemoryChunkStore {
    fn list_chunks<'a>(
        &'a self,
        document_id: &'a str,
        offset: usize,
        limit: usize,
    ) -> BoxFuture<'a, Result<DocumentChunkPage, ToolExecutionError>> {
        Box::pin(async move {
            let chunks = match self.by_doc.get(document_id) {
                Some(list) => list,
                None => {
                    return Ok(DocumentChunkPage {
                        document_id: document_id.to_string(),
                        total_chunks: 0,
                        offset,
                        limit,
                        chunks: Vec::new(),
                    });
                }
            };

            let total_chunks = chunks.len();
            let page_chunks = if offset >= total_chunks || limit == 0 {
                Vec::new()
            } else {
                let end = offset.saturating_add(limit).min(total_chunks);
                chunks[offset..end].to_vec()
            };

            Ok(DocumentChunkPage {
                document_id: document_id.to_string(),
                total_chunks,
                offset,
                limit,
                chunks: page_chunks,
            })
        })
    }
}

/// Arguments for the built-in `search_knowledge_base` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchKnowledgeBaseArgs {
    /// Natural language or keyword search query for the indexed knowledge base.
    pub query: String,
    /// Maximum number of top ranked chunks to return (1..=20, defaults to 5).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional document identifier to scope retrieval to a single document.
    #[serde(default)]
    pub document_id: Option<String>,
    /// Whether to apply second-stage reranking when a reranker is configured (defaults to true).
    #[serde(default)]
    pub rerank: Option<bool>,
}

#[derive(Debug, Serialize)]
struct SearchHitDto {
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
struct SearchKnowledgeBaseOutput {
    query: String,
    total_hits: usize,
    reranked: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    degraded_channels: Vec<String>,
    hits: Vec<SearchHitDto>,
}

/// Build the read-only `search_knowledge_base` tool backed by [`HybridSearchService`].
pub fn search_knowledge_base_tool(
    hybrid_search: Arc<HybridSearchService>,
) -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "search_knowledge_base",
        "Search indexed documents and source code using hybrid vector + keyword retrieval with RRF fusion and optional reranking.",
        ToolRiskLevel::ReadOnly,
        move |args: SearchKnowledgeBaseArgs| {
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
                    .unwrap_or(DEFAULT_SEARCH_TOP_K)
                    .clamp(1, MAX_SEARCH_TOP_K);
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

                let hits: Vec<SearchHitDto> = result
                    .hits
                    .into_iter()
                    .map(|hit| SearchHitDto {
                        id: hit.chunk.id,
                        document_id: hit.chunk.document_id,
                        chunk_index: hit.chunk.chunk_index,
                        rrf_score: hit.rrf_score,
                        rerank_score: hit.rerank_score,
                        token_count: hit.chunk.token_count,
                        metadata: hit.chunk.metadata,
                        content: hit.chunk.content,
                    })
                    .collect();

                let payload = SearchKnowledgeBaseOutput {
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

/// Arguments for the built-in `list_document_chunks` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListDocumentChunksArgs {
    /// Target document identifier whose sequential chunks should be inspected.
    pub document_id: String,
    /// Zero-based pagination offset into ordered chunks (defaults to 0).
    #[serde(default)]
    pub offset: Option<usize>,
    /// Maximum chunks to return in one page (1..=50, defaults to 10).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Include full chunk text (`true`, default) or return metadata/token counts only (`false`).
    #[serde(default)]
    pub include_content: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ListedChunkDto {
    id: String,
    chunk_index: i32,
    token_count: i32,
    content_hash: String,
    metadata: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

#[derive(Debug, Serialize)]
struct ListDocumentChunksOutput {
    document_id: String,
    total_chunks: usize,
    offset: usize,
    limit: usize,
    returned_chunks: usize,
    chunks: Vec<ListedChunkDto>,
}

/// Build the read-only `list_document_chunks` tool backed by a [`DocumentChunkStore`].
pub fn list_document_chunks_tool(
    chunk_store: Arc<dyn DocumentChunkStore>,
) -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "list_document_chunks",
        "List ordered chunks and provenance metadata for a specific document_id with offset/limit pagination.",
        ToolRiskLevel::ReadOnly,
        move |args: ListDocumentChunksArgs| {
            let chunk_store = Arc::clone(&chunk_store);
            async move {
                let doc_id = args.document_id.trim();
                if doc_id.is_empty() {
                    return Err(ToolExecutionError::Validation(
                        "document_id must be a non-empty string".to_string(),
                    ));
                }

                let offset = args.offset.unwrap_or(0);
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_CHUNK_LIST_LIMIT)
                    .clamp(1, MAX_CHUNK_LIST_LIMIT);
                let include_content = args.include_content.unwrap_or(true);

                let page = chunk_store.list_chunks(doc_id, offset, limit).await?;
                let chunks: Vec<ListedChunkDto> = page
                    .chunks
                    .into_iter()
                    .map(|c| ListedChunkDto {
                        id: c.id,
                        chunk_index: c.chunk_index,
                        token_count: c.token_count,
                        content_hash: c.content_hash,
                        metadata: c.metadata,
                        content: include_content.then_some(c.content),
                    })
                    .collect();

                let payload = ListDocumentChunksOutput {
                    document_id: page.document_id,
                    total_chunks: page.total_chunks,
                    offset: page.offset,
                    limit: page.limit,
                    returned_chunks: chunks.len(),
                    chunks,
                };
                ToolOutput::json(&payload)
            }
        },
    )?;

    Ok(Arc::new(tool))
}

/// Arguments for the built-in `parse_code_symbols` tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParseCodeSymbolsArgs {
    /// Raw source code snippet to analyze via tree-sitter AST parsing.
    pub source: String,
    /// Explicit programming language (`rust`, `typescript`, `tsx`, `python`). Optional if `filename` has a known extension.
    #[serde(default)]
    pub language: Option<SupportedLanguage>,
    /// Optional filename used to infer language when `language` is omitted (e.g. `src/main.rs`).
    #[serde(default)]
    pub filename: Option<String>,
    /// Whether to include each symbol's full source slice in the response (defaults to false).
    #[serde(default)]
    pub include_source: Option<bool>,
}

#[derive(Debug, Serialize)]
struct ParsedSymbolDto {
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
struct ParseCodeSymbolsOutput {
    language: SupportedLanguage,
    total_lines: usize,
    total_chars: usize,
    symbol_count: usize,
    symbols: Vec<ParsedSymbolDto>,
}

fn resolve_language(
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
        "could not determine language: pass 'language' (rust, typescript, tsx, python) or a 'filename' with a supported extension (.rs, .ts, .tsx, .py)".to_string(),
    ))
}

/// Build the read-only `parse_code_symbols` tool powered by `ai_parser::CodeParser`.
pub fn parse_code_symbols_tool() -> Result<Arc<dyn Tool>, ToolRegistrationError> {
    let tool = TypedTool::new(
        "parse_code_symbols",
        "Extract AST symbols (functions, structs, traits, impls, classes, interfaces) and signatures from Rust, TypeScript, TSX, or Python source code.",
        ToolRiskLevel::ReadOnly,
        |args: ParseCodeSymbolsArgs| async move {
            let language = resolve_language(args.language, args.filename.as_deref())?;
            let include_source = args.include_source.unwrap_or(false);

            let parsed = CodeParser::parse(&args.source, language)
                .map_err(|err| ToolExecutionError::Recoverable(err.to_string()))?;

            let symbols: Vec<ParsedSymbolDto> = parsed
                .symbols
                .into_iter()
                .map(|sym| ParsedSymbolDto {
                    name: sym.name,
                    kind: sym.kind,
                    start_line: sym.start_line,
                    end_line: sym.end_line,
                    signature: sym.signature,
                    docstring: sym.docstring,
                    source: include_source.then_some(sym.source),
                })
                .collect();

            let payload = ParseCodeSymbolsOutput {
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

/// Register the built-in read-only knowledge tools into `registry`.
///
/// `parse_code_symbols` is always registered; `search_knowledge_base` and
/// `list_document_chunks` are registered when their backing services are provided.
pub fn register_builtin_knowledge_tools(
    registry: &mut ToolRegistry,
    hybrid_search: Option<Arc<HybridSearchService>>,
    chunk_store: Option<Arc<dyn DocumentChunkStore>>,
) -> Result<(), ToolRegistrationError> {
    registry.register(parse_code_symbols_tool()?)?;
    if let Some(search) = hybrid_search {
        registry.register(search_knowledge_base_tool(search)?)?;
    }
    if let Some(store) = chunk_store {
        registry.register(list_document_chunks_tool(store)?)?;
    }
    Ok(())
}
