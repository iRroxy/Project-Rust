pub mod context;
pub mod embedding;
pub mod embedding_pipeline;
pub mod hybrid_search;
pub mod llm;
pub mod provider;
pub mod query_rewrite;
pub mod rate_limit;
pub mod report;
pub mod reranker;
pub mod rrf;
pub mod trace_context;

pub use context::{
    AssembledContext, CHAT_MESSAGE_FRAMING_TOKENS, CitationMeta, ContextAssembler,
    ContextBudgetConfig, DEFAULT_CONTEXT_WINDOW_TOKENS, DEFAULT_MIN_PARTIAL_CHUNK_TOKENS,
    DEFAULT_RESERVED_RESPONSE_TOKENS,
};
pub use embedding::{
    EmbeddingError, EmbeddingProvider, MockEmbeddingProvider, OllamaEmbeddingProvider,
    OpenAiEmbeddingProvider,
};
pub use embedding_pipeline::{
    BatchEmbeddingConfig, BatchEmbeddingPipeline, EmbeddingPipelineStats,
};
pub use hybrid_search::{
    DEFAULT_CHANNEL_LIMIT, HybridRecallResult, HybridSearchError, HybridSearchRequest,
    HybridSearchResult, HybridSearchService, KeywordRetriever, KeywordSearchParams, RetrievedChunk,
    VectorRetriever, VectorSearchParams,
};
pub use llm::{
    AgentMessage, FunctionDefinition, LlmClient, NamedToolChoice, ToolCall, ToolCallFunction,
    ToolChatResponse, ToolChoice, ToolChoiceMode, ToolDefinition,
};
pub use provider::{
    ModelProvider, ModelProviderExt, ModelRouter, ModelSelection, ModelSelectionError, ModelTier,
    TokenStream,
};
pub use query_rewrite::{
    DEFAULT_REWRITE_HISTORY_TURNS, DEFAULT_REWRITE_MAX_TURN_CHARS, DEFAULT_REWRITE_TIMEOUT,
    QueryRewriteDecision, QueryRewriteOutcome, QueryRewriter, QueryRewriterConfig, RetrievalIntent,
};
pub use rate_limit::{
    InMemoryRateLimiter, RateLimitDecision, RateLimitError, RateLimitFailurePolicy, RateLimiter,
    RateLimiterHealth, ResilientRateLimiter,
};
pub use reranker::{
    DEFAULT_RERANK_API_BASE, DEFAULT_RERANK_MODEL, DEFAULT_RERANK_TIMEOUT, HttpReranker,
    LocalLexicalReranker, RerankHit, Reranker, RerankerError,
};
pub use rrf::{DEFAULT_RRF_K, FusedChunk, rrf_contribution, rrf_merge};
pub use trace_context::{
    current_traceparent, extract_context_from_headers, inject_context_into_reqwest,
    inject_current_context_into_reqwest, install_w3c_propagator,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct SystemInfo {
    pub app_name: &'static str,
    pub version: &'static str,
    pub engine: &'static str,
}

impl SystemInfo {
    pub fn current() -> Self {
        Self {
            app_name: "AI Native SaaS Starter",
            version: env!("CARGO_PKG_VERSION"),
            engine: "Rust + Tokio",
        }
    }
}
