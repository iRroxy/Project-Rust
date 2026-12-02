use crate::provider::BoxFuture;
use crate::trace_context::inject_current_context_into_reqwest;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::time::Duration;
use thiserror::Error;
use tracing::{Instrument, debug, warn};

/// Default HTTP reranker base URL (Jina / Cohere-compatible `/v1/rerank`).
pub const DEFAULT_RERANK_API_BASE: &str = "https://api.jina.ai/v1";
/// Default cross-encoder reranking model identifier.
pub const DEFAULT_RERANK_MODEL: &str = "jina-reranker-v2-base-multilingual";
/// Default wall-clock timeout for a single rerank HTTP call.
pub const DEFAULT_RERANK_TIMEOUT: Duration = Duration::from_secs(5);

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_ERROR_BODY_CHARS: usize = 512;

/// Errors returned by [`Reranker`] implementations.
#[derive(Debug, Error)]
pub enum RerankerError {
    #[error("reranker API key is missing")]
    MissingApiKey,

    #[error("invalid reranker input: {0}")]
    InvalidInput(String),

    #[error("reranker network error: {0}")]
    Network(String),

    #[error("reranker upstream returned HTTP {status}: {message}")]
    Upstream { status: u16, message: String },

    #[error("invalid reranker response payload: {0}")]
    InvalidResponse(String),
}

/// Ranked candidate score emitted by [`Reranker::rerank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankHit {
    /// 0-based index into the `documents` slice passed to [`Reranker::rerank`].
    pub index: usize,
    /// Cross-encoder or lexical relevance score (higher means more relevant).
    pub score: f64,
}

/// Object-safe abstraction for second-stage RAG candidate reranking.
pub trait Reranker: Send + Sync {
    fn provider_name(&self) -> &str;

    fn model_name(&self) -> &str;

    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [String],
        top_n: usize,
    ) -> BoxFuture<'a, Result<Vec<RerankHit>, RerankerError>>;
}

fn build_http_client(timeout: Duration) -> Client {
    Client::builder()
        .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
        .timeout(timeout)
        .build()
        .expect("failed to build reqwest client for reranker")
}

fn trace_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    inject_current_context_into_reqwest(&mut headers);
    headers
}

fn truncate_error_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return "<empty response body>".to_string();
    }
    let mut out: String = trimmed.chars().take(MAX_ERROR_BODY_CHARS).collect();
    if trimmed.chars().count() > MAX_ERROR_BODY_CHARS {
        out.push_str("...");
    }
    out
}

fn finalize_rerank_hits(
    raw_hits: impl IntoIterator<Item = RerankHit>,
    doc_count: usize,
    top_n: usize,
) -> Result<Vec<RerankHit>, RerankerError> {
    let mut best_by_index: Vec<Option<f64>> = vec![None; doc_count];
    for hit in raw_hits {
        if hit.index >= doc_count {
            return Err(RerankerError::InvalidResponse(format!(
                "result index {} out of bounds for {} documents",
                hit.index, doc_count
            )));
        }
        if !hit.score.is_finite() {
            return Err(RerankerError::InvalidResponse(format!(
                "non-finite rerank score at index {}",
                hit.index
            )));
        }
        let slot = &mut best_by_index[hit.index];
        if slot.is_none_or(|prev| hit.score > prev) {
            *slot = Some(hit.score);
        }
    }

    let mut sorted: Vec<RerankHit> = best_by_index
        .into_iter()
        .enumerate()
        .filter_map(|(index, score)| score.map(|score| RerankHit { index, score }))
        .collect();

    sorted.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
    });
    sorted.truncate(top_n);
    Ok(sorted)
}

/// HTTP Cross-Encoder reranker compatible with Jina / Cohere / SiliconFlow `/rerank` APIs.
#[derive(Clone)]
pub struct HttpReranker {
    client: Client,
    api_base: String,
    api_key: String,
    model: String,
    timeout: Duration,
}

impl fmt::Debug for HttpReranker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpReranker")
            .field("api_base", &self.api_base)
            .field(
                "api_key",
                if self.api_key.is_empty() {
                    &"<empty>"
                } else {
                    &"[REDACTED]"
                },
            )
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .finish()
    }
}

#[derive(Serialize)]
struct HttpRerankRequest<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [String],
    top_n: usize,
    return_documents: bool,
}

#[derive(Deserialize)]
struct HttpRerankResponse {
    results: Vec<HttpRerankItem>,
}

#[derive(Deserialize)]
struct HttpRerankItem {
    index: usize,
    #[serde(alias = "score")]
    relevance_score: f64,
}

impl HttpReranker {
    pub fn new(
        api_base: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let raw_base = api_base.into();
        let trimmed_base = raw_base.trim().trim_end_matches('/');
        let api_base = if trimmed_base.is_empty() {
            DEFAULT_RERANK_API_BASE.to_string()
        } else {
            trimmed_base.to_string()
        };

        let raw_model = model.into();
        let trimmed_model = raw_model.trim();
        let model = if trimmed_model.is_empty() {
            DEFAULT_RERANK_MODEL.to_string()
        } else {
            trimmed_model.to_string()
        };

        Self {
            client: build_http_client(DEFAULT_RERANK_TIMEOUT),
            api_base,
            api_key: api_key.into().trim().to_string(),
            model,
            timeout: DEFAULT_RERANK_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self.client = build_http_client(timeout);
        self
    }
}

impl Reranker for HttpReranker {
    fn provider_name(&self) -> &str {
        "http"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [String],
        top_n: usize,
    ) -> BoxFuture<'a, Result<Vec<RerankHit>, RerankerError>> {
        let span = tracing::info_span!(
            "reranker.rerank",
            reranker.provider = "http",
            gen_ai.request.model = %self.model,
            reranker.document_count = documents.len(),
            reranker.top_n = top_n,
        );
        Box::pin(
            async move {
                let trimmed_query = query.trim();
                if trimmed_query.is_empty() {
                    return Err(RerankerError::InvalidInput(
                        "rerank query must not be empty".to_string(),
                    ));
                }
                if documents.is_empty() || top_n == 0 {
                    return Ok(Vec::new());
                }
                if self.api_key.is_empty() {
                    return Err(RerankerError::MissingApiKey);
                }

                let url = format!("{}/rerank", self.api_base);
                let clamped_top_n = top_n.min(documents.len());
                let payload = HttpRerankRequest {
                    model: &self.model,
                    query: trimmed_query,
                    documents,
                    top_n: clamped_top_n,
                    return_documents: false,
                };

                debug!(
                    url = %url,
                    model = %self.model,
                    doc_count = documents.len(),
                    top_n = clamped_top_n,
                    "Sending HTTP rerank request"
                );

                let response = self
                    .client
                    .post(&url)
                    .bearer_auth(&self.api_key)
                    .headers(trace_headers())
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|err| RerankerError::Network(err.to_string()))?;

                let status = response.status();
                if !status.is_success() {
                    let body = response.text().await.unwrap_or_default();
                    let message = truncate_error_body(&body);
                    warn!(status = status.as_u16(), message = %message, "Reranker upstream error");
                    return Err(RerankerError::Upstream {
                        status: status.as_u16(),
                        message,
                    });
                }

                let parsed: HttpRerankResponse = response
                    .json()
                    .await
                    .map_err(|err| RerankerError::InvalidResponse(err.to_string()))?;

                if status == StatusCode::OK && parsed.results.is_empty() {
                    return Ok(Vec::new());
                }

                finalize_rerank_hits(
                    parsed.results.into_iter().map(|item| RerankHit {
                        index: item.index,
                        score: item.relevance_score,
                    }),
                    documents.len(),
                    clamped_top_n,
                )
            }
            .instrument(span),
        )
    }
}

/// Deterministic zero-dependency lexical cross-match reranker for offline dev and fallback use.
#[derive(Debug, Clone, Default)]
pub struct LocalLexicalReranker {
    model: String,
}

impl LocalLexicalReranker {
    pub fn new() -> Self {
        Self {
            model: "local-lexical-reranker-v1".to_string(),
        }
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

fn extract_terms(text: &str) -> HashSet<String> {
    let lower = text.to_lowercase();
    let mut terms = HashSet::new();

    for token in lower.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if !token.is_empty() {
            terms.insert(token.to_string());
        }
    }

    let cjk_chars: Vec<char> = lower.chars().filter(|&c| is_cjk(c)).collect();
    for ch in &cjk_chars {
        terms.insert(ch.to_string());
    }
    for pair in cjk_chars.windows(2) {
        let mut bigram = String::with_capacity(6);
        bigram.push(pair[0]);
        bigram.push(pair[1]);
        terms.insert(bigram);
    }

    terms
}

fn lexical_score(query: &str, query_terms: &HashSet<String>, doc: &str) -> f64 {
    let trimmed_doc = doc.trim();
    if trimmed_doc.is_empty() || query_terms.is_empty() {
        return 0.0;
    }

    let doc_terms = extract_terms(trimmed_doc);
    let overlap = query_terms
        .iter()
        .filter(|term| doc_terms.contains(*term))
        .count();
    let coverage = overlap as f64 / query_terms.len() as f64;

    let query_lower = query.to_lowercase();
    let doc_lower = trimmed_doc.to_lowercase();
    let exact_phrase = if !query_lower.is_empty() && doc_lower.contains(&query_lower) {
        1.0
    } else {
        0.0
    };

    let compactness = 1.0 / (1.0 + (trimmed_doc.chars().count() as f64 / 400.0));
    (0.70 * coverage + 0.25 * exact_phrase + 0.05 * compactness).clamp(0.0, 1.0)
}

impl Reranker for LocalLexicalReranker {
    fn provider_name(&self) -> &str {
        "local"
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [String],
        top_n: usize,
    ) -> BoxFuture<'a, Result<Vec<RerankHit>, RerankerError>> {
        let span = tracing::info_span!(
            "reranker.rerank",
            reranker.provider = "local",
            gen_ai.request.model = %self.model,
            reranker.document_count = documents.len(),
            reranker.top_n = top_n,
        );
        Box::pin(
            async move {
                let trimmed_query = query.trim();
                if trimmed_query.is_empty() {
                    return Err(RerankerError::InvalidInput(
                        "rerank query must not be empty".to_string(),
                    ));
                }
                if documents.is_empty() || top_n == 0 {
                    return Ok(Vec::new());
                }

                let query_terms = extract_terms(trimmed_query);
                let hits = documents.iter().enumerate().map(|(index, doc)| RerankHit {
                    index,
                    score: lexical_score(trimmed_query, &query_terms, doc),
                });
                finalize_rerank_hits(hits, documents.len(), top_n.min(documents.len()))
            }
            .instrument(span),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        http::{HeaderMap, StatusCode},
        routing::post,
    };

    #[tokio::test]
    async fn local_lexical_reranker_promotes_exact_and_cjk_matches() {
        let reranker = LocalLexicalReranker::new();
        let docs = vec![
            "General PostgreSQL vacuum tuning tips for large tables.".to_string(),
            "PostgreSQL pgvector HNSW index uses cosine distance <=> and m=16.".to_string(),
            "pgvector HNSW 默认参数 m=16 和 ef_construction=64。".to_string(),
        ];

        let hits = reranker
            .rerank("pgvector HNSW 默认参数", &docs, 2)
            .await
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].index, 2);
        assert_eq!(hits[1].index, 1);
        assert!(hits[0].score > hits[1].score);
        assert!(hits[0].score <= 1.0);
        assert!(hits[1].score >= 0.0);
    }

    #[tokio::test]
    async fn http_reranker_posts_standard_payload_sorts_and_validates_indices() {
        let app = Router::new().route(
            "/rerank",
            post(
                |headers: HeaderMap, Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(
                        headers.get("authorization").and_then(|v| v.to_str().ok()),
                        Some("Bearer test-rerank-key")
                    );
                    assert_eq!(body["model"], "jina-reranker-v2-base-multilingual");
                    assert_eq!(body["query"], "pgvector HNSW");
                    assert_eq!(body["top_n"], 2);
                    assert_eq!(body["return_documents"], false);

                    Json(serde_json::json!({
                        "results": [
                            { "index": 0, "relevance_score": 0.21 },
                            { "index": 2, "relevance_score": 0.94 },
                            { "index": 1, "score": 0.65 }
                        ]
                    }))
                },
            ),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let reranker = HttpReranker::new(format!("http://{addr}"), "test-rerank-key", "");
        let docs = vec![
            "doc 0 unrelated".to_string(),
            "doc 1 partial".to_string(),
            "doc 2 pgvector HNSW".to_string(),
        ];
        let hits = reranker.rerank("pgvector HNSW", &docs, 2).await.unwrap();
        assert_eq!(
            hits,
            vec![
                RerankHit {
                    index: 2,
                    score: 0.94
                },
                RerankHit {
                    index: 1,
                    score: 0.65
                },
            ]
        );

        task.abort();
    }

    #[tokio::test]
    async fn http_reranker_handles_missing_key_upstream_error_and_out_of_bounds_index() {
        let missing_key = HttpReranker::new("http://127.0.0.1:1", "", "model-x");
        let err = missing_key
            .rerank("q", &["doc".to_string()], 1)
            .await
            .unwrap_err();
        assert!(matches!(err, RerankerError::MissingApiKey));

        let app = Router::new()
            .route(
                "/err/rerank",
                post(|| async { (StatusCode::TOO_MANY_REQUESTS, "rate limited") }),
            )
            .route(
                "/oob/rerank",
                post(|| async {
                    Json(serde_json::json!({
                        "results": [{ "index": 99, "relevance_score": 0.9 }]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let err_client = HttpReranker::new(format!("http://{addr}/err"), "key", "m");
        let upstream_err = err_client
            .rerank("q", &["doc".to_string()], 1)
            .await
            .unwrap_err();
        assert!(matches!(
            upstream_err,
            RerankerError::Upstream { status: 429, .. }
        ));

        let oob_client = HttpReranker::new(format!("http://{addr}/oob"), "key", "m");
        let oob_err = oob_client
            .rerank("q", &["doc".to_string()], 1)
            .await
            .unwrap_err();
        assert!(matches!(oob_err, RerankerError::InvalidResponse(_)));

        task.abort();
    }

    #[tokio::test]
    async fn http_reranker_enforces_request_timeout() {
        let app = Router::new().route(
            "/rerank",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                Json(serde_json::json!({ "results": [] }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let reranker = HttpReranker::new(format!("http://{addr}"), "key", "m")
            .with_timeout(Duration::from_millis(25));
        let err = reranker
            .rerank("q", &["doc".to_string()], 1)
            .await
            .unwrap_err();
        assert!(matches!(err, RerankerError::Network(_)));

        task.abort();
    }
}
