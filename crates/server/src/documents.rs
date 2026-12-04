use std::{collections::HashSet, sync::OnceLock, time::Instant};
use tokio::sync::Semaphore;

use ai_db::{
    ChunkRepoError, ChunkRepository, EMBEDDING_DIMENSIONS, NewDocumentChunk, StoredDocumentChunk,
    UnchangedChunkMetadata,
};
use ai_parser::{
    DiffCalculator, DocumentChunk, DocumentChunker, DocumentChunkerConfig, DocumentFingerprint,
    ParseError, ParsedDocument, RepositoryScanner, TokenizerEncoding, hash_text,
};
use axum::{
    Extension, Json,
    extract::{Path, State},
    http::StatusCode,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
    state::AppState,
};

const MAX_DOCUMENT_BYTES: usize = 2 * 1024 * 1024;
const MAX_BATCH_FILES: usize = 100;
const MIN_CHUNK_SIZE_TOKENS: usize = 32;
const MAX_CHUNK_SIZE_TOKENS: usize = 4096;
const MAX_CONCURRENT_PARSE_JOBS: usize = 8;
const MAX_INGEST_SYNC_RETRIES: usize = 2;

static PARSE_SEMAPHORE: OnceLock<Semaphore> = OnceLock::new();

fn parse_semaphore() -> &'static Semaphore {
    PARSE_SEMAPHORE.get_or_init(|| Semaphore::new(MAX_CONCURRENT_PARSE_JOBS))
}

#[derive(Debug, Deserialize)]
pub struct ParseDocumentRequest {
    pub filename: String,
    pub content: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ParseDocumentResponse {
    pub document: ParsedDocument,
    pub fingerprint: DocumentFingerprint,
    pub parse_time_ms: f64,
}

#[derive(Debug, Deserialize)]
pub struct ParseBatchRequest {
    pub files: Vec<ParseDocumentRequest>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ParseBatchItem {
    pub document: ParsedDocument,
    pub fingerprint: DocumentFingerprint,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ParseBatchFailure {
    pub filename: String,
    pub error: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ParseBatchResponse {
    pub parsed: Vec<ParseBatchItem>,
    pub failed: Vec<ParseBatchFailure>,
    pub total_bytes: usize,
    pub elapsed_ms: f64,
}

fn default_max_tokens() -> usize {
    256
}

fn default_overlap_tokens() -> usize {
    32
}

fn default_min_chunk_tokens() -> usize {
    32
}

fn default_include_headers() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct ChunkDocumentRequest {
    pub filename: String,
    pub content: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_overlap_tokens")]
    pub overlap_tokens: usize,
    #[serde(default = "default_min_chunk_tokens")]
    pub min_chunk_tokens: usize,
    #[serde(default)]
    pub encoding: TokenizerEncoding,
    #[serde(default = "default_include_headers")]
    pub include_context_headers: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChunkDocumentResponse {
    pub chunks: Vec<DocumentChunk>,
    pub total_chunks: usize,
    pub total_tokens: usize,
    pub avg_tokens: f64,
    pub chunk_time_ms: f64,
}

#[derive(Debug, Deserialize)]
pub struct IngestDocumentRequest {
    pub filename: String,
    pub content: String,
    #[serde(default)]
    pub document_id: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_overlap_tokens")]
    pub overlap_tokens: usize,
    #[serde(default = "default_min_chunk_tokens")]
    pub min_chunk_tokens: usize,
    #[serde(default)]
    pub encoding: TokenizerEncoding,
    #[serde(default = "default_include_headers")]
    pub include_context_headers: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct IngestDocumentResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kb_epoch: Option<i64>,
    pub document_id: String,
    pub filename: String,
    pub provider: String,
    pub model: String,
    pub dimensions: usize,
    pub total_chunks: usize,
    pub deduplicated_count: usize,
    pub upserted_rows: usize,
    #[serde(default)]
    pub embedded_chunks: usize,
    #[serde(default)]
    pub skipped_unchanged_chunks: usize,
    #[serde(default)]
    pub stale_chunks_deleted: u64,
    pub total_tokens: usize,
    pub chunk_time_ms: f64,
    pub embed_time_ms: f64,
    pub upsert_time_ms: f64,
    pub total_time_ms: f64,
    pub chunks: Vec<StoredDocumentChunk>,
}

fn map_parse_error(err: ParseError) -> AppError {
    match err {
        ParseError::UnsupportedLanguage(ext) => AppError::BadRequest(format!(
            "unsupported file extension '{ext}'. Supported: .md, .mdx, .txt, .rs, .ts, .tsx, .py"
        )),
        other => AppError::Internal(other.into()),
    }
}

/// POST /api/documents/parse - Parse a single Markdown, text, or source code document.
pub async fn parse_document(
    Json(payload): Json<ParseDocumentRequest>,
) -> AppResult<Json<ParseDocumentResponse>> {
    let filename = payload.filename.trim().to_string();
    if filename.is_empty() {
        return Err(AppError::BadRequest("filename cannot be empty".to_string()));
    }
    if payload.content.is_empty() {
        return Err(AppError::BadRequest("content cannot be empty".to_string()));
    }
    if payload.content.len() > MAX_DOCUMENT_BYTES {
        return Err(AppError::BadRequest(format!(
            "content exceeds maximum size of {} bytes",
            MAX_DOCUMENT_BYTES
        )));
    }

    let _permit = parse_semaphore().try_acquire().map_err(|_| {
        AppError::ServiceUnavailable("document parser is busy; please retry shortly".to_string())
    })?;

    let content = payload.content;
    let (document, fingerprint, parse_time_ms) = tokio::task::spawn_blocking(move || {
        let start = Instant::now();
        let document = RepositoryScanner::parse_content(&filename, &content)?;
        let fingerprint = DiffCalculator::fingerprint_document(&document);
        let parse_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok::<_, ParseError>((document, fingerprint, parse_time_ms))
    })
    .await
    .map_err(|err| AppError::Internal(err.into()))?
    .map_err(map_parse_error)?;

    Ok(Json(ParseDocumentResponse {
        document,
        fingerprint,
        parse_time_ms,
    }))
}

/// POST /api/documents/parse-batch - Parse multiple documents in parallel using Rayon.
pub async fn parse_documents_batch(
    Json(payload): Json<ParseBatchRequest>,
) -> AppResult<Json<ParseBatchResponse>> {
    if payload.files.is_empty() {
        return Err(AppError::BadRequest(
            "files list cannot be empty".to_string(),
        ));
    }
    if payload.files.len() > MAX_BATCH_FILES {
        return Err(AppError::BadRequest(format!(
            "batch exceeds maximum of {MAX_BATCH_FILES} files"
        )));
    }

    let _permit = parse_semaphore().try_acquire().map_err(|_| {
        AppError::ServiceUnavailable("document parser is busy; please retry shortly".to_string())
    })?;

    let files = payload.files;
    let response = tokio::task::spawn_blocking(move || {
        let start = Instant::now();

        let results: Vec<Result<ParseBatchItem, ParseBatchFailure>> = files
            .into_par_iter()
            .map(|file| {
                let name = file.filename.trim().to_string();
                if name.is_empty() {
                    return Err(ParseBatchFailure {
                        filename: file.filename,
                        error: "filename cannot be empty".to_string(),
                    });
                }
                if file.content.len() > MAX_DOCUMENT_BYTES {
                    return Err(ParseBatchFailure {
                        filename: name,
                        error: format!("exceeds maximum size of {MAX_DOCUMENT_BYTES} bytes"),
                    });
                }
                match RepositoryScanner::parse_content(&name, &file.content) {
                    Ok(document) => {
                        let fingerprint = DiffCalculator::fingerprint_document(&document);
                        Ok(ParseBatchItem {
                            document,
                            fingerprint,
                        })
                    }
                    Err(ParseError::UnsupportedLanguage(ext)) => Err(ParseBatchFailure {
                        filename: name,
                        error: format!("unsupported file extension '{ext}'. Supported: .md, .mdx, .txt, .rs, .ts, .tsx, .py"),
                    }),
                    Err(err) => {
                        tracing::warn!(filename = %name, error = %err, "Batch parse failed for file");
                        Err(ParseBatchFailure {
                            filename: name,
                            error: "failed to parse document".to_string(),
                        })
                    }
                }
            })
            .collect();

        let mut parsed = Vec::new();
        let mut failed = Vec::new();
        let mut total_bytes = 0usize;

        for item in results {
            match item {
                Ok(ok) => {
                    total_bytes += ok.document.size_bytes;
                    parsed.push(ok);
                }
                Err(err) => failed.push(err),
            }
        }

        ParseBatchResponse {
            parsed,
            failed,
            total_bytes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    })
    .await
    .map_err(|err| AppError::Internal(err.into()))?;

    Ok(Json(response))
}

/// POST /api/documents/chunk - Run semantic/AST-aware chunking with live tunable parameters.
pub async fn chunk_document(
    Json(payload): Json<ChunkDocumentRequest>,
) -> AppResult<Json<ChunkDocumentResponse>> {
    let filename = payload.filename.trim().to_string();
    if filename.is_empty() {
        return Err(AppError::BadRequest("filename cannot be empty".to_string()));
    }
    if payload.content.is_empty() {
        return Err(AppError::BadRequest("content cannot be empty".to_string()));
    }
    if payload.content.len() > MAX_DOCUMENT_BYTES {
        return Err(AppError::BadRequest(format!(
            "content exceeds maximum size of {} bytes",
            MAX_DOCUMENT_BYTES
        )));
    }
    if payload.max_tokens < MIN_CHUNK_SIZE_TOKENS || payload.max_tokens > MAX_CHUNK_SIZE_TOKENS {
        return Err(AppError::BadRequest(format!(
            "max_tokens must be between {MIN_CHUNK_SIZE_TOKENS} and {MAX_CHUNK_SIZE_TOKENS}"
        )));
    }
    if payload.overlap_tokens >= payload.max_tokens {
        return Err(AppError::BadRequest(
            "overlap_tokens must be strictly less than max_tokens".to_string(),
        ));
    }

    let config = DocumentChunkerConfig {
        max_tokens: payload.max_tokens,
        overlap_tokens: payload.overlap_tokens,
        min_chunk_tokens: payload.min_chunk_tokens,
        encoding: payload.encoding,
        include_context_headers: payload.include_context_headers,
    };
    let _permit = parse_semaphore().try_acquire().map_err(|_| {
        AppError::ServiceUnavailable("document chunker is busy; please retry shortly".to_string())
    })?;

    let content = payload.content;

    let response = tokio::task::spawn_blocking(move || {
        let start = Instant::now();
        let file_id = hash_text(&filename)[..24].to_string();
        let chunker = DocumentChunker::new(config);
        let chunks = chunker.chunk_file(&file_id, &filename, &content)?;
        let total_chunks = chunks.len();
        let total_tokens: usize = chunks.iter().map(|c| c.token_count).sum();
        let avg_tokens = if total_chunks == 0 {
            0.0
        } else {
            total_tokens as f64 / total_chunks as f64
        };
        let chunk_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok::<_, ParseError>(ChunkDocumentResponse {
            chunks,
            total_chunks,
            total_tokens,
            avg_tokens,
            chunk_time_ms,
        })
    })
    .await
    .map_err(|err| AppError::Internal(err.into()))?
    .map_err(map_parse_error)?;

    Ok(Json(response))
}

/// POST /api/documents/ingest - Full RAG ingestion pipeline:
/// parse -> semantic/AST chunk -> rate-limited batch embed -> pgvector bulk upsert.
pub async fn ingest_document(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<IngestDocumentRequest>,
) -> AppResult<Json<IngestDocumentResponse>> {
    ctx.require_admin_or_owner()?;
    let filename = payload.filename.trim().replace('\\', "/");
    if filename.is_empty() {
        return Err(AppError::BadRequest("filename cannot be empty".to_string()));
    }
    if payload.content.trim().is_empty() {
        return Err(AppError::BadRequest("content cannot be empty".to_string()));
    }
    if payload.content.len() > MAX_DOCUMENT_BYTES {
        return Err(AppError::BadRequest(format!(
            "content exceeds maximum size of {} bytes",
            MAX_DOCUMENT_BYTES
        )));
    }
    if payload.max_tokens < MIN_CHUNK_SIZE_TOKENS || payload.max_tokens > MAX_CHUNK_SIZE_TOKENS {
        return Err(AppError::BadRequest(format!(
            "max_tokens must be between {MIN_CHUNK_SIZE_TOKENS} and {MAX_CHUNK_SIZE_TOKENS}"
        )));
    }
    if payload.overlap_tokens >= payload.max_tokens {
        return Err(AppError::BadRequest(
            "overlap_tokens must be strictly less than max_tokens".to_string(),
        ));
    }

    let provider_dims = state.embeddings.dimensions();
    if provider_dims != EMBEDDING_DIMENSIONS {
        return Err(AppError::BadRequest(format!(
            "configured embedding provider '{}' outputs {provider_dims} dimensions, \
             but document_chunks pgvector index requires {EMBEDDING_DIMENSIONS}",
            state.embeddings.model_name()
        )));
    }

    let document_id = payload
        .document_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| filename.clone());

    let total_started = Instant::now();

    let config = DocumentChunkerConfig {
        max_tokens: payload.max_tokens,
        overlap_tokens: payload.overlap_tokens,
        min_chunk_tokens: payload.min_chunk_tokens,
        encoding: payload.encoding,
        include_context_headers: payload.include_context_headers,
    };

    let (chunks, chunk_time_ms) = {
        let _permit = parse_semaphore().try_acquire().map_err(|_| {
            AppError::ServiceUnavailable(
                "document chunker is busy; please retry shortly".to_string(),
            )
        })?;

        let chunk_filename = filename.clone();
        let chunk_doc_id = document_id.clone();
        let content = payload.content;

        tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            let chunker = DocumentChunker::new(config);
            let chunks = chunker.chunk_file(&chunk_doc_id, &chunk_filename, &content)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok::<_, ParseError>((chunks, elapsed_ms))
        })
        .await
        .map_err(|err| AppError::Internal(err.into()))?
        .map_err(map_parse_error)?
    };

    let total_chunks = chunks.len();
    let total_tokens: usize = chunks.iter().map(|c| c.token_count).sum();

    let mut seen = HashSet::new();
    let mut pending_chunks: Vec<_> = chunks
        .iter()
        .filter(|chunk| seen.insert(chunk.content_hash.as_str()))
        .collect();
    let valid_hashes: Vec<_> = pending_chunks
        .iter()
        .map(|chunk| chunk.content_hash.as_str())
        .collect();
    let deduplicated_count = total_chunks - valid_hashes.len();
    let embedding_identity = state.embeddings.embedding_identity();

    let to_i32 = |value: usize| i32::try_from(value).unwrap_or(i32::MAX);
    let chunk_metadata_json = |chunk: &DocumentChunk| {
        serde_json::to_value(&chunk.metadata).map_err(|err| AppError::Internal(err.into()))
    };

    let mut new_chunks = Vec::new();
    let mut embed_time_ms = 0.0;
    let mut upsert_time_ms = 0.0;
    let mut retries_left = MAX_INGEST_SYNC_RETRIES;
    let summary = loop {
        let reusable_hashes: HashSet<_> = ChunkRepository::list_chunk_hashes_by_document(
            &state.db,
            ctx.tenant_id,
            &document_id,
            Some(&embedding_identity),
        )
        .await?
        .into_iter()
        .collect();
        let (reusable, chunks_to_embed): (Vec<_>, Vec<_>) = pending_chunks
            .into_iter()
            .partition(|chunk| reusable_hashes.contains(&chunk.content_hash));
        // Only reused chunks can need embeddings on a retry. Keep all completed embeddings.
        pending_chunks = reusable;
        let unchanged_updates = pending_chunks
            .iter()
            .map(|chunk| {
                Ok(UnchangedChunkMetadata {
                    content_hash: chunk.content_hash.clone(),
                    chunk_index: to_i32(chunk.chunk_index),
                    metadata: chunk_metadata_json(chunk)?,
                })
            })
            .collect::<AppResult<Vec<_>>>()?;

        let (paired, embed_stats) = state
            .embedding_pipeline
            .embed_items(chunks_to_embed, |chunk| chunk.content.as_str())
            .await?;
        embed_time_ms += embed_stats.elapsed_ms;
        for (chunk, embedding) in paired {
            new_chunks.push(NewDocumentChunk {
                document_id: document_id.clone(),
                chunk_index: to_i32(chunk.chunk_index),
                content: chunk.content.clone(),
                metadata: chunk_metadata_json(chunk)?,
                content_hash: chunk.content_hash.clone(),
                token_count: to_i32(chunk.token_count),
                embedding,
            });
        }

        let upsert_started = Instant::now();
        let result = ChunkRepository::sync_document_chunks(
            &state.db,
            ctx.tenant_id,
            &document_id,
            &embedding_identity,
            &new_chunks,
            &unchanged_updates,
            &valid_hashes,
        )
        .await;
        upsert_time_ms += upsert_started.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(summary) => break summary,
            Err(ChunkRepoError::StaleSyncPlan) if retries_left > 0 => retries_left -= 1,
            Err(error) => return Err(error.into()),
        }
    };
    let embedded_chunks = new_chunks.len();
    let skipped_unchanged_chunks = pending_chunks.len();
    let total_time_ms = total_started.elapsed().as_secs_f64() * 1000.0;

    tracing::info!(
        document_id = %document_id,
        filename = %filename,
        total_chunks,
        embedded_chunks,
        skipped_unchanged_chunks,
        upserted_rows = summary.upserted_rows,
        metadata_refreshed_rows = summary.metadata_refreshed_rows,
        stale_chunks_deleted = summary.stale_deleted_rows,
        deduplicated_count,
        chunk_time_ms,
        embed_time_ms,
        upsert_time_ms,
        "Completed incremental document ingestion pipeline"
    );

    let kb_epoch = summary.kb_epoch;
    purge_stale_epochs(&state, ctx.tenant_id, kb_epoch).await;
    Ok(Json(IngestDocumentResponse {
        kb_epoch: Some(kb_epoch),
        document_id,
        filename,
        provider: state.embeddings.provider_name().to_string(),
        model: state.embeddings.model_name().to_string(),
        dimensions: provider_dims,
        total_chunks,
        deduplicated_count,
        upserted_rows: summary.upserted_rows,
        embedded_chunks,
        skipped_unchanged_chunks,
        stale_chunks_deleted: summary.stale_deleted_rows,
        total_tokens,
        chunk_time_ms,
        embed_time_ms,
        upsert_time_ms,
        total_time_ms,
        chunks: summary.chunks,
    }))
}

pub async fn delete_document(
    State(state): State<AppState>,
    Extension(ctx): Extension<TenantContext>,
    Path(document_id): Path<String>,
) -> AppResult<StatusCode> {
    ctx.require_admin_or_owner()?;
    let doc_id = document_id.trim();
    if doc_id.is_empty() {
        return Err(AppError::BadRequest(
            "document_id cannot be empty".to_string(),
        ));
    }

    let (_, epoch) =
        ChunkRepository::delete_document_chunks(&state.db, ctx.tenant_id, doc_id).await?;
    let Some(epoch) = epoch else {
        return Err(AppError::NotFound(format!("document '{doc_id}' not found")));
    };
    purge_stale_epochs(&state, ctx.tenant_id, epoch).await;

    Ok(StatusCode::NO_CONTENT)
}

async fn purge_stale_epochs(state: &AppState, tenant_id: uuid::Uuid, epoch: i64) {
    if let Err(error) = state
        .semantic_cache
        .purge_stale_epochs(tenant_id, epoch)
        .await
    {
        tracing::warn!(%tenant_id, %error, kb_epoch = epoch, "Semantic cache cleanup failed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, state::AppState, tests::test_config};
    use axum::{
        body::Body,
        http::{Method, Request, StatusCode, header},
    };
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_router() -> axum::Router {
        let cfg = test_config(None);
        let db = ai_db::connect_lazy(&cfg.database_url).unwrap();
        build_app(AppState::new(cfg, db))
    }

    #[tokio::test]
    async fn parse_and_chunk_endpoints_handle_valid_and_invalid_inputs() {
        let app = test_router();
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/documents/parse")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({"filename": "guide.md", "content": "# Arch\n\n## Gateway\nAxum."}).to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let parsed: ParseDocumentResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed.fingerprint.unit_hashes.len(), 2);

        let bad_req = Request::builder()
            .method(Method::POST)
            .uri("/api/documents/chunk")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({"filename": "a.md", "content": "# T\nB", "max_tokens": 64, "overlap_tokens": 64}).to_string()))
            .unwrap();
        assert_eq!(
            app.oneshot(bad_req).await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }
}
