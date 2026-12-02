use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{Executor, FromRow, PgConnection, PgPool, Postgres};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use thiserror::Error;
use uuid::Uuid;

/// Fixed embedding vector width declared in `document_chunks.embedding vector(1536)`.
pub const EMBEDDING_DIMENSIONS: usize = 1536;

/// Maximum rows packed into a single `UNNEST(...)` upsert statement to keep PostgreSQL
/// query parameters and transaction working memory bounded.
pub const DEFAULT_UPSERT_BATCH_SIZE: usize = 250;

/// Maximum Top-K neighbors returned by a single vector or keyword search.
pub const MAX_SEARCH_LIMIT: usize = 100;

/// Maximum byte length accepted for a full-text keyword search query.
pub const MAX_KEYWORD_QUERY_BYTES: usize = 2048;

/// Errors returned by [`ChunkRepository`].
#[derive(Debug, Error)]
pub enum ChunkRepoError {
    #[error("invalid chunk at index {index}: {reason}")]
    InvalidChunk { index: usize, reason: String },

    #[error("invalid search query: {0}")]
    InvalidQuery(String),

    #[error(
        "embedding dimension mismatch at chunk index {index}: expected {expected}, got {actual}"
    )]
    DimensionMismatch {
        index: usize,
        expected: usize,
        actual: usize,
    },

    #[error("embedding at chunk index {index} contains non-finite float values (NaN/Inf)")]
    NonFiniteEmbedding { index: usize },

    #[error("document chunks changed during ingestion")]
    StaleSyncPlan,

    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
}

/// Input payload for upserting an embedded document chunk into PostgreSQL `pgvector`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewDocumentChunk {
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: serde_json::Value,
    pub content_hash: String,
    pub token_count: i32,
    pub embedding: Vec<f32>,
}

/// Row returned from `document_chunks` after upsert or query.
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct StoredDocumentChunk {
    pub id: Uuid,
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: serde_json::Value,
    pub content_hash: String,
    pub token_count: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Ranked vector search hit returned by [`ChunkRepository::search_similar_chunks`].
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct SimilarChunk {
    pub id: Uuid,
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: serde_json::Value,
    pub content_hash: String,
    pub token_count: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    /// Raw pgvector cosine distance (`embedding <=> query`), in `[0.0, 2.0]`.
    pub cosine_distance: f64,
    /// Cosine similarity (`1.0 - cosine_distance`), in `[-1.0, 1.0]`.
    pub similarity: f64,
}

/// Ranked full-text keyword hit returned by [`ChunkRepository::search_keyword_chunks`].
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct KeywordChunk {
    pub id: Uuid,
    pub document_id: String,
    pub chunk_index: i32,
    pub content: String,
    pub metadata: serde_json::Value,
    pub content_hash: String,
    pub token_count: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    /// Length-normalized PostgreSQL full-text cover-density rank (`ts_rank_cd`).
    pub keyword_score: f64,
}

/// Summary returned by [`ChunkRepository::batch_insert_chunks`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchUpsertSummary {
    /// Total chunks passed by the caller before intra-batch deduplication.
    pub input_count: usize,
    /// Number of duplicate `(document_id, content_hash)` items collapsed before executing SQL.
    pub deduplicated_count: usize,
    /// Number of rows inserted or updated in `document_chunks`.
    pub upserted_rows: usize,
    /// Persisted rows returned from PostgreSQL.
    pub chunks: Vec<StoredDocumentChunk>,
}

/// Deterministic incremental diff plan computed from existing vs. current Blake3 chunk hashes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncrementalSyncPlan {
    /// Chunk hashes already persisted in PostgreSQL and still present in the latest document.
    pub unchanged_hashes: Vec<String>,
    /// New or modified chunk hashes that must be embedded and upserted.
    pub hashes_to_embed: Vec<String>,
    /// Obsolete chunk hashes still in PostgreSQL that must be garbage-collected.
    pub stale_hashes: Vec<String>,
}

/// Lightweight position/metadata update for an unchanged chunk whose Blake3 `content_hash`
/// already exists in PostgreSQL (avoids re-embedding when lines shift above it).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnchangedChunkMetadata {
    pub content_hash: String,
    pub chunk_index: i32,
    pub metadata: serde_json::Value,
}

/// Summary returned by [`ChunkRepository::sync_document_chunks`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncrementalSyncSummary {
    pub document_id: String,
    pub kb_epoch: i64,
    /// Number of duplicate hashes collapsed inside the new-chunk upsert batch.
    pub deduplicated_count: usize,
    /// Number of newly embedded chunks inserted or updated.
    pub upserted_rows: usize,
    /// Number of unchanged chunks whose `chunk_index` or `metadata` was refreshed without re-embedding.
    pub metadata_refreshed_rows: u64,
    /// Number of obsolete chunks deleted by stale-chunk garbage collection.
    pub stale_deleted_rows: u64,
    /// Final clean list of all active chunks belonging to `document_id`, ordered by `chunk_index`.
    pub chunks: Vec<StoredDocumentChunk>,
}

/// Compute an incremental Blake3 sync plan comparing stored DB hashes against latest chunk hashes.
pub fn plan_incremental_sync<S1: AsRef<str>, S2: AsRef<str>>(
    existing_hashes: &[S1],
    current_hashes: &[S2],
) -> IncrementalSyncPlan {
    let existing = normalize_valid_hashes(existing_hashes);
    let current = normalize_valid_hashes(current_hashes);

    let existing_set: HashSet<&str> = existing.iter().map(String::as_str).collect();
    let current_set: HashSet<&str> = current.iter().map(String::as_str).collect();

    let mut unchanged_hashes = Vec::new();
    let mut hashes_to_embed = Vec::new();
    for hash in &current {
        if existing_set.contains(hash.as_str()) {
            unchanged_hashes.push(hash.clone());
        } else {
            hashes_to_embed.push(hash.clone());
        }
    }

    let stale_hashes: Vec<String> = existing
        .into_iter()
        .filter(|hash| !current_set.contains(hash.as_str()))
        .collect();

    IncrementalSyncPlan {
        unchanged_hashes,
        hashes_to_embed,
        stale_hashes,
    }
}

/// Deduplicate and trim valid Blake3 hashes while preserving first-seen order.
pub fn normalize_valid_hashes<S: AsRef<str>>(hashes: &[S]) -> Vec<String> {
    let mut seen = HashSet::with_capacity(hashes.len());
    let mut normalized = Vec::with_capacity(hashes.len());
    for raw in hashes {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            normalized.push(trimmed.to_string());
        }
    }
    normalized
}

/// Format an `f32` embedding slice into a PostgreSQL `pgvector` text literal (`"[v0,v1,...]"`),
/// strictly validating length and finiteness so invalid payloads never reach PostgreSQL.
pub fn format_pgvector(
    values: &[f32],
    expected_dimensions: usize,
    chunk_index: usize,
) -> Result<String, ChunkRepoError> {
    if values.len() != expected_dimensions {
        return Err(ChunkRepoError::DimensionMismatch {
            index: chunk_index,
            expected: expected_dimensions,
            actual: values.len(),
        });
    }

    let mut out = String::with_capacity(values.len().saturating_mul(10).saturating_add(2));
    out.push('[');
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ChunkRepoError::NonFiniteEmbedding { index: chunk_index });
        }
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
    Ok(out)
}

/// Compute cosine similarity between two equal-length vectors in pure Rust.
///
/// Returns `None` if lengths differ, either vector contains non-finite floats,
/// or either vector has zero L2 norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom <= f64::EPSILON {
        return None;
    }

    Some((dot / denom).clamp(-1.0, 1.0))
}

fn validate_search_query(
    query_vector: &[f32],
    min_similarity: f32,
) -> Result<(String, f64), ChunkRepoError> {
    if !min_similarity.is_finite() || !(-1.0..=1.0).contains(&min_similarity) {
        return Err(ChunkRepoError::InvalidQuery(format!(
            "min_similarity must be finite and within [-1.0, 1.0], got {min_similarity}"
        )));
    }

    let literal = format_pgvector(query_vector, EMBEDDING_DIMENSIONS, 0)?;

    // pgvector's cosine distance `<=>` yields NaN for a zero-norm vector; reject upfront.
    let norm_sq: f64 = query_vector
        .iter()
        .map(|&v| {
            let f = f64::from(v);
            f * f
        })
        .sum();
    if norm_sq <= f64::EPSILON {
        return Err(ChunkRepoError::InvalidQuery(
            "query_vector cannot be the zero vector for cosine similarity search".to_string(),
        ));
    }

    let max_distance = (1.0_f64 - f64::from(min_similarity)).clamp(0.0, 2.0);
    Ok((literal, max_distance))
}

/// Normalize and validate a raw keyword query string before sending it to PostgreSQL `tsquery`.
pub fn normalize_keyword_query(query_text: &str) -> Result<String, ChunkRepoError> {
    let trimmed = query_text.trim();
    if trimmed.is_empty() {
        return Err(ChunkRepoError::InvalidQuery(
            "keyword query cannot be empty".to_string(),
        ));
    }
    if trimmed.len() > MAX_KEYWORD_QUERY_BYTES {
        return Err(ChunkRepoError::InvalidQuery(format!(
            "keyword query exceeds maximum length of {MAX_KEYWORD_QUERY_BYTES} bytes"
        )));
    }

    // Collapse runs of whitespace so PostgreSQL receives clean, predictable text.
    let collapsed: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    Ok(collapsed)
}

fn validate_chunk(index: usize, chunk: &NewDocumentChunk) -> Result<(), ChunkRepoError> {
    if chunk.document_id.trim().is_empty() {
        return Err(ChunkRepoError::InvalidChunk {
            index,
            reason: "document_id cannot be empty".to_string(),
        });
    }
    if chunk.content_hash.trim().is_empty() {
        return Err(ChunkRepoError::InvalidChunk {
            index,
            reason: "content_hash cannot be empty".to_string(),
        });
    }
    if chunk.chunk_index < 0 {
        return Err(ChunkRepoError::InvalidChunk {
            index,
            reason: "chunk_index cannot be negative".to_string(),
        });
    }
    if chunk.token_count < 0 {
        return Err(ChunkRepoError::InvalidChunk {
            index,
            reason: "token_count cannot be negative".to_string(),
        });
    }
    if chunk.embedding.len() != EMBEDDING_DIMENSIONS {
        return Err(ChunkRepoError::DimensionMismatch {
            index,
            expected: EMBEDDING_DIMENSIONS,
            actual: chunk.embedding.len(),
        });
    }
    if chunk.embedding.iter().any(|v| !v.is_finite()) {
        return Err(ChunkRepoError::NonFiniteEmbedding { index });
    }
    Ok(())
}

/// Deduplicate chunks sharing the same `(document_id, content_hash)` key within a single batch.
///
/// PostgreSQL's `INSERT ... ON CONFLICT DO UPDATE` fails with SQLSTATE `21000`
/// ("ON CONFLICT DO UPDATE command cannot affect row a second time") if the same statement
/// contains duplicate conflict keys. Keeping the last occurrence per key in Rust prevents
/// this failure deterministically while preserving relative order.
fn deduplicate_chunks(chunks: &[NewDocumentChunk]) -> (Vec<&NewDocumentChunk>, usize) {
    let mut key_to_pos: HashMap<(&str, &str), usize> = HashMap::with_capacity(chunks.len());
    let mut unique: Vec<&NewDocumentChunk> = Vec::with_capacity(chunks.len());
    let mut duplicates = 0_usize;

    for chunk in chunks {
        let key = (chunk.document_id.as_str(), chunk.content_hash.as_str());
        if let Some(&pos) = key_to_pos.get(&key) {
            unique[pos] = chunk;
            duplicates += 1;
        } else {
            key_to_pos.insert(key, unique.len());
            unique.push(chunk);
        }
    }

    (unique, duplicates)
}

async fn upsert_chunk_batches(
    conn: &mut PgConnection,
    tenant_id: Uuid,
    chunks: &[&NewDocumentChunk],
    embedding_identity: Option<&str>,
    mut persisted: Option<&mut Vec<StoredDocumentChunk>>,
) -> Result<usize, ChunkRepoError> {
    let mut sql = String::from(
        r#"
    INSERT INTO document_chunks (
        tenant_id,
        document_id,
        chunk_index,
        content,
        metadata,
        content_hash,
        token_count,
        embedding,
        embedding_identity
    )
    SELECT
        $1,
        u.document_id,
        u.chunk_index,
        u.content,
        u.metadata,
        u.content_hash,
        u.token_count,
        u.embedding::vector(1536),
        $9::text
    FROM UNNEST(
        $2::text[],
        $3::int4[],
        $4::text[],
        $5::jsonb[],
        $6::text[],
        $7::int4[],
        $8::text[]
    ) AS u(
        document_id,
        chunk_index,
        content,
        metadata,
        content_hash,
        token_count,
        embedding
    )
    ON CONFLICT (tenant_id, document_id, content_hash) DO UPDATE
    SET
        chunk_index = EXCLUDED.chunk_index,
        content     = EXCLUDED.content,
        metadata    = EXCLUDED.metadata,
        token_count = EXCLUDED.token_count,
        embedding   = EXCLUDED.embedding,
        embedding_identity = EXCLUDED.embedding_identity,
        updated_at  = now()
    "#,
    );
    if persisted.is_some() {
        sql.push_str(
            " RETURNING id, document_id, chunk_index, content, metadata, content_hash, \
             token_count, created_at, updated_at",
        );
    }

    let mut upserted_rows = 0;
    for batch in chunks.chunks(DEFAULT_UPSERT_BATCH_SIZE) {
        let mut document_ids = Vec::with_capacity(batch.len());
        let mut chunk_indices = Vec::with_capacity(batch.len());
        let mut contents = Vec::with_capacity(batch.len());
        let mut metadatas = Vec::with_capacity(batch.len());
        let mut content_hashes = Vec::with_capacity(batch.len());
        let mut token_counts = Vec::with_capacity(batch.len());
        let mut embeddings = Vec::with_capacity(batch.len());

        for (idx, chunk) in batch.iter().enumerate() {
            document_ids.push(chunk.document_id.as_str());
            chunk_indices.push(chunk.chunk_index);
            contents.push(chunk.content.as_str());
            metadatas.push(chunk.metadata.clone());
            content_hashes.push(chunk.content_hash.as_str());
            token_counts.push(chunk.token_count);
            embeddings.push(format_pgvector(
                &chunk.embedding,
                EMBEDDING_DIMENSIONS,
                idx,
            )?);
        }

        let query = sqlx::query(&sql)
            .bind(tenant_id)
            .bind(&document_ids)
            .bind(&chunk_indices)
            .bind(&contents)
            .bind(&metadatas)
            .bind(&content_hashes)
            .bind(&token_counts)
            .bind(&embeddings)
            .bind(embedding_identity);

        if let Some(persisted) = &mut persisted {
            let rows = query
                .try_map(|row| StoredDocumentChunk::from_row(&row))
                .fetch_all(&mut *conn)
                .await?;
            upserted_rows += rows.len();
            persisted.extend(rows);
        } else {
            let result = query.execute(&mut *conn).await?;
            upserted_rows += usize::try_from(result.rows_affected()).unwrap_or(batch.len());
        }
    }
    Ok(upserted_rows)
}

fn require_non_empty<'a>(field: &str, value: &'a str) -> Result<&'a str, ChunkRepoError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(ChunkRepoError::InvalidQuery(format!(
            "{field} must not be empty"
        )));
    }
    Ok(trimmed)
}

async fn lock_document(
    conn: &mut PgConnection,
    tenant_id: Uuid,
    document_id: &str,
) -> Result<(), ChunkRepoError> {
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
        .bind(format!("{tenant_id}:{document_id}"))
        .execute(conn)
        .await?;
    Ok(())
}

async fn delete_stale_chunks<'e>(
    executor: impl Executor<'e, Database = Postgres>,
    tenant_id: Uuid,
    document_id: &str,
    valid_hashes: &[String],
) -> Result<u64, ChunkRepoError> {
    // With an empty array, ANY is false for every hash, deleting the whole document.
    let result = sqlx::query(
        "DELETE FROM document_chunks WHERE tenant_id = $1 AND document_id = $2 AND NOT (content_hash = ANY($3::text[]))",
    )
    .bind(tenant_id)
    .bind(document_id)
    .bind(valid_hashes)
    .execute(executor)
    .await?;
    Ok(result.rows_affected())
}

/// Repository for bulk-ingesting and querying vectorized `document_chunks` in PostgreSQL.
pub struct ChunkRepository;

impl ChunkRepository {
    /// Bulk upsert document chunks using PostgreSQL `UNNEST(...)` with
    /// `ON CONFLICT (tenant_id, document_id, content_hash) DO UPDATE`.
    ///
    /// - Validates every chunk and embedding dimension (`1536`) before opening a transaction.
    /// - Deduplicates `(document_id, content_hash)` inside the batch to prevent SQLSTATE `21000`.
    /// - Executes sub-batches of up to [`DEFAULT_UPSERT_BATCH_SIZE`] inside a single atomic transaction.
    pub async fn batch_insert_chunks(
        pool: &PgPool,
        tenant_id: Uuid,
        chunks: &[NewDocumentChunk],
    ) -> Result<BatchUpsertSummary, ChunkRepoError> {
        Self::batch_insert_chunks_with_identity(pool, tenant_id, chunks, None).await
    }

    /// Bulk upsert document chunks while tagging each stored vector with `embedding_identity`.
    pub async fn batch_insert_chunks_with_identity(
        pool: &PgPool,
        tenant_id: Uuid,
        chunks: &[NewDocumentChunk],
        embedding_identity: Option<&str>,
    ) -> Result<BatchUpsertSummary, ChunkRepoError> {
        if chunks.is_empty() {
            return Ok(BatchUpsertSummary {
                input_count: 0,
                deduplicated_count: 0,
                upserted_rows: 0,
                chunks: Vec::new(),
            });
        }

        for (idx, chunk) in chunks.iter().enumerate() {
            validate_chunk(idx, chunk)?;
        }

        let (unique_chunks, deduplicated_count) = deduplicate_chunks(chunks);
        let doc_ids: BTreeSet<&str> = unique_chunks
            .iter()
            .map(|c| c.document_id.as_str())
            .collect();

        let mut tx = pool.begin().await?;
        for doc_id in doc_ids {
            lock_document(&mut tx, tenant_id, doc_id).await?;
        }
        let mut persisted: Vec<StoredDocumentChunk> = Vec::with_capacity(unique_chunks.len());

        let upserted_rows = upsert_chunk_batches(
            &mut tx,
            tenant_id,
            &unique_chunks,
            embedding_identity,
            Some(&mut persisted),
        )
        .await?;

        tx.commit().await?;

        Ok(BatchUpsertSummary {
            input_count: chunks.len(),
            deduplicated_count,
            upserted_rows,
            chunks: persisted,
        })
    }

    /// Perform Top-K cosine similarity search using pgvector's `<=>` operator and HNSW index.
    ///
    /// Returns chunks ordered from highest similarity (`1.0 - distance`) to lowest,
    /// filtering out candidates below `min_similarity`.
    pub async fn search_similar_chunks(
        pool: &PgPool,
        tenant_id: Uuid,
        query_vector: &[f32],
        limit: usize,
        min_similarity: f32,
    ) -> Result<Vec<SimilarChunk>, ChunkRepoError> {
        Self::search_similar_chunks_filtered(
            pool,
            tenant_id,
            query_vector,
            limit,
            min_similarity,
            None,
            None,
        )
        .await
    }

    /// Perform Top-K cosine similarity search with optional `document_id` and `embedding_identity` filters.
    pub async fn search_similar_chunks_filtered(
        pool: &PgPool,
        tenant_id: Uuid,
        query_vector: &[f32],
        limit: usize,
        min_similarity: f32,
        document_id: Option<&str>,
        embedding_identity: Option<&str>,
    ) -> Result<Vec<SimilarChunk>, ChunkRepoError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let (query_literal, max_distance) = validate_search_query(query_vector, min_similarity)?;
        let clamped_limit =
            i64::try_from(limit.min(MAX_SEARCH_LIMIT)).unwrap_or(MAX_SEARCH_LIMIT as i64);
        let doc_filter = document_id.map(str::trim).filter(|s| !s.is_empty());
        let identity_filter = embedding_identity.map(str::trim).filter(|s| !s.is_empty());

        // Ordering by `embedding <=> $2::vector(1536) ASC LIMIT $3` inside the CTE allows
        // PostgreSQL to utilize `idx_document_chunks_embedding_hnsw` (vector_cosine_ops),
        // then applies the similarity threshold cleanly on the candidate set.
        let rows: Vec<SimilarChunk> = sqlx::query_as(
            r#"
            WITH nearest AS (
                SELECT
                    id,
                    document_id,
                    chunk_index,
                    content,
                    metadata,
                    content_hash,
                    token_count,
                    created_at,
                    updated_at,
                    (embedding <=> $2::vector(1536))::float8 AS cosine_distance
                FROM document_chunks
                WHERE tenant_id = $1
                  AND ($5::text IS NULL OR document_id = $5)
                  AND ($6::text IS NULL OR embedding_identity = $6)
                ORDER BY embedding <=> $2::vector(1536) ASC
                LIMIT $3
            )
            SELECT
                id,
                document_id,
                chunk_index,
                content,
                metadata,
                content_hash,
                token_count,
                created_at,
                updated_at,
                cosine_distance,
                (1.0::float8 - cosine_distance) AS similarity
            FROM nearest
            WHERE cosine_distance <= $4::float8
            ORDER BY cosine_distance ASC, id ASC
            "#,
        )
        .bind(tenant_id)
        .bind(&query_literal)
        .bind(clamped_limit)
        .bind(max_distance)
        .bind(doc_filter)
        .bind(identity_filter)
        .fetch_all(pool)
        .await?;

        Ok(rows)
    }

    /// Perform Top-K full-text keyword search backed by PostgreSQL `tsv_content` (`tsvector`)
    /// and its GIN inverted index.
    ///
    /// Uses `to_tsvector('simple', content)` so exact error codes, identifiers, and technical
    /// terms are matched without aggressive stemming, combining relaxed OR-recall with a
    /// strict `websearch_to_tsquery` boost via length-normalized `ts_rank_cd(..., 32)`.
    pub async fn search_keyword_chunks(
        pool: &PgPool,
        tenant_id: Uuid,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<KeywordChunk>, ChunkRepoError> {
        Self::search_keyword_chunks_filtered(pool, tenant_id, query_text, limit, None).await
    }

    /// Perform Top-K full-text keyword search with an optional `document_id` scope filter.
    pub async fn search_keyword_chunks_filtered(
        pool: &PgPool,
        tenant_id: Uuid,
        query_text: &str,
        limit: usize,
        document_id: Option<&str>,
    ) -> Result<Vec<KeywordChunk>, ChunkRepoError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let normalized = normalize_keyword_query(query_text)?;
        let clamped_limit =
            i64::try_from(limit.min(MAX_SEARCH_LIMIT)).unwrap_or(MAX_SEARCH_LIMIT as i64);
        let doc_filter = document_id.map(str::trim).filter(|s| !s.is_empty());

        let rows: Vec<KeywordChunk> = sqlx::query_as(
            r#"
            WITH q AS (
                SELECT
                    websearch_to_tsquery('simple', $2) AS strict_q,
                    CASE
                        WHEN numnode(plainto_tsquery('simple', $2)) > 0
                        THEN replace(plainto_tsquery('simple', $2)::text, ' & ', ' | ')::tsquery
                        ELSE plainto_tsquery('simple', $2)
                    END AS relaxed_q
            )
            SELECT
                c.id,
                c.document_id,
                c.chunk_index,
                c.content,
                c.metadata,
                c.content_hash,
                c.token_count,
                c.created_at,
                c.updated_at,
                (
                    ts_rank_cd(c.tsv_content, q.relaxed_q, 32)::float8
                    + CASE
                        WHEN c.tsv_content @@ q.strict_q
                        THEN ts_rank_cd(c.tsv_content, q.strict_q, 32)::float8
                        ELSE 0.0::float8
                    END
                ) AS keyword_score
            FROM document_chunks c
            CROSS JOIN q
            WHERE c.tenant_id = $1
              AND c.tsv_content @@ q.relaxed_q
              AND ($4::text IS NULL OR c.document_id = $4)
            ORDER BY keyword_score DESC, c.id ASC
            LIMIT $3
            "#,
        )
        .bind(tenant_id)
        .bind(&normalized)
        .bind(clamped_limit)
        .bind(doc_filter)
        .fetch_all(pool)
        .await?;

        Ok(rows)
    }

    /// List all stored chunks belonging to a single document, ordered by `chunk_index`.
    pub async fn list_chunks_by_document(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
    ) -> Result<Vec<StoredDocumentChunk>, ChunkRepoError> {
        let rows: Vec<StoredDocumentChunk> = sqlx::query_as(
            r#"
            SELECT
                id,
                document_id,
                chunk_index,
                content,
                metadata,
                content_hash,
                token_count,
                created_at,
                updated_at
            FROM document_chunks
            WHERE tenant_id = $1 AND document_id = $2
            ORDER BY chunk_index ASC, created_at ASC
            "#,
        )
        .bind(tenant_id)
        .bind(document_id)
        .fetch_all(pool)
        .await?;

        Ok(rows)
    }

    /// Delete all stored chunks belonging to a single document and return the affected row count.
    pub async fn delete_chunks_by_document(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
    ) -> Result<u64, ChunkRepoError> {
        Self::delete_document_chunks(pool, tenant_id, document_id)
            .await
            .map(|(deleted, _)| deleted)
    }

    pub async fn delete_document_chunks(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
    ) -> Result<(u64, Option<i64>), ChunkRepoError> {
        let doc_id = require_non_empty("document_id", document_id)?;
        let mut tx = pool.begin().await?;
        lock_document(&mut tx, tenant_id, doc_id).await?;
        let deleted = delete_stale_chunks(&mut *tx, tenant_id, doc_id, &[]).await?;
        let epoch = if deleted > 0 {
            Some(advance_kb_epoch(&mut tx, tenant_id).await?)
        } else {
            None
        };
        tx.commit().await?;
        Ok((deleted, epoch))
    }

    /// Fetch only the stored Blake3 `content_hash` values for a document (avoids transferring
    /// large `content` and `vector(1536)` columns during incremental diff checks).
    /// When an embedding identity is supplied, legacy and other models' vectors are excluded.
    pub async fn list_chunk_hashes_by_document(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
        embedding_identity: Option<&str>,
    ) -> Result<Vec<String>, ChunkRepoError> {
        let doc_id = require_non_empty("document_id", document_id)?;

        let hashes: Vec<String> = sqlx::query_scalar(
            r#"
            SELECT content_hash
            FROM document_chunks
            WHERE tenant_id = $1 AND document_id = $2
              AND ($3::text IS NULL OR embedding_identity = $3)
            ORDER BY chunk_index ASC, created_at ASC
            "#,
        )
        .bind(tenant_id)
        .bind(doc_id)
        .bind(embedding_identity)
        .fetch_all(pool)
        .await?;

        Ok(hashes)
    }

    /// Garbage-collect stale chunks belonging to `document_id` whose Blake3 `content_hash`
    /// is no longer present in `valid_hashes`.
    ///
    /// - When `valid_hashes` is empty (after trimming), deletes all chunks for `document_id`.
    /// - Affects only chunks for the supplied tenant and document.
    /// - Returns the number of deleted stale rows.
    pub async fn clean_stale_chunks<S: AsRef<str>>(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
        valid_hashes: &[S],
    ) -> Result<u64, ChunkRepoError> {
        let doc_id = require_non_empty("document_id", document_id)?;

        let normalized = normalize_valid_hashes(valid_hashes);
        let mut tx = pool.begin().await?;
        lock_document(&mut tx, tenant_id, doc_id).await?;
        let deleted = delete_stale_chunks(&mut *tx, tenant_id, doc_id, &normalized).await?;
        tx.commit().await?;
        Ok(deleted)
    }

    /// Atomically synchronize a document's chunks inside a single PostgreSQL transaction:
    /// 1. Upsert newly embedded or modified chunks (`upsert_chunks`)
    /// 2. Refresh `chunk_index` / `metadata` for unchanged chunks without touching embeddings
    /// 3. Garbage-collect all obsolete chunks whose `content_hash` is not in `valid_hashes`
    /// 4. Return the clean post-sync chunk list ordered by `chunk_index`
    pub async fn sync_document_chunks<S: AsRef<str>>(
        pool: &PgPool,
        tenant_id: Uuid,
        document_id: &str,
        embedding_identity: &str,
        upsert_chunks: &[NewDocumentChunk],
        unchanged_updates: &[UnchangedChunkMetadata],
        valid_hashes: &[S],
    ) -> Result<IncrementalSyncSummary, ChunkRepoError> {
        let doc_id = require_non_empty("document_id", document_id)?;
        let embedding_identity = require_non_empty("embedding_identity", embedding_identity)?;

        for (idx, chunk) in upsert_chunks.iter().enumerate() {
            validate_chunk(idx, chunk)?;
            if chunk.document_id != doc_id {
                return Err(ChunkRepoError::InvalidChunk {
                    index: idx,
                    reason: format!(
                        "chunk document_id '{}' does not match sync target '{doc_id}'",
                        chunk.document_id
                    ),
                });
            }
        }

        for (idx, item) in unchanged_updates.iter().enumerate() {
            if item.content_hash.trim().is_empty() {
                return Err(ChunkRepoError::InvalidChunk {
                    index: idx,
                    reason: "unchanged chunk content_hash must not be empty".to_string(),
                });
            }
            if item.chunk_index < 0 {
                return Err(ChunkRepoError::InvalidChunk {
                    index: idx,
                    reason: "unchanged chunk_index must be non-negative".to_string(),
                });
            }
        }

        let (unique_upserts, deduplicated_count) = deduplicate_chunks(upsert_chunks);
        let normalized_valid = normalize_valid_hashes(valid_hashes);

        let mut tx = pool.begin().await?;
        // Serialize writes for this document, including when the document has no rows yet.
        lock_document(&mut tx, tenant_id, doc_id).await?;
        let upserted_rows = upsert_chunk_batches(
            &mut tx,
            tenant_id,
            &unique_upserts,
            Some(embedding_identity),
            None,
        )
        .await?;

        // Refresh shifted chunk_index / metadata for unchanged chunks (keeping stored embeddings intact).
        let mut metadata_refreshed_rows = 0_u64;
        let mut seen_hashes = HashSet::with_capacity(unchanged_updates.len());
        let dedup_updates: Vec<_> = unchanged_updates
            .iter()
            .filter(|item| seen_hashes.insert(item.content_hash.as_str()))
            .collect();
        for batch in dedup_updates.chunks(DEFAULT_UPSERT_BATCH_SIZE) {
            let hashes: Vec<&str> = batch.iter().map(|u| u.content_hash.as_str()).collect();
            let indices: Vec<i32> = batch.iter().map(|u| u.chunk_index).collect();
            let metadatas: Vec<serde_json::Value> =
                batch.iter().map(|u| u.metadata.clone()).collect();

            let res = sqlx::query(
                r#"
                UPDATE document_chunks AS c
                SET
                    chunk_index = u.chunk_index,
                    metadata    = u.metadata,
                    updated_at  = now()
                FROM UNNEST($3::text[], $4::int4[], $5::jsonb[])
                    AS u(content_hash, chunk_index, metadata)
                WHERE c.tenant_id = $1 AND c.document_id = $2
                  AND c.content_hash = u.content_hash
                  AND (
                      c.chunk_index IS DISTINCT FROM u.chunk_index
                      OR c.metadata IS DISTINCT FROM u.metadata
                  )
                "#,
            )
            .bind(tenant_id)
            .bind(doc_id)
            .bind(&hashes)
            .bind(&indices)
            .bind(&metadatas)
            .execute(&mut *tx)
            .await?;

            metadata_refreshed_rows += res.rows_affected();
        }

        let stale_deleted_rows =
            delete_stale_chunks(&mut *tx, tenant_id, doc_id, &normalized_valid).await?;

        let chunks: Vec<StoredDocumentChunk> = sqlx::query_as(
            r#"
            SELECT
                id,
                document_id,
                chunk_index,
                content,
                metadata,
                content_hash,
                token_count,
                created_at,
                updated_at
            FROM document_chunks
            WHERE tenant_id = $1 AND document_id = $2 AND embedding_identity = $3
            ORDER BY chunk_index ASC, created_at ASC
            "#,
        )
        .bind(tenant_id)
        .bind(doc_id)
        .bind(embedding_identity)
        .fetch_all(&mut *tx)
        .await?;

        // A concurrent ingest can invalidate a reuse decision while this request is embedding.
        if chunks.len() != normalized_valid.len() {
            tx.rollback().await?;
            return Err(ChunkRepoError::StaleSyncPlan);
        }

        let kb_epoch = advance_kb_epoch(&mut tx, tenant_id).await?;
        tx.commit().await?;

        Ok(IncrementalSyncSummary {
            document_id: doc_id.to_string(),
            kb_epoch,
            deduplicated_count,
            upserted_rows,
            metadata_refreshed_rows,
            stale_deleted_rows,
            chunks,
        })
    }
}

async fn advance_kb_epoch(
    conn: &mut sqlx::PgConnection,
    tenant_id: Uuid,
) -> Result<i64, ChunkRepoError> {
    let (epoch,) = sqlx::query_as::<_, (i64,)>(
        "UPDATE tenants SET kb_epoch = kb_epoch + 1 WHERE id = $1 RETURNING kb_epoch",
    )
    .bind(tenant_id)
    .fetch_one(conn)
    .await?;
    Ok(epoch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::create_test_tenant;
    use serde_json::json;

    fn sample_embedding(x: f32, y: f32) -> Vec<f32> {
        let mut vec = vec![0.0_f32; EMBEDDING_DIMENSIONS];
        vec[0] = x;
        vec[1] = y;
        vec
    }

    fn sample_chunk(doc: &str, idx: i32, hash: &str, content: &str) -> NewDocumentChunk {
        NewDocumentChunk {
            document_id: doc.to_string(),
            chunk_index: idx,
            content: content.to_string(),
            metadata: json!({ "source": doc, "chunk_index": idx }),
            content_hash: hash.to_string(),
            token_count: 42,
            embedding: sample_embedding(0.5, 0.5),
        }
    }

    #[test]
    fn format_pgvector_validates_dimension_and_finiteness() {
        let formatted = format_pgvector(&[0.25, -0.5, 1.0], 3, 0).unwrap();
        assert_eq!(formatted, "[0.25,-0.5,1]");

        let dim_err = format_pgvector(&[0.1, 0.2], 3, 2).unwrap_err();
        assert!(matches!(
            dim_err,
            ChunkRepoError::DimensionMismatch {
                index: 2,
                expected: 3,
                actual: 2
            }
        ));

        let nan_err = format_pgvector(&[0.1, f32::NAN, 0.3], 3, 1).unwrap_err();
        assert!(matches!(
            nan_err,
            ChunkRepoError::NonFiniteEmbedding { index: 1 }
        ));

        let inf_err = format_pgvector(&[f32::INFINITY, 0.2, 0.3], 3, 0).unwrap_err();
        assert!(matches!(
            inf_err,
            ChunkRepoError::NonFiniteEmbedding { index: 0 }
        ));
    }

    #[test]
    fn cosine_similarity_and_search_query_validation() {
        let a = sample_embedding(1.0, 0.0);
        let b = sample_embedding(0.8, 0.6);
        let c = sample_embedding(0.0, 1.0);
        let d = sample_embedding(-1.0, 0.0);

        assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&a, &b).unwrap() - 0.8).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).unwrap().abs() < 1e-6);
        assert!((cosine_similarity(&a, &d).unwrap() + 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[0.0; 4], &[1.0, 0.0, 0.0, 0.0]).is_none());

        let (_, max_dist) = validate_search_query(&a, 0.75).unwrap();
        assert!((max_dist - 0.25).abs() < 1e-6);

        // Zero vector must be rejected before pgvector produces NaN cosine distance.
        let zero = vec![0.0_f32; EMBEDDING_DIMENSIONS];
        assert!(matches!(
            validate_search_query(&zero, 0.5),
            Err(ChunkRepoError::InvalidQuery(_))
        ));

        // Out-of-range or NaN similarity threshold must be rejected.
        assert!(matches!(
            validate_search_query(&a, 1.5),
            Err(ChunkRepoError::InvalidQuery(_))
        ));
        assert!(matches!(
            validate_search_query(&a, f32::NAN),
            Err(ChunkRepoError::InvalidQuery(_))
        ));
    }

    #[test]
    fn normalize_keyword_query_trims_collapses_and_enforces_bounds() {
        assert_eq!(
            normalize_keyword_query("   E0599   SQLSTATE   21000 \n ").unwrap(),
            "E0599 SQLSTATE 21000"
        );
        assert!(matches!(
            normalize_keyword_query("   \t\n  "),
            Err(ChunkRepoError::InvalidQuery(_))
        ));
        let oversized = "a".repeat(MAX_KEYWORD_QUERY_BYTES + 1);
        assert!(matches!(
            normalize_keyword_query(&oversized),
            Err(ChunkRepoError::InvalidQuery(_))
        ));
    }

    #[test]
    fn deduplicate_chunks_keeps_latest_entry_per_doc_hash() {
        let chunks = vec![
            sample_chunk("doc-a", 0, "hash-1", "old version"),
            sample_chunk("doc-a", 1, "hash-2", "second chunk"),
            sample_chunk("doc-a", 0, "hash-1", "updated version"),
            sample_chunk("doc-b", 0, "hash-1", "different doc same hash"),
        ];

        let (unique, dup_count) = deduplicate_chunks(&chunks);
        assert_eq!(dup_count, 1);
        assert_eq!(unique.len(), 3);
        assert_eq!(unique[0].content, "updated version");
        assert_eq!(unique[1].content, "second chunk");
        assert_eq!(unique[2].document_id, "doc-b");
    }

    #[test]
    fn validate_chunk_rejects_empty_ids_and_negative_fields() {
        let mut bad_doc = sample_chunk("   ", 0, "h1", "text");
        assert!(matches!(
            validate_chunk(0, &bad_doc),
            Err(ChunkRepoError::InvalidChunk { index: 0, .. })
        ));

        bad_doc.document_id = "doc-1".to_string();
        bad_doc.content_hash = "".to_string();
        assert!(matches!(
            validate_chunk(1, &bad_doc),
            Err(ChunkRepoError::InvalidChunk { index: 1, .. })
        ));

        bad_doc.content_hash = "h1".to_string();
        bad_doc.chunk_index = -1;
        assert!(matches!(
            validate_chunk(2, &bad_doc),
            Err(ChunkRepoError::InvalidChunk { index: 2, .. })
        ));

        bad_doc.chunk_index = 0;
        bad_doc.token_count = -5;
        assert!(matches!(
            validate_chunk(3, &bad_doc),
            Err(ChunkRepoError::InvalidChunk { index: 3, .. })
        ));
    }

    #[tokio::test]
    async fn batch_insert_and_search_short_circuit_invalid_inputs_before_db() {
        let lazy_pool = crate::connect_lazy("postgres://user:pass@127.0.0.1:5432/nonexistent")
            .expect("lazy pool creation should not connect");

        let empty = ChunkRepository::batch_insert_chunks(&lazy_pool, crate::DEFAULT_TENANT_ID, &[])
            .await
            .unwrap();
        assert_eq!(empty.input_count, 0);
        assert_eq!(empty.upserted_rows, 0);
        assert!(empty.chunks.is_empty());

        let mut bad_dim = sample_chunk("doc-1", 0, "h1", "hello");
        bad_dim.embedding = vec![0.1; 768];
        let err =
            ChunkRepository::batch_insert_chunks(&lazy_pool, crate::DEFAULT_TENANT_ID, &[bad_dim])
                .await
                .expect_err("wrong dimension must fail before touching PostgreSQL");
        assert!(matches!(
            err,
            ChunkRepoError::DimensionMismatch {
                index: 0,
                expected: EMBEDDING_DIMENSIONS,
                actual: 768
            }
        ));

        // limit = 0 short-circuits cleanly for both vector and keyword search.
        let zero_limit = ChunkRepository::search_similar_chunks(
            &lazy_pool,
            crate::DEFAULT_TENANT_ID,
            &sample_embedding(1.0, 0.0),
            0,
            0.5,
        )
        .await
        .unwrap();
        assert!(zero_limit.is_empty());

        let zero_kw = ChunkRepository::search_keyword_chunks(
            &lazy_pool,
            crate::DEFAULT_TENANT_ID,
            "E0599",
            0,
        )
        .await
        .unwrap();
        assert!(zero_kw.is_empty());

        // Blank keyword query fails before touching PostgreSQL.
        let kw_err =
            ChunkRepository::search_keyword_chunks(&lazy_pool, crate::DEFAULT_TENANT_ID, "   ", 5)
                .await
                .expect_err("empty keyword query must fail before DB");
        assert!(matches!(kw_err, ChunkRepoError::InvalidQuery(_)));

        // Zero-norm query vector fails before touching PostgreSQL.
        let zero_vec = vec![0.0_f32; EMBEDDING_DIMENSIONS];
        let search_err = ChunkRepository::search_similar_chunks(
            &lazy_pool,
            crate::DEFAULT_TENANT_ID,
            &zero_vec,
            5,
            0.5,
        )
        .await
        .expect_err("zero query vector must fail before DB");
        assert!(matches!(search_err, ChunkRepoError::InvalidQuery(_)));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn chunks_are_isolated_by_tenant(pool: PgPool) {
        let tenant_a = crate::DEFAULT_TENANT_ID;
        let tenant_b = create_test_tenant(&pool).await;
        let doc = "docs/shared.md";
        let identity = "shared-model";
        let mut a = [
            sample_chunk(doc, 0, "shared", "sharedterm tenant A"),
            sample_chunk(doc, 1, "a-only", "obsolete tenant A"),
        ];
        let mut b = [
            sample_chunk(doc, 0, "shared", "sharedterm tenant B"),
            sample_chunk(doc, 1, "b-only", "extra tenant B"),
        ];
        a[0].embedding = sample_embedding(1.0, 0.0);
        b[0].embedding = sample_embedding(0.8, 0.6);
        b[1].embedding = sample_embedding(0.0, 1.0);

        let a_rows =
            ChunkRepository::batch_insert_chunks_with_identity(&pool, tenant_a, &a, Some(identity))
                .await
                .unwrap()
                .chunks;
        let b_rows =
            ChunkRepository::batch_insert_chunks_with_identity(&pool, tenant_b, &b, Some(identity))
                .await
                .unwrap()
                .chunks;
        let a_shared = a_rows
            .iter()
            .find(|row| row.content_hash == "shared")
            .unwrap();
        let b_shared = b_rows
            .iter()
            .find(|row| row.content_hash == "shared")
            .unwrap();
        assert_ne!(a_shared.id, b_shared.id);

        let vector_hits = ChunkRepository::search_similar_chunks_filtered(
            &pool,
            tenant_b,
            &sample_embedding(1.0, 0.0),
            1,
            0.5,
            Some(doc),
            Some(identity),
        )
        .await
        .unwrap();
        assert_eq!(vector_hits.len(), 1);
        assert_eq!(vector_hits[0].id, b_shared.id);

        let keyword_hits = ChunkRepository::search_keyword_chunks_filtered(
            &pool,
            tenant_b,
            "sharedterm",
            10,
            Some(doc),
        )
        .await
        .unwrap();
        assert_eq!(keyword_hits.len(), 1);
        assert_eq!(keyword_hits[0].id, b_shared.id);

        let hashes =
            ChunkRepository::list_chunk_hashes_by_document(&pool, tenant_b, doc, Some(identity))
                .await
                .unwrap();
        assert_eq!(hashes, ["shared", "b-only"]);

        let synced = ChunkRepository::sync_document_chunks(
            &pool,
            tenant_a,
            doc,
            identity,
            &[sample_chunk(doc, 0, "new", "replacement tenant A")],
            &[UnchangedChunkMetadata {
                content_hash: "shared".into(),
                chunk_index: 2,
                metadata: json!({"synced": true}),
            }],
            &["new", "shared"],
        )
        .await
        .unwrap();
        assert_eq!(synced.upserted_rows, 1);
        assert_eq!(synced.metadata_refreshed_rows, 1);
        assert_eq!(synced.stale_deleted_rows, 1);
        assert_eq!(synced.chunks.len(), 2);
        assert_eq!(synced.chunks[1].id, a_shared.id);
        assert_eq!(synced.chunks[1].chunk_index, 2);
        assert_eq!(synced.chunks[1].metadata, json!({"synced": true}));

        assert_eq!(
            ChunkRepository::delete_chunks_by_document(&pool, tenant_a, doc)
                .await
                .unwrap(),
            2
        );
        assert!(
            ChunkRepository::list_chunks_by_document(&pool, tenant_a, doc)
                .await
                .unwrap()
                .is_empty()
        );
        let remaining = ChunkRepository::list_chunks_by_document(&pool, tenant_b, doc)
            .await
            .unwrap();
        assert_eq!(remaining.len(), 2);
        for actual in remaining {
            let original = b_rows
                .iter()
                .find(|row| row.content_hash == actual.content_hash)
                .unwrap();
            assert_eq!(actual.id, original.id);
            assert_eq!(actual.chunk_index, original.chunk_index);
            assert_eq!(actual.content, original.content);
            assert_eq!(actual.metadata, original.metadata);
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn batch_insert_chunks_upserts_deduplicates_and_updates_on_conflict(pool: PgPool) {
        let initial_batch = vec![
            sample_chunk("docs/rag.md", 0, "blake3-aaa", "initial chunk 0"),
            sample_chunk("docs/rag.md", 1, "blake3-bbb", "initial chunk 1"),
            // Intra-batch duplicate for (docs/rag.md, blake3-aaa): must collapse cleanly without SQLSTATE 21000.
            sample_chunk("docs/rag.md", 0, "blake3-aaa", "deduped chunk 0"),
        ];

        let first =
            ChunkRepository::batch_insert_chunks(&pool, crate::DEFAULT_TENANT_ID, &initial_batch)
                .await
                .unwrap();
        assert_eq!(first.input_count, 3);
        assert_eq!(first.deduplicated_count, 1);
        assert_eq!(first.upserted_rows, 2);

        let listed = ChunkRepository::list_chunks_by_document(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/rag.md",
        )
        .await
        .unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].content, "deduped chunk 0");
        assert_eq!(listed[1].content, "initial chunk 1");
        let original_id = listed[0].id;

        // Re-upsert same (document_id, content_hash) with updated metadata & chunk_index.
        let mut updated = sample_chunk("docs/rag.md", 2, "blake3-aaa", "refreshed chunk 0");
        updated.metadata = json!({ "source": "docs/rag.md", "updated": true });
        updated.token_count = 99;
        updated.embedding = sample_embedding(0.9, 0.1);

        let second =
            ChunkRepository::batch_insert_chunks(&pool, crate::DEFAULT_TENANT_ID, &[updated])
                .await
                .unwrap();
        assert_eq!(second.upserted_rows, 1);
        assert_eq!(second.chunks[0].id, original_id);
        assert_eq!(second.chunks[0].chunk_index, 2);
        assert_eq!(second.chunks[0].content, "refreshed chunk 0");
        assert_eq!(second.chunks[0].token_count, 99);
        assert_eq!(second.chunks[0].metadata["updated"], true);

        let deleted = ChunkRepository::delete_chunks_by_document(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/rag.md",
        )
        .await
        .unwrap();
        assert_eq!(deleted, 2);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn search_similar_chunks_ranks_by_cosine_similarity_and_applies_threshold(pool: PgPool) {
        let mut exact = sample_chunk("doc-a", 0, "h-exact", "exact match");
        exact.embedding = sample_embedding(1.0, 0.0);

        let mut close = sample_chunk("doc-b", 0, "h-close", "close match");
        close.embedding = sample_embedding(0.8, 0.6);

        let mut orthogonal = sample_chunk("doc-a", 1, "h-ortho", "orthogonal match");
        orthogonal.embedding = sample_embedding(0.0, 1.0);

        let mut opposite = sample_chunk("doc-b", 1, "h-opposite", "opposite match");
        opposite.embedding = sample_embedding(-1.0, 0.0);

        ChunkRepository::batch_insert_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &[exact, close, orthogonal, opposite],
        )
        .await
        .unwrap();

        let query = sample_embedding(1.0, 0.0);

        // Threshold 0.5 should return exact (~1.0) then close (~0.8) only.
        let hits = ChunkRepository::search_similar_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &query,
            10,
            0.5,
        )
        .await
        .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].content, "exact match");
        assert!((hits[0].similarity - 1.0).abs() < 1e-5);
        assert!(hits[0].cosine_distance.abs() < 1e-5);
        assert_eq!(hits[1].content, "close match");
        assert!((hits[1].similarity - 0.8).abs() < 1e-5);

        // Top-1 limit returns only exact match.
        let top1 =
            ChunkRepository::search_similar_chunks(&pool, crate::DEFAULT_TENANT_ID, &query, 1, 0.0)
                .await
                .unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].content, "exact match");

        // Document scope filter returns only doc-b's matching chunk.
        let scoped = ChunkRepository::search_similar_chunks_filtered(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &query,
            10,
            0.5,
            Some("doc-b"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].document_id, "doc-b");
        assert_eq!(scoped[0].content, "close match");

        // Embedding identity filter isolates vectors by originating provider configuration.
        let mut model_a = sample_chunk("doc-model", 0, "h-model-a", "model a vector");
        model_a.embedding = sample_embedding(1.0, 0.0);
        ChunkRepository::batch_insert_chunks_with_identity(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &[model_a],
            Some("model-a"),
        )
        .await
        .unwrap();

        let mut model_b = sample_chunk("doc-model", 1, "h-model-b", "model b vector");
        model_b.embedding = sample_embedding(1.0, 0.0);
        ChunkRepository::batch_insert_chunks_with_identity(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &[model_b],
            Some("model-b"),
        )
        .await
        .unwrap();

        let filtered_a = ChunkRepository::search_similar_chunks_filtered(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &query,
            10,
            0.5,
            None,
            Some("model-a"),
        )
        .await
        .unwrap();
        assert_eq!(filtered_a.len(), 1);
        assert_eq!(filtered_a[0].content, "model a vector");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn search_keyword_chunks_hits_exact_codes_symbols_and_document_scope(pool: PgPool) {
        let chunks = vec![
            sample_chunk(
                "docs/errors.md",
                0,
                "h-err-21000",
                "PostgreSQL SQLSTATE 21000 occurs when ON CONFLICT DO UPDATE hits duplicate keys in one batch.",
            ),
            sample_chunk(
                "crates/core/src/rrf.rs",
                0,
                "h-rrf-fn",
                "pub fn reciprocal_rank_fusion(rank: usize, k: f32) -> f32 fuses vector and BM25 keyword rankings.",
            ),
            sample_chunk(
                "docs/errors.md",
                1,
                "h-partial",
                "PostgreSQL connection pool tuning guide for high-concurrency Axum servers.",
            ),
        ];

        ChunkRepository::batch_insert_chunks(&pool, crate::DEFAULT_TENANT_ID, &chunks)
            .await
            .unwrap();

        // Exact error code query ranks the exact-match chunk first.
        let code_hits = ChunkRepository::search_keyword_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "SQLSTATE 21000",
            5,
        )
        .await
        .unwrap();
        assert_eq!(code_hits.len(), 1);
        assert_eq!(code_hits[0].content_hash, "h-err-21000");
        assert!(code_hits[0].keyword_score > 0.0);

        // Multi-term query boosts full match above partial match.
        let multi_hits = ChunkRepository::search_keyword_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "PostgreSQL 21000",
            5,
        )
        .await
        .unwrap();
        assert_eq!(multi_hits.len(), 2);
        assert_eq!(multi_hits[0].content_hash, "h-err-21000");
        assert!(multi_hits[0].keyword_score > multi_hits[1].keyword_score);

        // Scoped document filter isolates Rust file symbol match.
        let scoped = ChunkRepository::search_keyword_chunks_filtered(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "reciprocal_rank_fusion",
            5,
            Some("crates/core/src/rrf.rs"),
        )
        .await
        .unwrap();
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].document_id, "crates/core/src/rrf.rs");
    }

    #[test]
    fn plan_incremental_sync_classifies_unchanged_new_and_stale_hashes() {
        // Initial ingestion: everything requires embedding, nothing stale.
        let initial = plan_incremental_sync(&[] as &[&str], &["h1", "h2", "h2", "h3"]);
        assert!(initial.unchanged_hashes.is_empty());
        assert_eq!(initial.hashes_to_embed, vec!["h1", "h2", "h3"]);
        assert!(initial.stale_hashes.is_empty());

        // Document edited: h1 unchanged, h2 removed (stale), h3 unchanged, h4 added.
        let updated = plan_incremental_sync(&["h1", "h2", "h3"], &["h1", "h3", "h4"]);
        assert_eq!(updated.unchanged_hashes, vec!["h1", "h3"]);
        assert_eq!(updated.hashes_to_embed, vec!["h4"]);
        assert_eq!(updated.stale_hashes, vec!["h2"]);

        // Re-ingesting identical document: zero embeddings, zero GC.
        let identical = plan_incremental_sync(&["h1", "h3", "h4"], &["h1", "h3", "h4"]);
        assert_eq!(identical.unchanged_hashes, vec!["h1", "h3", "h4"]);
        assert!(identical.hashes_to_embed.is_empty());
        assert!(identical.stale_hashes.is_empty());

        // Emptying a document marks every existing hash as stale.
        let cleared = plan_incremental_sync(&["h1", "h3"], &["   ", ""]);
        assert!(cleared.unchanged_hashes.is_empty());
        assert!(cleared.hashes_to_embed.is_empty());
        assert_eq!(cleared.stale_hashes, vec!["h1", "h3"]);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn clean_stale_chunks_removes_only_obsolete_hashes_for_target_document(pool: PgPool) {
        let chunks = vec![
            sample_chunk("docs/guide.md", 0, "h1", "Section 1 kept"),
            sample_chunk("docs/guide.md", 1, "h2", "Section 2 obsolete"),
            sample_chunk("docs/guide.md", 2, "h3", "Section 3 kept"),
            sample_chunk("docs/other.md", 0, "h-other", "Other document untouched"),
        ];
        ChunkRepository::batch_insert_chunks(&pool, crate::DEFAULT_TENANT_ID, &chunks)
            .await
            .unwrap();

        // Keep only h1 and h3 for docs/guide.md -> h2 must be deleted; docs/other.md untouched.
        let deleted = ChunkRepository::clean_stale_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/guide.md",
            &["h1", "h3"],
        )
        .await
        .unwrap();
        assert_eq!(deleted, 1);

        let guide_hashes = ChunkRepository::list_chunk_hashes_by_document(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/guide.md",
            None,
        )
        .await
        .unwrap();
        assert_eq!(guide_hashes, vec!["h1", "h3"]);

        let other_hashes = ChunkRepository::list_chunk_hashes_by_document(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/other.md",
            None,
        )
        .await
        .unwrap();
        assert_eq!(other_hashes, vec!["h-other"]);

        // Passing empty valid_hashes clears all chunks for target document only.
        let cleared = ChunkRepository::clean_stale_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "docs/guide.md",
            &[] as &[&str],
        )
        .await
        .unwrap();
        assert_eq!(cleared, 2);
        assert!(
            ChunkRepository::list_chunks_by_document(
                &pool,
                crate::DEFAULT_TENANT_ID,
                "docs/guide.md"
            )
            .await
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            ChunkRepository::list_chunks_by_document(
                &pool,
                crate::DEFAULT_TENANT_ID,
                "docs/other.md"
            )
            .await
            .unwrap()
            .len(),
            1
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn epoch_update_failure_rolls_back_document_ingest_and_delete(pool: PgPool) {
        let tenant = crate::DEFAULT_TENANT_ID;
        let document = "atomic-document";
        let chunks = [sample_chunk(document, 0, "original", "original payload")];
        let initial = ChunkRepository::sync_document_chunks(
            &pool,
            tenant,
            document,
            "test-model",
            &chunks,
            &[],
            &["original"],
        )
        .await
        .unwrap();
        assert_eq!(initial.kb_epoch, 2);
        sqlx::query(
            "ALTER TABLE tenants ADD CONSTRAINT reject_future_epochs CHECK (kb_epoch <= 2)",
        )
        .execute(&pool)
        .await
        .unwrap();

        let new_chunks = [sample_chunk(
            document,
            0,
            "replacement",
            "replacement payload",
        )];
        let ingest = ChunkRepository::sync_document_chunks(
            &pool,
            tenant,
            document,
            "test-model",
            &new_chunks,
            &[],
            &["replacement"],
        )
        .await;
        assert!(matches!(ingest, Err(ChunkRepoError::Database(_))));
        let deletion = ChunkRepository::delete_document_chunks(&pool, tenant, document).await;
        assert!(matches!(deletion, Err(ChunkRepoError::Database(_))));
        let hashes = ChunkRepository::list_chunk_hashes_by_document(
            &pool,
            tenant,
            document,
            Some("test-model"),
        )
        .await
        .unwrap();
        assert_eq!(hashes, ["original"]);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn sync_document_chunks_atomically_upserts_refreshes_positions_and_gcs_stale(
        pool: PgPool,
    ) {
        let mut v1_keep = sample_chunk("src/engine.rs", 0, "h-keep", "fn keep() {}");
        v1_keep.embedding = sample_embedding(1.0, 0.0);
        let mut v1_stale = sample_chunk("src/engine.rs", 1, "h-stale", "fn obsolete_legacy() {}");
        v1_stale.embedding = sample_embedding(0.0, 1.0);

        ChunkRepository::sync_document_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "src/engine.rs",
            "test-model",
            &[v1_keep, v1_stale],
            &[],
            &["h-keep", "h-stale"],
        )
        .await
        .unwrap();

        // v2: insert a new chunk at index 0, keep h-keep shifted to index 1 (no re-embed!), drop h-stale.
        let mut v2_new = sample_chunk("src/engine.rs", 0, "h-new", "fn brand_new() {}");
        v2_new.embedding = sample_embedding(0.6, 0.8);

        let unchanged = vec![UnchangedChunkMetadata {
            content_hash: "h-keep".to_string(),
            chunk_index: 1,
            metadata: json!({ "line_range": { "start": 20, "end": 35 } }),
        }];

        let summary = ChunkRepository::sync_document_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "src/engine.rs",
            "test-model",
            &[v2_new],
            &unchanged,
            &["h-new", "h-keep"],
        )
        .await
        .unwrap();

        assert_eq!(summary.upserted_rows, 1);
        assert_eq!(summary.metadata_refreshed_rows, 1);
        assert_eq!(summary.stale_deleted_rows, 1);
        assert_eq!(summary.chunks.len(), 2);
        assert_eq!(summary.chunks[0].content_hash, "h-new");
        assert_eq!(summary.chunks[0].chunk_index, 0);
        assert_eq!(summary.chunks[1].content_hash, "h-keep");
        assert_eq!(summary.chunks[1].chunk_index, 1);
        assert_eq!(summary.chunks[1].metadata["line_range"]["start"], 20);

        // Stale chunk must be completely absent from both keyword and vector search.
        let stale_kw = ChunkRepository::search_keyword_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            "obsolete_legacy",
            5,
        )
        .await
        .unwrap();
        assert!(stale_kw.is_empty());

        // Unchanged chunk's original embedding (1.0, 0.0) must still be intact & searchable.
        let keep_hits = ChunkRepository::search_similar_chunks(
            &pool,
            crate::DEFAULT_TENANT_ID,
            &sample_embedding(1.0, 0.0),
            1,
            0.9,
        )
        .await
        .unwrap();
        assert_eq!(keep_hits.len(), 1);
        assert_eq!(keep_hits[0].content_hash, "h-keep");
    }
}
