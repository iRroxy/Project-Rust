use chrono::{DateTime, Utc};
use serde_json::Value;
use sqlx::{FromRow, PgPool};
use thiserror::Error;
use uuid::Uuid;

use crate::chunks::{ChunkRepoError, EMBEDDING_DIMENSIONS, format_pgvector};

pub const DEFAULT_SEMANTIC_CACHE_SIMILARITY: f32 = 0.96;
pub const MIN_SEMANTIC_CACHE_SIMILARITY: f32 = 0.50;
pub const DEFAULT_SEMANTIC_CACHE_TTL_SECS: i64 = 3600;
pub const MAX_SEMANTIC_CACHE_TTL_SECS: i64 = 86_400 * 30;

#[derive(Debug, Error)]
pub enum SemanticCacheRepoError {
    #[error("invalid semantic cache input: {0}")]
    InvalidInput(String),
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("embedding contains non-finite values")]
    NonFiniteEmbedding,
    #[error("embedding L2 norm must exceed f64::EPSILON")]
    ZeroNormEmbedding,
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
}

#[derive(Debug, Clone)]
pub struct NewSemanticCacheEntry {
    pub tenant_id: Uuid,
    pub query_hash: String,
    pub query_text: String,
    pub embedding: Vec<f32>,
    pub embedding_identity: String,
    pub model_identity: String,
    pub scope_key: String,
    pub kb_epoch: i64,
    pub response_text: String,
    pub citations: Value,
    pub saved_prompt_tokens: i32,
    pub saved_completion_tokens: i32,
    pub ttl_secs: i64,
}

#[derive(Debug, Clone)]
pub struct SemanticCacheQuery {
    pub tenant_id: Uuid,
    pub embedding: Vec<f32>,
    pub embedding_identity: String,
    pub model_identity: String,
    pub scope_key: String,
    pub kb_epoch: i64,
    pub min_similarity: Option<f32>,
}

#[derive(Debug, Clone, FromRow)]
pub struct SemanticCacheRecord {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub query_hash: String,
    pub query_text: String,
    pub embedding_identity: String,
    pub model_identity: String,
    pub scope_key: String,
    pub kb_epoch: i64,
    pub response_text: String,
    pub citations: Value,
    pub saved_prompt_tokens: i32,
    pub saved_completion_tokens: i32,
    pub hit_count: i64,
    pub last_hit_at: Option<DateTime<Utc>>,
    pub expires_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, FromRow)]
pub struct SemanticCacheHit {
    #[sqlx(flatten)]
    pub record: SemanticCacheRecord,
    pub cosine_distance: f64,
    pub similarity: f64,
}

#[derive(Clone)]
pub struct SemanticCacheRepository {
    pool: PgPool,
}

// Recheck distance and expiry against the row being updated in case a concurrent store refreshed it.
const LOOKUP_SQL: &str = r#"
    WITH candidate AS (
        SELECT id FROM semantic_cache
        WHERE tenant_id = $1 AND model_identity = $2 AND embedding_identity = $3
          AND scope_key = $4 AND kb_epoch = $5 AND expires_at > NOW()
          AND (SELECT kb_epoch FROM tenants WHERE id = $1) = $5
          AND (embedding <=> $6::vector(1536)) <= $7
        ORDER BY embedding <=> $6::vector(1536) ASC
        LIMIT 1
    ), updated AS (
        UPDATE semantic_cache sc
        SET hit_count = sc.hit_count + 1, last_hit_at = NOW(), updated_at = NOW()
        FROM candidate c
        WHERE sc.id = c.id AND sc.expires_at > NOW()
          AND (sc.embedding <=> $6::vector(1536)) <= $7
        RETURNING sc.id, sc.tenant_id, sc.query_hash, sc.query_text, sc.embedding_identity,
                  sc.model_identity, sc.scope_key, sc.kb_epoch, sc.response_text, sc.citations,
                  sc.saved_prompt_tokens, sc.saved_completion_tokens, sc.hit_count,
                  sc.last_hit_at, sc.expires_at, sc.created_at, sc.updated_at,
                  (sc.embedding <=> $6::vector(1536)) AS cosine_distance
    )
    SELECT *, LEAST(1.0::float8, GREATEST(-1.0::float8, 1.0 - cosine_distance)) AS similarity
    FROM updated
"#;

impl SemanticCacheRepository {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Find and count a hit in the requested scope if its knowledge-base epoch is still current.
    pub async fn lookup(
        &self,
        query: &SemanticCacheQuery,
    ) -> Result<Option<SemanticCacheHit>, SemanticCacheRepoError> {
        let (embedding, max_distance) = validate_lookup(query)?;
        let mut tx = self.pool.begin().await?;

        // pgvector 0.8+ can scan past candidates discarded by the scope filters.
        sqlx::query("SET LOCAL hnsw.iterative_scan = strict_order")
            .execute(&mut *tx)
            .await?;
        let hit = sqlx::query_as(LOOKUP_SQL)
            .bind(query.tenant_id)
            .bind(query.model_identity.trim())
            .bind(query.embedding_identity.trim())
            .bind(query.scope_key.trim())
            .bind(query.kb_epoch)
            .bind(embedding)
            .bind(max_distance)
            .fetch_optional(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(hit)
    }

    pub async fn store(
        &self,
        entry: &NewSemanticCacheEntry,
    ) -> Result<SemanticCacheRecord, SemanticCacheRepoError> {
        let embedding = validate_entry(entry)?;
        let row = sqlx::query_as(
            r#"
            INSERT INTO semantic_cache (
                tenant_id, query_hash, query_text, embedding, embedding_identity,
                model_identity, scope_key, kb_epoch, response_text, citations,
                saved_prompt_tokens, saved_completion_tokens, expires_at
            ) VALUES (
                $1, $2, $3, $4::vector(1536), $5, $6, $7, $8, $9, $10, $11, $12,
                NOW() + $13::bigint * INTERVAL '1 second'
            )
            ON CONFLICT (tenant_id, model_identity, embedding_identity, scope_key, kb_epoch, query_hash)
            DO UPDATE SET query_text = EXCLUDED.query_text, embedding = EXCLUDED.embedding,
                response_text = EXCLUDED.response_text, citations = EXCLUDED.citations,
                saved_prompt_tokens = EXCLUDED.saved_prompt_tokens,
                saved_completion_tokens = EXCLUDED.saved_completion_tokens,
                expires_at = EXCLUDED.expires_at, updated_at = NOW()
            RETURNING id, tenant_id, query_hash, query_text, embedding_identity, model_identity,
                      scope_key, kb_epoch, response_text, citations, saved_prompt_tokens,
                      saved_completion_tokens, hit_count, last_hit_at, expires_at, created_at, updated_at
            "#,
        )
        .bind(entry.tenant_id)
        .bind(entry.query_hash.trim())
        .bind(&entry.query_text)
        .bind(embedding)
        .bind(entry.embedding_identity.trim())
        .bind(entry.model_identity.trim())
        .bind(entry.scope_key.trim())
        .bind(entry.kb_epoch)
        .bind(&entry.response_text)
        .bind(&entry.citations)
        .bind(entry.saved_prompt_tokens)
        .bind(entry.saved_completion_tokens)
        .bind(entry.ttl_secs)
        .fetch_one(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn purge_expired(
        &self,
        batch_limit: Option<i64>,
    ) -> Result<u64, SemanticCacheRepoError> {
        validate_batch_limit(batch_limit)?;
        let result = if let Some(limit) = batch_limit {
            sqlx::query(
                "DELETE FROM semantic_cache
                 WHERE expires_at <= NOW() AND id IN (
                     SELECT id FROM semantic_cache WHERE expires_at <= NOW()
                     ORDER BY expires_at, id LIMIT $1
                 )",
            )
            .bind(limit)
            .execute(&self.pool)
            .await?
        } else {
            sqlx::query("DELETE FROM semantic_cache WHERE expires_at <= NOW()")
                .execute(&self.pool)
                .await?
        };
        Ok(result.rows_affected())
    }

    pub async fn purge_stale_epochs(
        &self,
        tenant_id: Uuid,
        current_kb_epoch: i64,
    ) -> Result<u64, SemanticCacheRepoError> {
        validate_epoch(current_kb_epoch)?;
        let result =
            sqlx::query("DELETE FROM semantic_cache WHERE tenant_id = $1 AND kb_epoch < $2")
                .bind(tenant_id)
                .bind(current_kb_epoch)
                .execute(&self.pool)
                .await?;
        Ok(result.rows_affected())
    }

    pub async fn invalidate_tenant(&self, tenant_id: Uuid) -> Result<u64, SemanticCacheRepoError> {
        let result = sqlx::query("DELETE FROM semantic_cache WHERE tenant_id = $1")
            .bind(tenant_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected())
    }
}

fn format_embedding(embedding: &[f32]) -> Result<String, SemanticCacheRepoError> {
    let formatted =
        format_pgvector(embedding, EMBEDDING_DIMENSIONS, 0).map_err(|error| match error {
            ChunkRepoError::DimensionMismatch {
                expected, actual, ..
            } => SemanticCacheRepoError::DimensionMismatch { expected, actual },
            ChunkRepoError::NonFiniteEmbedding { .. } => SemanticCacheRepoError::NonFiniteEmbedding,
            error => SemanticCacheRepoError::InvalidInput(error.to_string()),
        })?;
    let norm = embedding
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm <= f64::EPSILON {
        return Err(SemanticCacheRepoError::ZeroNormEmbedding);
    }
    Ok(formatted)
}

fn validate_non_empty(value: &str, field: &str) -> Result<(), SemanticCacheRepoError> {
    if value.trim().is_empty() {
        return Err(SemanticCacheRepoError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

fn validate_epoch(kb_epoch: i64) -> Result<(), SemanticCacheRepoError> {
    if kb_epoch < 1 {
        return Err(SemanticCacheRepoError::InvalidInput(
            "kb_epoch must be >= 1".into(),
        ));
    }
    Ok(())
}

fn validate_lookup(query: &SemanticCacheQuery) -> Result<(String, f64), SemanticCacheRepoError> {
    validate_non_empty(&query.model_identity, "model_identity")?;
    validate_non_empty(&query.embedding_identity, "embedding_identity")?;
    validate_epoch(query.kb_epoch)?;
    let min_similarity = query
        .min_similarity
        .unwrap_or(DEFAULT_SEMANTIC_CACHE_SIMILARITY);
    if !(MIN_SEMANTIC_CACHE_SIMILARITY..=1.0).contains(&min_similarity) {
        return Err(SemanticCacheRepoError::InvalidInput(format!(
            "min_similarity must be finite and within [{MIN_SEMANTIC_CACHE_SIMILARITY}, 1.0]"
        )));
    }
    Ok((
        format_embedding(&query.embedding)?,
        1.0 - f64::from(min_similarity),
    ))
}

fn validate_entry(entry: &NewSemanticCacheEntry) -> Result<String, SemanticCacheRepoError> {
    for (value, field) in [
        (&entry.query_hash, "query_hash"),
        (&entry.query_text, "query_text"),
        (&entry.model_identity, "model_identity"),
        (&entry.embedding_identity, "embedding_identity"),
        (&entry.response_text, "response_text"),
    ] {
        validate_non_empty(value, field)?;
    }
    validate_epoch(entry.kb_epoch)?;
    if !(1..=MAX_SEMANTIC_CACHE_TTL_SECS).contains(&entry.ttl_secs) {
        return Err(SemanticCacheRepoError::InvalidInput(format!(
            "ttl_secs must be within [1, {MAX_SEMANTIC_CACHE_TTL_SECS}]"
        )));
    }
    if entry.saved_prompt_tokens < 0 || entry.saved_completion_tokens < 0 {
        return Err(SemanticCacheRepoError::InvalidInput(
            "saved token counts must be >= 0".into(),
        ));
    }
    format_embedding(&entry.embedding)
}

fn validate_batch_limit(batch_limit: Option<i64>) -> Result<(), SemanticCacheRepoError> {
    if batch_limit.is_some_and(|limit| limit < 1) {
        return Err(SemanticCacheRepoError::InvalidInput(
            "batch_limit must be >= 1".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_cache_validates_embeddings_and_bounds() {
        let mut q = SemanticCacheQuery {
            tenant_id: Uuid::nil(),
            embedding: vec![1.0],
            embedding_identity: "e1".into(),
            model_identity: "m1".into(),
            scope_key: "docs".into(),
            kb_epoch: 1,
            min_similarity: None,
        };
        assert!(matches!(
            validate_lookup(&q),
            Err(SemanticCacheRepoError::DimensionMismatch { .. })
        ));
        q.embedding = vec![0.0; EMBEDDING_DIMENSIONS];
        assert!(matches!(
            validate_lookup(&q),
            Err(SemanticCacheRepoError::ZeroNormEmbedding)
        ));
        q.embedding[0] = 1.0;
        assert!(validate_lookup(&q).is_ok());
    }
}
