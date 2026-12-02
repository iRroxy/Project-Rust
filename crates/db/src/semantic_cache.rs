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
    use crate::{TenantRepoError, TenantRepository, tests::create_test_tenant};
    use serde_json::json;
    use sqlx::postgres::PgPoolOptions;

    fn embedding(x: f32, y: f32) -> Vec<f32> {
        let mut embedding = vec![0.0; EMBEDDING_DIMENSIONS];
        embedding[..2].copy_from_slice(&[x, y]);
        embedding
    }

    fn entry(tenant_id: Uuid) -> NewSemanticCacheEntry {
        NewSemanticCacheEntry {
            tenant_id,
            query_hash: "query-hash".into(),
            query_text: "Where is the guide?".into(),
            embedding: embedding(1.0, 0.0),
            embedding_identity: "embedding-v1".into(),
            model_identity: "model-v1".into(),
            scope_key: "docs".into(),
            kb_epoch: 1,
            response_text: "Look in the documentation.".into(),
            citations: json!([{"document_id": "guide"}]),
            saved_prompt_tokens: 42,
            saved_completion_tokens: 12,
            ttl_secs: DEFAULT_SEMANTIC_CACHE_TTL_SECS,
        }
    }

    fn query(tenant_id: Uuid) -> SemanticCacheQuery {
        SemanticCacheQuery {
            tenant_id,
            embedding: embedding(1.0, 0.0),
            embedding_identity: "embedding-v1".into(),
            model_identity: "model-v1".into(),
            scope_key: "docs".into(),
            kb_epoch: 1,
            min_similarity: None,
        }
    }

    fn assert_invalid<T>(result: Result<T, SemanticCacheRepoError>, field: &str) {
        assert!(
            matches!(result, Err(SemanticCacheRepoError::InvalidInput(message)) if message.contains(field))
        );
    }

    #[test]
    fn rejects_wrong_dimensions_non_finite_and_zero_norm_embeddings() {
        let mut entry = entry(Uuid::nil());
        let mut query = query(entry.tenant_id);
        entry.embedding = vec![1.0];
        query.embedding.clone_from(&entry.embedding);
        for result in [
            validate_entry(&entry),
            validate_lookup(&query).map(|(vector, _)| vector),
        ] {
            assert!(matches!(
                result,
                Err(SemanticCacheRepoError::DimensionMismatch {
                    expected: EMBEDDING_DIMENSIONS,
                    actual: 1
                })
            ));
        }

        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            entry.embedding = embedding(1.0, invalid);
            query.embedding.clone_from(&entry.embedding);
            assert!(matches!(
                validate_entry(&entry),
                Err(SemanticCacheRepoError::NonFiniteEmbedding)
            ));
            assert!(matches!(
                validate_lookup(&query),
                Err(SemanticCacheRepoError::NonFiniteEmbedding)
            ));
        }

        for near_zero in [0.0, f32::MIN_POSITIVE] {
            entry.embedding = embedding(near_zero, 0.0);
            query.embedding.clone_from(&entry.embedding);
            assert!(matches!(
                validate_entry(&entry),
                Err(SemanticCacheRepoError::ZeroNormEmbedding)
            ));
            assert!(matches!(
                validate_lookup(&query),
                Err(SemanticCacheRepoError::ZeroNormEmbedding)
            ));
        }
    }

    #[test]
    fn validates_lookup_scope_and_similarity() {
        let original = query(Uuid::nil());
        let mut query = original.clone();
        assert_eq!(
            validate_lookup(&query).unwrap().1,
            1.0 - f64::from(DEFAULT_SEMANTIC_CACHE_SIMILARITY)
        );
        for min_similarity in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.49, 1.01] {
            query.min_similarity = Some(min_similarity);
            assert_invalid(validate_lookup(&query), "min_similarity");
        }
        for min_similarity in [MIN_SEMANTIC_CACHE_SIMILARITY, 1.0] {
            query.min_similarity = Some(min_similarity);
            assert!(validate_lookup(&query).is_ok());
        }

        query.model_identity = " \t".into();
        assert_invalid(validate_lookup(&query), "model_identity");
        query.model_identity.clone_from(&original.model_identity);
        query.embedding_identity.clear();
        assert_invalid(validate_lookup(&query), "embedding_identity");
        query
            .embedding_identity
            .clone_from(&original.embedding_identity);
        query.kb_epoch = 0;
        assert_invalid(validate_lookup(&query), "kb_epoch");
        query.kb_epoch = 1;
        query.scope_key.clear();
        assert!(validate_lookup(&query).is_ok());
    }

    #[test]
    fn validates_store_text_ttl_tokens_and_epoch() {
        let valid = entry(Uuid::nil());
        let blank = " \n".to_owned();
        let invalid_entries = [
            (
                "query_hash",
                NewSemanticCacheEntry {
                    query_hash: blank.clone(),
                    ..valid.clone()
                },
            ),
            (
                "query_text",
                NewSemanticCacheEntry {
                    query_text: blank.clone(),
                    ..valid.clone()
                },
            ),
            (
                "model_identity",
                NewSemanticCacheEntry {
                    model_identity: blank.clone(),
                    ..valid.clone()
                },
            ),
            (
                "embedding_identity",
                NewSemanticCacheEntry {
                    embedding_identity: blank.clone(),
                    ..valid.clone()
                },
            ),
            (
                "response_text",
                NewSemanticCacheEntry {
                    response_text: blank,
                    ..valid.clone()
                },
            ),
            (
                "kb_epoch",
                NewSemanticCacheEntry {
                    kb_epoch: -1,
                    ..valid.clone()
                },
            ),
            (
                "ttl_secs",
                NewSemanticCacheEntry {
                    ttl_secs: 0,
                    ..valid.clone()
                },
            ),
            (
                "ttl_secs",
                NewSemanticCacheEntry {
                    ttl_secs: MAX_SEMANTIC_CACHE_TTL_SECS + 1,
                    ..valid.clone()
                },
            ),
            (
                "token",
                NewSemanticCacheEntry {
                    saved_prompt_tokens: -1,
                    ..valid.clone()
                },
            ),
            (
                "token",
                NewSemanticCacheEntry {
                    saved_completion_tokens: -1,
                    ..valid.clone()
                },
            ),
        ];
        for (field, entry) in invalid_entries {
            assert_invalid(validate_entry(&entry), field);
        }
        for ttl_secs in [1, MAX_SEMANTIC_CACHE_TTL_SECS] {
            let entry = NewSemanticCacheEntry {
                ttl_secs,
                scope_key: String::new(),
                ..valid.clone()
            };
            assert!(validate_entry(&entry).is_ok());
        }
    }

    #[test]
    fn validates_purge_inputs() {
        for invalid_limit in [-1, 0] {
            assert_invalid(validate_batch_limit(Some(invalid_limit)), "batch_limit");
        }
        assert!(validate_batch_limit(None).is_ok());
        assert!(validate_batch_limit(Some(1)).is_ok());
        assert_invalid(validate_epoch(0), "kb_epoch");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn schema_installs_cosine_hnsw_and_tenant_epoch(pool: PgPool) {
        let indexes: Vec<String> = sqlx::query_scalar(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema()
               AND tablename = 'semantic_cache' AND indexname = 'idx_semantic_cache_embedding_hnsw'",
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(indexes.len(), 1);
        assert!(indexes[0].contains("USING hnsw (embedding vector_cosine_ops)"));

        let has_epoch: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_schema = current_schema() AND table_name = 'tenants' AND column_name = 'kb_epoch'
               AND data_type = 'bigint' AND is_nullable = 'NO')",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(has_epoch);

        let tenants = TenantRepository::new(pool);
        assert_eq!(
            tenants
                .get_kb_epoch(crate::DEFAULT_TENANT_ID)
                .await
                .unwrap(),
            1
        );
        let missing = Uuid::new_v4();
        assert!(matches!(
            tenants.get_kb_epoch(missing).await,
            Err(TenantRepoError::NotFound(_))
        ));
        assert!(matches!(
            tenants.bump_kb_epoch(missing).await,
            Err(TenantRepoError::NotFound(_))
        ));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn lookup_selects_nearest_and_only_counts_above_threshold(pool: PgPool) {
        let tenant_id = create_test_tenant(&pool).await;
        let cache = SemanticCacheRepository::new(pool.clone());
        let mut entry = entry(tenant_id);
        entry.embedding = embedding(0.97, 0.243_104_9);
        let farther = cache.store(&entry).await.unwrap();
        entry.query_hash = "nearest".into();
        entry.embedding = embedding(0.98, 0.198_997_5);
        let nearest = cache.store(&entry).await.unwrap();
        assert_eq!(nearest.hit_count, 0);
        assert_eq!(nearest.last_hit_at, None);

        let mut query = query(tenant_id);
        let hit = cache.lookup(&query).await.unwrap().unwrap();
        assert_eq!(hit.record.id, nearest.id);
        assert!((hit.similarity - 0.98).abs() < 1e-6);
        assert!((hit.cosine_distance - 0.02).abs() < 1e-6);
        assert_eq!(hit.record.hit_count, 1);
        assert_eq!(hit.record.last_hit_at, Some(hit.record.updated_at));
        assert_eq!(hit.record.response_text, nearest.response_text);
        assert_eq!(hit.record.citations, nearest.citations);
        assert_eq!(hit.record.saved_prompt_tokens, nearest.saved_prompt_tokens);
        assert_eq!(
            hit.record.saved_completion_tokens,
            nearest.saved_completion_tokens
        );

        query.embedding = embedding(0.99, -0.141_067_4);
        assert!(cache.lookup(&query).await.unwrap().is_none());
        let rows: Vec<(Uuid, i64, Option<DateTime<Utc>>)> = sqlx::query_as(
            "SELECT id, hit_count, last_hit_at FROM semantic_cache ORDER BY hit_count DESC",
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(
            rows,
            [
                (nearest.id, 1, hit.record.last_hit_at),
                (farther.id, 0, None)
            ]
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn lookup_isolates_each_scope_key_and_rejects_a_stale_epoch(pool: PgPool) {
        let tenant = create_test_tenant(&pool).await;
        let other_tenant = create_test_tenant(&pool).await;
        let cache = SemanticCacheRepository::new(pool.clone());
        let tenants = TenantRepository::new(pool.clone());
        let mut entry = entry(tenant);
        entry.model_identity = " model-v1 ".into();
        entry.kb_epoch = tenants.get_kb_epoch(tenant).await.unwrap();
        let stored = cache.store(&entry).await.unwrap();
        assert_eq!(stored.model_identity, "model-v1");

        let mut query = query(tenant);
        query.scope_key = " docs ".into();
        query.embedding_identity = " embedding-v1 ".into();
        let misses = [
            SemanticCacheQuery {
                tenant_id: other_tenant,
                ..query.clone()
            },
            SemanticCacheQuery {
                model_identity: "model-v2".into(),
                ..query.clone()
            },
            SemanticCacheQuery {
                embedding_identity: "embedding-v2".into(),
                ..query.clone()
            },
            SemanticCacheQuery {
                scope_key: "different".into(),
                ..query.clone()
            },
            SemanticCacheQuery {
                kb_epoch: 2,
                ..query.clone()
            },
        ];
        for miss in &misses {
            assert!(cache.lookup(miss).await.unwrap().is_none());
        }
        assert_eq!(
            cache.lookup(&query).await.unwrap().unwrap().record.id,
            stored.id
        );

        assert_eq!(tenants.bump_kb_epoch(tenant).await.unwrap(), 2);
        assert_eq!(tenants.get_kb_epoch(tenant).await.unwrap(), 2);
        assert_eq!(tenants.get_kb_epoch(other_tenant).await.unwrap(), 1);
        assert_eq!(
            TenantRepository::get_tenant(&pool, tenant)
                .await
                .unwrap()
                .unwrap()
                .kb_epoch,
            2
        );
        assert!(cache.lookup(&query).await.unwrap().is_none());
        query.kb_epoch = 2;
        assert!(cache.lookup(&query).await.unwrap().is_none());
        entry.kb_epoch = query.kb_epoch;
        let fresh = cache.store(&entry).await.unwrap();
        assert_ne!(fresh.id, stored.id);
        assert_eq!(
            cache.lookup(&query).await.unwrap().unwrap().record.id,
            fresh.id
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn filtered_hnsw_scan_finds_entry_beyond_other_tenants_and_scopes(pool: PgPool) {
        let tenant = create_test_tenant(&pool).await;
        let other_tenant = create_test_tenant(&pool).await;
        let another_tenant = create_test_tenant(&pool).await;
        let mut entry = entry(tenant);
        entry.embedding = embedding(0.98, 0.198_997_5);
        let stored = SemanticCacheRepository::new(pool.clone())
            .store(&entry)
            .await
            .unwrap();
        let query = query(tenant);
        let (vector, max_distance) = validate_lookup(&query).unwrap();
        sqlx::query(
            "INSERT INTO semantic_cache (
                tenant_id, query_hash, query_text, embedding, embedding_identity, model_identity,
                scope_key, kb_epoch, response_text, expires_at
             ) SELECT CASE i % 3 WHEN 0 THEN $1 WHEN 1 THEN $2 ELSE $3 END,
                      i::text, 'distractor', $4::vector(1536), $5, $6,
                      CASE WHEN i % 3 = 0 THEN 'other-scope' ELSE $7 END,
                      1, 'wrong response', NOW() + INTERVAL '1 hour'
               FROM generate_series(1, 128) AS i",
        )
        .bind(tenant)
        .bind(other_tenant)
        .bind(another_tenant)
        .bind(&vector)
        .bind(&query.embedding_identity)
        .bind(&query.model_identity)
        .bind(&query.scope_key)
        .execute(&pool)
        .await
        .unwrap();

        // Give the test its own session so forcing an HNSW plan only affects this fixture.
        let hnsw_pool = PgPoolOptions::new()
            .max_connections(1)
            .connect_with((*pool.connect_options()).clone())
            .await
            .unwrap();
        sqlx::raw_sql(
            "SET enable_seqscan = off; SET enable_sort = off;
             SET hnsw.ef_search = 8; SET hnsw.iterative_scan = off;",
        )
        .execute(&hnsw_pool)
        .await
        .unwrap();
        let plan: Vec<String> = sqlx::query_scalar(&format!("EXPLAIN {LOOKUP_SQL}"))
            .bind(tenant)
            .bind(&query.model_identity)
            .bind(&query.embedding_identity)
            .bind(&query.scope_key)
            .bind(query.kb_epoch)
            .bind(&vector)
            .bind(max_distance)
            .fetch_all(&hnsw_pool)
            .await
            .unwrap();
        assert!(
            plan.iter()
                .any(|line| line.contains("Index Scan using idx_semantic_cache_embedding_hnsw")),
            "{plan:?}"
        );
        let without_iteration: Option<SemanticCacheHit> = sqlx::query_as(LOOKUP_SQL)
            .bind(tenant)
            .bind(&query.model_identity)
            .bind(&query.embedding_identity)
            .bind(&query.scope_key)
            .bind(query.kb_epoch)
            .bind(&vector)
            .bind(max_distance)
            .fetch_optional(&hnsw_pool)
            .await
            .unwrap();
        assert!(without_iteration.is_none());

        let cache = SemanticCacheRepository::new(hnsw_pool.clone());
        let hit = cache.lookup(&query).await.unwrap().unwrap();
        assert_eq!(hit.record.id, stored.id);
        assert_eq!(hit.record.hit_count, 1);
        let iterative_scan: String = sqlx::query_scalar("SHOW hnsw.iterative_scan")
            .fetch_one(&hnsw_pool)
            .await
            .unwrap();
        assert_eq!(iterative_scan, "off");
        hnsw_pool.close().await;
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn store_upserts_payload_and_ttl_while_preserving_hit_history(pool: PgPool) {
        let tenant = create_test_tenant(&pool).await;
        let cache = SemanticCacheRepository::new(pool.clone());
        let mut entry = entry(tenant);
        entry.scope_key = " ".into();
        let first = cache.store(&entry).await.unwrap();
        assert!(first.scope_key.is_empty());
        let mut query = query(tenant);
        query.scope_key.clear();
        let first_hit = cache.lookup(&query).await.unwrap().unwrap();

        entry.query_hash = " query-hash ".into();
        entry.query_text = "Where is the updated guide?".into();
        entry.embedding = embedding(0.0, 1.0);
        entry.response_text = "Updated link:\n\n    docs/guide.md\n".into();
        entry.citations = json!([{"document_id": "updated-guide"}]);
        entry.saved_prompt_tokens = 50;
        entry.saved_completion_tokens = 15;
        entry.ttl_secs *= 2;
        let updated = cache.store(&entry).await.unwrap();
        assert_eq!(updated.id, first.id);
        assert_eq!(updated.query_hash, first.query_hash);
        assert_eq!(updated.created_at, first.created_at);
        assert_eq!(updated.hit_count, first_hit.record.hit_count);
        assert_eq!(updated.last_hit_at, first_hit.record.last_hit_at);
        assert_eq!(updated.query_text, entry.query_text);
        assert_eq!(updated.response_text, entry.response_text);
        assert_eq!(updated.citations, entry.citations);
        assert_eq!(updated.saved_prompt_tokens, entry.saved_prompt_tokens);
        assert_eq!(
            updated.saved_completion_tokens,
            entry.saved_completion_tokens
        );
        assert!(updated.expires_at > first.expires_at);
        assert_eq!(
            updated.expires_at - updated.updated_at,
            chrono::Duration::seconds(entry.ttl_secs)
        );
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM semantic_cache")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(count, 1);
        assert!(cache.lookup(&query).await.unwrap().is_none());
        query.embedding = entry.embedding;
        assert_eq!(
            cache.lookup(&query).await.unwrap().unwrap().record.id,
            updated.id
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn expiry_and_tenant_maintenance_delete_only_intended_rows(pool: PgPool) {
        let tenant = create_test_tenant(&pool).await;
        let other_tenant = create_test_tenant(&pool).await;
        let tenants = TenantRepository::new(pool.clone());
        let cache = SemanticCacheRepository::new(pool.clone());
        let mut entry = entry(tenant);
        let expired_first = cache.store(&entry).await.unwrap().id;
        entry.query_hash = "expired-second".into();
        let expired_second = cache.store(&entry).await.unwrap().id;
        sqlx::query(
            "UPDATE semantic_cache SET expires_at = NOW() -
                 CASE WHEN id = $1 THEN INTERVAL '2 minutes' ELSE INTERVAL '1 minute' END
             WHERE id IN ($1, $2)",
        )
        .bind(expired_first)
        .bind(expired_second)
        .execute(&pool)
        .await
        .unwrap();
        let mut query = query(tenant);
        assert!(cache.lookup(&query).await.unwrap().is_none());
        let untouched: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM semantic_cache WHERE hit_count = 0 AND last_hit_at IS NULL",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(untouched, 2);

        entry.query_hash = "stale".into();
        cache.store(&entry).await.unwrap();
        entry.kb_epoch = tenants.bump_kb_epoch(tenant).await.unwrap();
        entry.query_hash = "active".into();
        let active = cache.store(&entry).await.unwrap();
        entry.tenant_id = other_tenant;
        entry.kb_epoch = 1;
        let other = cache.store(&entry).await.unwrap();
        entry.tenant_id = tenant;
        entry.kb_epoch = active.kb_epoch + 1;
        cache.store(&entry).await.unwrap();

        assert_eq!(cache.purge_expired(Some(1)).await.unwrap(), 1);
        let remaining_expired: Vec<Uuid> =
            sqlx::query_scalar("SELECT id FROM semantic_cache WHERE expires_at <= NOW()")
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(remaining_expired, [expired_second]);
        assert_eq!(cache.purge_expired(None).await.unwrap(), 1);
        assert_eq!(cache.purge_expired(None).await.unwrap(), 0);
        assert_eq!(
            cache
                .purge_stale_epochs(tenant, active.kb_epoch)
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            cache
                .purge_stale_epochs(tenant, active.kb_epoch)
                .await
                .unwrap(),
            0
        );
        query.kb_epoch = active.kb_epoch;
        assert_eq!(
            cache.lookup(&query).await.unwrap().unwrap().record.id,
            active.id
        );
        assert_eq!(cache.invalidate_tenant(tenant).await.unwrap(), 2);
        assert_eq!(cache.invalidate_tenant(tenant).await.unwrap(), 0);
        assert!(cache.lookup(&query).await.unwrap().is_none());
        query.tenant_id = other_tenant;
        query.kb_epoch = other.kb_epoch;
        assert_eq!(
            cache.lookup(&query).await.unwrap().unwrap().record.id,
            other.id
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_lookups_count_every_hit_once(pool: PgPool) {
        const LOOKUPS: usize = 24;
        let tenant = create_test_tenant(&pool).await;
        let cache = SemanticCacheRepository::new(pool.clone());
        let stored = cache.store(&entry(tenant)).await.unwrap();
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(LOOKUPS));
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..LOOKUPS {
            let cache = cache.clone();
            let barrier = barrier.clone();
            tasks.spawn(async move {
                barrier.wait().await;
                cache.lookup(&query(tenant)).await.unwrap().unwrap()
            });
        }
        let mut hit_counts = Vec::with_capacity(LOOKUPS);
        while let Some(result) = tasks.join_next().await {
            let hit = result.unwrap();
            assert_eq!(hit.record.id, stored.id);
            assert!(hit.record.last_hit_at.is_some());
            hit_counts.push(hit.record.hit_count);
        }
        hit_counts.sort_unstable();
        assert!(hit_counts.into_iter().eq(1..=LOOKUPS as i64));
        let persisted: i64 =
            sqlx::query_scalar("SELECT hit_count FROM semantic_cache WHERE id = $1")
                .bind(stored.id)
                .fetch_one(&pool)
                .await
                .unwrap();
        assert_eq!(persisted, LOOKUPS as i64);
    }
}
