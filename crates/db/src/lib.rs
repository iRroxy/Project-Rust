pub mod agent_runs;
pub mod analytics;
pub mod chunks;
pub mod conversations;
pub mod message;
pub mod models;
pub mod semantic_cache;
pub mod tenants;
pub mod user_memories;

pub use agent_runs::{
    AgentApprovalRecord, AgentRunDetail, AgentRunRecord, AgentRunRepoError, AgentRunRepository,
    AgentStepRecord, NewAgentApproval, NewAgentRun, NewAgentStep,
};
pub use analytics::{
    AnalyticsOverview, AnalyticsRepoError, AnalyticsRepository, DEFAULT_ANALYTICS_BREAKDOWN_LIMIT,
    DEFAULT_ANALYTICS_WINDOW_DAYS, DailyUsageBucket, MAX_ANALYTICS_BREAKDOWN_LIMIT,
    MAX_ANALYTICS_WINDOW_DAYS, ModelUsageBreakdown, NewUsageEvent, ToolUsageBreakdown,
    UsageEventRecord, estimate_cost_micros, micros_to_usd,
};
pub use chunks::{
    BatchUpsertSummary, ChunkRepoError, ChunkRepository, DEFAULT_UPSERT_BATCH_SIZE,
    EMBEDDING_DIMENSIONS, IncrementalSyncPlan, IncrementalSyncSummary, KeywordChunk,
    MAX_KEYWORD_QUERY_BYTES, MAX_SEARCH_LIMIT, NewDocumentChunk, SimilarChunk, StoredDocumentChunk,
    UnchangedChunkMetadata, cosine_similarity, format_pgvector, normalize_keyword_query,
    normalize_valid_hashes, plan_incremental_sync,
};
pub use semantic_cache::{
    DEFAULT_SEMANTIC_CACHE_SIMILARITY, DEFAULT_SEMANTIC_CACHE_TTL_SECS,
    MAX_SEMANTIC_CACHE_TTL_SECS, MIN_SEMANTIC_CACHE_SIMILARITY, NewSemanticCacheEntry,
    SemanticCacheHit, SemanticCacheQuery, SemanticCacheRecord, SemanticCacheRepoError,
    SemanticCacheRepository,
};
pub use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use std::time::Duration;
pub use tenants::{
    ApiKeyAuthRecord, ApiKeyRecord, BillingIntentRecord, DEFAULT_FREE_RPM_LIMIT,
    DEFAULT_FREE_STARTER_TOKENS, DEFAULT_TENANT_ID, PaymentEventRecord, PaymentWebhookOutcome,
    TenantRecord, TenantRepoError, TenantRepository, TenantSignupResult, TokenLedgerEntry,
    TokenLedgerPage, TokenLedgerSummary, TokenSettlementResult, UserRecord,
};

/// Embedded SQLx migrator pointing at the workspace `migrations/` directory.
pub static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("../../migrations");

pub async fn connect(database_url: &str) -> Result<PgPool, sqlx::Error> {
    PgPoolOptions::new()
        .max_connections(10)
        .acquire_timeout(Duration::from_secs(5))
        .connect(database_url)
        .await
}

pub fn connect_lazy(database_url: &str) -> Result<PgPool, sqlx::Error> {
    PgPoolOptions::new().connect_lazy(database_url)
}

/// Run all pending SQL migrations against the provided PostgreSQL pool.
pub async fn run_migrations(pool: &PgPool) -> Result<(), sqlx::migrate::MigrateError> {
    MIGRATOR.run(pool).await
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) async fn create_test_tenant(pool: &PgPool) -> uuid::Uuid {
        let slug = uuid::Uuid::new_v4().to_string();
        sqlx::query_scalar("INSERT INTO tenants (slug, name) VALUES ($1, $1) RETURNING id")
            .bind(slug)
            .fetch_one(pool)
            .await
            .unwrap()
    }

    #[test]
    fn embedded_migrations_include_usage_events_and_analytics_indexes() {
        let migration = MIGRATOR
            .iter()
            .find(|migration| migration.version == 20261202100000)
            .unwrap();
        for statement in [
            "CREATE TABLE usage_events",
            "ON usage_events (tenant_id, created_at DESC)",
            "ON usage_events (tenant_id, model, created_at DESC)",
            "ON agent_steps (run_id, tool_name, created_at DESC) WHERE tool_name IS NOT NULL",
        ] {
            assert!(migration.sql.contains(statement));
        }
    }

    #[test]
    fn embedded_migrations_include_semantic_cache_and_tenant_epoch() {
        let migration = MIGRATOR
            .iter()
            .find(|m| m.description == "add semantic cache")
            .expect("semantic cache migration must be embedded");

        assert!(migration.sql.contains("CREATE TABLE semantic_cache"));
        assert!(migration.sql.contains("vector(1536) NOT NULL"));
        assert!(migration.sql.contains("idx_semantic_cache_embedding_hnsw"));
        assert!(
            migration
                .sql
                .contains("USING hnsw (embedding vector_cosine_ops)")
        );
        assert!(migration.sql.contains(
            "ALTER TABLE tenants ADD COLUMN kb_epoch BIGINT NOT NULL DEFAULT 1 CHECK (kb_epoch >= 1)"
        ));
    }

    #[test]
    fn embedded_migrations_include_business_table_tenant_foreign_keys() {
        let migration = MIGRATOR
            .iter()
            .find(|m| m.description == "add tenant id to business tables")
            .expect("business table tenant migration must be embedded");

        for table in [
            "conversations",
            "document_chunks",
            "agent_runs",
            "user_memories",
        ] {
            assert!(migration.sql.contains(&format!(
                "ALTER TABLE {table} ADD COLUMN tenant_id UUID NOT NULL DEFAULT \
                 '00000000-0000-0000-0000-000000000000' REFERENCES tenants(id) ON DELETE CASCADE"
            )));
        }
    }

    #[test]
    fn embedded_migrations_include_pgvector_and_fulltext_gin() {
        let pgvector_migration = MIGRATOR
            .iter()
            .find(|m| m.description.contains("pgvector"))
            .expect("pgvector migration must be embedded in MIGRATOR");

        assert!(
            pgvector_migration
                .sql
                .contains("CREATE EXTENSION IF NOT EXISTS vector"),
            "migration must enable pgvector extension"
        );
        assert!(
            pgvector_migration
                .sql
                .contains("CREATE TABLE document_chunks"),
            "migration must create document_chunks table"
        );
        assert!(
            pgvector_migration.sql.contains("vector(1536)"),
            "migration must declare 1536-dim vector column"
        );
        assert!(
            pgvector_migration
                .sql
                .contains("USING hnsw (embedding vector_cosine_ops)"),
            "migration must create cosine HNSW index"
        );

        let fulltext_migration = MIGRATOR
            .iter()
            .find(|m| m.description.contains("fulltext"))
            .expect("full-text tsvector migration must be embedded in MIGRATOR");
        assert!(
            fulltext_migration
                .sql
                .contains("GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED"),
            "migration must declare stored generated tsv_content column"
        );
        assert!(
            fulltext_migration.sql.contains("USING gin (tsv_content)"),
            "migration must create GIN index on tsv_content"
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn pgvector_hnsw_and_fulltext_gin_indexes_are_installed(pool: PgPool) {
        let has_vector: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(has_vector, "pgvector extension must be enabled");

        let has_hnsw_index: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                  AND indexname = 'idx_document_chunks_embedding_hnsw'
                  AND indexdef ILIKE '%USING hnsw%'
            )",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(has_hnsw_index, "HNSW index on document_chunks must exist");

        let has_gin_index: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                  AND indexname = 'idx_document_chunks_tsv_content_gin'
                  AND indexdef ILIKE '%USING gin%'
            )",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(
            has_gin_index,
            "GIN full-text index on tsv_content must exist"
        );
    }
}
