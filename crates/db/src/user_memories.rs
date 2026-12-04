use crate::{EMBEDDING_DIMENSIONS, PgPool, format_pgvector};
use serde::Serialize;
use sqlx::{FromRow, Postgres, QueryBuilder};
use uuid::Uuid;

pub struct NewUserMemory<'a> {
    pub kind: &'a str,
    pub content: &'a str,
    pub content_hash: &'a str,
    pub embedding: &'a [f32],
}

#[derive(FromRow, Serialize)]
pub struct UserMemory {
    pub kind: String,
    pub content: String,
}

pub async fn archive(
    pool: &PgPool,
    tenant_id: Uuid,
    scope_hash: &str,
    embedding_identity: &str,
    memories: &[NewUserMemory<'_>],
) -> Result<(), crate::ChunkRepoError> {
    if memories.is_empty() {
        return Ok(());
    }
    let vectors = memories
        .iter()
        .enumerate()
        .map(|(index, memory)| format_pgvector(memory.embedding, EMBEDDING_DIMENSIONS, index))
        .collect::<Result<Vec<_>, _>>()?;
    let mut query = QueryBuilder::<Postgres>::new(
        "INSERT INTO user_memories (tenant_id, scope_hash, embedding_identity, content_hash, kind, content, embedding) ",
    );
    query.push_values(memories.iter().zip(vectors), |mut row, (memory, vector)| {
        row.push_bind(tenant_id)
            .push_bind(scope_hash)
            .push_bind(embedding_identity)
            .push_bind(memory.content_hash)
            .push_bind(memory.kind)
            .push_bind(memory.content)
            .push_bind(vector)
            .push_unseparated("::vector(1536)");
    });
    query.push(" ON CONFLICT (tenant_id, scope_hash, embedding_identity, content_hash) DO NOTHING");
    query.build().execute(pool).await?;
    Ok(())
}

pub async fn recall(
    pool: &PgPool,
    tenant_id: Uuid,
    scope_hash: &str,
    embedding_identity: &str,
    query_embedding: &[f32],
    limit: i64,
    min_similarity: f64,
) -> Result<Vec<UserMemory>, crate::ChunkRepoError> {
    let vector = format_pgvector(query_embedding, EMBEDDING_DIMENSIONS, 0)?;
    // The primary key narrows the exact cosine search to one tenant, scope, and model.
    let rows = sqlx::query_as(
        "SELECT kind, content FROM user_memories \
         WHERE tenant_id = $1 AND scope_hash = $2 AND embedding_identity = $3 \
           AND (embedding <=> $4::vector(1536)) <= $5 \
         ORDER BY embedding <=> $4::vector(1536), created_at DESC, content_hash \
         LIMIT $6",
    )
    .bind(tenant_id)
    .bind(scope_hash)
    .bind(embedding_identity)
    .bind(vector)
    .bind(1.0 - min_similarity)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}
