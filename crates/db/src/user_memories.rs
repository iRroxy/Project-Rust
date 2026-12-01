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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_TENANT_ID, tests::create_test_tenant};

    #[sqlx::test(migrations = "../../migrations")]
    async fn user_memories_are_isolated_by_tenant(pool: PgPool) {
        let tenant_a = DEFAULT_TENANT_ID;
        let tenant_b = create_test_tenant(&pool).await;
        let scope = "shared-scope";
        let identity = "shared-model";
        let mut embedding = vec![0.0; EMBEDDING_DIMENSIONS];
        embedding[0] = 1.0;

        for (tenant, content) in [(tenant_a, "tenant A memory"), (tenant_b, "tenant B memory")] {
            archive(
                &pool,
                tenant,
                scope,
                identity,
                &[NewUserMemory {
                    kind: "preference",
                    content,
                    content_hash: "shared-content-hash",
                    embedding: &embedding,
                }],
            )
            .await
            .unwrap();
        }

        for (tenant, expected) in [(tenant_a, "tenant A memory"), (tenant_b, "tenant B memory")] {
            let rows = recall(&pool, tenant, scope, identity, &embedding, 10, 0.9)
                .await
                .unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].content, expected);
        }
    }
}
