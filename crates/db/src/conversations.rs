use crate::models::Conversation;
use sqlx::PgPool;
use uuid::Uuid;

pub async fn create_conversation(
    pool: &PgPool,
    tenant_id: Uuid,
    title: Option<&str>,
) -> Result<Conversation, sqlx::Error> {
    sqlx::query_as::<_, Conversation>(
        r#"
        INSERT INTO conversations (tenant_id, title)
        VALUES ($1, $2)
        RETURNING id, tenant_id, title, created_at
        "#,
    )
    .bind(tenant_id)
    .bind(title)
    .fetch_one(pool)
    .await
}
pub async fn list_conversations(
    pool: &PgPool,
    tenant_id: Uuid,
) -> Result<Vec<Conversation>, sqlx::Error> {
    sqlx::query_as::<_, Conversation>(
        r#"
        SELECT id, tenant_id, title, created_at
        FROM conversations
        WHERE tenant_id = $1
        ORDER BY created_at DESC
        "#,
    )
    .bind(tenant_id)
    .fetch_all(pool)
    .await
}

pub async fn get_conversation(
    pool: &PgPool,
    tenant_id: Uuid,
    id: Uuid,
) -> Result<Option<Conversation>, sqlx::Error> {
    sqlx::query_as::<_, Conversation>(
        "SELECT id, tenant_id, title, created_at FROM conversations WHERE tenant_id = $1 AND id = $2",
    )
    .bind(tenant_id)
    .bind(id)
    .fetch_optional(pool)
    .await
}
pub async fn delete_conversation(
    pool: &PgPool,
    tenant_id: Uuid,
    id: Uuid,
) -> Result<bool, sqlx::Error> {
    let result = sqlx::query("DELETE FROM conversations WHERE tenant_id = $1 AND id = $2")
        .bind(tenant_id)
        .bind(id)
        .execute(pool)
        .await?;
    Ok(result.rows_affected() > 0)
}
