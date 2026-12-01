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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_TENANT_ID, tests::create_test_tenant};

    #[sqlx::test(migrations = "../../migrations")]
    async fn create_list_delete(pool: PgPool) {
        let tenant = DEFAULT_TENANT_ID;
        let created = create_conversation(&pool, tenant, Some("hello"))
            .await
            .unwrap();
        assert_eq!(created.tenant_id, tenant);
        assert_eq!(created.title.as_deref(), Some("hello"));

        let untitled = create_conversation(&pool, tenant, None).await.unwrap();
        assert!(untitled.title.is_none());

        let all = list_conversations(&pool, tenant).await.unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, untitled.id);

        assert!(
            delete_conversation(&pool, tenant, created.id)
                .await
                .unwrap()
        );
        assert!(
            !delete_conversation(&pool, tenant, created.id)
                .await
                .unwrap()
        );
        assert_eq!(list_conversations(&pool, tenant).await.unwrap().len(), 1);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn conversations_are_isolated_by_tenant(pool: PgPool) {
        let tenant_a = crate::DEFAULT_TENANT_ID;
        let tenant_b = create_test_tenant(&pool).await;
        let a = create_conversation(&pool, tenant_a, Some("A"))
            .await
            .unwrap();
        let b = create_conversation(&pool, tenant_b, Some("B"))
            .await
            .unwrap();

        let listed = list_conversations(&pool, tenant_b).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, b.id);
        assert_eq!(listed[0].tenant_id, tenant_b);
        assert!(
            get_conversation(&pool, tenant_b, a.id)
                .await
                .unwrap()
                .is_none()
        );
        assert!(!delete_conversation(&pool, tenant_b, a.id).await.unwrap());
        assert_eq!(
            get_conversation(&pool, tenant_a, a.id)
                .await
                .unwrap()
                .unwrap()
                .id,
            a.id
        );
    }
}
