use crate::models::{ChatHistoryMessage, Message};
use sqlx::PgPool;
use uuid::Uuid;

#[derive(sqlx::FromRow)]
pub struct ClientChatTurn {
    pub id: Uuid,
    pub content: String,
    pub in_progress: bool,
    pub reply_message_id: Option<Uuid>,
}

pub async fn get_client_chat_turn(
    pool: &PgPool,
    conversation_id: Uuid,
    client_message_id: Uuid,
) -> Result<Option<ClientChatTurn>, sqlx::Error> {
    sqlx::query_as(
        "SELECT id, content, COALESCE(reply_attempt_expires_at > now(), false) AS in_progress,
                reply_message_id
         FROM messages
         WHERE id = encode(substring(sha256(uuid_send($1) || uuid_send($2)) for 16), 'hex')::uuid
           AND conversation_id = $1 AND role = 'user'
           AND rag_metadata->>'client_message_id' = $2::uuid::text",
    )
    .bind(conversation_id)
    .bind(client_message_id)
    .fetch_optional(pool)
    .await
}

pub async fn get_message(pool: &PgPool, id: Uuid) -> Result<Message, sqlx::Error> {
    sqlx::query_as(
        "SELECT id, conversation_id, role, content, token_count, created_at, rag_metadata
         FROM messages WHERE id = $1",
    )
    .bind(id)
    .fetch_one(pool)
    .await
}

/// One client submission key per conversation. The scoped hash keeps client
/// keys out of the global message ID namespace without a schema change.
pub async fn insert_user_message_once(
    pool: &PgPool,
    conversation_id: Uuid,
    client_message_id: Uuid,
    content: &str,
) -> Result<Option<Message>, sqlx::Error> {
    sqlx::query_as::<_, Message>(
        "INSERT INTO messages (id, conversation_id, role, content, rag_metadata)
         VALUES (encode(substring(sha256(uuid_send($1) || uuid_send($2)) for 16), 'hex')::uuid,
                 $1, 'user', $3, jsonb_build_object('client_message_id', $2))
         ON CONFLICT (id) DO NOTHING
         RETURNING id, conversation_id, role, content, token_count, created_at, rag_metadata",
    )
    .bind(conversation_id)
    .bind(client_message_id)
    .bind(content)
    .fetch_optional(pool)
    .await
}

/// Keep the claim longer than the HTTP handler's 120-second deadline so a
/// process exit can be recovered without overlapping an active request.
pub async fn claim_chat_reply(
    pool: &PgPool,
    user_message_id: Uuid,
    attempt_id: Uuid,
) -> Result<bool, sqlx::Error> {
    let result = sqlx::query(
        "UPDATE messages SET reply_attempt_id = $2, reply_attempt_expires_at = now() + interval '3 minutes'
         WHERE id = $1 AND reply_message_id IS NULL
           AND (reply_attempt_expires_at IS NULL OR reply_attempt_expires_at <= now())",
    )
    .bind(user_message_id)
    .bind(attempt_id)
    .execute(pool)
    .await?;
    Ok(result.rows_affected() == 1)
}

pub async fn release_chat_reply(
    pool: &PgPool,
    user_message_id: Uuid,
    attempt_id: Uuid,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE messages SET reply_attempt_id = NULL, reply_attempt_expires_at = NULL
         WHERE id = $1 AND reply_attempt_id = $2",
    )
    .bind(user_message_id)
    .bind(attempt_id)
    .execute(pool)
    .await?;
    Ok(())
}

/// Save the reply and link it to the original question in one transaction.
pub async fn save_claimed_chat_reply(
    pool: &PgPool,
    user_message_id: Uuid,
    attempt_id: Uuid,
    content: &str,
    metadata: &serde_json::Value,
) -> Result<Option<Message>, sqlx::Error> {
    let mut tx = pool.begin().await?;
    let conversation_id = sqlx::query_scalar::<_, Uuid>(
        "SELECT conversation_id FROM messages WHERE id = $1 AND reply_attempt_id = $2 FOR UPDATE",
    )
    .bind(user_message_id)
    .bind(attempt_id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(conversation_id) = conversation_id else {
        return Ok(None);
    };
    let reply = save_message_with_metadata(
        &mut *tx,
        conversation_id,
        "assistant",
        content,
        None,
        Some(metadata),
    )
    .await?;
    sqlx::query(
        "UPDATE messages SET reply_message_id = $2, reply_attempt_id = NULL, reply_attempt_expires_at = NULL
         WHERE id = $1",
    )
    .bind(user_message_id)
    .bind(reply.id)
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(Some(reply))
}

pub async fn save_message(
    pool: &PgPool,
    conversation_id: Uuid,
    role: &str,
    content: &str,
    token_count: Option<i32>,
) -> Result<Message, sqlx::Error> {
    save_message_with_metadata(pool, conversation_id, role, content, token_count, None).await
}

pub async fn save_message_with_metadata<'e>(
    executor: impl sqlx::PgExecutor<'e>,
    conversation_id: Uuid,
    role: &str,
    content: &str,
    token_count: Option<i32>,
    rag_metadata: Option<&serde_json::Value>,
) -> Result<Message, sqlx::Error> {
    sqlx::query_as!(
        Message,
        r#"
        INSERT INTO messages (conversation_id, role, content, token_count, rag_metadata)
        VALUES ($1, $2, $3, $4, $5)
        RETURNING id, conversation_id, role, content, token_count, created_at, rag_metadata
        "#,
        conversation_id,
        role,
        content,
        token_count,
        rag_metadata
    )
    .fetch_one(executor)
    .await
}

/// Returns the latest messages in ascending (created_at, id) order.
/// UUID breaks timestamp ties deterministically, not by insertion order.
pub async fn get_recent_messages(
    pool: &PgPool,
    conversation_id: Uuid,
    limit: i64,
) -> Result<Vec<Message>, sqlx::Error> {
    let mut message = sqlx::query_as!(
        Message,
        r#"
        SELECT id, conversation_id, role, content, token_count, created_at, rag_metadata
        FROM messages
        WHERE conversation_id = $1
        ORDER BY created_at DESC, id DESC
        LIMIT $2
        "#,
        conversation_id,
        limit
    )
    .fetch_all(pool)
    .await?;
    message.reverse();
    Ok(message)
}

/// Lightweight history query for LLM context assembly; omits large `rag_metadata` snapshots.
pub async fn get_recent_chat_history(
    pool: &PgPool,
    conversation_id: Uuid,
    limit: i64,
) -> Result<Vec<ChatHistoryMessage>, sqlx::Error> {
    let mut messages: Vec<ChatHistoryMessage> = sqlx::query_as(
        r#"
        SELECT id, role, content
        FROM messages
        WHERE conversation_id = $1
        ORDER BY created_at DESC, id DESC
        LIMIT $2
        "#,
    )
    .bind(conversation_id)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    messages.reverse();
    Ok(messages)
}
