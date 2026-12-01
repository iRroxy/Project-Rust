use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{FromRow, PgPool};
use thiserror::Error;
use uuid::Uuid;

/// Built-in default tenant ID seeded by migrations for local dev and legacy compatibility.
pub const DEFAULT_TENANT_ID: Uuid = Uuid::nil();

/// Starter token grant assigned when registering a new free workspace.
pub const DEFAULT_FREE_STARTER_TOKENS: i64 = 100_000;

/// Default requests-per-minute quota for newly registered workspaces.
pub const DEFAULT_FREE_RPM_LIMIT: i32 = 30;

/// Errors returned by [`TenantRepository`].
#[derive(Debug, Error)]
pub enum TenantRepoError {
    #[error("invalid tenant input: {0}")]
    InvalidInput(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("insufficient token balance: {0}")]
    InsufficientBalance(String),

    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct TenantRecord {
    pub id: Uuid,
    pub slug: String,
    pub name: String,
    pub plan_tier: String,
    pub token_balance: i64,
    pub rpm_limit: i32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct UserRecord {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub email: String,
    #[serde(skip_serializing)]
    pub password_hash: String,
    pub role: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ApiKeyRecord {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub user_id: Uuid,
    pub name: String,
    pub key_prefix: String,
    pub revoked_at: Option<DateTime<Utc>>,
    pub last_used_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ApiKeyAuthRecord {
    pub key_id: Uuid,
    pub tenant_id: Uuid,
    pub user_id: Uuid,
    pub email: String,
    pub role: String,
    pub plan_tier: String,
    pub rpm_limit: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct TokenLedgerEntry {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub user_id: Option<Uuid>,
    pub entry_type: String,
    pub delta: i64,
    pub balance_after: i64,
    pub reference_id: Option<String>,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantSignupResult {
    pub tenant: TenantRecord,
    pub user: UserRecord,
    pub initial_ledger: TokenLedgerEntry,
}

pub struct TenantRepository;

fn map_sqlx_err(err: sqlx::Error, conflict_context: &str) -> TenantRepoError {
    if let sqlx::Error::Database(ref db_err) = err
        && db_err.code().as_deref() == Some("23505")
    {
        return TenantRepoError::Conflict(conflict_context.to_string());
    }
    TenantRepoError::Database(err)
}

fn normalize_email(raw: &str) -> Result<String, TenantRepoError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || !trimmed.contains('@') || trimmed.len() > 254 {
        return Err(TenantRepoError::InvalidInput(
            "email must be a valid non-empty address".to_string(),
        ));
    }
    Ok(trimmed)
}

fn normalize_non_empty(raw: &str, field: &str, max_len: usize) -> Result<String, TenantRepoError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TenantRepoError::InvalidInput(format!(
            "{field} cannot be empty"
        )));
    }
    if trimmed.len() > max_len {
        return Err(TenantRepoError::InvalidInput(format!(
            "{field} exceeds maximum length of {max_len}"
        )));
    }
    Ok(trimmed.to_string())
}

impl TenantRepository {
    /// Atomically creates a workspace tenant, its owner user, and initial token grant ledger entry.
    pub async fn create_tenant_with_owner(
        pool: &PgPool,
        tenant_name: &str,
        slug: &str,
        email: &str,
        password_hash: &str,
        starter_tokens: i64,
    ) -> Result<TenantSignupResult, TenantRepoError> {
        let tenant_name = normalize_non_empty(tenant_name, "tenant_name", 120)?;
        let slug = normalize_non_empty(slug, "slug", 80)?.to_ascii_lowercase();
        let email = normalize_email(email)?;
        let password_hash = normalize_non_empty(password_hash, "password_hash", 512)?;
        if starter_tokens < 0 {
            return Err(TenantRepoError::InvalidInput(
                "starter_tokens must be non-negative".to_string(),
            ));
        }

        let mut tx = pool.begin().await?;

        let tenant = sqlx::query_as::<_, TenantRecord>(
            r#"
            INSERT INTO tenants (slug, name, plan_tier, token_balance, rpm_limit)
            VALUES ($1, $2, 'free', $3, $4)
            RETURNING id, slug, name, plan_tier, token_balance, rpm_limit, created_at, updated_at
            "#,
        )
        .bind(&slug)
        .bind(&tenant_name)
        .bind(starter_tokens)
        .bind(DEFAULT_FREE_RPM_LIMIT)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| map_sqlx_err(err, "workspace slug already exists"))?;

        let user = sqlx::query_as::<_, UserRecord>(
            r#"
            INSERT INTO users (tenant_id, email, password_hash, role)
            VALUES ($1, $2, $3, 'owner')
            RETURNING id, tenant_id, email, password_hash, role, created_at, updated_at
            "#,
        )
        .bind(tenant.id)
        .bind(&email)
        .bind(&password_hash)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| map_sqlx_err(err, "an account with this email already exists"))?;

        let reference_id = format!("signup:{}", tenant.id);
        let initial_ledger = sqlx::query_as::<_, TokenLedgerEntry>(
            r#"
            INSERT INTO token_ledger (tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata)
            VALUES ($1, $2, 'grant', $3, $3, $4, $5)
            RETURNING id, tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata, created_at
            "#,
        )
        .bind(tenant.id)
        .bind(user.id)
        .bind(starter_tokens)
        .bind(reference_id)
        .bind(serde_json::json!({ "reason": "starter_grant" }))
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;

        Ok(TenantSignupResult {
            tenant,
            user,
            initial_ledger,
        })
    }

    pub async fn get_tenant(
        pool: &PgPool,
        tenant_id: Uuid,
    ) -> Result<Option<TenantRecord>, TenantRepoError> {
        let row = sqlx::query_as::<_, TenantRecord>(
            r#"
            SELECT id, slug, name, plan_tier, token_balance, rpm_limit, created_at, updated_at
            FROM tenants
            WHERE id = $1
            "#,
        )
        .bind(tenant_id)
        .fetch_optional(pool)
        .await?;
        Ok(row)
    }

    pub async fn get_user_by_email(
        pool: &PgPool,
        email: &str,
    ) -> Result<Option<UserRecord>, TenantRepoError> {
        let normalized = email.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return Ok(None);
        }
        let row = sqlx::query_as::<_, UserRecord>(
            r#"
            SELECT id, tenant_id, email, password_hash, role, created_at, updated_at
            FROM users
            WHERE email = $1
            "#,
        )
        .bind(normalized)
        .fetch_optional(pool)
        .await?;
        Ok(row)
    }

    pub async fn get_user_by_id(
        pool: &PgPool,
        user_id: Uuid,
    ) -> Result<Option<UserRecord>, TenantRepoError> {
        let row = sqlx::query_as::<_, UserRecord>(
            r#"
            SELECT id, tenant_id, email, password_hash, role, created_at, updated_at
            FROM users
            WHERE id = $1
            "#,
        )
        .bind(user_id)
        .fetch_optional(pool)
        .await?;
        Ok(row)
    }

    pub async fn add_user_to_tenant(
        pool: &PgPool,
        tenant_id: Uuid,
        email: &str,
        password_hash: &str,
        role: &str,
    ) -> Result<UserRecord, TenantRepoError> {
        let email = normalize_email(email)?;
        let password_hash = normalize_non_empty(password_hash, "password_hash", 512)?;
        let role = role.trim().to_ascii_lowercase();
        if role != "admin" && role != "member" {
            return Err(TenantRepoError::InvalidInput(
                "member role must be 'admin' or 'member'".to_string(),
            ));
        }

        let row = sqlx::query_as::<_, UserRecord>(
            r#"
            INSERT INTO users (tenant_id, email, password_hash, role)
            VALUES ($1, $2, $3, $4)
            RETURNING id, tenant_id, email, password_hash, role, created_at, updated_at
            "#,
        )
        .bind(tenant_id)
        .bind(&email)
        .bind(&password_hash)
        .bind(&role)
        .fetch_one(pool)
        .await
        .map_err(|err| map_sqlx_err(err, "an account with this email already exists"))?;

        Ok(row)
    }

    pub async fn list_tenant_users(
        pool: &PgPool,
        tenant_id: Uuid,
    ) -> Result<Vec<UserRecord>, TenantRepoError> {
        let rows = sqlx::query_as::<_, UserRecord>(
            r#"
            SELECT id, tenant_id, email, password_hash, role, created_at, updated_at
            FROM users
            WHERE tenant_id = $1
            ORDER BY created_at ASC
            "#,
        )
        .bind(tenant_id)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }

    pub async fn create_api_key(
        pool: &PgPool,
        tenant_id: Uuid,
        user_id: Uuid,
        name: &str,
        key_prefix: &str,
        key_hash: &str,
    ) -> Result<ApiKeyRecord, TenantRepoError> {
        let name = normalize_non_empty(name, "api_key_name", 100)?;
        let key_prefix = normalize_non_empty(key_prefix, "key_prefix", 32)?;
        let key_hash = normalize_non_empty(key_hash, "key_hash", 128)?;

        let row = sqlx::query_as::<_, ApiKeyRecord>(
            r#"
            INSERT INTO api_keys (tenant_id, user_id, name, key_prefix, key_hash)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id, tenant_id, user_id, name, key_prefix, revoked_at, last_used_at, created_at
            "#,
        )
        .bind(tenant_id)
        .bind(user_id)
        .bind(name)
        .bind(key_prefix)
        .bind(key_hash)
        .fetch_one(pool)
        .await
        .map_err(|err| map_sqlx_err(err, "api key hash collision"))?;

        Ok(row)
    }

    pub async fn list_api_keys(
        pool: &PgPool,
        tenant_id: Uuid,
    ) -> Result<Vec<ApiKeyRecord>, TenantRepoError> {
        let rows = sqlx::query_as::<_, ApiKeyRecord>(
            r#"
            SELECT id, tenant_id, user_id, name, key_prefix, revoked_at, last_used_at, created_at
            FROM api_keys
            WHERE tenant_id = $1
            ORDER BY created_at DESC
            "#,
        )
        .bind(tenant_id)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }

    /// Revokes an API key only if it belongs to `tenant_id` and has not already been revoked.
    pub async fn revoke_api_key(
        pool: &PgPool,
        tenant_id: Uuid,
        key_id: Uuid,
    ) -> Result<bool, TenantRepoError> {
        let result = sqlx::query(
            r#"
            UPDATE api_keys
            SET revoked_at = NOW()
            WHERE id = $1
              AND tenant_id = $2
              AND revoked_at IS NULL
            "#,
        )
        .bind(key_id)
        .bind(tenant_id)
        .execute(pool)
        .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Looks up an active (non-revoked) API key by hash and stamps `last_used_at`.
    pub async fn authenticate_api_key_hash(
        pool: &PgPool,
        key_hash: &str,
    ) -> Result<Option<ApiKeyAuthRecord>, TenantRepoError> {
        let trimmed = key_hash.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }

        let row = sqlx::query_as::<_, ApiKeyAuthRecord>(
            r#"
            WITH matched AS (
                UPDATE api_keys
                SET last_used_at = NOW()
                WHERE key_hash = $1
                  AND revoked_at IS NULL
                RETURNING id AS key_id, tenant_id, user_id
            )
            SELECT
                m.key_id,
                m.tenant_id,
                m.user_id,
                u.email,
                u.role,
                t.plan_tier,
                t.rpm_limit
            FROM matched m
            INNER JOIN users u ON u.id = m.user_id AND u.tenant_id = m.tenant_id
            INNER JOIN tenants t ON t.id = m.tenant_id
            "#,
        )
        .bind(trimmed)
        .fetch_optional(pool)
        .await?;

        Ok(row)
    }

    pub async fn list_ledger(
        pool: &PgPool,
        tenant_id: Uuid,
        limit: i64,
    ) -> Result<Vec<TokenLedgerEntry>, TenantRepoError> {
        let clamped = limit.clamp(1, 200);
        let rows = sqlx::query_as::<_, TokenLedgerEntry>(
            r#"
            SELECT id, tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata, created_at
            FROM token_ledger
            WHERE tenant_id = $1
            ORDER BY created_at DESC
            LIMIT $2
            "#,
        )
        .bind(tenant_id)
        .bind(clamped)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_migrations_include_multitenant_auth_and_billing() {
        let migration = crate::MIGRATOR
            .iter()
            .find(|m| m.description.contains("multitenant auth and billing"))
            .expect("multitenant auth and billing migration must be embedded in MIGRATOR");
        assert!(migration.sql.contains("CREATE TABLE tenants"));
        assert!(migration.sql.contains("CREATE TABLE users"));
        assert!(migration.sql.contains("CREATE TABLE api_keys"));
        assert!(migration.sql.contains("CREATE TABLE token_ledger"));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn tenant_repository_signup_api_key_lifecycle_and_isolation(pool: PgPool) {
        let default_tenant = TenantRepository::get_tenant(&pool, DEFAULT_TENANT_ID)
            .await
            .unwrap()
            .expect("default tenant must be seeded by migration");
        assert_eq!(default_tenant.slug, "default");
        assert_eq!(default_tenant.plan_tier, "pro");

        let signup_a = TenantRepository::create_tenant_with_owner(
            &pool,
            "Acme Labs",
            "acme-labs",
            "Owner@Acme.dev",
            "$argon2id$hash-a",
            DEFAULT_FREE_STARTER_TOKENS,
        )
        .await
        .unwrap();
        assert_eq!(signup_a.tenant.token_balance, DEFAULT_FREE_STARTER_TOKENS);
        assert_eq!(signup_a.user.email, "owner@acme.dev");
        assert_eq!(signup_a.user.role, "owner");
        assert_eq!(signup_a.initial_ledger.entry_type, "grant");
        assert_eq!(
            signup_a.initial_ledger.balance_after,
            DEFAULT_FREE_STARTER_TOKENS
        );

        let dup = TenantRepository::create_tenant_with_owner(
            &pool,
            "Other Labs",
            "other-labs",
            "owner@acme.dev",
            "$argon2id$hash-dup",
            DEFAULT_FREE_STARTER_TOKENS,
        )
        .await;
        assert!(matches!(dup, Err(TenantRepoError::Conflict(_))));

        let signup_b = TenantRepository::create_tenant_with_owner(
            &pool,
            "Beta Corp",
            "beta-corp",
            "beta@corp.dev",
            "$argon2id$hash-b",
            50_000,
        )
        .await
        .unwrap();

        let key = TenantRepository::create_api_key(
            &pool,
            signup_a.tenant.id,
            signup_a.user.id,
            "CI Runner",
            "sk_live_abcd1234",
            "hash_deadbeef_01",
        )
        .await
        .unwrap();

        let auth = TenantRepository::authenticate_api_key_hash(&pool, "hash_deadbeef_01")
            .await
            .unwrap()
            .expect("active key must authenticate");
        assert_eq!(auth.tenant_id, signup_a.tenant.id);
        assert_eq!(auth.user_id, signup_a.user.id);
        assert_eq!(auth.email, "owner@acme.dev");
        assert_eq!(auth.rpm_limit, DEFAULT_FREE_RPM_LIMIT);

        // Tenant B cannot revoke Tenant A's key.
        assert!(
            !TenantRepository::revoke_api_key(&pool, signup_b.tenant.id, key.id)
                .await
                .unwrap()
        );

        assert!(
            TenantRepository::revoke_api_key(&pool, signup_a.tenant.id, key.id)
                .await
                .unwrap()
        );
        assert!(
            TenantRepository::authenticate_api_key_hash(&pool, "hash_deadbeef_01")
                .await
                .unwrap()
                .is_none()
        );

        let ledger = TenantRepository::list_ledger(&pool, signup_a.tenant.id, 10)
            .await
            .unwrap();
        assert_eq!(ledger.len(), 1);
    }
}
