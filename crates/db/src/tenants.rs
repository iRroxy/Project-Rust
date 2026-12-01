use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{FromRow, PgConnection, PgPool, Postgres, Transaction};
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
pub struct TokenSettlementResult {
    pub commit_entry: TokenLedgerEntry,
    pub refund_entry: Option<TokenLedgerEntry>,
    pub reserved_tokens: i64,
    pub actual_tokens: i64,
    pub refunded_tokens: i64,
    pub extra_charged_tokens: i64,
    pub balance_after: i64,
}

impl TokenSettlementResult {
    fn from_entries(
        commit_entry: TokenLedgerEntry,
        refund_entry: Option<TokenLedgerEntry>,
        reserved_tokens: i64,
        actual_tokens: i64,
    ) -> Self {
        Self {
            reserved_tokens,
            actual_tokens,
            refunded_tokens: refund_entry.as_ref().map_or(0, |entry| entry.delta),
            extra_charged_tokens: -commit_entry.delta,
            balance_after: commit_entry.balance_after,
            commit_entry,
            refund_entry,
        }
    }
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

struct LedgerReservation<'a> {
    tenant_id: Uuid,
    user_id: Option<Uuid>,
    reference_id: &'a str,
}

#[derive(Default)]
struct ReservationEntries {
    reserve: Option<TokenLedgerEntry>,
    commit: Option<TokenLedgerEntry>,
    refund: Option<TokenLedgerEntry>,
}

impl ReservationEntries {
    fn reserved_tokens(&self, reference_id: &str) -> Result<i64, TenantRepoError> {
        self.reserve
            .as_ref()
            .map(|entry| -entry.delta)
            .ok_or_else(|| {
                TenantRepoError::NotFound(format!("reservation {reference_id} not found"))
            })
    }
}

impl<'a> LedgerReservation<'a> {
    fn new(
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        reference_id: &'a str,
    ) -> Result<Self, TenantRepoError> {
        let reference_id = reference_id.trim();
        if reference_id.is_empty() || reference_id.chars().count() > 128 {
            return Err(TenantRepoError::InvalidInput(
                "reference_id must be between 1 and 128 characters".to_string(),
            ));
        }
        Ok(Self {
            tenant_id,
            user_id,
            reference_id,
        })
    }

    fn for_reserve(
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        reference_id: &'a str,
        amount: i64,
    ) -> Result<Self, TenantRepoError> {
        if amount <= 0 {
            return Err(TenantRepoError::InvalidInput(
                "reservation amount must be positive".to_string(),
            ));
        }
        Self::new(tenant_id, user_id, reference_id)
    }

    async fn reserve(
        &self,
        tx: &mut PgConnection,
        amount: i64,
        metadata: Value,
    ) -> Result<TokenLedgerEntry, TenantRepoError> {
        let current_balance = self.lock_balance(tx).await?;
        if let Some(existing) = self.entries(tx).await?.reserve {
            if existing.delta != -amount {
                return Err(TenantRepoError::Conflict(
                    "reservation amount differs from the original".to_string(),
                ));
            }
            return Ok(existing);
        }
        if current_balance < amount {
            return Err(TenantRepoError::InsufficientBalance(format!(
                "insufficient token balance: required {amount}, available {current_balance}"
            )));
        }
        let balance_after = self.update_balance(tx, -amount).await?;
        Ok(self
            .insert(tx, "reserve", -amount, balance_after, metadata)
            .await?)
    }

    async fn lock_balance(&self, tx: &mut PgConnection) -> Result<i64, TenantRepoError> {
        sqlx::query_scalar("SELECT token_balance FROM tenants WHERE id = $1 FOR UPDATE")
            .bind(self.tenant_id)
            .fetch_optional(tx)
            .await?
            .ok_or_else(|| {
                TenantRepoError::NotFound(format!("tenant {} not found", self.tenant_id))
            })
    }

    async fn entries(&self, tx: &mut PgConnection) -> Result<ReservationEntries, sqlx::Error> {
        let rows = sqlx::query_as::<_, TokenLedgerEntry>(
            "SELECT id, tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata, created_at
             FROM token_ledger
             WHERE tenant_id = $1 AND reference_id = $2 AND entry_type IN ('reserve', 'commit', 'refund')",
        )
        .bind(self.tenant_id)
        .bind(self.reference_id)
        .fetch_all(tx)
        .await?;
        let mut entries = ReservationEntries::default();
        for entry in rows {
            match entry.entry_type.as_str() {
                "reserve" => entries.reserve = Some(entry),
                "commit" => entries.commit = Some(entry),
                "refund" => entries.refund = Some(entry),
                _ => unreachable!("query only selects reservation entries"),
            }
        }
        Ok(entries)
    }

    async fn update_balance(&self, tx: &mut PgConnection, delta: i64) -> Result<i64, sqlx::Error> {
        sqlx::query_scalar(
            "UPDATE tenants SET token_balance = token_balance + $1, updated_at = NOW()
             WHERE id = $2 RETURNING token_balance",
        )
        .bind(delta)
        .bind(self.tenant_id)
        .fetch_one(tx)
        .await
    }

    async fn insert(
        &self,
        tx: &mut PgConnection,
        entry_type: &str,
        delta: i64,
        balance_after: i64,
        metadata: Value,
    ) -> Result<TokenLedgerEntry, sqlx::Error> {
        sqlx::query_as(
            "INSERT INTO token_ledger (tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata)
             VALUES ($1, $2, $3, $4, $5, $6, $7)
             RETURNING id, tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata, created_at",
        )
        .bind(self.tenant_id)
        .bind(self.user_id)
        .bind(entry_type)
        .bind(delta)
        .bind(balance_after)
        .bind(self.reference_id)
        .bind(metadata)
        .fetch_one(tx)
        .await
    }
}

fn merge_metadata(mut metadata: Value, fields: Value) -> Value {
    if !metadata.is_object() {
        metadata = json!({ "request_metadata": metadata });
    }
    if let (Value::Object(metadata), Value::Object(fields)) = (&mut metadata, fields) {
        metadata.extend(fields);
    }
    metadata
}

impl TenantRepository {
    pub async fn reserve_tokens(
        pool: &PgPool,
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        amount: i64,
        reference_id: &str,
        metadata: Value,
    ) -> Result<TokenLedgerEntry, TenantRepoError> {
        let reservation = LedgerReservation::for_reserve(tenant_id, user_id, reference_id, amount)?;
        let mut tx = pool.begin().await?;
        let entry = reservation.reserve(&mut tx, amount, metadata).await?;
        tx.commit().await?;
        Ok(entry)
    }

    /// Reserve funds as part of a larger transaction, such as an approval decision.
    pub async fn reserve_tokens_on(
        tx: &mut Transaction<'_, Postgres>,
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        amount: i64,
        reference_id: &str,
        metadata: Value,
    ) -> Result<TokenLedgerEntry, TenantRepoError> {
        let reservation = LedgerReservation::for_reserve(tenant_id, user_id, reference_id, amount)?;
        reservation.reserve(tx, amount, metadata).await
    }

    pub async fn commit_tokens(
        pool: &PgPool,
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        actual_tokens: i64,
        reference_id: &str,
        metadata: Value,
    ) -> Result<TokenSettlementResult, TenantRepoError> {
        if actual_tokens < 0 {
            return Err(TenantRepoError::InvalidInput(
                "actual_tokens must be non-negative".to_string(),
            ));
        }
        let reservation = LedgerReservation::new(tenant_id, user_id, reference_id)?;
        let mut tx = pool.begin().await?;
        let current_balance = reservation.lock_balance(&mut tx).await?;
        let entries = reservation.entries(&mut tx).await?;
        let reserved = entries.reserved_tokens(reservation.reference_id)?;
        if let Some(commit) = entries.commit {
            if commit.metadata["actual_tokens"].as_i64() != Some(actual_tokens) {
                return Err(TenantRepoError::Conflict(
                    "actual token count differs from the original settlement".to_string(),
                ));
            }
            tx.commit().await?;
            return Ok(TokenSettlementResult::from_entries(
                commit,
                entries.refund,
                reserved,
                actual_tokens,
            ));
        }
        if entries.refund.is_some() {
            return Err(TenantRepoError::Conflict(
                "reservation has already been refunded".to_string(),
            ));
        }

        let refund_amount = (reserved - actual_tokens).max(0);
        let overflow = (actual_tokens - reserved).max(0);
        let extra_charge = overflow.min(current_balance);
        let balance_delta = refund_amount - extra_charge;
        let balance_after = if balance_delta == 0 {
            current_balance
        } else {
            reservation.update_balance(&mut tx, balance_delta).await?
        };
        let refund = if refund_amount > 0 {
            Some(
                reservation
                    .insert(
                        &mut tx,
                        "refund",
                        refund_amount,
                        balance_after,
                        json!({
                            "reason": "unused_reserve_settlement",
                            "reserved_tokens": reserved,
                            "actual_tokens": actual_tokens,
                            "refunded_tokens": refund_amount,
                        }),
                    )
                    .await?,
            )
        } else {
            None
        };
        let commit = reservation
            .insert(
                &mut tx,
                "commit",
                -extra_charge,
                balance_after,
                merge_metadata(
                    metadata,
                    json!({
                        "reserved_tokens": reserved,
                        "actual_tokens": actual_tokens,
                        "refunded_tokens": refund_amount,
                        "extra_charged_tokens": extra_charge,
                        "unbilled_overflow": overflow - extra_charge,
                    }),
                ),
            )
            .await?;
        tx.commit().await?;
        Ok(TokenSettlementResult::from_entries(
            commit,
            refund,
            reserved,
            actual_tokens,
        ))
    }

    pub async fn refund_tokens(
        pool: &PgPool,
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        reference_id: &str,
        metadata: Value,
    ) -> Result<TokenLedgerEntry, TenantRepoError> {
        let reservation = LedgerReservation::new(tenant_id, user_id, reference_id)?;
        let mut tx = pool.begin().await?;
        reservation.lock_balance(&mut tx).await?;
        let entries = reservation.entries(&mut tx).await?;
        let reserved = entries.reserved_tokens(reservation.reference_id)?;
        if entries.commit.is_some() {
            return Err(TenantRepoError::Conflict(
                "reservation has already been committed".to_string(),
            ));
        }
        if let Some(refund) = entries.refund {
            tx.commit().await?;
            return Ok(refund);
        }
        let balance_after = reservation.update_balance(&mut tx, reserved).await?;
        let refund = reservation
            .insert(
                &mut tx,
                "refund",
                reserved,
                balance_after,
                merge_metadata(
                    metadata,
                    json!({
                        "reserved_tokens": reserved,
                    }),
                ),
            )
            .await?;
        tx.commit().await?;
        Ok(refund)
    }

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

    async fn billing_tenant(pool: &PgPool, balance: i64) -> Uuid {
        TenantRepository::create_tenant_with_owner(
            pool,
            "Billing test",
            "billing-test",
            "billing@example.test",
            "test-hash",
            balance,
        )
        .await
        .unwrap()
        .tenant
        .id
    }

    async fn assert_balance(pool: &PgPool, tenant_id: Uuid, expected: i64) {
        let tenant = TenantRepository::get_tenant(pool, tenant_id)
            .await
            .unwrap()
            .unwrap();
        let sum: i64 = sqlx::query_scalar(
            "SELECT COALESCE(SUM(delta), 0)::BIGINT FROM token_ledger WHERE tenant_id = $1",
        )
        .bind(tenant_id)
        .fetch_one(pool)
        .await
        .unwrap();
        assert!(tenant.token_balance >= 0);
        assert_eq!(tenant.token_balance, expected);
        assert_eq!(sum, expected);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn token_ledger_settles_partial_exact_and_overflow_usage(pool: PgPool) {
        assert_balance(&pool, DEFAULT_TENANT_ID, 10_000_000).await;
        let tenant = billing_tenant(&pool, 100).await;
        for (reference, reserved, actual, refund, extra, unbilled, balance) in [
            ("partial", 20, 5, 15, 0, 0, 95),
            ("exact", 10, 10, 0, 0, 0, 85),
            ("overflow", 20, 25, 0, 5, 0, 60),
            ("clamped", 40, 100, 0, 20, 40, 0),
        ] {
            let reserve = TenantRepository::reserve_tokens(
                &pool,
                tenant,
                None,
                reserved,
                reference,
                json!({}),
            )
            .await
            .unwrap();
            assert_eq!(reserve.delta, -reserved);
            let result = TenantRepository::commit_tokens(
                &pool,
                tenant,
                None,
                actual,
                reference,
                json!({ "source": "test", "actual_tokens": -1 }),
            )
            .await
            .unwrap();
            assert_eq!(result.reserved_tokens, reserved);
            assert_eq!(result.actual_tokens, actual);
            assert_eq!(result.refunded_tokens, refund);
            assert_eq!(result.extra_charged_tokens, extra);
            assert_eq!(result.balance_after, balance);
            assert_eq!(result.commit_entry.delta, -extra);
            assert_eq!(result.commit_entry.metadata["unbilled_overflow"], unbilled);
            assert_eq!(result.commit_entry.metadata["actual_tokens"], actual);
            assert_eq!(result.commit_entry.metadata["source"], "test");
            assert_eq!(
                result.refund_entry.as_ref().map(|entry| entry.delta),
                (refund > 0).then_some(refund)
            );
            if let Some(entry) = result.refund_entry {
                assert_eq!(entry.balance_after, balance);
                assert_eq!(entry.metadata["reason"], "unused_reserve_settlement");
            }
            assert_balance(&pool, tenant, balance).await;
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn token_ledger_retries_are_idempotent_and_terminal_states_conflict(pool: PgPool) {
        let tenant = billing_tenant(&pool, 100).await;
        let reserve =
            TenantRepository::reserve_tokens(&pool, tenant, None, 20, " commit ", json!({}))
                .await
                .unwrap();
        let replay = TenantRepository::reserve_tokens(&pool, tenant, None, 20, "commit", json!({}))
            .await
            .unwrap();
        assert_eq!(reserve.id, replay.id);
        assert_eq!(reserve.reference_id.as_deref(), Some("commit"));
        assert!(matches!(
            TenantRepository::reserve_tokens(&pool, tenant, None, 21, "commit", json!({})).await,
            Err(TenantRepoError::Conflict(_)),
        ));

        let commit = TenantRepository::commit_tokens(&pool, tenant, None, 8, "commit", json!({}))
            .await
            .unwrap();
        TenantRepository::reserve_tokens(&pool, tenant, None, 20, "refund", json!({}))
            .await
            .unwrap();
        let replay = TenantRepository::commit_tokens(
            &pool,
            tenant,
            None,
            8,
            "commit",
            json!({"retry": true}),
        )
        .await
        .unwrap();
        assert_eq!(replay.commit_entry.id, commit.commit_entry.id);
        assert_eq!(
            replay.refund_entry.unwrap().id,
            commit.refund_entry.unwrap().id
        );
        assert_eq!(replay.balance_after, 92);
        assert!(matches!(
            TenantRepository::commit_tokens(&pool, tenant, None, 9, "commit", json!({})).await,
            Err(TenantRepoError::Conflict(_)),
        ));
        assert!(matches!(
            TenantRepository::refund_tokens(&pool, tenant, None, "commit", json!({})).await,
            Err(TenantRepoError::Conflict(_)),
        ));

        let refund = TenantRepository::refund_tokens(
            &pool,
            tenant,
            None,
            "refund",
            json!({"reason": "failed"}),
        )
        .await
        .unwrap();
        let replay = TenantRepository::refund_tokens(&pool, tenant, None, " refund ", json!({}))
            .await
            .unwrap();
        assert_eq!(refund.id, replay.id);
        assert_eq!(refund.delta, 20);
        assert_eq!(refund.metadata["reserved_tokens"], 20);
        assert_eq!(refund.metadata["reason"], "failed");
        assert!(matches!(
            TenantRepository::commit_tokens(&pool, tenant, None, 0, "refund", json!({})).await,
            Err(TenantRepoError::Conflict(_)),
        ));
        assert_balance(&pool, tenant, 92).await;
        assert_eq!(
            TenantRepository::list_ledger(&pool, tenant, 20)
                .await
                .unwrap()
                .len(),
            6
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn insufficient_token_balance_does_not_write_ledger_rows(pool: PgPool) {
        let tenant = crate::tests::create_test_tenant(&pool).await;
        let result =
            TenantRepository::reserve_tokens(&pool, tenant, None, 100_001, "too-large", json!({}))
                .await;
        assert!(
            matches!(result, Err(TenantRepoError::InsufficientBalance(message))
            if message == "insufficient token balance: required 100001, available 100000")
        );
        assert_eq!(
            TenantRepository::get_tenant(&pool, tenant)
                .await
                .unwrap()
                .unwrap()
                .token_balance,
            100_000,
        );
        assert!(
            TenantRepository::list_ledger(&pool, tenant, 10)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_token_reservations_never_overdraw(pool: PgPool) {
        let tenant = billing_tenant(&pool, 100).await;
        let mut tasks = tokio::task::JoinSet::new();
        for i in 0..16 {
            let pool = pool.clone();
            tasks.spawn(async move {
                TenantRepository::reserve_tokens(
                    &pool,
                    tenant,
                    None,
                    15,
                    &format!("request-{i}"),
                    json!({}),
                )
                .await
            });
        }
        let mut admitted = 0;
        while let Some(result) = tasks.join_next().await {
            match result.unwrap() {
                Ok(_) => admitted += 1,
                Err(TenantRepoError::InsufficientBalance(_)) => {}
                Err(error) => panic!("unexpected reservation error: {error}"),
            }
        }
        assert_eq!(admitted, 6);
        assert_balance(&pool, tenant, 10).await;
        assert_eq!(
            TenantRepository::list_ledger(&pool, tenant, 20)
                .await
                .unwrap()
                .len(),
            7
        );
    }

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
