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
    pub kb_epoch: i64,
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
pub struct TokenLedgerPage {
    pub items: Vec<TokenLedgerEntry>,
    pub total: i64,
    pub limit: i64,
    pub offset: i64,
    pub has_more: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow, PartialEq, Eq)]
pub struct TokenLedgerSummary {
    pub total_granted: i64,
    pub total_purchased: i64,
    pub total_spent: i64,
    pub ledger_balance_sum: i64,
    pub total_entries: i64,
    pub last_activity_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow, PartialEq, Eq)]
pub struct BillingIntentRecord {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub user_id: Option<Uuid>,
    pub idempotency_key: String,
    pub package_id: String,
    pub target_plan: String,
    pub tokens_to_grant: i64,
    pub amount_cents: i32,
    pub currency: String,
    pub status: String,
    pub completed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow, PartialEq, Eq)]
pub struct PaymentEventRecord {
    pub id: Uuid,
    pub provider: String,
    pub provider_event_id: String,
    pub event_type: String,
    pub tenant_id: Uuid,
    pub intent_id: Option<Uuid>,
    pub payload_hash: String,
    pub payload_json: Value,
    pub processed_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug)]
pub struct PaymentWebhookOutcome {
    pub event: PaymentEventRecord,
    pub duplicate: bool,
    pub tenant: TenantRecord,
    pub ledger_entry: Option<TokenLedgerEntry>,
    pub intent: Option<BillingIntentRecord>,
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

pub struct TenantRepository {
    pool: PgPool,
}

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

fn plan_rank(plan: &str) -> Option<u8> {
    match plan {
        "free" => Some(0),
        "pro" => Some(1),
        "enterprise" => Some(2),
        _ => None,
    }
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
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub async fn get_kb_epoch(&self, tenant_id: Uuid) -> Result<i64, TenantRepoError> {
        sqlx::query_scalar("SELECT kb_epoch FROM tenants WHERE id = $1")
            .bind(tenant_id)
            .fetch_optional(&self.pool)
            .await?
            .ok_or_else(|| TenantRepoError::NotFound(format!("tenant {tenant_id}")))
    }

    pub async fn bump_kb_epoch(&self, tenant_id: Uuid) -> Result<i64, TenantRepoError> {
        sqlx::query_scalar(
            "UPDATE tenants SET kb_epoch = kb_epoch + 1, updated_at = NOW()
             WHERE id = $1 RETURNING kb_epoch",
        )
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| TenantRepoError::NotFound(format!("tenant {tenant_id}")))
    }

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
            RETURNING id, slug, name, plan_tier, token_balance, rpm_limit, kb_epoch, created_at, updated_at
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
            SELECT id, slug, name, plan_tier, token_balance, rpm_limit, kb_epoch, created_at, updated_at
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

    /// Looks up an active API key by hash and refreshes its usage timestamp at most once per minute.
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
                SELECT id AS key_id, tenant_id, user_id
                FROM api_keys
                WHERE key_hash = $1 AND revoked_at IS NULL
            ), touched AS (
                UPDATE api_keys AS key
                SET last_used_at = NOW()
                FROM matched
                WHERE key.id = matched.key_id
                  AND key.revoked_at IS NULL
                  AND (key.last_used_at IS NULL OR key.last_used_at <= NOW() - INTERVAL '1 minute')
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

    pub async fn get_ledger_summary(
        pool: &PgPool,
        tenant_id: Uuid,
    ) -> Result<TokenLedgerSummary, TenantRepoError> {
        Ok(sqlx::query_as::<_, TokenLedgerSummary>(
            r#"
            SELECT
                COALESCE(SUM(delta) FILTER (
                    WHERE entry_type IN ('grant', 'purchase', 'adjustment') AND delta > 0
                ), 0)::BIGINT AS total_granted,
                COALESCE(SUM(delta) FILTER (WHERE entry_type = 'purchase'), 0)::BIGINT AS total_purchased,
                COALESCE(-SUM(delta) FILTER (
                    WHERE entry_type IN ('reserve', 'commit', 'refund')
                ), 0)::BIGINT AS total_spent,
                COALESCE(SUM(delta), 0)::BIGINT AS ledger_balance_sum,
                COUNT(*)::BIGINT AS total_entries,
                MAX(created_at) AS last_activity_at
            FROM token_ledger
            WHERE tenant_id = $1
            "#,
        )
        .bind(tenant_id)
        .fetch_one(pool)
        .await?)
    }

    pub async fn list_ledger_paginated(
        pool: &PgPool,
        tenant_id: Uuid,
        entry_type: Option<&str>,
        limit: i64,
        offset: i64,
    ) -> Result<TokenLedgerPage, TenantRepoError> {
        let entry_type = entry_type.map(str::trim);
        if let Some(entry_type) = entry_type
            && !matches!(
                entry_type,
                "grant" | "reserve" | "commit" | "refund" | "purchase" | "adjustment"
            )
        {
            return Err(TenantRepoError::InvalidInput(
                "invalid ledger entry_type".to_string(),
            ));
        }
        if !(1..=100).contains(&limit) {
            return Err(TenantRepoError::InvalidInput(
                "limit must be in 1..=100".to_string(),
            ));
        }
        if offset < 0 {
            return Err(TenantRepoError::InvalidInput(
                "offset must be non-negative".to_string(),
            ));
        }

        let mut tx = pool.begin().await?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            .execute(&mut *tx)
            .await?;
        let total = sqlx::query_scalar::<_, i64>(
            "SELECT COUNT(*) FROM token_ledger WHERE tenant_id = $1 AND ($2::TEXT IS NULL OR entry_type = $2)",
        )
        .bind(tenant_id)
        .bind(entry_type)
        .fetch_one(&mut *tx)
        .await?;
        let items = sqlx::query_as::<_, TokenLedgerEntry>(
            r#"
            SELECT id, tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata, created_at
            FROM token_ledger
            WHERE tenant_id = $1 AND ($2::TEXT IS NULL OR entry_type = $2)
            ORDER BY created_at DESC, id DESC
            LIMIT $3 OFFSET $4
            "#,
        )
        .bind(tenant_id)
        .bind(entry_type)
        .bind(limit)
        .bind(offset)
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;

        Ok(TokenLedgerPage {
            has_more: offset.saturating_add(items.len() as i64) < total,
            items,
            total,
            limit,
            offset,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn create_billing_intent(
        pool: &PgPool,
        tenant_id: Uuid,
        user_id: Option<Uuid>,
        idempotency_key: &str,
        package_id: &str,
        target_plan: &str,
        tokens_to_grant: i64,
        amount_cents: i32,
        currency: &str,
    ) -> Result<(BillingIntentRecord, bool), TenantRepoError> {
        let idempotency_key = idempotency_key.trim();
        let package_id = package_id.trim();
        for (value, field, max_len) in [
            (idempotency_key, "idempotency_key", 128),
            (package_id, "package_id", 64),
        ] {
            if value.is_empty() || value.chars().count() > max_len || value.contains('\0') {
                return Err(TenantRepoError::InvalidInput(format!(
                    "{field} must contain 1 to {max_len} characters and no NUL"
                )));
            }
        }
        if !matches!(target_plan, "free" | "pro" | "enterprise") {
            return Err(TenantRepoError::InvalidInput(
                "invalid target_plan".to_string(),
            ));
        }
        if tokens_to_grant <= 0 || amount_cents < 0 {
            return Err(TenantRepoError::InvalidInput(
                "tokens_to_grant must be positive and amount_cents must be non-negative"
                    .to_string(),
            ));
        }
        let currency = currency.trim().to_ascii_lowercase();
        if !(3..=8).contains(&currency.len())
            || !currency.bytes().all(|byte| byte.is_ascii_lowercase())
        {
            return Err(TenantRepoError::InvalidInput(
                "currency must contain 3 to 8 ASCII letters".to_string(),
            ));
        }

        let mut tx = pool.begin().await?;
        let inserted = sqlx::query_as::<_, BillingIntentRecord>(
            r#"
            INSERT INTO billing_intents (
                tenant_id, user_id, idempotency_key, package_id, target_plan, tokens_to_grant, amount_cents, currency
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
            RETURNING *
            "#,
        )
        .bind(tenant_id)
        .bind(user_id)
        .bind(idempotency_key)
        .bind(package_id)
        .bind(target_plan)
        .bind(tokens_to_grant)
        .bind(amount_cents)
        .bind(&currency)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some(row) = inserted {
            tx.commit().await?;
            return Ok((row, true));
        }

        let existing = sqlx::query_as::<_, BillingIntentRecord>(
            "SELECT * FROM billing_intents WHERE tenant_id = $1 AND idempotency_key = $2",
        )
        .bind(tenant_id)
        .bind(idempotency_key)
        .fetch_one(&mut *tx)
        .await?;
        if existing.package_id != package_id
            || existing.target_plan != target_plan
            || existing.tokens_to_grant != tokens_to_grant
            || existing.amount_cents != amount_cents
            || existing.currency != currency
        {
            return Err(TenantRepoError::Conflict(
                "idempotency_key was already used for a different billing package".to_string(),
            ));
        }
        tx.commit().await?;
        Ok((existing, false))
    }

    pub async fn list_billing_intents(
        pool: &PgPool,
        tenant_id: Uuid,
        limit: i64,
    ) -> Result<Vec<BillingIntentRecord>, TenantRepoError> {
        Ok(sqlx::query_as::<_, BillingIntentRecord>(
            "SELECT * FROM billing_intents WHERE tenant_id = $1 ORDER BY created_at DESC, id DESC LIMIT $2",
        )
        .bind(tenant_id)
        .bind(limit.clamp(1, 100))
        .fetch_all(pool)
        .await?)
    }

    pub async fn get_billing_intent(
        pool: &PgPool,
        tenant_id: Uuid,
        intent_id: Uuid,
    ) -> Result<Option<BillingIntentRecord>, TenantRepoError> {
        Self::get_billing_intent_on(pool, tenant_id, intent_id).await
    }

    async fn get_billing_intent_on<'e>(
        executor: impl sqlx::PgExecutor<'e>,
        tenant_id: Uuid,
        intent_id: Uuid,
    ) -> Result<Option<BillingIntentRecord>, TenantRepoError> {
        Ok(sqlx::query_as::<_, BillingIntentRecord>(
            "SELECT * FROM billing_intents WHERE tenant_id = $1 AND id = $2",
        )
        .bind(tenant_id)
        .bind(intent_id)
        .fetch_optional(executor)
        .await?)
    }

    /// Fulfill one payment and record its effects atomically.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply_payment_webhook_event(
        pool: &PgPool,
        provider: &str,
        provider_event_id: &str,
        event_type: &str,
        tenant_id: Uuid,
        intent_id: Option<Uuid>,
        target_plan: &str,
        target_rpm_limit: i32,
        tokens_to_grant: i64,
        payload_hash: &str,
        payload_json: Value,
    ) -> Result<PaymentWebhookOutcome, TenantRepoError> {
        for (value, field, max_len) in [
            (provider, "provider", 64),
            (provider_event_id, "provider_event_id", 128),
            (event_type, "event_type", 64),
            (payload_hash, "payload_hash", 128),
        ] {
            if value.trim().is_empty() || value.len() > max_len || value.contains('\0') {
                return Err(TenantRepoError::InvalidInput(format!(
                    "{field} must contain 1 to {max_len} bytes and no NUL"
                )));
            }
        }
        let target_rank = plan_rank(target_plan)
            .ok_or_else(|| TenantRepoError::InvalidInput("invalid target_plan".to_string()))?;
        if target_rpm_limit <= 0 || tokens_to_grant <= 0 {
            return Err(TenantRepoError::InvalidInput(
                "target_rpm_limit and tokens_to_grant must be positive".to_string(),
            ));
        }

        let reference_id = format!("payment_event:{provider_event_id}");
        let mut tx = pool.begin().await?;
        let tenant = sqlx::query_as::<_, TenantRecord>(
            "SELECT id, slug, name, plan_tier, token_balance, rpm_limit, kb_epoch, created_at, updated_at
             FROM tenants WHERE id = $1 FOR UPDATE",
        )
        .bind(tenant_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| TenantRepoError::NotFound("tenant not found".to_string()))?;

        if let Some(event) = sqlx::query_as::<_, PaymentEventRecord>(
            "SELECT * FROM payment_events WHERE provider_event_id = $1",
        )
        .bind(provider_event_id)
        .fetch_optional(&mut *tx)
        .await?
        {
            if event.tenant_id != tenant_id || event.payload_hash != payload_hash {
                return Err(TenantRepoError::Conflict(
                    "provider_event_id already exists with a different payload".to_string(),
                ));
            }
            let ledger_entry = sqlx::query_as::<_, TokenLedgerEntry>(
                "SELECT * FROM token_ledger WHERE tenant_id = $1 AND entry_type = 'purchase' AND reference_id = $2",
            )
            .bind(tenant_id)
            .bind(&reference_id)
            .fetch_optional(&mut *tx)
            .await?;
            let intent = if let Some(intent_id) = event.intent_id {
                Self::get_billing_intent_on(&mut *tx, tenant_id, intent_id).await?
            } else {
                None
            };
            tx.commit().await?;
            return Ok(PaymentWebhookOutcome {
                event,
                duplicate: true,
                tenant,
                ledger_entry,
                intent,
            });
        }

        let intent = if let Some(intent_id) = intent_id {
            let intent = sqlx::query_as::<_, BillingIntentRecord>(
                "SELECT * FROM billing_intents WHERE id = $1 AND tenant_id = $2 FOR UPDATE",
            )
            .bind(intent_id)
            .bind(tenant_id)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or_else(|| TenantRepoError::NotFound("billing intent not found".to_string()))?;
            if intent.status != "pending" {
                return Err(TenantRepoError::Conflict(
                    "billing intent has already been processed or closed".to_string(),
                ));
            }
            if intent.tokens_to_grant != tokens_to_grant || intent.target_plan != target_plan {
                return Err(TenantRepoError::Conflict(
                    "payment does not match the billing intent's plan and token grant".to_string(),
                ));
            }
            Some(
                sqlx::query_as::<_, BillingIntentRecord>(
                    "UPDATE billing_intents SET status = 'completed', completed_at = NOW(), updated_at = NOW() WHERE id = $1 RETURNING *",
                )
                .bind(intent_id)
                .fetch_one(&mut *tx)
                .await?,
            )
        } else {
            None
        };

        let event = sqlx::query_as::<_, PaymentEventRecord>(
            r#"
            INSERT INTO payment_events (provider, provider_event_id, event_type, tenant_id, intent_id, payload_hash, payload_json)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING *
            "#,
        )
        .bind(provider)
        .bind(provider_event_id)
        .bind(event_type)
        .bind(tenant_id)
        .bind(intent_id)
        .bind(payload_hash)
        .bind(payload_json)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| map_sqlx_err(err, "provider_event_id or billing intent has already been processed"))?;

        let next_plan =
            if target_rank > plan_rank(&tenant.plan_tier).expect("tenants.plan_tier constraint") {
                target_plan
            } else {
                &tenant.plan_tier
            };
        let next_rpm = tenant.rpm_limit.max(target_rpm_limit);
        let updated_tenant = sqlx::query_as::<_, TenantRecord>(
            r#"
            UPDATE tenants SET plan_tier = $1, rpm_limit = $2, token_balance = token_balance + $3, updated_at = NOW()
            WHERE id = $4
            RETURNING id, slug, name, plan_tier, token_balance, rpm_limit, kb_epoch, created_at, updated_at
            "#,
        )
        .bind(next_plan)
        .bind(next_rpm)
        .bind(tokens_to_grant)
        .bind(tenant_id)
        .fetch_one(&mut *tx)
        .await?;

        let ledger_entry = sqlx::query_as::<_, TokenLedgerEntry>(
            r#"
            INSERT INTO token_ledger (tenant_id, user_id, entry_type, delta, balance_after, reference_id, metadata)
            VALUES ($1, $2, 'purchase', $3, $4, $5, $6)
            RETURNING *
            "#,
        )
        .bind(tenant_id)
        .bind(intent.as_ref().and_then(|intent| intent.user_id))
        .bind(tokens_to_grant)
        .bind(updated_tenant.token_balance)
        .bind(reference_id)
        .bind(json!({
            "provider": provider,
            "provider_event_id": provider_event_id,
            "event_type": event_type,
            "intent_id": intent_id,
            "previous_plan": tenant.plan_tier,
            "new_plan": updated_tenant.plan_tier,
            "previous_rpm_limit": tenant.rpm_limit,
            "new_rpm_limit": updated_tenant.rpm_limit,
        }))
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;

        Ok(PaymentWebhookOutcome {
            event,
            duplicate: false,
            tenant: updated_tenant,
            ledger_entry: Some(ledger_entry),
            intent,
        })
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
