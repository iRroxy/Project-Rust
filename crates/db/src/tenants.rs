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

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Arc, time::Duration};
    use tokio::{sync::Barrier, task::JoinSet};

    #[sqlx::test(migrations = "../../migrations")]
    async fn ledger_summary_and_pagination_are_tenant_scoped(pool: PgPool) {
        let tenant = billing_tenant(&pool, 100).await;
        let grant = TenantRepository::list_ledger(&pool, tenant, 1)
            .await
            .unwrap()
            .remove(0);
        let mut tied_ids: Vec<Uuid> = sqlx::query_scalar(
            r#"
            INSERT INTO token_ledger (tenant_id, entry_type, delta, balance_after, created_at)
            SELECT $1, entry_type, delta, balance, $2 FROM (VALUES
                ('purchase', 50, 150), ('adjustment', 10, 160), ('adjustment', -3, 157),
                ('reserve', -20, 137), ('commit', -2, 135), ('refund', 5, 140)
            ) AS entries(entry_type, delta, balance)
            RETURNING id
            "#,
        )
        .bind(tenant)
        .bind(grant.created_at - chrono::Duration::seconds(1))
        .fetch_all(&pool)
        .await
        .unwrap();
        tied_ids.sort_unstable_by(|left, right| right.cmp(left));
        let expected: Vec<_> = std::iter::once(grant.id).chain(tied_ids).collect();

        assert_eq!(
            TenantRepository::get_ledger_summary(&pool, tenant)
                .await
                .unwrap(),
            TokenLedgerSummary {
                total_granted: 160,
                total_purchased: 50,
                total_spent: 17,
                ledger_balance_sum: 140,
                total_entries: 7,
                last_activity_at: Some(grant.created_at),
            }
        );
        let mut ids = Vec::new();
        for offset in [0, 2, 4, 6, 8, i64::MAX] {
            let page = TenantRepository::list_ledger_paginated(&pool, tenant, None, 2, offset)
                .await
                .unwrap();
            assert_eq!(
                (page.total, page.limit, page.offset, page.has_more),
                (7, 2, offset, offset < 6)
            );
            assert_eq!(page.items.len() as i64, (7 - offset).clamp(0, 2));
            assert!(page.items.iter().all(|row| row.tenant_id == tenant));
            ids.extend(page.items.into_iter().map(|row| row.id));
        }
        assert_eq!(ids, expected);

        let refunds =
            TenantRepository::list_ledger_paginated(&pool, tenant, Some(" refund "), 100, 0)
                .await
                .unwrap();
        assert_eq!(
            (refunds.total, refunds.items.len(), refunds.has_more),
            (1, 1, false)
        );
        assert_eq!(
            (refunds.items[0].entry_type.as_str(), refunds.items[0].delta),
            ("refund", 5)
        );

        for (entry_type, limit, offset) in [
            (Some("unknown"), 20, 0),
            (Some(" "), 20, 0),
            (None, 0, 0),
            (None, 101, 0),
            (None, 20, -1),
        ] {
            assert!(matches!(
                TenantRepository::list_ledger_paginated(&pool, tenant, entry_type, limit, offset)
                    .await,
                Err(TenantRepoError::InvalidInput(_))
            ));
        }

        let other = TenantRepository::list_ledger_paginated(&pool, DEFAULT_TENANT_ID, None, 20, 0)
            .await
            .unwrap();
        assert_eq!(other.total, 1);
        assert_eq!(other.items[0].tenant_id, DEFAULT_TENANT_ID);
        let empty = crate::tests::create_test_tenant(&pool).await;
        assert_eq!(
            TenantRepository::get_ledger_summary(&pool, empty)
                .await
                .unwrap(),
            TokenLedgerSummary {
                total_granted: 0,
                total_purchased: 0,
                total_spent: 0,
                ledger_balance_sum: 0,
                total_entries: 0,
                last_activity_at: None,
            }
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn billing_intent_replay_is_atomic_and_tenant_scoped(pool: PgPool) {
        let tenant = billing_tenant(&pool, 100).await;
        let create = |tenant_id, key| {
            TenantRepository::create_billing_intent(
                &pool,
                tenant_id,
                None,
                key,
                "pro_monthly",
                "pro",
                1_000_000,
                2900,
                " USD ",
            )
        };
        let (first, second) = tokio::join!(create(tenant, "checkout"), create(tenant, "checkout"));
        let (first, first_created) = first.unwrap();
        let (second, second_created) = second.unwrap();
        assert_ne!(first_created, second_created);
        assert_eq!(first, second);
        assert_eq!(
            create(tenant, "checkout").await.unwrap(),
            (first.clone(), false)
        );
        assert_eq!(first.status, "pending");
        assert_eq!(first.currency, "usd");
        assert!(first.completed_at.is_none());

        for (package, plan, tokens, amount, currency) in [
            ("other", "pro", 1_000_000, 2900, "usd"),
            ("pro_monthly", "free", 1_000_000, 2900, "usd"),
            ("pro_monthly", "pro", 1, 2900, "usd"),
            ("pro_monthly", "pro", 1_000_000, 0, "usd"),
            ("pro_monthly", "pro", 1_000_000, 2900, "eur"),
        ] {
            assert!(matches!(
                TenantRepository::create_billing_intent(
                    &pool, tenant, None, "checkout", package, plan, tokens, amount, currency,
                ).await,
                Err(TenantRepoError::Conflict(message))
                    if message == "idempotency_key was already used for a different billing package"
            ));
        }
        for (key, package, plan, tokens, amount, currency) in [
            (" ", "pro_monthly", "pro", 1, 0, "usd"),
            (&"a".repeat(129), "pro_monthly", "pro", 1, 0, "usd"),
            ("checkout", " ", "pro", 1, 0, "usd"),
            ("checkout", &"a".repeat(65), "pro", 1, 0, "usd"),
            ("checkout", "pro_monthly", "invalid", 1, 0, "usd"),
            ("checkout", "pro_monthly", "pro", 0, 0, "usd"),
            ("checkout", "pro_monthly", "pro", 1, -1, "usd"),
            ("checkout", "pro_monthly", "pro", 1, 0, "us"),
            ("checkout", "pro_monthly", "pro", 1, 0, "usdollars"),
            ("checkout", "pro_monthly", "pro", 1, 0, "us1"),
        ] {
            assert!(matches!(
                TenantRepository::create_billing_intent(
                    &pool, tenant, None, key, package, plan, tokens, amount, currency,
                )
                .await,
                Err(TenantRepoError::InvalidInput(_))
            ));
        }

        let (other, created) = create(DEFAULT_TENANT_ID, "checkout").await.unwrap();
        assert!(created);
        assert_ne!(first.id, other.id);
        assert_eq!(
            TenantRepository::get_billing_intent(&pool, tenant, first.id)
                .await
                .unwrap(),
            Some(first.clone())
        );
        assert_eq!(
            TenantRepository::get_billing_intent(&pool, DEFAULT_TENANT_ID, first.id)
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            TenantRepository::list_billing_intents(&pool, DEFAULT_TENANT_ID, 20)
                .await
                .unwrap(),
            vec![other]
        );
        let (newer, _) = create(tenant, "next-checkout").await.unwrap();
        assert_eq!(
            TenantRepository::list_billing_intents(&pool, tenant, 0)
                .await
                .unwrap(),
            vec![newer.clone()]
        );
        assert_eq!(
            TenantRepository::list_billing_intents(&pool, tenant, 150)
                .await
                .unwrap(),
            vec![newer, first]
        );
        assert_balance(&pool, tenant, 100).await;
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn payment_webhook_fulfills_once_and_preserves_higher_plan(pool: PgPool) {
        let tenant_id = billing_tenant(&pool, 100_000).await;
        let (pro_intent, _) = TenantRepository::create_billing_intent(
            &pool,
            tenant_id,
            None,
            "pro-order",
            "pro_monthly",
            "pro",
            1_000_000,
            2900,
            "usd",
        )
        .await
        .unwrap();
        let payload = json!({ "intent_id": pro_intent.id, "package_id": "pro_monthly" });
        let deliver = |event_id, payload_hash| {
            TenantRepository::apply_payment_webhook_event(
                &pool,
                "test_provider",
                event_id,
                "checkout.completed",
                tenant_id,
                Some(pro_intent.id),
                "pro",
                120,
                1_000_000,
                payload_hash,
                payload.clone(),
            )
        };

        // Concurrent deliveries must return the same event and purchase row.
        let (first, second) = tokio::join!(
            deliver("event-pro", "pro-hash"),
            deliver("event-pro", "pro-hash"),
        );
        let (first, second) = (first.unwrap(), second.unwrap());
        let (fresh, replay) = if first.duplicate {
            (second, first)
        } else {
            (first, second)
        };
        assert!(!fresh.duplicate);
        assert!(replay.duplicate);
        assert_eq!(fresh.tenant.plan_tier, "pro");
        assert_eq!(fresh.tenant.rpm_limit, 120);
        assert_eq!(fresh.tenant.token_balance, 1_100_000);
        assert_eq!(fresh.event.tenant_id, tenant_id);
        assert_eq!(fresh.event.intent_id, Some(pro_intent.id));
        assert_eq!(fresh.event.payload_hash, "pro-hash");
        assert_eq!(fresh.event.payload_json, payload);
        assert_eq!(replay.event, fresh.event);
        assert_eq!(replay.tenant.token_balance, fresh.tenant.token_balance);
        assert_eq!(replay.intent, fresh.intent);
        let completed = fresh.intent.unwrap();
        assert_eq!(completed.status, "completed");
        assert!(completed.completed_at.is_some());
        let purchase = fresh.ledger_entry.unwrap();
        assert_eq!(purchase.entry_type, "purchase");
        assert_eq!(
            purchase.reference_id.as_deref(),
            Some("payment_event:event-pro")
        );
        assert_eq!(purchase.delta, 1_000_000);
        assert_eq!(purchase.balance_after, 1_100_000);
        assert_eq!(replay.ledger_entry.unwrap().id, purchase.id);
        assert_eq!(
            purchase.metadata,
            json!({
                "provider": "test_provider",
                "provider_event_id": "event-pro",
                "event_type": "checkout.completed",
                "intent_id": pro_intent.id,
                "previous_plan": "free",
                "new_plan": "pro",
                "previous_rpm_limit": 30,
                "new_rpm_limit": 120,
            })
        );
        assert_balance(&pool, tenant_id, 1_100_000).await;

        assert!(matches!(
            deliver("event-pro", "mismatched-hash").await,
            Err(TenantRepoError::Conflict(message))
                if message == "provider_event_id already exists with a different payload"
        ));
        assert!(matches!(
            deliver("another-pro-event", "different-pro-hash").await,
            Err(TenantRepoError::Conflict(message))
                if message == "billing intent has already been processed or closed"
        ));
        assert_balance(&pool, tenant_id, 1_100_000).await;
        let before_topup = TenantRepository::get_ledger_summary(&pool, tenant_id)
            .await
            .unwrap();
        assert_eq!(before_topup.total_purchased, 1_000_000);
        assert_eq!(before_topup.total_entries, 2);

        let (topup_intent, _) = TenantRepository::create_billing_intent(
            &pool,
            tenant_id,
            None,
            "topup-order",
            "topup_100k",
            "free",
            100_000,
            500,
            "usd",
        )
        .await
        .unwrap();
        let topup = TenantRepository::apply_payment_webhook_event(
            &pool,
            "test_provider",
            "event-topup",
            "payment.succeeded",
            tenant_id,
            Some(topup_intent.id),
            "free",
            30,
            100_000,
            "topup-hash",
            json!({ "intent_id": topup_intent.id, "package_id": "topup_100k" }),
        )
        .await
        .unwrap();
        assert!(!topup.duplicate);
        assert_eq!(topup.tenant.plan_tier, "pro");
        assert_eq!(topup.tenant.rpm_limit, 120);
        assert_eq!(topup.ledger_entry.unwrap().delta, 100_000);
        assert_eq!(topup.intent.unwrap().status, "completed");
        assert_balance(&pool, tenant_id, 1_200_000).await;

        let event_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM payment_events")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(event_count, 2);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn payment_webhook_rolls_back_when_purchase_ledger_insert_fails(pool: PgPool) {
        let tenant_id = billing_tenant(&pool, 100_000).await;
        let (intent, _) = TenantRepository::create_billing_intent(
            &pool,
            tenant_id,
            None,
            "pro-order",
            "pro_monthly",
            "pro",
            1_000_000,
            2900,
            "usd",
        )
        .await
        .unwrap();

        // Occupy the ledger reference to fail the last write in fulfillment.
        sqlx::query(
            "INSERT INTO token_ledger (tenant_id, entry_type, delta, balance_after, reference_id)
             VALUES ($1, 'purchase', 0, 100000, 'payment_event:event-pro')",
        )
        .bind(tenant_id)
        .execute(&pool)
        .await
        .unwrap();
        let result = TenantRepository::apply_payment_webhook_event(
            &pool,
            "test_provider",
            "event-pro",
            "checkout.completed",
            tenant_id,
            Some(intent.id),
            "pro",
            120,
            1_000_000,
            "pro-hash",
            json!({}),
        )
        .await;
        assert!(matches!(
            result,
            Err(TenantRepoError::Database(sqlx::Error::Database(error)))
                if error.code().as_deref() == Some("23505")
        ));
        assert_eq!(
            TenantRepository::get_billing_intent(&pool, tenant_id, intent.id)
                .await
                .unwrap(),
            Some(intent)
        );
        let tenant = TenantRepository::get_tenant(&pool, tenant_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(tenant.plan_tier, "free");
        assert_eq!(tenant.rpm_limit, 30);
        assert_balance(&pool, tenant_id, 100_000).await;
        let event_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM payment_events")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(event_count, 0);
    }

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

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_64_token_reserve_and_settlement_never_overdraws(pool: PgPool) {
        const TASKS: usize = 64;
        const INITIAL_BALANCE: i64 = 1_000;
        const RESERVE: i64 = 100;
        const ACTUAL: i64 = 35;

        let tenant = billing_tenant(&pool, INITIAL_BALANCE).await;
        let barrier = Arc::new(Barrier::new(TASKS));
        let mut tasks = JoinSet::new();
        for index in 0..TASKS {
            let pool = pool.clone();
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                let reference = format!("concurrent-reservation-{index}");
                barrier.wait().await;
                match TenantRepository::reserve_tokens(
                    &pool,
                    tenant,
                    None,
                    RESERVE,
                    &reference,
                    json!({}),
                )
                .await
                {
                    Ok(_) => {
                        tokio::time::sleep(Duration::from_millis(15)).await;
                        let settlement = TenantRepository::commit_tokens(
                            &pool,
                            tenant,
                            None,
                            ACTUAL,
                            &reference,
                            json!({}),
                        )
                        .await
                        .expect("admitted reservation must settle");
                        assert_eq!(settlement.commit_entry.delta, 0);
                        assert_eq!(settlement.refund_entry.unwrap().delta, RESERVE - ACTUAL);
                        true
                    }
                    Err(TenantRepoError::InsufficientBalance(_)) => false,
                    Err(error) => panic!("unexpected reservation error for {reference}: {error}"),
                }
            });
        }

        let (mut admitted, mut insufficient) = (0_usize, 0_usize);
        while let Some(result) = tasks.join_next().await {
            if result.unwrap() {
                admitted += 1;
            } else {
                insufficient += 1;
            }
        }
        assert!(admitted >= 10, "only {admitted} reservations were admitted");
        assert_eq!(admitted + insufficient, TASKS);

        let spent = admitted as i64 * ACTUAL;
        let expected_balance = INITIAL_BALANCE - spent;
        assert_balance(&pool, tenant, expected_balance).await;
        let summary = TenantRepository::get_ledger_summary(&pool, tenant)
            .await
            .unwrap();
        assert_eq!(summary.total_granted, INITIAL_BALANCE);
        assert_eq!(summary.total_purchased, 0);
        assert_eq!(summary.total_spent, spent);
        assert_eq!(summary.ledger_balance_sum, expected_balance);
        assert_eq!(
            summary.total_granted - summary.total_spent,
            expected_balance
        );
        assert_eq!(summary.total_entries, 1 + 3 * admitted as i64);

        let entries: Vec<(Uuid, i64, i64)> = sqlx::query_as(
            "SELECT id, delta, balance_after FROM token_ledger WHERE tenant_id = $1",
        )
        .bind(tenant)
        .fetch_all(&pool)
        .await
        .unwrap();
        let mut total_delta = 0_i64;
        let mut out_degree: std::collections::HashMap<i64, usize> =
            std::collections::HashMap::new();
        let mut in_degree: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        for (id, delta, balance_after) in entries {
            assert!(
                balance_after >= 0,
                "negative balance_after {balance_after} after {id}"
            );
            let before = balance_after - delta;
            assert!(before >= 0, "negative balance before {id}: {before}");
            total_delta += delta;
            *out_degree.entry(before).or_insert(0) += 1;
            *in_degree.entry(balance_after).or_insert(0) += 1;
        }
        assert_eq!(total_delta, expected_balance);

        // `created_at` uses PostgreSQL transaction start time (`NOW()`) and `id` is UUIDv4,
        // so serialize-order verification must inspect the state transition chain `(before -> balance_after)`.
        let states: std::collections::BTreeSet<i64> =
            out_degree.keys().chain(in_degree.keys()).copied().collect();
        if expected_balance == 0 {
            assert!(out_degree.get(&0).copied().unwrap_or(0) >= 1);
            for state in states {
                assert_eq!(
                    in_degree.get(&state).copied().unwrap_or(0),
                    out_degree.get(&state).copied().unwrap_or(0),
                    "unbalanced ledger transition degree at state {state}"
                );
            }
        } else {
            for state in states {
                let in_cnt = in_degree.get(&state).copied().unwrap_or(0) as isize;
                let out_cnt = out_degree.get(&state).copied().unwrap_or(0) as isize;
                let expected_net = if state == 0 {
                    -1
                } else if state == expected_balance {
                    1
                } else {
                    0
                };
                assert_eq!(
                    in_cnt - out_cnt,
                    expected_net,
                    "unbalanced ledger transition degree at state {state}"
                );
            }
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_32_payment_webhooks_credit_once_without_conflict(pool: PgPool) {
        const DELIVERIES: usize = 32;
        const INITIAL_BALANCE: i64 = 100_000;
        const GRANT: i64 = 1_000_000;

        let tenant_id = billing_tenant(&pool, INITIAL_BALANCE).await;
        let (intent, created) = TenantRepository::create_billing_intent(
            &pool,
            tenant_id,
            None,
            "concurrent-checkout",
            "pro_monthly",
            "pro",
            GRANT,
            2900,
            "usd",
        )
        .await
        .unwrap();
        assert!(created);
        assert_eq!(intent.status, "pending");
        let intent_id = intent.id;

        let barrier = Arc::new(Barrier::new(DELIVERIES));
        let mut tasks = JoinSet::new();
        for _ in 0..DELIVERIES {
            let pool = pool.clone();
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                TenantRepository::apply_payment_webhook_event(
                    &pool,
                    "test_provider",
                    "concurrent-pro-payment",
                    "checkout.completed",
                    tenant_id,
                    Some(intent_id),
                    "pro",
                    120,
                    GRANT,
                    "concurrent-pro-payload-hash",
                    json!({ "intent_id": intent_id, "package_id": "pro_monthly" }),
                )
                .await
                .expect("identical webhook delivery must succeed")
                .duplicate
            });
        }

        let (mut processed, mut duplicates) = (0, 0);
        while let Some(result) = tasks.join_next().await {
            if result.unwrap() {
                duplicates += 1;
            } else {
                processed += 1;
            }
        }
        assert_eq!((processed, duplicates), (1, DELIVERIES - 1));
        assert_balance(&pool, tenant_id, INITIAL_BALANCE + GRANT).await;
        let tenant = TenantRepository::get_tenant(&pool, tenant_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(tenant.plan_tier, "pro");
        assert_eq!(tenant.rpm_limit, 120);

        let event_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM payment_events")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(event_count, 1);
        let purchases =
            TenantRepository::list_ledger_paginated(&pool, tenant_id, Some("purchase"), 10, 0)
                .await
                .unwrap();
        assert_eq!(purchases.total, 1);
        assert_eq!(purchases.items[0].delta, GRANT);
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
