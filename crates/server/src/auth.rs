use crate::{
    error::{AppError, AppResult},
    state::{AppConfig, AppState},
};
use ai_db::{
    ApiKeyRecord, DEFAULT_FREE_STARTER_TOKENS, DEFAULT_TENANT_ID, TenantRecord, TenantRepository,
    UserRecord,
};
use argon2::{Argon2, PasswordHash, PasswordHasher, PasswordVerifier, password_hash::SaltString};
use axum::{
    Json,
    extract::{FromRef, FromRequestParts, Path, Request, State},
    http::{HeaderMap, StatusCode, header, request::Parts},
    middleware::Next,
    response::Response,
};
use jsonwebtoken::{Algorithm, DecodingKey, EncodingKey, Header, Validation, decode, encode};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

const JWT_ISSUER: &str = "ai-saas-server";
const MIN_PASSWORD_LEN: usize = 8;
const MAX_PASSWORD_LEN: usize = 128;
const API_KEY_PREFIX: &str = "sk_live_";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantRole {
    Owner,
    Admin,
    Member,
}

impl TenantRole {
    pub fn from_db(raw: &str) -> Result<Self, AppError> {
        match raw {
            "owner" => Ok(Self::Owner),
            "admin" => Ok(Self::Admin),
            "member" => Ok(Self::Member),
            other => Err(AppError::Unauthorized(format!(
                "unsupported tenant role '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthMethod {
    Jwt,
    ApiKey,
    DevDefault,
}

/// Request-scoped tenant & identity context resolved once per request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantContext {
    pub tenant_id: Uuid,
    pub user_id: Option<Uuid>,
    pub email: Option<String>,
    pub role: TenantRole,
    pub plan_tier: String,
    pub rpm_limit: i32,
    pub auth_method: AuthMethod,
}

impl TenantContext {
    pub fn dev_default() -> Self {
        Self {
            tenant_id: DEFAULT_TENANT_ID,
            user_id: None,
            email: None,
            role: TenantRole::Owner,
            plan_tier: "pro".to_string(),
            rpm_limit: 120,
            auth_method: AuthMethod::DevDefault,
        }
    }
}

/// Extractor requiring non-anonymous JWT or API Key credentials even in development mode.
#[derive(Debug, Clone)]
pub struct AuthenticatedTenant(pub TenantContext);

impl<S> FromRequestParts<S> for TenantContext
where
    AppState: FromRef<S>,
    S: Send + Sync,
{
    type Rejection = AppError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        if let Some(existing) = parts.extensions.get::<TenantContext>() {
            return Ok(existing.clone());
        }
        let app_state = AppState::from_ref(state);
        resolve_tenant_context(&app_state, &parts.headers).await
    }
}

impl<S> FromRequestParts<S> for AuthenticatedTenant
where
    AppState: FromRef<S>,
    S: Send + Sync,
{
    type Rejection = AppError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        let ctx = TenantContext::from_request_parts(parts, state).await?;
        if ctx.auth_method == AuthMethod::DevDefault {
            return Err(AppError::Unauthorized(
                "authentication required; provide Bearer JWT or X-API-Key".to_string(),
            ));
        }
        Ok(Self(ctx))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct AuthClaims {
    sub: Uuid,
    tid: Uuid,
    email: String,
    role: String,
    iss: String,
    iat: usize,
    exp: usize,
}

pub async fn hash_password(password: &str) -> AppResult<String> {
    if password.len() < MIN_PASSWORD_LEN {
        return Err(AppError::BadRequest(format!(
            "password must be at least {MIN_PASSWORD_LEN} characters"
        )));
    }
    if password.len() > MAX_PASSWORD_LEN {
        return Err(AppError::BadRequest(format!(
            "password cannot exceed {MAX_PASSWORD_LEN} characters"
        )));
    }
    let owned = password.to_owned();
    tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
        let salt = SaltString::encode_b64(Uuid::new_v4().as_bytes())
            .map_err(|err| anyhow::anyhow!("salt generation failed: {err}"))?;
        let hash = Argon2::default()
            .hash_password(owned.as_bytes(), &salt)
            .map_err(|err| anyhow::anyhow!("password hashing failed: {err}"))?
            .to_string();
        Ok(hash)
    })
    .await
    .map_err(|err| AppError::Internal(err.into()))?
    .map_err(AppError::Internal)
}

pub async fn verify_password(password: &str, stored_hash: &str) -> AppResult<bool> {
    if password.is_empty() || password.len() > MAX_PASSWORD_LEN || stored_hash.is_empty() {
        return Ok(false);
    }
    let owned_pw = password.to_owned();
    let owned_hash = stored_hash.to_owned();
    tokio::task::spawn_blocking(move || -> bool {
        let Ok(parsed) = PasswordHash::new(&owned_hash) else {
            return false;
        };
        Argon2::default()
            .verify_password(owned_pw.as_bytes(), &parsed)
            .is_ok()
    })
    .await
    .map_err(|err| AppError::Internal(err.into()))
}

pub fn issue_access_token(config: &AppConfig, user: &UserRecord) -> AppResult<(String, u64)> {
    let secret = config.effective_jwt_secret()?;
    let now = chrono::Utc::now().timestamp().max(0) as usize;
    let ttl = config.jwt_ttl_secs;
    let claims = AuthClaims {
        sub: user.id,
        tid: user.tenant_id,
        email: user.email.clone(),
        role: user.role.clone(),
        iss: JWT_ISSUER.to_string(),
        iat: now,
        exp: now.saturating_add(ttl as usize),
    };
    let token = encode(
        &Header::new(Algorithm::HS256),
        &claims,
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .map_err(|err| AppError::Internal(err.into()))?;
    Ok((token, ttl))
}

fn verify_access_token(config: &AppConfig, token: &str) -> AppResult<AuthClaims> {
    let secret = config.effective_jwt_secret()?;
    let mut validation = Validation::new(Algorithm::HS256);
    validation.set_issuer(&[JWT_ISSUER]);
    validation.leeway = 5;
    let data = decode::<AuthClaims>(
        token,
        &DecodingKey::from_secret(secret.as_bytes()),
        &validation,
    )
    .map_err(|_| AppError::Unauthorized("invalid or expired access token".to_string()))?;
    Ok(data.claims)
}

pub fn generate_api_key() -> (String, String, String) {
    let part_a = Uuid::new_v4().simple().to_string();
    let part_b = Uuid::new_v4().simple().to_string();
    let plaintext = format!("{API_KEY_PREFIX}{part_a}{part_b}");
    let prefix = plaintext.chars().take(16).collect();
    let hash = blake3::hash(plaintext.as_bytes()).to_hex().to_string();
    (plaintext, prefix, hash)
}

enum PresentedCredential<'a> {
    Jwt(&'a str),
    ApiKey(&'a str),
    None,
}

fn extract_credential(headers: &HeaderMap) -> Result<PresentedCredential<'_>, AppError> {
    if let Some(auth_val) = headers.get(header::AUTHORIZATION) {
        let raw = auth_val
            .to_str()
            .map_err(|_| AppError::Unauthorized("malformed Authorization header".to_string()))?;
        let token = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .ok_or_else(|| {
                AppError::Unauthorized("Authorization header must use Bearer scheme".to_string())
            })?;
        if token.starts_with(API_KEY_PREFIX) {
            return Ok(PresentedCredential::ApiKey(token));
        }
        return Ok(PresentedCredential::Jwt(token));
    }

    if let Some(api_key_val) = headers.get("x-api-key") {
        let key = api_key_val
            .to_str()
            .map_err(|_| AppError::Unauthorized("malformed X-API-Key header".to_string()))?
            .trim();
        if key.is_empty() {
            return Err(AppError::Unauthorized(
                "X-API-Key header cannot be empty".to_string(),
            ));
        }
        return Ok(PresentedCredential::ApiKey(key));
    }

    Ok(PresentedCredential::None)
}

async fn authenticate_api_key(state: &AppState, raw_key: &str) -> AppResult<TenantContext> {
    if !raw_key.starts_with(API_KEY_PREFIX) || raw_key.len() < 24 {
        return Err(AppError::Unauthorized("invalid API key".to_string()));
    }
    let key_hash = blake3::hash(raw_key.as_bytes()).to_hex().to_string();
    let record = TenantRepository::authenticate_api_key_hash(&state.db, &key_hash)
        .await?
        .ok_or_else(|| AppError::Unauthorized("invalid or revoked API key".to_string()))?;

    Ok(TenantContext {
        tenant_id: record.tenant_id,
        user_id: Some(record.user_id),
        email: Some(record.email),
        role: TenantRole::from_db(&record.role)?,
        plan_tier: record.plan_tier,
        rpm_limit: record.rpm_limit,
        auth_method: AuthMethod::ApiKey,
    })
}

async fn authenticate_jwt(state: &AppState, token: &str) -> AppResult<TenantContext> {
    let claims = verify_access_token(&state.config, token)?;
    let tenant = TenantRepository::get_tenant(&state.db, claims.tid)
        .await?
        .ok_or_else(|| {
            AppError::Unauthorized("workspace for token no longer exists".to_string())
        })?;

    Ok(TenantContext {
        tenant_id: tenant.id,
        user_id: Some(claims.sub),
        email: Some(claims.email),
        role: TenantRole::from_db(&claims.role)?,
        plan_tier: tenant.plan_tier,
        rpm_limit: tenant.rpm_limit,
        auth_method: AuthMethod::Jwt,
    })
}

pub async fn resolve_tenant_context(
    state: &AppState,
    headers: &HeaderMap,
) -> AppResult<TenantContext> {
    match extract_credential(headers)? {
        PresentedCredential::Jwt(token) => authenticate_jwt(state, token).await,
        PresentedCredential::ApiKey(key) => authenticate_api_key(state, key).await,
        PresentedCredential::None => {
            if state.config.auth_required {
                Err(AppError::Unauthorized(
                    "authentication required; provide Bearer JWT or X-API-Key".to_string(),
                ))
            } else {
                Ok(TenantContext::dev_default())
            }
        }
    }
}

/// Middleware that resolves [`TenantContext`] once per request and stores it in request extensions.
pub async fn tenant_auth_middleware(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Result<Response, AppError> {
    let ctx = resolve_tenant_context(&state, req.headers()).await?;
    tracing::Span::current().record("tenant_id", tracing::field::display(ctx.tenant_id));
    req.extensions_mut().insert(ctx);
    Ok(next.run(req).await)
}

fn build_workspace_slug(raw_name: &str, requested_slug: Option<&str>) -> String {
    let source = requested_slug
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(raw_name);
    let mut slug: String = source
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches('-').to_string();
    if requested_slug.is_some() && !slug.is_empty() {
        return slug.chars().take(72).collect();
    }
    let suffix = &Uuid::new_v4().simple().to_string()[..6];
    let base: String = if slug.is_empty() {
        "workspace".to_string()
    } else {
        slug.chars().take(64).collect()
    };
    format!("{base}-{suffix}")
}

#[derive(Deserialize)]
pub struct RegisterRequest {
    pub email: String,
    pub password: String,
    #[serde(default)]
    pub workspace_name: Option<String>,
    #[serde(default)]
    pub slug: Option<String>,
}

#[derive(Deserialize)]
pub struct LoginRequest {
    pub email: String,
    pub password: String,
}

#[derive(Serialize)]
pub struct AuthResponse {
    pub access_token: String,
    pub token_type: &'static str,
    pub expires_in: u64,
    pub user: UserRecord,
    pub tenant: TenantRecord,
}

#[derive(Serialize)]
pub struct MeResponse {
    pub auth_method: AuthMethod,
    pub tenant: TenantRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<UserRecord>,
}

#[derive(Deserialize)]
pub struct CreateApiKeyRequest {
    pub name: String,
}

#[derive(Serialize)]
pub struct CreateApiKeyResponse {
    pub api_key: String,
    pub key: ApiKeyRecord,
}

/// POST /api/auth/register
pub async fn register(
    State(state): State<AppState>,
    Json(payload): Json<RegisterRequest>,
) -> AppResult<(StatusCode, Json<AuthResponse>)> {
    let email = payload.email.trim().to_ascii_lowercase();
    if email.is_empty() || !email.contains('@') {
        return Err(AppError::BadRequest(
            "email must be a valid email address".to_string(),
        ));
    }
    let workspace_name = payload
        .workspace_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            let prefix = email.split('@').next().unwrap_or("workspace");
            format!("{prefix}'s Workspace")
        });
    let slug = build_workspace_slug(&workspace_name, payload.slug.as_deref());
    let password_hash = hash_password(&payload.password).await?;

    let signup = TenantRepository::create_tenant_with_owner(
        &state.db,
        &workspace_name,
        &slug,
        &email,
        &password_hash,
        DEFAULT_FREE_STARTER_TOKENS,
    )
    .await?;

    let (access_token, expires_in) = issue_access_token(&state.config, &signup.user)?;
    Ok((
        StatusCode::CREATED,
        Json(AuthResponse {
            access_token,
            token_type: "Bearer",
            expires_in,
            user: signup.user,
            tenant: signup.tenant,
        }),
    ))
}

/// POST /api/auth/login
pub async fn login(
    State(state): State<AppState>,
    Json(payload): Json<LoginRequest>,
) -> AppResult<Json<AuthResponse>> {
    let user = TenantRepository::get_user_by_email(&state.db, &payload.email)
        .await?
        .ok_or_else(|| AppError::Unauthorized("invalid email or password".to_string()))?;

    if !verify_password(&payload.password, &user.password_hash).await? {
        return Err(AppError::Unauthorized(
            "invalid email or password".to_string(),
        ));
    }

    let tenant = TenantRepository::get_tenant(&state.db, user.tenant_id)
        .await?
        .ok_or_else(|| AppError::Unauthorized("workspace no longer exists".to_string()))?;

    let (access_token, expires_in) = issue_access_token(&state.config, &user)?;
    Ok(Json(AuthResponse {
        access_token,
        token_type: "Bearer",
        expires_in,
        user,
        tenant,
    }))
}

/// GET /api/auth/me
pub async fn me(
    State(state): State<AppState>,
    AuthenticatedTenant(ctx): AuthenticatedTenant,
) -> AppResult<Json<MeResponse>> {
    let tenant = TenantRepository::get_tenant(&state.db, ctx.tenant_id)
        .await?
        .ok_or_else(|| AppError::NotFound("workspace not found".to_string()))?;
    let user = match ctx.user_id {
        Some(uid) => TenantRepository::get_user_by_id(&state.db, uid).await?,
        None => None,
    };
    Ok(Json(MeResponse {
        auth_method: ctx.auth_method,
        tenant,
        user,
    }))
}

/// POST /api/auth/api-keys
pub async fn create_api_key(
    State(state): State<AppState>,
    AuthenticatedTenant(ctx): AuthenticatedTenant,
    Json(payload): Json<CreateApiKeyRequest>,
) -> AppResult<(StatusCode, Json<CreateApiKeyResponse>)> {
    let user_id = ctx.user_id.ok_or_else(|| {
        AppError::Unauthorized("API key creation requires a user identity".to_string())
    })?;
    let (plaintext, prefix, hash) = generate_api_key();
    let key = TenantRepository::create_api_key(
        &state.db,
        ctx.tenant_id,
        user_id,
        &payload.name,
        &prefix,
        &hash,
    )
    .await?;

    Ok((
        StatusCode::CREATED,
        Json(CreateApiKeyResponse {
            api_key: plaintext,
            key,
        }),
    ))
}

/// GET /api/auth/api-keys
pub async fn list_api_keys(
    State(state): State<AppState>,
    AuthenticatedTenant(ctx): AuthenticatedTenant,
) -> AppResult<Json<Vec<ApiKeyRecord>>> {
    let keys = TenantRepository::list_api_keys(&state.db, ctx.tenant_id).await?;
    Ok(Json(keys))
}

/// DELETE /api/auth/api-keys/{id}
pub async fn revoke_api_key(
    State(state): State<AppState>,
    AuthenticatedTenant(ctx): AuthenticatedTenant,
    Path(id): Path<Uuid>,
) -> AppResult<StatusCode> {
    if TenantRepository::revoke_api_key(&state.db, ctx.tenant_id, id).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!("API key {id} not found")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        build_app,
        state::{EmbeddingConfig, RerankerConfig},
    };
    use axum::body::Body;
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use std::net::{IpAddr, Ipv4Addr};
    use tower::ServiceExt;

    fn test_config(app_env: &str, jwt_secret: Option<&str>, auth_required: bool) -> AppConfig {
        AppConfig {
            app_env: app_env.to_string(),
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: String::new(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            jwt_secret: jwt_secret.map(str::to_string),
            jwt_ttl_secs: 3600,
            auth_required,
            embedding: EmbeddingConfig::default(),
            reranker: RerankerConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
        }
    }

    #[tokio::test]
    async fn password_hash_and_verify_roundtrip() {
        let hash = hash_password("correct-horse-battery-staple").await.unwrap();
        assert!(hash.starts_with("$argon2id$"));
        assert!(
            verify_password("correct-horse-battery-staple", &hash)
                .await
                .unwrap()
        );
        assert!(!verify_password("wrong-password", &hash).await.unwrap());
        assert!(hash_password("short").await.is_err());
    }

    #[test]
    fn jwt_issue_verify_and_production_fail_closed() {
        let prod_missing = test_config("production", None, true);
        assert!(matches!(
            prod_missing.effective_jwt_secret(),
            Err(AppError::ServiceUnavailable(_))
        ));

        let prod_short = test_config("production", Some("too-short"), true);
        assert!(matches!(
            prod_short.effective_jwt_secret(),
            Err(AppError::ServiceUnavailable(_))
        ));

        let dev_cfg = test_config(
            "development",
            Some("test-signing-secret-with-at-least-32-bytes"),
            false,
        );
        let user = UserRecord {
            id: Uuid::new_v4(),
            tenant_id: Uuid::new_v4(),
            email: "alice@example.com".to_string(),
            password_hash: "unused".to_string(),
            role: "owner".to_string(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        };
        let (token, ttl) = issue_access_token(&dev_cfg, &user).unwrap();
        assert_eq!(ttl, 3600);
        let claims = verify_access_token(&dev_cfg, &token).unwrap();
        assert_eq!(claims.sub, user.id);
        assert_eq!(claims.tid, user.tenant_id);
        assert_eq!(claims.email, "alice@example.com");

        let wrong_secret = test_config(
            "development",
            Some("different-signing-secret-at-least-32-bytes"),
            false,
        );
        assert!(matches!(
            verify_access_token(&wrong_secret, &token),
            Err(AppError::Unauthorized(_))
        ));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn auth_register_login_api_keys_and_middleware_enforcement(pool: ai_db::PgPool) {
        let app = build_app(AppState::new(
            test_config("test", Some("auth-e2e-jwt-secret-at-least-32-bytes"), true),
            pool.clone(),
        ));

        // 1. Anonymous request to protected route must fail with 401 when auth_required = true.
        let unauth_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/conversations")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

        // 2. Register workspace A.
        let reg_a = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "email": "Founder@Acme.ai",
                            "password": "super-secure-password-1",
                            "workspace_name": "Acme AI"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(reg_a.status(), StatusCode::CREATED);
        let reg_bytes = reg_a.into_body().collect().await.unwrap().to_bytes();
        let reg_json: Value = serde_json::from_slice(&reg_bytes).unwrap();
        let token_a = reg_json["access_token"].as_str().unwrap().to_string();
        assert_eq!(reg_json["tenant"]["token_balance"], 100_000);

        // Duplicate email returns 409 Conflict.
        let dup_reg = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "email": "founder@acme.ai",
                            "password": "super-secure-password-2"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup_reg.status(), StatusCode::CONFLICT);

        // 3. Wrong password rejected with 401; correct login succeeds.
        let bad_login = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/login")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "email": "founder@acme.ai",
                            "password": "wrong-password"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_login.status(), StatusCode::UNAUTHORIZED);

        let ok_login = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/login")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "email": "founder@acme.ai",
                            "password": "super-secure-password-1"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_login.status(), StatusCode::OK);

        // 4. GET /api/auth/me returns tenant + user.
        let me_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/auth/me")
                    .header(header::AUTHORIZATION, format!("Bearer {token_a}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(me_resp.status(), StatusCode::OK);

        // 5. Create API Key, authenticate via X-API-Key & Bearer, then test cross-tenant revoke isolation.
        let create_key_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/api-keys")
                    .header(header::AUTHORIZATION, format!("Bearer {token_a}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({ "name": "Prod Gateway" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create_key_resp.status(), StatusCode::CREATED);
        let key_json: Value = serde_json::from_slice(
            &create_key_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        let api_key = key_json["api_key"].as_str().unwrap().to_string();
        let key_id = key_json["key"]["id"].as_str().unwrap().to_string();

        for (hdr_name, hdr_val) in [
            ("x-api-key", api_key.clone()),
            ("authorization", format!("Bearer {api_key}")),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/auth/me")
                        .header(hdr_name, hdr_val)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        // Register tenant B and attempt to revoke tenant A's API key -> 404.
        let reg_b = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auth/register")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "email": "bob@beta.io",
                            "password": "bob-secure-password"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let reg_b_json: Value =
            serde_json::from_slice(&reg_b.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let token_b = reg_b_json["access_token"].as_str().unwrap();

        let cross_revoke = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/auth/api-keys/{key_id}"))
                    .header(header::AUTHORIZATION, format!("Bearer {token_b}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cross_revoke.status(), StatusCode::NOT_FOUND);

        // Tenant A revokes its own key -> 204, then key fails with 401.
        let own_revoke = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/auth/api-keys/{key_id}"))
                    .header(header::AUTHORIZATION, format!("Bearer {token_a}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(own_revoke.status(), StatusCode::NO_CONTENT);

        let revoked_auth = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/auth/me")
                    .header("x-api-key", api_key)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(revoked_auth.status(), StatusCode::UNAUTHORIZED);

        // 6. When auth_required = false, invalid Bearer tokens STILL return 401 instead of DevDefault.
        let dev_app = build_app(AppState::new(
            test_config(
                "development",
                Some("auth-e2e-jwt-secret-at-least-32-bytes"),
                false,
            ),
            pool,
        ));
        let bad_bearer = dev_app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/conversations")
                    .header(header::AUTHORIZATION, "Bearer invalid.jwt.token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_bearer.status(), StatusCode::UNAUTHORIZED);
    }
}
