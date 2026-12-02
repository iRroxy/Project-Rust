use crate::{
    error::{AppError, AppResult},
    rag::build_pg_hybrid_search,
    rate_limit::{RateLimitConfig, build_rate_limiter},
    telemetry::{LlmEndpoint, LlmRequest, TelemetryRegistry},
};
use ai_core::{
    BatchEmbeddingConfig, BatchEmbeddingPipeline, ContextAssembler, DEFAULT_RERANK_API_BASE,
    DEFAULT_RERANK_MODEL, EmbeddingProvider, HttpReranker, HybridSearchService, LlmClient,
    LocalLexicalReranker, MockEmbeddingProvider, ModelProvider, ModelRouter, ModelSelection,
    ModelTier, OllamaEmbeddingProvider, OpenAiEmbeddingProvider, RateLimiter, Reranker,
    embedding::{
        DEFAULT_OLLAMA_BASE, DEFAULT_OLLAMA_EMBEDDING_DIMENSIONS, DEFAULT_OLLAMA_EMBEDDING_MODEL,
        DEFAULT_OPENAI_EMBEDDING_BASE, DEFAULT_OPENAI_EMBEDDING_DIMENSIONS,
        DEFAULT_OPENAI_EMBEDDING_MODEL,
    },
};
use ai_db::PgPool;
use serde::Serialize;
use std::{
    cell::RefCell,
    env, fmt,
    net::{IpAddr, Ipv4Addr},
    str::FromStr,
    sync::Arc,
    time::{Duration, Instant},
};

const DEFAULT_CORS_ORIGINS: [&str; 4] = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
];

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub(crate) struct ConfigEnv<F> {
    pub(crate) lookup: F,
    pub(crate) errors: RefCell<Vec<String>>,
}

impl<F: Fn(&str) -> Result<String, env::VarError>> ConfigEnv<F> {
    pub(crate) fn value(&self, name: &str) -> Option<String> {
        self.raw_value(name).filter(|raw| !raw.is_empty())
    }

    fn raw_value(&self, name: &str) -> Option<String> {
        match (self.lookup)(name) {
            Ok(raw) => Some(raw.trim().to_owned()),
            Err(env::VarError::NotPresent) => None,
            Err(env::VarError::NotUnicode(_)) => {
                self.errors
                    .borrow_mut()
                    .push(format!("{name} must be valid Unicode"));
                None
            }
        }
    }

    pub(crate) fn parse_with<T>(
        &self,
        name: &str,
        parse: impl FnOnce(&str) -> Option<T>,
    ) -> Option<T> {
        let raw = self.value(name)?;
        let parsed = parse(&raw);
        if parsed.is_none() {
            self.errors
                .borrow_mut()
                .push(format!("{name} has an invalid or out-of-range value"));
        }
        parsed
    }

    pub(crate) fn parse<T: FromStr>(
        &self,
        name: &str,
        valid: impl FnOnce(&T) -> bool,
    ) -> Option<T> {
        self.parse_with(name, |raw| raw.parse().ok().filter(valid))
    }

    fn boolean(&self, name: &str) -> Option<bool> {
        self.parse_with(name, |raw| match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        })
    }
}

pub(crate) fn positive_timeout(duration: Duration) -> bool {
    !duration.is_zero() && Instant::now().checked_add(duration).is_some()
}

fn parse_cors_origins(raw: Option<String>) -> Vec<String> {
    let origins: Vec<String> = raw
        .into_iter()
        .flat_map(|value| {
            value
                .split(',')
                .map(|origin| origin.trim().to_string())
                .filter(|origin| !origin.is_empty())
                .collect::<Vec<_>>()
        })
        .collect();

    if origins.is_empty() {
        DEFAULT_CORS_ORIGINS
            .into_iter()
            .map(str::to_string)
            .collect()
    } else {
        origins
    }
}

/// Configuration for the embedding provider (`openai`, `ollama`, or `mock`).
#[derive(Clone)]
pub struct EmbeddingConfig {
    pub provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub dimensions: Option<usize>,
    pub batch_size: usize,
    pub max_concurrency: usize,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            provider: None,
            api_base: None,
            api_key: None,
            model: None,
            dimensions: None,
            batch_size: ai_core::embedding_pipeline::DEFAULT_EMBEDDING_BATCH_SIZE,
            max_concurrency: ai_core::embedding_pipeline::DEFAULT_EMBEDDING_MAX_CONCURRENCY,
        }
    }
}

impl fmt::Debug for EmbeddingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingConfig")
            .field("provider", &self.provider)
            .field("api_base", &self.api_base)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .field("batch_size", &self.batch_size)
            .field("max_concurrency", &self.max_concurrency)
            .finish()
    }
}

impl EmbeddingConfig {
    fn from_lookup(env: &ConfigEnv<impl Fn(&str) -> Result<String, env::VarError>>) -> Self {
        let defaults = Self::default();
        Self {
            provider: env.value("EMBEDDING_PROVIDER"),
            api_base: env.value("EMBEDDING_API_BASE"),
            api_key: env.value("EMBEDDING_API_KEY"),
            model: env.value("EMBEDDING_MODEL"),
            dimensions: env.parse("EMBEDDING_DIMENSIONS", |dims| (1..=16_000).contains(dims)),
            batch_size: env
                .parse("EMBEDDING_BATCH_SIZE", |&size| size > 0)
                .unwrap_or(defaults.batch_size),
            max_concurrency: env
                .parse("EMBEDDING_MAX_CONCURRENCY", |permits| {
                    (1..=tokio::sync::Semaphore::MAX_PERMITS).contains(permits)
                })
                .unwrap_or(defaults.max_concurrency),
        }
    }
}

/// Configuration for the second-stage candidate reranker (`http` or `local`).
#[derive(Clone, Default)]
pub struct RerankerConfig {
    pub provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
}

impl fmt::Debug for RerankerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RerankerConfig")
            .field("provider", &self.provider)
            .field("api_base", &self.api_base)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .finish()
    }
}

impl RerankerConfig {
    pub fn from_env() -> Self {
        Self {
            provider: env_non_empty("RERANKER_PROVIDER"),
            api_base: env_non_empty("RERANKER_API_BASE"),
            api_key: env_non_empty("RERANKER_API_KEY"),
            model: env_non_empty("RERANKER_MODEL"),
        }
    }
}

const DEFAULT_BILLING_WEBHOOK_TOLERANCE_SECS: u64 = 300;
const DEV_FALLBACK_BILLING_WEBHOOK_SECRET: &str = "dev-only-billing-webhook-secret-change-me-32b";

pub struct BillingConfig {
    pub webhook_secret: Option<String>,
    pub webhook_tolerance_secs: u64,
}

impl Default for BillingConfig {
    fn default() -> Self {
        Self {
            webhook_secret: None,
            webhook_tolerance_secs: DEFAULT_BILLING_WEBHOOK_TOLERANCE_SECS,
        }
    }
}

impl BillingConfig {
    fn from_lookup(env: &ConfigEnv<impl Fn(&str) -> Result<String, env::VarError>>) -> Self {
        Self {
            webhook_secret: (env.lookup)("BILLING_WEBHOOK_SECRET")
                .ok()
                .filter(|secret| !secret.is_empty()),
            webhook_tolerance_secs: env
                .parse("BILLING_WEBHOOK_TOLERANCE_SECS", |&secs| {
                    secs > 0 && i64::try_from(secs).is_ok()
                })
                .unwrap_or(DEFAULT_BILLING_WEBHOOK_TOLERANCE_SECS),
        }
    }
}

impl fmt::Debug for BillingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BillingConfig")
            .field(
                "webhook_secret",
                &self.webhook_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field("webhook_tolerance_secs", &self.webhook_tolerance_secs)
            .finish()
    }
}

pub struct TelemetryConfig {
    pub metrics_auth_token: Option<String>,
    pub otlp_endpoint: Option<String>,
    pub otlp_headers: Vec<(String, String)>,
    pub service_name: String,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            metrics_auth_token: None,
            otlp_endpoint: None,
            otlp_headers: Vec::new(),
            service_name: "ai-server".to_string(),
        }
    }
}

impl TelemetryConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|key| env::var(key).ok())
    }

    pub(crate) fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let non_empty = |key| {
            lookup(key).and_then(|value| {
                let value = value.trim();
                (!value.is_empty()).then(|| value.to_owned())
            })
        };
        let otlp_headers = non_empty("OTEL_EXPORTER_OTLP_HEADERS")
            .as_deref()
            .unwrap_or_default()
            .split(',')
            .filter_map(|entry| {
                let (key, value) = entry.split_once('=')?;
                let (key, value) = (key.trim(), value.trim());
                if key.is_empty() || value.is_empty() {
                    return None;
                }
                // Canonicalize the name and discard invalid HTTP header pairs.
                let name = axum::http::HeaderName::from_bytes(key.as_bytes()).ok()?;
                axum::http::HeaderValue::from_str(value).ok()?;
                Some((name.to_string(), value.to_owned()))
            })
            .collect();
        Self {
            metrics_auth_token: non_empty("METRICS_AUTH_TOKEN"),
            otlp_endpoint: non_empty("OTEL_EXPORTER_OTLP_ENDPOINT"),
            otlp_headers,
            service_name: non_empty("OTEL_SERVICE_NAME")
                .unwrap_or_else(|| Self::default().service_name),
        }
    }
}

impl fmt::Debug for TelemetryConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TelemetryConfig")
            .field(
                "metrics_auth_token",
                &self.metrics_auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("otlp_endpoint", &self.otlp_endpoint)
            .field("otlp_headers", &"[REDACTED]")
            .field("service_name", &self.service_name)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct SemanticCacheConfig {
    pub enabled: bool,
    pub similarity_threshold: f32,
    pub ttl_secs: i64,
}

impl Default for SemanticCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            similarity_threshold: ai_db::DEFAULT_SEMANTIC_CACHE_SIMILARITY,
            ttl_secs: ai_db::DEFAULT_SEMANTIC_CACHE_TTL_SECS,
        }
    }
}

impl SemanticCacheConfig {
    fn from_lookup(env: &ConfigEnv<impl Fn(&str) -> Result<String, env::VarError>>) -> Self {
        let defaults = Self::default();
        Self {
            enabled: env
                .boolean("SEMANTIC_CACHE_ENABLED")
                .unwrap_or(defaults.enabled),
            similarity_threshold: env
                .parse("SEMANTIC_CACHE_SIMILARITY", |value| {
                    (ai_db::MIN_SEMANTIC_CACHE_SIMILARITY..=1.0).contains(value)
                })
                .unwrap_or(defaults.similarity_threshold),
            ttl_secs: env
                .parse("SEMANTIC_CACHE_TTL_SECS", |secs| {
                    (1..=ai_db::MAX_SEMANTIC_CACHE_TTL_SECS).contains(secs)
                })
                .unwrap_or(defaults.ttl_secs),
        }
    }
}

pub struct AppConfig {
    pub(crate) config_errors: Vec<String>,
    pub app_env: String,
    pub host: IpAddr,
    pub port: u16,
    pub run_migrations: bool,
    pub shutdown_drain_timeout_secs: u64,
    pub cors_allow_origins: Vec<String>,
    pub llm_api_base: String,
    pub llm_api_key: String,
    pub llm_model: String,
    pub llm_reasoning_model: Option<String>,
    pub llm_reasoning_api_base: Option<String>,
    pub llm_reasoning_api_key: Option<String>,
    pub mcp_auth_token: Option<String>,
    pub jwt_secret: Option<String>,
    pub jwt_ttl_secs: u64,
    pub auth_required: bool,
    pub embedding: EmbeddingConfig,
    pub semantic_cache: SemanticCacheConfig,
    pub reranker: RerankerConfig,
    pub rate_limit: RateLimitConfig,
    pub billing: BillingConfig,
    pub telemetry: TelemetryConfig,
    pub database_url: String,
}

impl fmt::Debug for AppConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppConfig")
            .field("app_env", &self.app_env)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("run_migrations", &self.run_migrations)
            .field(
                "shutdown_drain_timeout_secs",
                &self.shutdown_drain_timeout_secs,
            )
            .field("cors_allow_origins", &self.cors_allow_origins)
            .field("llm_api_base", &self.llm_api_base)
            .field("llm_api_key", &"[REDACTED]")
            .field("llm_model", &self.llm_model)
            .field("llm_reasoning_model", &self.llm_reasoning_model)
            .field("llm_reasoning_api_base", &self.llm_reasoning_api_base)
            .field(
                "llm_reasoning_api_key",
                &self.llm_reasoning_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "mcp_auth_token",
                &self.mcp_auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "jwt_secret",
                &self.jwt_secret.as_ref().map(|_| "[REDACTED]"),
            )
            .field("jwt_ttl_secs", &self.jwt_ttl_secs)
            .field("auth_required", &self.auth_required)
            .field("embedding", &self.embedding)
            .field("semantic_cache", &self.semantic_cache)
            .field("reranker", &self.reranker)
            .field("rate_limit", &self.rate_limit)
            .field("billing", &self.billing)
            .field("telemetry", &self.telemetry)
            .field("database_url", &"[REDACTED]")
            .finish()
    }
}

const DEFAULT_JWT_TTL_SECS: u64 = 86_400;
pub const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS: u64 = 15;
const DEV_FALLBACK_JWT_SECRET: &str = "dev-only-jwt-secret-change-in-production-32bytes";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupConfigError {
    pub violations: Vec<String>,
}

impl fmt::Display for StartupConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "invalid server configuration ({} violation(s)):",
            self.violations.len()
        )?;
        for (idx, violation) in self.violations.iter().enumerate() {
            writeln!(f, "  {}. {violation}", idx + 1)?;
        }
        Ok(())
    }
}

impl std::error::Error for StartupConfigError {}

pub(crate) fn canonical_cors_origin(origin: &str, production: bool) -> Result<String, String> {
    let origin = origin.trim();
    if origin.contains('*') {
        return Err(format!("wildcard origin '{origin}' is forbidden"));
    }
    let uri: axum::http::Uri = origin
        .parse()
        .map_err(|err| format!("invalid origin '{origin}': {err}"))?;
    if production && uri.scheme_str() != Some("https") {
        return Err(format!("origin '{origin}' must use https:// in production"));
    }
    if !matches!(uri.scheme_str(), Some("http" | "https")) {
        return Err(format!("origin '{origin}' must use http:// or https://"));
    }
    if origin.contains('#')
        || uri.query().is_some()
        || (!uri.path().is_empty() && uri.path() != "/")
    {
        return Err(format!(
            "origin '{origin}' must not include a path, query or fragment"
        ));
    }
    let Some(authority) = uri.authority() else {
        return Err(format!("origin '{origin}' is missing a host authority"));
    };
    if authority.as_str().contains('@') {
        return Err(format!("origin '{origin}' must not contain userinfo"));
    }
    let url = url::Url::parse(origin).map_err(|err| format!("invalid origin '{origin}': {err}"))?;
    if production {
        let ip = match url.host() {
            Some(url::Host::Domain(host)) => {
                let host = host.trim_end_matches('.');
                if host == "localhost" || host.ends_with(".localhost") {
                    return Err(format!(
                        "loopback origin '{origin}' is forbidden in production"
                    ));
                }
                None
            }
            Some(url::Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
            Some(url::Host::Ipv6(ip)) => Some(IpAddr::V6(ip).to_canonical()),
            None => return Err(format!("origin '{origin}' is missing a hostname")),
        };
        if ip.is_some_and(|ip| ip.is_loopback() || ip.is_unspecified()) {
            return Err(format!(
                "loopback/unspecified IP origin '{origin}' is forbidden in production"
            ));
        }
    }
    Ok(url.origin().ascii_serialization())
}

impl AppConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|name| env::var(name))
    }

    fn from_lookup(lookup: impl Fn(&str) -> Result<String, env::VarError>) -> Self {
        let env = ConfigEnv {
            lookup,
            errors: RefCell::default(),
        };
        let env_non_empty = |name| env.value(name);
        let app_env = env
            .raw_value("APP_ENV")
            .unwrap_or_else(|| "development".to_string());
        let host = env
            .parse("HOST", |_: &IpAddr| true)
            .unwrap_or(Ipv4Addr::LOCALHOST.into());
        let port = env.parse("PORT", |&port| port > 0).unwrap_or(3000);
        let run_migrations = env.boolean("RUN_MIGRATIONS").unwrap_or(true);
        let shutdown_drain_timeout_secs = env
            .parse("SHUTDOWN_DRAIN_TIMEOUT_SECS", |&secs| {
                positive_timeout(Duration::from_secs(secs))
            })
            .unwrap_or(DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS);
        let cors_allow_origins = parse_cors_origins(env_non_empty("CORS_ALLOW_ORIGINS"));
        let llm_api_base = env_non_empty("LLM_API_BASE")
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let llm_api_key = env_non_empty("LLM_API_KEY").unwrap_or_default();
        let llm_model = env_non_empty("LLM_MODEL").unwrap_or_else(|| "deepseek-chat".to_string());
        let llm_reasoning_model = env_non_empty("LLM_REASONING_MODEL");
        let llm_reasoning_api_base = env_non_empty("LLM_REASONING_API_BASE");
        let llm_reasoning_api_key = env_non_empty("LLM_REASONING_API_KEY");
        let mcp_auth_token = env_non_empty("MCP_AUTH_TOKEN");
        let jwt_secret = env_non_empty("JWT_SECRET");
        let jwt_ttl_secs = env
            .parse("JWT_TTL_SECS", |&secs| {
                secs > 0 && i64::try_from(secs).is_ok()
            })
            .unwrap_or(DEFAULT_JWT_TTL_SECS);
        let is_prod = app_env.eq_ignore_ascii_case("production");
        let auth_required = env.boolean("AUTH_REQUIRED").unwrap_or(is_prod);
        let embedding = EmbeddingConfig::from_lookup(&env);
        let reranker = RerankerConfig::from_env();
        let database_url = env_non_empty("DATABASE_URL").unwrap_or_default();

        Self {
            app_env,
            host,
            port,
            run_migrations,
            shutdown_drain_timeout_secs,
            cors_allow_origins,
            llm_api_base,
            llm_api_key,
            llm_model,
            llm_reasoning_model,
            llm_reasoning_api_base,
            llm_reasoning_api_key,
            mcp_auth_token,
            jwt_secret,
            jwt_ttl_secs,
            auth_required,
            embedding,
            semantic_cache: SemanticCacheConfig::from_lookup(&env),
            reranker,
            rate_limit: RateLimitConfig::from_lookup(&env),
            billing: BillingConfig::from_lookup(&env),
            telemetry: TelemetryConfig::from_env(),
            database_url,
            config_errors: env.errors.into_inner(),
        }
    }

    pub fn is_production(&self) -> bool {
        self.app_env.eq_ignore_ascii_case("production")
    }

    pub fn effective_jwt_secret(&self) -> AppResult<&str> {
        match self.jwt_secret.as_deref() {
            Some(secret) if secret.len() >= 32 => Ok(secret),
            Some(_) => Err(AppError::ServiceUnavailable(
                "JWT_SECRET must be at least 32 bytes".to_string(),
            )),
            None if self.is_production() => Err(AppError::ServiceUnavailable(
                "JWT_SECRET is not configured".to_string(),
            )),
            None => Ok(DEV_FALLBACK_JWT_SECRET),
        }
    }

    pub fn effective_billing_webhook_secret(&self) -> AppResult<&str> {
        match self.billing.webhook_secret.as_deref() {
            Some(secret) if secret.len() >= 32 => Ok(secret),
            Some(_) => Err(AppError::ServiceUnavailable(
                "BILLING_WEBHOOK_SECRET must be at least 32 bytes".to_string(),
            )),
            None if self.is_production() => Err(AppError::ServiceUnavailable(
                "BILLING_WEBHOOK_SECRET is not configured".to_string(),
            )),
            None => Ok(DEV_FALLBACK_BILLING_WEBHOOK_SECRET),
        }
    }

    /// Enforce startup invariants across environments, failing closed under `APP_ENV=production`.
    pub fn validate_for_startup(&self) -> Result<(), StartupConfigError> {
        let mut violations = self.config_errors.clone();
        if !matches!(
            self.app_env.to_ascii_lowercase().as_str(),
            "development" | "test" | "production"
        ) {
            violations.push("APP_ENV must be development, test, or production".to_string());
        }

        if self.database_url.trim().is_empty() {
            violations.push("DATABASE_URL must be set and non-empty".to_string());
        }
        if self.shutdown_drain_timeout_secs == 0 {
            violations.push("SHUTDOWN_DRAIN_TIMEOUT_SECS must be greater than 0".to_string());
        }
        if self.jwt_ttl_secs == 0 {
            violations.push("JWT_TTL_SECS must be greater than 0".to_string());
        }
        for origin in &self.cors_allow_origins {
            if let Err(reason) = canonical_cors_origin(origin, self.is_production()) {
                violations.push(format!("CORS_ALLOW_ORIGINS violation: {reason}"));
            }
        }
        if let Some(endpoint) = self
            .telemetry
            .otlp_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && let Err(err) = crate::telemetry::validate_otlp_endpoint(endpoint)
        {
            violations.push(format!(
                "OTEL_EXPORTER_OTLP_ENDPOINT is invalid ('{endpoint}'): {err}"
            ));
        }

        if self.is_production() {
            if !self.auth_required {
                violations.push("AUTH_REQUIRED must be true when APP_ENV=production".to_string());
            }

            match self.jwt_secret.as_deref() {
                None => {
                    violations.push("JWT_SECRET must be set when APP_ENV=production".to_string())
                }
                Some(secret) if secret.len() < 32 => violations.push(
                    "JWT_SECRET must be at least 32 bytes when APP_ENV=production".to_string(),
                ),
                Some(secret) if secret == DEV_FALLBACK_JWT_SECRET => violations.push(
                    "JWT_SECRET must not use the development fallback secret in production"
                        .to_string(),
                ),
                Some(_) => {}
            }

            match self.billing.webhook_secret.as_deref() {
                None => violations.push(
                    "BILLING_WEBHOOK_SECRET must be set when APP_ENV=production".to_string(),
                ),
                Some(secret) if secret.len() < 32 => violations.push(
                    "BILLING_WEBHOOK_SECRET must be at least 32 bytes when APP_ENV=production"
                        .to_string(),
                ),
                Some(secret) if secret == DEV_FALLBACK_BILLING_WEBHOOK_SECRET => violations.push(
                    "BILLING_WEBHOOK_SECRET must not use the development fallback secret in production"
                        .to_string(),
                ),
                Some(_) => {}
            }

            if self.cors_allow_origins.is_empty() {
                violations.push(
                    "CORS_ALLOW_ORIGINS must specify explicit allowed origins in production"
                        .to_string(),
                );
            }

            if !matches!(
                self.embedding
                    .provider
                    .as_deref()
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("ollama" | "mock")
            ) && self
                .embedding
                .api_key
                .as_deref()
                .is_none_or(|key| key.trim().is_empty())
            {
                violations.push(
                    "EMBEDDING_API_KEY must be configured for OpenAI embeddings in production"
                        .to_string(),
                );
            }

            if self.llm_api_key.trim().is_empty() {
                violations.push(
                    "LLM_API_KEY must be configured when APP_ENV=production (mock fallback is forbidden)"
                        .to_string(),
                );
            }

            if self
                .mcp_auth_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                violations
                    .push("MCP_AUTH_TOKEN must be configured when APP_ENV=production".to_string());
            }

            if let Some(token) = self.telemetry.metrics_auth_token.as_deref()
                && token.len() < 16
            {
                violations.push(
                    "METRICS_AUTH_TOKEN must be at least 16 characters when configured in production"
                        .to_string(),
                );
            }
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(StartupConfigError { violations })
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelTiersInfo {
    pub fast: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelsInfo {
    pub default_tier: ModelTier,
    pub tiers: ModelTiersInfo,
    pub models: Vec<String>,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub telemetry: Arc<TelemetryRegistry>,
    pub llm: Arc<dyn ModelProvider>,
    pub embeddings: Arc<dyn EmbeddingProvider>,
    pub embedding_pipeline: BatchEmbeddingPipeline,
    pub reranker: Arc<dyn Reranker>,
    pub rate_limiter: Arc<dyn RateLimiter>,
    pub hybrid_search: HybridSearchService,
    pub context_assembler: ContextAssembler,
    pub agent_tools: ai_agent::ToolRegistry,
    pub mcp_server: Arc<ai_mcp::McpServer>,
    pub db: PgPool,
    pub semantic_cache: ai_db::SemanticCacheRepository,
    pub analytics: ai_db::AnalyticsRepository,
    pub(crate) usage_recorder: crate::analytics::UsageRecorder,
    pub(crate) background_tasks: tokio_util::task::TaskTracker,
    models: Arc<ModelsInfo>,
    custom_hybrid_search: bool,
    custom_agent_tools: bool,
    custom_mcp_server: bool,
}

fn build_reranker(config: &AppConfig) -> Arc<dyn Reranker> {
    let cfg = &config.reranker;
    let selected = cfg.provider.as_deref().map(str::to_ascii_lowercase);
    let build_http = || -> Arc<dyn Reranker> {
        let base = cfg
            .api_base
            .clone()
            .unwrap_or_else(|| DEFAULT_RERANK_API_BASE.to_string());
        let key = cfg.api_key.clone().unwrap_or_default();
        let model = cfg
            .model
            .clone()
            .unwrap_or_else(|| DEFAULT_RERANK_MODEL.to_string());
        Arc::new(HttpReranker::new(base, key, model))
    };

    match selected.as_deref() {
        Some("http" | "jina" | "cohere" | "openai") => build_http(),
        Some("local" | "lexical") => Arc::new(LocalLexicalReranker::new()),
        Some(other) => {
            tracing::warn!(
                provider = %other,
                "Unknown RERANKER_PROVIDER; falling back to LocalLexicalReranker"
            );
            Arc::new(LocalLexicalReranker::new())
        }
        None => {
            if cfg.api_key.is_some() || config.is_production() {
                build_http()
            } else {
                Arc::new(LocalLexicalReranker::new())
            }
        }
    }
}

fn build_embedding_provider(config: &AppConfig) -> Arc<dyn EmbeddingProvider> {
    let emb = &config.embedding;
    let selected = emb.provider.as_deref().map(str::to_ascii_lowercase);

    match selected.as_deref() {
        Some("ollama") => {
            let base = emb
                .api_base
                .clone()
                .unwrap_or_else(|| DEFAULT_OLLAMA_BASE.to_string());
            let model = emb
                .model
                .clone()
                .unwrap_or_else(|| DEFAULT_OLLAMA_EMBEDDING_MODEL.to_string());
            let dims = emb
                .dimensions
                .unwrap_or(DEFAULT_OLLAMA_EMBEDDING_DIMENSIONS);
            Arc::new(OllamaEmbeddingProvider::new(base, model, dims))
        }
        Some("mock") => {
            let dims = emb.dimensions.unwrap_or(ai_db::EMBEDDING_DIMENSIONS);
            Arc::new(MockEmbeddingProvider::new(dims))
        }
        Some("openai") => build_openai_embedding_provider(emb),
        Some(other) => {
            tracing::warn!(
                provider = %other,
                "Unknown EMBEDDING_PROVIDER; falling back to OpenAI embedding provider"
            );
            build_openai_embedding_provider(emb)
        }
        None => {
            if emb.api_key.is_some() || config.is_production() {
                build_openai_embedding_provider(emb)
            } else {
                let dims = emb.dimensions.unwrap_or(ai_db::EMBEDDING_DIMENSIONS);
                tracing::info!(
                    dimensions = dims,
                    "EMBEDDING_API_KEY not set in non-production mode; using MockEmbeddingProvider"
                );
                Arc::new(MockEmbeddingProvider::new(dims))
            }
        }
    }
}

fn build_openai_embedding_provider(emb: &EmbeddingConfig) -> Arc<dyn EmbeddingProvider> {
    let base = emb
        .api_base
        .clone()
        .unwrap_or_else(|| DEFAULT_OPENAI_EMBEDDING_BASE.to_string());
    let key = emb.api_key.clone().unwrap_or_default();
    let model = emb
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_OPENAI_EMBEDDING_MODEL.to_string());
    let dims = emb
        .dimensions
        .unwrap_or(DEFAULT_OPENAI_EMBEDDING_DIMENSIONS);
    Arc::new(OpenAiEmbeddingProvider::new(base, key, model, dims))
}

fn build_embedding_pipeline(
    provider: Arc<dyn EmbeddingProvider>,
    emb: &EmbeddingConfig,
) -> BatchEmbeddingPipeline {
    let pipeline_cfg = BatchEmbeddingConfig::default()
        .with_batch_size(emb.batch_size)
        .with_max_concurrency(emb.max_concurrency);
    BatchEmbeddingPipeline::new(provider, pipeline_cfg)
}

impl AppState {
    pub fn new(config: AppConfig, db: PgPool) -> Self {
        let allow_mock = !config.is_production();
        let fast_provider: Arc<dyn ModelProvider> = Arc::new(
            LlmClient::new(
                config.llm_api_base.clone(),
                config.llm_api_key.clone(),
                config.llm_model.clone(),
            )
            .with_mock_fallback(allow_mock),
        );

        let mut router = ModelRouter::new(
            ModelTier::Fast,
            fast_provider.clone(),
            config.llm_model.clone(),
        )
        .expect("LLM_MODEL must not be empty");

        if let Some(reasoning_model) = config.llm_reasoning_model.as_deref() {
            let reasoning_api_base = config
                .llm_reasoning_api_base
                .as_deref()
                .unwrap_or(&config.llm_api_base);
            let same_base = reasoning_api_base.trim_end_matches('/')
                == config.llm_api_base.trim_end_matches('/');
            let same_key = config
                .llm_reasoning_api_key
                .as_deref()
                .is_none_or(|key| key == config.llm_api_key);

            let reasoning_provider: Arc<dyn ModelProvider> = if same_base && same_key {
                fast_provider
            } else {
                let reasoning_key = match &config.llm_reasoning_api_key {
                    Some(key) => key.clone(),
                    None if same_base => config.llm_api_key.clone(),
                    None => {
                        tracing::warn!(
                            "LLM_REASONING_API_BASE differs from LLM_API_BASE without LLM_REASONING_API_KEY"
                        );
                        String::new()
                    }
                };
                Arc::new(
                    LlmClient::new(
                        reasoning_api_base.to_string(),
                        reasoning_key,
                        reasoning_model.to_string(),
                    )
                    .with_mock_fallback(allow_mock),
                )
            };

            router = router
                .with_tier(ModelTier::Reasoning, reasoning_provider, reasoning_model)
                .expect("LLM_REASONING_MODEL must not be empty");
        } else if config.llm_reasoning_api_base.is_some() || config.llm_reasoning_api_key.is_some()
        {
            tracing::warn!(
                "LLM_REASONING_API_BASE or LLM_REASONING_API_KEY is set without LLM_REASONING_MODEL; reasoning tier is disabled"
            );
        }

        let models = ModelsInfo {
            default_tier: router.default_tier(),
            tiers: ModelTiersInfo {
                fast: router
                    .tier_model(ModelTier::Fast)
                    .unwrap_or(&config.llm_model)
                    .to_string(),
                reasoning: router.tier_model(ModelTier::Reasoning).map(str::to_string),
            },
            models: router
                .configured_models()
                .into_iter()
                .map(str::to_string)
                .collect(),
        };

        let embeddings = build_embedding_provider(&config);
        let embedding_pipeline =
            build_embedding_pipeline(Arc::clone(&embeddings), &config.embedding);
        let reranker = build_reranker(&config);
        let hybrid_search = build_pg_hybrid_search(db.clone(), Arc::clone(&embeddings))
            .with_reranker(Arc::clone(&reranker));
        let context_assembler = ContextAssembler::with_defaults();
        let agent_tools =
            crate::agent::build_agent_tool_registry(Arc::new(hybrid_search.clone()), db.clone());
        let mcp_server = crate::mcp::build_mcp_server(Arc::new(hybrid_search.clone()), db.clone());

        Self {
            rate_limiter: build_rate_limiter(&config.rate_limit),
            config: Arc::new(config),
            telemetry: Arc::new(TelemetryRegistry::default()),
            llm: Arc::new(router),
            embeddings,
            embedding_pipeline,
            reranker,
            hybrid_search,
            context_assembler,
            agent_tools,
            mcp_server,
            semantic_cache: ai_db::SemanticCacheRepository::new(db.clone()),
            analytics: ai_db::AnalyticsRepository::new(db.clone()),
            usage_recorder: crate::analytics::UsageRecorder::new(ai_db::AnalyticsRepository::new(
                db.clone(),
            )),
            background_tasks: Default::default(),
            db,
            models: Arc::new(models),
            custom_hybrid_search: false,
            custom_agent_tools: false,
            custom_mcp_server: false,
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn with_provider(config: AppConfig, db: PgPool, llm: Arc<dyn ModelProvider>) -> Self {
        let mut models = vec![config.llm_model.clone()];
        if let Some(reasoning) = &config.llm_reasoning_model
            && reasoning != &config.llm_model
        {
            models.push(reasoning.clone());
        }
        models.sort_unstable();
        let models_info = ModelsInfo {
            default_tier: ModelTier::Fast,
            tiers: ModelTiersInfo {
                fast: config.llm_model.clone(),
                reasoning: config.llm_reasoning_model.clone(),
            },
            models,
        };
        let embeddings = build_embedding_provider(&config);
        let embedding_pipeline =
            build_embedding_pipeline(Arc::clone(&embeddings), &config.embedding);
        let reranker = build_reranker(&config);
        let hybrid_search = build_pg_hybrid_search(db.clone(), Arc::clone(&embeddings))
            .with_reranker(Arc::clone(&reranker));
        let context_assembler = ContextAssembler::with_defaults();
        let agent_tools =
            crate::agent::build_agent_tool_registry(Arc::new(hybrid_search.clone()), db.clone());
        let mcp_server = crate::mcp::build_mcp_server(Arc::new(hybrid_search.clone()), db.clone());
        Self {
            rate_limiter: build_rate_limiter(&config.rate_limit),
            config: Arc::new(config),
            telemetry: Arc::new(TelemetryRegistry::default()),
            llm,
            embeddings,
            embedding_pipeline,
            reranker,
            hybrid_search,
            context_assembler,
            agent_tools,
            mcp_server,
            semantic_cache: ai_db::SemanticCacheRepository::new(db.clone()),
            analytics: ai_db::AnalyticsRepository::new(db.clone()),
            usage_recorder: crate::analytics::UsageRecorder::new(ai_db::AnalyticsRepository::new(
                db.clone(),
            )),
            background_tasks: Default::default(),
            db,
            models: Arc::new(models_info),
            custom_hybrid_search: false,
            custom_agent_tools: false,
            custom_mcp_server: false,
        }
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn with_rate_limiter(mut self, rate_limiter: Arc<dyn RateLimiter>) -> Self {
        self.rate_limiter = rate_limiter;
        self
    }

    #[cfg(test)]
    pub fn with_embedding_provider(mut self, embeddings: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedding_pipeline =
            build_embedding_pipeline(Arc::clone(&embeddings), &self.config.embedding);
        self.hybrid_search = build_pg_hybrid_search(self.db.clone(), Arc::clone(&embeddings))
            .with_reranker(Arc::clone(&self.reranker));
        self.agent_tools = crate::agent::build_agent_tool_registry(
            Arc::new(self.hybrid_search.clone()),
            self.db.clone(),
        );
        self.mcp_server =
            crate::mcp::build_mcp_server(Arc::new(self.hybrid_search.clone()), self.db.clone());
        self.embeddings = embeddings;
        self.custom_hybrid_search = false;
        self
    }

    #[cfg(test)]
    pub fn with_hybrid_search(mut self, hybrid_search: HybridSearchService) -> Self {
        self.hybrid_search = hybrid_search;
        self.custom_hybrid_search = true;
        self.agent_tools = crate::agent::build_agent_tool_registry(
            Arc::new(self.hybrid_search.clone()),
            self.db.clone(),
        );
        self.mcp_server =
            crate::mcp::build_mcp_server(Arc::new(self.hybrid_search.clone()), self.db.clone());
        self
    }

    #[cfg(test)]
    pub fn with_agent_tools(mut self, tools: ai_agent::ToolRegistry) -> Self {
        self.agent_tools = tools;
        self.custom_agent_tools = true;
        self
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn with_mcp_server(mut self, mcp_server: Arc<ai_mcp::McpServer>) -> Self {
        self.mcp_server = mcp_server;
        self.custom_mcp_server = true;
        self
    }

    pub fn hybrid_search_for_tenant(&self, tenant_id: uuid::Uuid) -> HybridSearchService {
        if self.custom_hybrid_search {
            return self.hybrid_search.clone();
        }
        crate::rag::build_pg_hybrid_search_for_tenant(
            self.db.clone(),
            tenant_id,
            Arc::clone(&self.embeddings),
        )
        .with_reranker(Arc::clone(&self.reranker))
    }

    pub fn agent_tools_for_tenant(&self, tenant_id: uuid::Uuid) -> ai_agent::ToolRegistry {
        if self.custom_agent_tools {
            return self.agent_tools.clone();
        }
        crate::agent::build_agent_tool_registry_for_tenant(
            Arc::new(self.hybrid_search_for_tenant(tenant_id)),
            self.db.clone(),
            tenant_id,
        )
    }

    pub fn mcp_server_for_tenant(&self, tenant_id: uuid::Uuid) -> Arc<ai_mcp::McpServer> {
        if self.custom_mcp_server {
            return Arc::clone(&self.mcp_server);
        }
        crate::mcp::build_mcp_server_for_tenant(
            Arc::new(self.hybrid_search_for_tenant(tenant_id)),
            self.db.clone(),
            tenant_id,
        )
    }

    pub fn models_info(&self) -> &ModelsInfo {
        &self.models
    }

    pub fn start_llm_request(
        &self,
        endpoint: LlmEndpoint,
        selection: ModelSelection<'_>,
    ) -> LlmRequest {
        self.telemetry
            .start_llm(endpoint, self.model_tier(selection))
    }

    pub(crate) fn model_tier(&self, selection: ModelSelection<'_>) -> ModelTier {
        match selection {
            ModelSelection::Tier(tier) => tier,
            ModelSelection::Model(model)
                if self.models.tiers.reasoning.as_deref() == Some(model) =>
            {
                ModelTier::Reasoning
            }
            _ => self.models.default_tier,
        }
    }

    pub fn resolve_model_selection<'a>(
        &self,
        tier: Option<ModelTier>,
        model: Option<&'a str>,
    ) -> AppResult<ModelSelection<'a>> {
        let selection = ModelSelection::from_request(tier, model)
            .map_err(|err| AppError::BadRequest(err.to_string()))?;
        self.llm
            .resolve_model(selection)
            .map_err(|err| AppError::BadRequest(err.to_string()))?;
        Ok(selection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_core::llm::ChatMessage;
    use axum::{
        Json, Router,
        http::{HeaderMap, header},
        routing::post,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn cors_origin_parser_defaults_and_trims() {
        assert_eq!(
            parse_cors_origins(None),
            vec![
                "http://localhost:3000",
                "http://127.0.0.1:3000",
                "http://localhost:3001",
                "http://127.0.0.1:3001"
            ]
        );
        assert_eq!(
            parse_cors_origins(Some(
                " http://localhost:3001/ , , https://app.example.com/ ".to_string()
            )),
            vec!["http://localhost:3001/", "https://app.example.com/"]
        );
    }

    #[test]
    fn app_config_debug_redacts_secrets() {
        let cfg = AppConfig {
            app_env: "production".to_string(),
            host: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            port: 3000,
            run_migrations: true,
            shutdown_drain_timeout_secs: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["https://app.example.com".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: "sk-super-secret".to_string(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: Some("sk-reasoning-secret".to_string()),
            mcp_auth_token: Some("mcp-secret-token".to_string()),
            jwt_secret: Some("super-secret-jwt-key-must-be-32bytes".to_string()),
            jwt_ttl_secs: 3600,
            auth_required: true,
            embedding: EmbeddingConfig {
                api_key: Some("sk-embed-secret".to_string()),
                ..EmbeddingConfig::default()
            },
            reranker: RerankerConfig {
                api_key: Some("sk-rerank-secret".to_string()),
                ..RerankerConfig::default()
            },
            rate_limit: RateLimitConfig {
                redis_url: Some("redis://user:redis-secret@localhost:6379".to_string()),
                ..RateLimitConfig::default()
            },
            semantic_cache: SemanticCacheConfig::default(),
            billing: BillingConfig {
                webhook_secret: Some("billing-webhook-private-signing-key".to_string()),
                ..BillingConfig::default()
            },
            telemetry: TelemetryConfig {
                metrics_auth_token: Some("private-metrics-scrape-token".to_string()),
                otlp_headers: vec![
                    (
                        "authorization".into(),
                        "Bearer private-collector-token".into(),
                    ),
                    ("x-api-key".into(), "private-collector-api-key".into()),
                ],
                ..TelemetryConfig::default()
            },
            database_url: "postgres://user:dbpass@localhost:5432/db".to_string(),
            config_errors: Vec::new(),
        };
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sk-super-secret"));
        assert!(!rendered.contains("sk-reasoning-secret"));
        assert!(!rendered.contains("sk-embed-secret"));
        assert!(!rendered.contains("sk-rerank-secret"));
        assert!(!rendered.contains("mcp-secret-token"));
        assert!(!rendered.contains("super-secret-jwt-key"));
        assert!(!rendered.contains("dbpass"));
        assert!(!rendered.contains("redis-secret"));
        assert!(!rendered.contains("billing-webhook-private-signing-key"));
        assert!(rendered.contains("redis_url: Some(\"[REDACTED]\")"));
        assert!(rendered.contains("webhook_secret: Some(\"[REDACTED]\")"));
        assert!(!rendered.contains("private-metrics-scrape-token"));
        assert!(rendered.contains("metrics_auth_token: Some(\"[REDACTED]\")"));
        assert!(!rendered.contains("private-collector-token"));
        assert!(!rendered.contains("private-collector-api-key"));
        assert!(rendered.contains("otlp_headers: \"[REDACTED]\""));
        assert!(rendered.contains("[REDACTED]"));
    }

    #[test]
    fn telemetry_config_trims_values_and_skips_malformed_headers() {
        let config = TelemetryConfig::from_lookup(|key| {
            match key {
            "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("  http://localhost:4318  ".into()),
            "OTEL_EXPORTER_OTLP_HEADERS" => {
                Some(" Authorization = Bearer abc==, , no-equals, =no-key, blank=, bad key=x, x-env= dev ".into())
            }
            "OTEL_SERVICE_NAME" => Some("  custom-server  ".into()),
            _ => None,
        }
        });
        assert_eq!(
            config.otlp_endpoint.as_deref(),
            Some("http://localhost:4318")
        );
        assert_eq!(config.service_name, "custom-server");
        assert_eq!(
            config.otlp_headers,
            [
                ("authorization".into(), "Bearer abc==".into()),
                ("x-env".into(), "dev".into()),
            ]
        );
        assert_eq!(
            TelemetryConfig::from_lookup(|_| Some("  ".into())).service_name,
            "ai-server"
        );
    }

    #[tokio::test]
    async fn reasoning_provider_does_not_leak_fast_key_to_different_host() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hit = Arc::new(AtomicBool::new(false));
        let hit_flag = hit.clone();
        let foreign_app = Router::new().route(
            "/chat/completions",
            post(move |headers: HeaderMap| {
                let hit_flag = hit_flag.clone();
                async move {
                    hit_flag.store(true, Ordering::SeqCst);
                    assert!(headers.get(header::AUTHORIZATION).is_none());
                    Json(serde_json::json!({
                        "choices": [{"finish_reason": "stop", "message": {"content": "unexpected"}}]
                    }))
                }
            }),
        );
        let task = tokio::spawn(async move {
            axum::serve(listener, foreign_app).await.unwrap();
        });

        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let state = AppState::new(
            AppConfig {
                app_env: "test".to_string(),
                host: IpAddr::V4(Ipv4Addr::LOCALHOST),
                port: 0,
                run_migrations: false,
                shutdown_drain_timeout_secs: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
                cors_allow_origins: vec!["http://localhost:3000".to_string()],
                llm_api_base: "https://api.deepseek.com/v1".to_string(),
                llm_api_key: "sk-fast-secret".to_string(),
                llm_model: "deepseek-chat".to_string(),
                llm_reasoning_model: Some("o3-mini".to_string()),
                llm_reasoning_api_base: Some(format!("http://{addr}")),
                llm_reasoning_api_key: None,
                mcp_auth_token: None,
                jwt_secret: None,
                jwt_ttl_secs: 3600,
                auth_required: false,
                embedding: EmbeddingConfig::default(),
                semantic_cache: crate::state::SemanticCacheConfig::default(),
                reranker: RerankerConfig::default(),
                rate_limit: crate::rate_limit::RateLimitConfig::default(),
                billing: crate::state::BillingConfig::default(),
                telemetry: crate::telemetry::TelemetryConfig::default(),
                database_url: String::new(),
                config_errors: Vec::new(),
            },
            db,
        );

        let reply = state
            .llm
            .chat_completion(
                &[ChatMessage {
                    role: "user",
                    content: "hi",
                }],
                ModelSelection::Tier(ModelTier::Reasoning),
            )
            .await
            .unwrap();
        task.abort();
        assert_eq!(reply, "[Mock LLM (o3-mini)] You said: hi");
        assert!(!hit.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn reasoning_provider_reuses_fast_key_on_same_base() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/chat/completions",
            post(
                |headers: HeaderMap, Json(body): Json<serde_json::Value>| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default();
                    let model = body["model"].as_str().unwrap_or_default();
                    Json(serde_json::json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {"content": format!("{auth}|{model}")}
                        }]
                    }))
                },
            ),
        );
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let state = AppState::new(
            AppConfig {
                app_env: "test".to_string(),
                host: IpAddr::V4(Ipv4Addr::LOCALHOST),
                port: 0,
                run_migrations: false,
                shutdown_drain_timeout_secs: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
                cors_allow_origins: vec!["http://localhost:3000".to_string()],
                llm_api_base: format!("http://{addr}/"),
                llm_api_key: "sk-shared-key".to_string(),
                llm_model: "deepseek-chat".to_string(),
                llm_reasoning_model: Some("deepseek-reasoner".to_string()),
                llm_reasoning_api_base: Some(format!("http://{addr}")),
                llm_reasoning_api_key: None,
                mcp_auth_token: None,
                jwt_secret: None,
                jwt_ttl_secs: 3600,
                auth_required: false,
                embedding: EmbeddingConfig::default(),
                semantic_cache: crate::state::SemanticCacheConfig::default(),
                reranker: RerankerConfig::default(),
                rate_limit: crate::rate_limit::RateLimitConfig::default(),
                billing: crate::state::BillingConfig::default(),
                telemetry: crate::telemetry::TelemetryConfig::default(),
                database_url: String::new(),
                config_errors: Vec::new(),
            },
            db,
        );

        let reply = state
            .llm
            .chat_completion(
                &[ChatMessage {
                    role: "user",
                    content: "hi",
                }],
                ModelSelection::Tier(ModelTier::Reasoning),
            )
            .await
            .unwrap();
        task.abort();
        assert_eq!(reply, "Bearer sk-shared-key|deepseek-reasoner");
    }

    fn valid_prod_config() -> AppConfig {
        AppConfig {
            app_env: "production".to_string(),
            host: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            port: 3000,
            run_migrations: true,
            shutdown_drain_timeout_secs: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["https://app.example.com".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: "sk-prod-key".to_string(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: Some("prod-mcp-auth-token-value".to_string()),
            jwt_secret: Some("prod-jwt-secret-key-at-least-32-bytes-long".to_string()),
            jwt_ttl_secs: 3600,
            auth_required: true,
            embedding: EmbeddingConfig {
                api_key: Some("sk-prod-embedding".to_string()),
                ..EmbeddingConfig::default()
            },
            semantic_cache: SemanticCacheConfig::default(),
            reranker: RerankerConfig::default(),
            rate_limit: RateLimitConfig::default(),
            billing: BillingConfig {
                webhook_secret: Some("prod-billing-webhook-secret-at-least-32-bytes".to_string()),
                ..BillingConfig::default()
            },
            telemetry: TelemetryConfig::default(),
            database_url: "postgres://ai_saas:secret@postgres:5432/ai_saas".to_string(),
            config_errors: Vec::new(),
        }
    }

    #[test]
    fn startup_validation_allows_dev_defaults_and_valid_production() {
        let dev_cfg = AppConfig {
            app_env: "development".to_string(),
            auth_required: false,
            jwt_secret: None,
            billing: BillingConfig::default(),
            cors_allow_origins: vec!["http://localhost:3000".to_string()],
            llm_api_key: String::new(),
            mcp_auth_token: None,
            ..valid_prod_config()
        };
        assert!(dev_cfg.validate_for_startup().is_ok());

        let prod_cfg = valid_prod_config();
        assert!(prod_cfg.validate_for_startup().is_ok());
    }

    #[test]
    fn startup_validation_rejects_malformed_explicit_env() {
        for (name, value) in [
            ("APP_ENV", "prodution"),
            ("APP_ENV", " "),
            ("HOST", "not-an-ip"),
            ("PORT", "abc"),
            ("PORT", "0"),
            ("JWT_TTL_SECS", "0"),
            ("SHUTDOWN_DRAIN_TIMEOUT_SECS", "0"),
            ("BILLING_WEBHOOK_TOLERANCE_SECS", "-1"),
            ("RATE_LIMIT_BACKEND", "typo"),
            ("RATE_LIMIT_FAILURE_POLICY", "typo"),
            ("RATE_LIMIT_WINDOW_SECS", "0"),
            ("REDIS_CONNECT_TIMEOUT_MS", "0"),
            ("REDIS_RESPONSE_TIMEOUT_MS", "nope"),
            ("REDIS_RETRIES", "-1"),
            ("SEMANTIC_CACHE_ENABLED", "maybe"),
            ("SEMANTIC_CACHE_SIMILARITY", "NaN"),
            ("SEMANTIC_CACHE_TTL_SECS", "0"),
            ("EMBEDDING_DIMENSIONS", "0"),
            ("EMBEDDING_BATCH_SIZE", "0"),
            ("EMBEDDING_MAX_CONCURRENCY", "0"),
        ] {
            let config = AppConfig::from_lookup(|key| match key {
                key if key == name => Ok(value.into()),
                "DATABASE_URL" => Ok("postgres://db/example".into()),
                _ => Err(env::VarError::NotPresent),
            });
            let error = config.validate_for_startup().unwrap_err().to_string();
            assert!(error.contains(name), "{name}={value:?}: {error}");
        }
    }

    #[test]
    fn production_requires_openai_embedding_key_even_without_cache() {
        let mut config = valid_prod_config();
        config.semantic_cache.enabled = false;
        for provider in [None, Some("openai".into())] {
            config.embedding.provider = provider;
            config.embedding.api_key = Some("   ".into());
            let error = config.validate_for_startup().unwrap_err().to_string();
            assert!(error.contains("EMBEDDING_API_KEY"));
        }
        for provider in ["ollama", "mock"] {
            config.embedding.provider = Some(provider.into());
            config.embedding.api_key = None;
            assert!(config.validate_for_startup().is_ok());
        }
    }

    #[test]
    fn startup_validation_fails_closed_on_production_redlines() {
        let assert_fails = |mutate: fn(&mut AppConfig), expected_substr: &str| {
            let mut cfg = valid_prod_config();
            mutate(&mut cfg);
            let err = cfg
                .validate_for_startup()
                .expect_err("expected startup guard failure");
            let rendered = err.to_string();
            assert!(
                rendered.contains(expected_substr),
                "expected '{expected_substr}' in:\n{rendered}"
            );
        };

        assert_fails(|c| c.auth_required = false, "AUTH_REQUIRED");
        assert_fails(|c| c.jwt_secret = None, "JWT_SECRET must be set");
        assert_fails(
            |c| c.jwt_secret = Some("too-short".to_string()),
            "JWT_SECRET must be at least 32 bytes",
        );
        assert_fails(
            |c| c.jwt_secret = Some(DEV_FALLBACK_JWT_SECRET.to_string()),
            "development fallback secret",
        );
        assert_fails(
            |c| c.billing.webhook_secret = None,
            "BILLING_WEBHOOK_SECRET must be set",
        );
        assert_fails(
            |c| c.billing.webhook_secret = Some("short-webhook".to_string()),
            "BILLING_WEBHOOK_SECRET must be at least 32 bytes",
        );
        assert_fails(
            |c| c.billing.webhook_secret = Some(DEV_FALLBACK_BILLING_WEBHOOK_SECRET.to_string()),
            "development fallback secret",
        );
        assert_fails(
            |c| c.cors_allow_origins.clear(),
            "CORS_ALLOW_ORIGINS must specify",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["*".to_string()],
            "wildcard origin",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["https://*.example.com".to_string()],
            "wildcard origin",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["https://localhost:3000".to_string()],
            "loopback origin",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["https://127.0.0.1:3000".to_string()],
            "loopback/unspecified IP origin",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["https://[::1]:3000".to_string()],
            "loopback/unspecified IP origin",
        );
        assert_fails(
            |c| c.cors_allow_origins = vec!["https://app.example.com/subpath".to_string()],
            "must not include a path",
        );
        assert_fails(|c| c.llm_api_key.clear(), "LLM_API_KEY");
        for origin in [
            "http://app.example.com",
            "https://a.localhost.",
            "https://0.0.0.0",
            "https://[::]",
            "https://[::ffff:127.0.0.1]",
            "https://[::ffff:0.0.0.0]",
            "https://user@app.example.com",
            "https://app.example.com?query",
        ] {
            let mut config = valid_prod_config();
            config.cors_allow_origins = vec![origin.into()];
            assert!(config.validate_for_startup().is_err(), "{origin}");
        }
        assert_fails(|c| c.mcp_auth_token = None, "MCP_AUTH_TOKEN");
        assert_fails(
            |c| c.mcp_auth_token = Some("   ".to_string()),
            "MCP_AUTH_TOKEN",
        );
        assert_fails(
            |c| c.telemetry.metrics_auth_token = Some("short".to_string()),
            "METRICS_AUTH_TOKEN",
        );
        assert_fails(
            |c| c.shutdown_drain_timeout_secs = 0,
            "SHUTDOWN_DRAIN_TIMEOUT_SECS",
        );
        assert_fails(|c| c.database_url.clear(), "DATABASE_URL");
        assert_fails(
            |c| c.telemetry.otlp_endpoint = Some("not-a-valid-uri".to_string()),
            "OTEL_EXPORTER_OTLP_ENDPOINT",
        );
    }
}
