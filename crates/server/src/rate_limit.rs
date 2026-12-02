use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
    state::{AppState, ConfigEnv, positive_timeout},
};
use ai_core::{
    InMemoryRateLimiter, RateLimitDecision, RateLimitError, RateLimitFailurePolicy, RateLimiter,
    RateLimiterHealth, ResilientRateLimiter, provider::BoxFuture, rate_limit::validate_input,
};
use axum::{
    extract::{Request, State},
    http::{HeaderMap, HeaderValue},
    middleware::Next,
    response::{IntoResponse, Response},
};
use redis::aio::{ConnectionManager, ConnectionManagerConfig};
use std::{
    env, fmt,
    sync::{Arc, LazyLock},
    time::Duration,
};
use tokio::sync::{OnceCell, RwLock};
use uuid::Uuid;

// Redis Lua represents numbers as doubles, with exact integer arithmetic in this range.
const MAX_LUA_INTEGER: u128 = (1 << 53) - 1;

const SLIDING_WINDOW_LUA: &str = r#"
if redis.replicate_commands then redis.replicate_commands() end

local key = KEYS[1]
local window_ms = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local member = ARGV[3]
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms - window_ms)
local count = tonumber(redis.call('ZCARD', key))
local allowed = 0
local remaining = 0
if count < limit then
    redis.call('ZADD', key, now_ms, member)
    redis.call('PEXPIRE', key, ARGV[1])
    allowed = 1
    remaining = limit - count - 1
end

-- If the limit was lowered, multiple entries may need to expire before admission.
local reset_index = math.max(0, count - limit)
local reset_score = redis.call('ZRANGE', key, reset_index, reset_index, 'WITHSCORES')[2]
local age_ms = math.max(0, now_ms - tonumber(reset_score))
local reset_ms = math.max(1, window_ms - age_ms)
return { allowed, remaining, reset_ms }
"#;

static SLIDING_WINDOW_SCRIPT: LazyLock<redis::Script> =
    LazyLock::new(|| redis::Script::new(SLIDING_WINDOW_LUA));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RateLimitBackend {
    #[default]
    Auto,
    Memory,
    Redis,
}

impl RateLimitBackend {
    fn parse_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "memory" => Some(Self::Memory),
            "redis" => Some(Self::Redis),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct RateLimitConfig {
    pub backend: RateLimitBackend,
    pub redis_url: Option<String>,
    pub failure_policy: RateLimitFailurePolicy,
    pub connect_timeout_ms: u64,
    pub response_timeout_ms: u64,
    pub retries: usize,
    pub key_prefix: String,
    pub window_secs: u64,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            backend: RateLimitBackend::Auto,
            redis_url: None,
            failure_policy: RateLimitFailurePolicy::FallbackLocal,
            connect_timeout_ms: 1500,
            response_timeout_ms: 500,
            retries: 2,
            key_prefix: "ai_saas:rl".to_string(),
            window_secs: 60,
        }
    }
}

impl fmt::Debug for RateLimitConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RateLimitConfig")
            .field("backend", &self.backend)
            .field("redis_url", &self.redis_url.as_ref().map(|_| "[REDACTED]"))
            .field("failure_policy", &self.failure_policy)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("response_timeout_ms", &self.response_timeout_ms)
            .field("retries", &self.retries)
            .field("key_prefix", &self.key_prefix)
            .field("window_secs", &self.window_secs)
            .finish()
    }
}

impl RateLimitConfig {
    pub(crate) fn from_lookup(
        env: &ConfigEnv<impl Fn(&str) -> Result<String, env::VarError>>,
    ) -> Self {
        let defaults = Self::default();
        let timeout = |name, default| {
            env.parse(name, |&millis| {
                positive_timeout(Duration::from_millis(millis))
            })
            .unwrap_or(default)
        };
        Self {
            backend: env
                .parse_with("RATE_LIMIT_BACKEND", RateLimitBackend::parse_str)
                .unwrap_or(defaults.backend),
            redis_url: env.value("REDIS_URL"),
            failure_policy: env
                .parse_with(
                    "RATE_LIMIT_FAILURE_POLICY",
                    RateLimitFailurePolicy::parse_str,
                )
                .unwrap_or(defaults.failure_policy),
            connect_timeout_ms: timeout("REDIS_CONNECT_TIMEOUT_MS", defaults.connect_timeout_ms),
            response_timeout_ms: timeout("REDIS_RESPONSE_TIMEOUT_MS", defaults.response_timeout_ms),
            retries: env
                .parse("REDIS_RETRIES", |&retries| u32::try_from(retries).is_ok())
                .unwrap_or(defaults.retries),
            key_prefix: env
                .value("RATE_LIMIT_KEY_PREFIX")
                .unwrap_or(defaults.key_prefix),
            window_secs: env
                .parse("RATE_LIMIT_WINDOW_SECS", |&secs| {
                    secs > 0 && u128::from(secs) * 1000 <= MAX_LUA_INTEGER
                })
                .unwrap_or(defaults.window_secs),
        }
    }

    #[cfg(test)]
    fn test_from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self::from_lookup(&ConfigEnv {
            lookup: |name: &str| lookup(name).ok_or(env::VarError::NotPresent),
            errors: Default::default(),
        })
    }
}

type RedisConnectAttempt = OnceCell<Result<ConnectionManager, RateLimitError>>;

pub struct RedisRateLimiter {
    client: Result<redis::Client, RateLimitError>,
    manager_config: ConnectionManagerConfig,
    manager: RwLock<Arc<RedisConnectAttempt>>,
    key_prefix: String,
}

impl RedisRateLimiter {
    pub fn new(config: &RateLimitConfig) -> Self {
        let client = match config.redis_url.as_deref() {
            Some(url) => redis::Client::open(url).map_err(|_| {
                RateLimitError::BackendUnavailable("REDIS_URL is invalid".to_string())
            }),
            None => Err(RateLimitError::BackendUnavailable(
                "REDIS_URL is not configured".to_string(),
            )),
        };
        Self {
            client,
            manager_config: ConnectionManagerConfig::new()
                .set_connection_timeout(Duration::from_millis(config.connect_timeout_ms))
                .set_response_timeout(Duration::from_millis(config.response_timeout_ms))
                .set_number_of_retries(config.retries),
            manager: RwLock::new(Arc::new(OnceCell::new())),
            key_prefix: config.key_prefix.clone(),
        }
    }

    async fn connection(&self) -> Result<ConnectionManager, RateLimitError> {
        let client = self.client.as_ref().map_err(Clone::clone)?;
        let attempt = self.manager.read().await.clone();
        let result = attempt
            .get_or_init(|| async {
                ConnectionManager::new_with_config(client.clone(), self.manager_config.clone())
                    .await
                    .map_err(|err| redis_error("connect", err))
            })
            .await;
        if result.is_err() {
            // Current waiters share the failed attempt. Later requests can reconnect.
            let mut manager = self.manager.write().await;
            if Arc::ptr_eq(&manager, &attempt) {
                *manager = Arc::new(OnceCell::new());
            }
        }
        result.clone()
    }

    #[allow(dead_code)]
    pub async fn warm_connect(&self) -> Result<(), RateLimitError> {
        self.connection().await.map(|_| ())
    }

    fn redis_key(&self, key: &str) -> String {
        format!("{}:{key}", self.key_prefix)
    }

    async fn check_redis(
        &self,
        key: &str,
        limit: u32,
        window: Duration,
    ) -> Result<RateLimitDecision, RateLimitError> {
        validate_input(key, limit, window)?;
        let window_ms = window.as_nanos().div_ceil(1_000_000);
        if window_ms > MAX_LUA_INTEGER {
            return Err(RateLimitError::InvalidInput(
                "window is too large for Redis".to_string(),
            ));
        }
        let key = self.redis_key(key);
        let member = Uuid::new_v4().to_string();
        let evaluation = |name, script| {
            let mut command = redis::cmd(name);
            command
                .arg(script)
                .arg(1)
                .arg(&key)
                .arg(window_ms as i64)
                .arg(limit)
                .arg(&member);
            command
        };
        let mut manager = self.connection().await?;
        let result = evaluation("EVALSHA", SLIDING_WINDOW_SCRIPT.get_hash())
            .query_async(&mut manager)
            .await;
        let (allowed, remaining, reset_ms): (u8, u32, u64) = match result {
            Err(err) if err.kind() == redis::ErrorKind::NoScriptError => {
                evaluation("EVAL", SLIDING_WINDOW_LUA)
                    .query_async(&mut manager)
                    .await
            }
            other => other,
        }
        .map_err(|err| redis_error("evaluate sliding window", err))?;
        Ok(RateLimitDecision {
            allowed: allowed == 1,
            limit,
            remaining,
            reset_after_secs: reset_ms.div_ceil(1000),
            degraded: false,
        })
    }
}

fn redis_error(operation: &str, error: redis::RedisError) -> RateLimitError {
    RateLimitError::BackendUnavailable(format!("Redis {operation} failed ({:?})", error.kind()))
}

impl RateLimiter for RedisRateLimiter {
    fn backend_name(&self) -> &'static str {
        "redis"
    }

    fn check<'a>(
        &'a self,
        key: &'a str,
        limit: u32,
        window: Duration,
    ) -> BoxFuture<'a, Result<RateLimitDecision, RateLimitError>> {
        Box::pin(self.check_redis(key, limit, window))
    }

    fn health_check<'a>(&'a self) -> BoxFuture<'a, RateLimiterHealth> {
        Box::pin(async move {
            let result = async {
                let mut manager = self.connection().await?;
                let pong: String = redis::cmd("PING")
                    .query_async(&mut manager)
                    .await
                    .map_err(|err| redis_error("PING", err))?;
                if pong != "PONG" {
                    return Err(RateLimitError::BackendUnavailable(
                        "unexpected Redis PING response".to_string(),
                    ));
                }
                Ok(())
            }
            .await;
            RateLimiterHealth {
                backend: self.backend_name(),
                healthy: result.is_ok(),
                degraded: false,
                detail: result.err().map(|err| err.to_string()),
            }
        })
    }
}

pub fn build_rate_limiter(config: &RateLimitConfig) -> Arc<dyn RateLimiter> {
    let local = Arc::new(InMemoryRateLimiter::new());
    match config.backend {
        RateLimitBackend::Memory => local,
        RateLimitBackend::Auto if config.redis_url.is_none() => local,
        RateLimitBackend::Auto | RateLimitBackend::Redis => Arc::new(ResilientRateLimiter::new(
            Arc::new(RedisRateLimiter::new(config)),
            local,
            config.failure_policy,
        )),
    }
}

pub async fn rate_limit_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> AppResult<Response> {
    let ctx = req
        .extensions()
        .get::<TenantContext>()
        .ok_or_else(|| AppError::Unauthorized("missing tenant context".to_string()))?;
    let key = format!("tenant:{}", ctx.tenant_id);
    let limit = u32::try_from(ctx.rpm_limit)
        .ok()
        .filter(|&value| value > 0)
        .unwrap_or(30);
    let window = Duration::from_secs(state.config.rate_limit.window_secs.max(1));
    let decision = state.rate_limiter.check(&key, limit, window).await?;

    let mut response = if decision.allowed {
        next.run(req).await
    } else {
        let retry_after = decision.reset_after_secs.max(1);
        AppError::TooManyRequests {
            message: format!(
                "rate limit exceeded ({} requests per {}s); retry after {}s",
                decision.limit,
                window.as_secs(),
                retry_after
            ),
            retry_after_secs: retry_after,
        }
        .into_response()
    };
    apply_rate_limit_headers(response.headers_mut(), &decision);
    Ok(response)
}

fn apply_rate_limit_headers(headers: &mut HeaderMap, decision: &RateLimitDecision) {
    headers.insert("x-ratelimit-limit", HeaderValue::from(decision.limit));
    headers.insert(
        "x-ratelimit-remaining",
        HeaderValue::from(decision.remaining),
    );
    headers.insert(
        "x-ratelimit-reset",
        HeaderValue::from(decision.reset_after_secs),
    );
    if decision.degraded {
        headers.insert("x-ratelimit-degraded", HeaderValue::from_static("true"));
    } else {
        headers.remove("x-ratelimit-degraded");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, tests::test_config};
    use RateLimitFailurePolicy::{FailClosed, FailOpen, FallbackLocal};
    use axum::{
        Extension, Router,
        body::Body,
        http::{Method, StatusCode, header},
        middleware,
        routing::post,
    };
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[test]
    fn config_parses_environment_and_redacts_redis_credentials() {
        let values = std::collections::HashMap::from([
            ("RATE_LIMIT_BACKEND", " ReDiS "),
            (
                "REDIS_URL",
                "redis://redis-user:secret-password@localhost:6379",
            ),
            ("RATE_LIMIT_FAILURE_POLICY", " Fail_CLOSED "),
            ("REDIS_CONNECT_TIMEOUT_MS", "240"),
            ("REDIS_RESPONSE_TIMEOUT_MS", "150"),
            ("REDIS_RETRIES", "0"),
            ("RATE_LIMIT_KEY_PREFIX", " custom:rl "),
            ("RATE_LIMIT_WINDOW_SECS", " 45 "),
        ]);
        let config =
            RateLimitConfig::test_from_lookup(|name| values.get(name).map(|raw| raw.to_string()));
        assert_eq!(config.backend, RateLimitBackend::Redis);
        assert_eq!(config.redis_url.as_deref(), Some(values["REDIS_URL"]));
        assert_eq!(config.failure_policy, FailClosed);
        assert_eq!(config.connect_timeout_ms, 240);
        assert_eq!(config.response_timeout_ms, 150);
        assert_eq!(config.retries, 0);
        assert_eq!(config.key_prefix, "custom:rl");
        assert_eq!(config.window_secs, 45);
        assert_eq!(RateLimitConfig::default().window_secs, 60);
        for invalid in ["0", "-1", "not-a-number", ""] {
            let config = RateLimitConfig::test_from_lookup(|name| {
                (name == "RATE_LIMIT_WINDOW_SECS").then(|| invalid.to_string())
            });
            assert_eq!(config.window_secs, 60);
        }
        let debug = format!("{config:?}");
        assert!(debug.contains("window_secs: 45"));
        assert!(debug.contains("redis_url: Some(\"[REDACTED]\")"));
        assert!(!debug.contains("secret-password"));
        assert!(!debug.contains("redis-user"));
    }

    #[test]
    fn automatic_backend_selection_respects_redis_url_and_memory_override() {
        let mut config = RateLimitConfig::test_from_lookup(|_| Some(" ".to_string()));
        assert_eq!(config.backend, RateLimitBackend::Auto);
        assert_eq!(config.failure_policy, FallbackLocal);
        assert_eq!(config.connect_timeout_ms, 1500);
        assert_eq!(config.response_timeout_ms, 500);
        assert_eq!(config.retries, 2);
        assert_eq!(config.key_prefix, "ai_saas:rl");
        assert_eq!(build_rate_limiter(&config).backend_name(), "memory");
        config.redis_url = Some("redis://127.0.0.1:6379".to_string());
        assert_eq!(build_rate_limiter(&config).backend_name(), "redis");
        config.backend = RateLimitBackend::Memory;
        assert_eq!(build_rate_limiter(&config).backend_name(), "memory");
    }

    #[tokio::test]
    async fn unreachable_redis_obeys_failure_policy_and_reports_health() {
        let window = Duration::from_secs(30);
        for policy in [FallbackLocal, FailOpen, FailClosed] {
            let limiter = build_rate_limiter(&RateLimitConfig {
                backend: RateLimitBackend::Redis,
                redis_url: Some("redis://127.0.0.1:1".to_string()),
                failure_policy: policy,
                connect_timeout_ms: 100,
                response_timeout_ms: 100,
                retries: 0,
                ..RateLimitConfig::default()
            });
            let health = limiter.health_check().await;
            assert_eq!(health.backend, "redis");
            assert!(!health.healthy);
            assert_eq!(health.degraded, policy != FailClosed);
            assert!(health.detail.is_some());

            let first = limiter.check("key", 1, window).await;
            if policy == FailClosed {
                assert!(matches!(first, Err(RateLimitError::BackendUnavailable(_))));
            } else {
                let first = first.unwrap();
                assert!(first.allowed && first.degraded);
                let next = limiter.check("key", 1, window).await.unwrap();
                assert!(next.degraded);
                assert_eq!(next.allowed, policy == FailOpen);
            }
            assert!(matches!(
                limiter.check(" ", 1, window).await,
                Err(RateLimitError::InvalidInput(_))
            ));
        }
    }

    #[tokio::test]
    async fn concurrent_redis_startup_shares_failed_attempt_and_can_retry() {
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let limiter = RedisRateLimiter::new(&RateLimitConfig {
            redis_url: Some(format!("redis://{}", listener.local_addr().unwrap())),
            connect_timeout_ms: 250,
            response_timeout_ms: 250,
            retries: 0,
            ..RateLimitConfig::default()
        });
        let reject_connection = || async {
            let (socket, _) = tokio::time::timeout(Duration::from_secs(1), listener.accept())
                .await
                .expect("expected a connection attempt")
                .unwrap();
            drop(socket);
        };
        let (first, second, third, ()) = tokio::join!(
            limiter.warm_connect(),
            limiter.warm_connect(),
            limiter.warm_connect(),
            reject_connection()
        );
        assert!(first.is_err() && second.is_err() && third.is_err());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err(),
            "the concurrent callers opened redundant TCP connections"
        );
        let (retry, ()) = tokio::join!(limiter.warm_connect(), reject_connection());
        assert!(retry.is_err());
    }

    #[tokio::test]
    async fn missing_or_invalid_redis_url_fails_without_exposing_credentials() {
        for redis_url in [
            None,
            Some("invalid://redis-user:secret-password@host".to_string()),
        ] {
            let limiter = RedisRateLimiter::new(&RateLimitConfig {
                redis_url,
                ..RateLimitConfig::default()
            });
            assert!(matches!(
                limiter.warm_connect().await,
                Err(RateLimitError::BackendUnavailable(_))
            ));
            let health = limiter.health_check().await;
            assert!(!health.healthy);
            let detail = health.detail.unwrap();
            assert!(detail.contains("REDIS_URL"));
            assert!(!detail.contains("secret-password"));
            let oversized_window = Duration::from_millis((MAX_LUA_INTEGER + 1) as u64);
            assert!(matches!(
                limiter.check("key", 1, oversized_window).await,
                Err(RateLimitError::InvalidInput(_))
            ));
        }
    }

    #[tokio::test]
    async fn redis_rate_limiter_live_integration_when_configured() {
        let Ok(url) = env::var("TEST_REDIS_URL") else {
            return;
        };
        let limiter = Arc::new(RedisRateLimiter::new(&RateLimitConfig {
            redis_url: Some(url),
            key_prefix: format!("ai_saas:rl:test:{}", Uuid::new_v4()),
            ..RateLimitConfig::default()
        }));
        limiter.warm_connect().await.unwrap();
        let health = limiter.health_check().await;
        assert!(health.healthy, "{health:?}");
        let window = Duration::from_secs(10);
        let short_window = Duration::from_millis(50);
        let first = limiter.check("shared", 2, window).await;
        let second = limiter.check("shared", 2, window).await;
        let denied = limiter.check("shared", 2, window).await;
        let isolated = limiter.check("isolated", 2, window).await;
        let before_expiry = limiter.check("short", 2, short_window).await;
        tokio::time::sleep(short_window).await;
        let after_expiry = limiter.check("short", 2, short_window).await;

        let tasks: Vec<_> = (0..32)
            .map(|_| {
                let limiter = Arc::clone(&limiter);
                tokio::spawn(async move { limiter.check("burst", 10, window).await })
            })
            .collect();
        let mut burst_decisions = Vec::new();
        for task in tasks {
            burst_decisions.push(task.await);
        }

        let mut manager = limiter.connection().await.unwrap();
        let rolling_key = limiter.redis_key("rolling");
        let rolling_first = limiter.check("rolling", 2, window).await;
        let rolling_second = limiter.check("rolling", 2, window).await;
        let (oldest_member,): (String,) = redis::cmd("ZRANGE")
            .arg(&rolling_key)
            .arg(0)
            .arg(0)
            .query_async(&mut manager)
            .await
            .unwrap();
        // Age one entry explicitly so scheduler delays cannot decide which entry expires.
        let _: f64 = redis::cmd("ZINCRBY")
            .arg(&rolling_key)
            .arg(-(window.as_millis() as i64 / 2))
            .arg(&oldest_member)
            .query_async(&mut manager)
            .await
            .unwrap();
        let rolling_denied = limiter.check("rolling", 2, window).await;
        let reduced_limit = limiter.check("rolling", 1, window).await;
        redis::cmd("ZADD")
            .arg(&rolling_key)
            .arg(0)
            .arg(&oldest_member)
            .exec_async(&mut manager)
            .await
            .unwrap();
        let rolling_recovered = limiter.check("rolling", 2, window).await;
        let rolling_still_denied = limiter.check("rolling", 2, window).await;

        redis::cmd("DEL")
            .arg(&[
                limiter.redis_key("shared"),
                limiter.redis_key("isolated"),
                limiter.redis_key("short"),
                limiter.redis_key("burst"),
                rolling_key,
            ])
            .exec_async(&mut manager)
            .await
            .unwrap();

        let first = first.unwrap();
        assert_eq!(
            first,
            RateLimitDecision {
                allowed: true,
                limit: 2,
                remaining: 1,
                reset_after_secs: 10,
                degraded: false
            }
        );
        let second = second.unwrap();
        assert!(second.allowed);
        assert_eq!(second.remaining, 0);
        let denied = denied.unwrap();
        assert!(!denied.allowed);
        assert_eq!(denied.remaining, 0);
        assert_eq!(isolated.unwrap(), first);
        let before_expiry = before_expiry.unwrap();
        assert!(before_expiry.allowed);
        assert_eq!(before_expiry.remaining, 1);
        assert_eq!(before_expiry.reset_after_secs, 1);
        let after_expiry = after_expiry.unwrap();
        assert!(after_expiry.allowed);
        assert_eq!(after_expiry.remaining, 1);
        assert_eq!(after_expiry.reset_after_secs, 1);

        let mut allowed_remaining = Vec::new();
        let mut denied_count = 0;
        for result in burst_decisions {
            let decision = result.unwrap().unwrap();
            if decision.allowed {
                allowed_remaining.push(decision.remaining);
            } else {
                denied_count += 1;
                assert_eq!(decision.remaining, 0);
                assert!(decision.reset_after_secs >= 1);
            }
        }
        allowed_remaining.sort_unstable();
        assert_eq!(allowed_remaining, (0..10).collect::<Vec<_>>());
        assert_eq!(denied_count, 22);

        assert!(rolling_first.unwrap().allowed);
        assert!(rolling_second.unwrap().allowed);
        let rolling_denied = rolling_denied.unwrap();
        assert!(!rolling_denied.allowed);
        let reduced_limit = reduced_limit.unwrap();
        assert!(!reduced_limit.allowed);
        assert!(reduced_limit.reset_after_secs > rolling_denied.reset_after_secs);
        let recovered = rolling_recovered.unwrap();
        assert!(recovered.allowed);
        assert_eq!(recovered.remaining, 0);
        assert!(!rolling_still_denied.unwrap().allowed);
    }

    async fn echo_request(app: &Router, token: Option<&str>) -> Response {
        let mut request = Request::builder()
            .method(Method::POST)
            .uri("/api/echo")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ORIGIN, "http://localhost:3000");
        if let Some(token) = token {
            request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        app.clone()
            .oneshot(request.body(Body::from(r#"{"message":"hello"}"#)).unwrap())
            .await
            .unwrap()
    }

    fn numeric_header(response: &Response, name: &str) -> u64 {
        response.headers()[name].to_str().unwrap().parse().unwrap()
    }

    fn assert_rate_limit(response: &Response, limit: u64, remaining: u64) {
        assert_eq!(numeric_header(response, "x-ratelimit-limit"), limit);
        assert_eq!(numeric_header(response, "x-ratelimit-remaining"), remaining);
        assert!(numeric_header(response, "x-ratelimit-reset") >= 1);
    }

    async fn assert_throttled(response: Response, limit: u64, degraded: bool) {
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_rate_limit(&response, limit, 0);
        let retry_after = numeric_header(&response, "retry-after");
        assert_eq!(retry_after, numeric_header(&response, "x-ratelimit-reset"));
        assert_eq!(
            response.headers().get("x-ratelimit-degraded"),
            degraded.then_some(&HeaderValue::from_static("true")),
        );
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let payload: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["error"]["code"], "TOO_MANY_REQUESTS");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn rate_limit_middleware_uses_database_limits_and_isolates_tenants(db: ai_db::PgPool) {
        let mut config = test_config(None);
        config.auth_required = true;
        config.jwt_secret = Some("test-rate-limit-signing-secret-32-bytes".to_string());
        let mut tokens = Vec::new();
        for (slug, limit) in [("tenant-a", 2_i32), ("tenant-b", 4)] {
            let signup = ai_db::TenantRepository::create_tenant_with_owner(
                &db,
                slug,
                slug,
                &format!("{slug}@example.com"),
                "test-password-hash",
                0,
            )
            .await
            .unwrap();
            let (token, _) = crate::auth::issue_access_token(&config, &signup.user).unwrap();
            tokens.push(token);
            sqlx::query("UPDATE tenants SET rpm_limit = $1 WHERE id = $2")
                .bind(limit)
                .bind(signup.tenant.id)
                .execute(&db)
                .await
                .unwrap();
        }
        let app = build_app(AppState::new(config, db));
        let anonymous = echo_request(&app, None).await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
        assert!(!anonymous.headers().contains_key("x-ratelimit-limit"));

        for remaining in [1, 0] {
            let response = echo_request(&app, Some(&tokens[0])).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_rate_limit(&response, 2, remaining);
            assert!(!response.headers().contains_key("retry-after"));
            assert!(!response.headers().contains_key("x-ratelimit-degraded"));
        }
        let denied = echo_request(&app, Some(&tokens[0])).await;
        let exposed = denied.headers()[header::ACCESS_CONTROL_EXPOSE_HEADERS]
            .to_str()
            .unwrap();
        for name in [
            "retry-after",
            "x-ratelimit-limit",
            "x-ratelimit-remaining",
            "x-ratelimit-reset",
            "x-ratelimit-degraded",
        ] {
            assert!(
                exposed
                    .split(',')
                    .any(|entry| entry.trim().eq_ignore_ascii_case(name))
            );
        }
        assert_throttled(denied, 2, false).await;

        let isolated = echo_request(&app, Some(&tokens[1])).await;
        assert_eq!(isolated.status(), StatusCode::OK);
        assert_rate_limit(&isolated, 4, 3);
    }

    #[tokio::test]
    async fn unreachable_redis_middleware_obeys_fail_closed_and_local_fallback() {
        fn unreachable_config(policy: RateLimitFailurePolicy) -> crate::state::AppConfig {
            let mut config = test_config(None);
            config.rate_limit = RateLimitConfig {
                backend: RateLimitBackend::Redis,
                redis_url: Some("redis://127.0.0.1:1".to_string()),
                failure_policy: policy,
                connect_timeout_ms: 100,
                response_timeout_ms: 100,
                retries: 0,
                ..RateLimitConfig::default()
            };
            config
        }

        let config = unreachable_config(FailClosed);
        let db = ai_db::connect_lazy(&config.database_url).unwrap();
        let closed = build_app(AppState::new(config, db.clone()));
        let unavailable = echo_request(&closed, None).await;
        assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(!unavailable.headers().contains_key("x-ratelimit-degraded"));

        let fallback = build_app(AppState::new(unreachable_config(FallbackLocal), db));
        let limit = u64::try_from(TenantContext::dev_default().rpm_limit).unwrap();
        for remaining in (0..limit).rev() {
            let response = echo_request(&fallback, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_rate_limit(&response, limit, remaining);
            assert_eq!(response.headers()["x-ratelimit-degraded"], "true");
        }
        assert_throttled(echo_request(&fallback, None).await, limit, true).await;
    }

    #[tokio::test]
    async fn rate_limit_middleware_recovers_after_configured_window() {
        let mut config = test_config(None);
        config.rate_limit.window_secs = 1;
        let db = ai_db::connect_lazy(&config.database_url).unwrap();
        let state = AppState::new(config, db);
        let app = Router::new()
            .route("/api/echo", post(crate::echo))
            .route_layer(middleware::from_fn_with_state(state, rate_limit_middleware))
            .layer(Extension(TenantContext {
                rpm_limit: 1,
                ..TenantContext::dev_default()
            }));

        let first = echo_request(&app, None).await;
        assert_eq!(first.status(), StatusCode::OK);
        assert_rate_limit(&first, 1, 0);
        assert_eq!(numeric_header(&first, "x-ratelimit-reset"), 1);
        assert_throttled(echo_request(&app, None).await, 1, false).await;
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let recovered = echo_request(&app, None).await;
        assert_eq!(recovered.status(), StatusCode::OK);
        assert_rate_limit(&recovered, 1, 0);
    }
}
