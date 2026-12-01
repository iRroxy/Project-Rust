use ai_core::{
    InMemoryRateLimiter, RateLimitDecision, RateLimitError, RateLimitFailurePolicy, RateLimiter,
    RateLimiterHealth, ResilientRateLimiter, provider::BoxFuture, rate_limit::validate_input,
};
use redis::aio::{ConnectionManager, ConnectionManagerConfig};
use std::{env, fmt, sync::Arc, time::Duration};
use tokio::sync::RwLock;
use uuid::Uuid;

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
            .finish()
    }
}

impl RateLimitConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|name| env::var(name).ok())
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let value = |name| {
            lookup(name)
                .map(|raw| raw.trim().to_string())
                .filter(|raw| !raw.is_empty())
        };
        let defaults = Self::default();
        Self {
            backend: value("RATE_LIMIT_BACKEND")
                .as_deref()
                .and_then(RateLimitBackend::parse_str)
                .unwrap_or(defaults.backend),
            redis_url: value("REDIS_URL"),
            failure_policy: value("RATE_LIMIT_FAILURE_POLICY")
                .as_deref()
                .and_then(RateLimitFailurePolicy::parse_str)
                .unwrap_or(defaults.failure_policy),
            connect_timeout_ms: value("REDIS_CONNECT_TIMEOUT_MS")
                .and_then(|raw| raw.parse().ok())
                .filter(|&timeout| timeout > 0)
                .unwrap_or(defaults.connect_timeout_ms),
            response_timeout_ms: value("REDIS_RESPONSE_TIMEOUT_MS")
                .and_then(|raw| raw.parse().ok())
                .filter(|&timeout| timeout > 0)
                .unwrap_or(defaults.response_timeout_ms),
            retries: value("REDIS_RETRIES")
                .and_then(|raw| raw.parse().ok())
                .unwrap_or(defaults.retries),
            key_prefix: value("RATE_LIMIT_KEY_PREFIX").unwrap_or(defaults.key_prefix),
        }
    }
}

pub struct RedisRateLimiter {
    client: Result<redis::Client, RateLimitError>,
    manager_config: ConnectionManagerConfig,
    manager: RwLock<Option<ConnectionManager>>,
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
            manager: RwLock::new(None),
            key_prefix: config.key_prefix.clone(),
        }
    }

    async fn connection(&self) -> Result<ConnectionManager, RateLimitError> {
        if let Some(manager) = self.manager.read().await.clone() {
            return Ok(manager);
        }
        let client = self.client.as_ref().map_err(Clone::clone)?;
        let connected =
            ConnectionManager::new_with_config(client.clone(), self.manager_config.clone())
                .await
                .map_err(|err| redis_error("connect", err))?;
        let mut manager = self.manager.write().await;
        Ok(manager.get_or_insert(connected).clone())
    }

    #[allow(dead_code)]
    pub async fn warm_connect(&self) -> Result<(), RateLimitError> {
        self.connection().await.map(|_| ())
    }

    fn redis_key(&self, key: &str) -> String {
        format!("{}:{key}", self.key_prefix)
    }

    /// The read and conditional write are not atomic. Day 99 moves the full check
    /// to a single-round-trip Lua script and adds Tower middleware.
    async fn check_redis(
        &self,
        key: &str,
        limit: u32,
        window: Duration,
    ) -> Result<RateLimitDecision, RateLimitError> {
        validate_input(key, limit, window)?;
        let window_ms = i64::try_from(window.as_nanos().div_ceil(1_000_000)).map_err(|_| {
            RateLimitError::InvalidInput("window is too large for Redis".to_string())
        })?;
        let key = self.redis_key(key);
        let mut manager = self.connection().await?;
        let (seconds, micros): (i64, i64) = redis::cmd("TIME")
            .query_async(&mut manager)
            .await
            .map_err(|err| redis_error("TIME", err))?;
        let now_ms = seconds * 1000 + micros / 1000;
        let (count, oldest): (u64, Vec<(String, i64)>) = redis::pipe()
            .cmd("ZREMRANGEBYSCORE")
            .arg(&key)
            .arg("-inf")
            .arg(now_ms - window_ms)
            .ignore()
            .cmd("ZCARD")
            .arg(&key)
            .cmd("ZRANGE")
            .arg(&key)
            .arg(0)
            .arg(0)
            .arg("WITHSCORES")
            .query_async(&mut manager)
            .await
            .map_err(|err| redis_error("read window", err))?;

        let allowed = count < u64::from(limit);
        if allowed {
            redis::pipe()
                .atomic()
                .cmd("ZADD")
                .arg(&key)
                .arg(now_ms)
                .arg(Uuid::new_v4().to_string())
                .ignore()
                .cmd("PEXPIRE")
                .arg(&key)
                .arg(window_ms)
                .ignore()
                .exec_async(&mut manager)
                .await
                .map_err(|err| redis_error("write window", err))?;
        }

        let elapsed_ms = oldest
            .first()
            .map_or(0, |(_, score)| now_ms.saturating_sub(*score).max(0));
        let reset_ms = (window_ms as u64).saturating_sub(elapsed_ms as u64);
        Ok(RateLimitDecision {
            allowed,
            limit,
            remaining: if allowed { limit - count as u32 - 1 } else { 0 },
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

#[cfg(test)]
mod tests {
    use super::*;
    use RateLimitFailurePolicy::{FailClosed, FailOpen, FallbackLocal};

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
        ]);
        let config =
            RateLimitConfig::from_lookup(|name| values.get(name).map(|raw| raw.to_string()));
        assert_eq!(config.backend, RateLimitBackend::Redis);
        assert_eq!(config.redis_url.as_deref(), Some(values["REDIS_URL"]));
        assert_eq!(config.failure_policy, FailClosed);
        assert_eq!(config.connect_timeout_ms, 240);
        assert_eq!(config.response_timeout_ms, 150);
        assert_eq!(config.retries, 0);
        assert_eq!(config.key_prefix, "custom:rl");
        let debug = format!("{config:?}");
        assert!(debug.contains("redis_url: Some(\"[REDACTED]\")"));
        assert!(!debug.contains("secret-password"));
        assert!(!debug.contains("redis-user"));
    }

    #[test]
    fn automatic_backend_selection_respects_redis_url_and_memory_override() {
        let mut config = RateLimitConfig::from_lookup(|_| Some(" ".to_string()));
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
        }
    }

    #[tokio::test]
    async fn redis_rate_limiter_live_integration_when_configured() {
        let Ok(url) = env::var("TEST_REDIS_URL") else {
            return;
        };
        let limiter = RedisRateLimiter::new(&RateLimitConfig {
            redis_url: Some(url),
            key_prefix: format!("ai_saas:rl:test:{}", Uuid::new_v4()),
            ..RateLimitConfig::default()
        });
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

        let mut manager = limiter.connection().await.unwrap();
        redis::cmd("DEL")
            .arg(&[
                limiter.redis_key("shared"),
                limiter.redis_key("isolated"),
                limiter.redis_key("short"),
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
        assert_eq!(before_expiry.unwrap().remaining, 1);
        let after_expiry = after_expiry.unwrap();
        assert!(after_expiry.allowed);
        assert_eq!(after_expiry.remaining, 1);
        assert_eq!(after_expiry.reset_after_secs, 1);
    }
}
