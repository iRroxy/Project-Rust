use crate::provider::BoxFuture;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitDecision {
    pub allowed: bool,
    pub limit: u32,
    pub remaining: u32,
    pub reset_after_secs: u64,
    pub degraded: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateLimitFailurePolicy {
    #[default]
    FallbackLocal,
    FailOpen,
    FailClosed,
}

impl RateLimitFailurePolicy {
    pub fn parse_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fallback_local" => Some(Self::FallbackLocal),
            "fail_open" => Some(Self::FailOpen),
            "fail_closed" => Some(Self::FailClosed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RateLimitError {
    #[error("invalid rate limit parameter: {0}")]
    InvalidInput(String),
    #[error("rate limiter backend unavailable: {0}")]
    BackendUnavailable(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimiterHealth {
    pub backend: &'static str,
    pub healthy: bool,
    pub degraded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

pub trait RateLimiter: Send + Sync {
    fn backend_name(&self) -> &'static str;

    fn check<'a>(
        &'a self,
        key: &'a str,
        limit: u32,
        window: Duration,
    ) -> BoxFuture<'a, Result<RateLimitDecision, RateLimitError>>;

    fn health_check<'a>(&'a self) -> BoxFuture<'a, RateLimiterHealth>;
}

pub fn validate_input(key: &str, limit: u32, window: Duration) -> Result<(), RateLimitError> {
    let message = if key.trim().is_empty() {
        "key must not be empty"
    } else if limit == 0 {
        "limit must be positive"
    } else if window.is_zero() {
        "window must be positive"
    } else {
        return Ok(());
    };
    Err(RateLimitError::InvalidInput(message.to_string()))
}

const PRUNE_INTERVAL: usize = 256;

struct Bucket {
    timestamps: VecDeque<Instant>,
    window: Duration,
}

#[derive(Default)]
struct MemoryState {
    buckets: HashMap<String, Bucket>,
    checks_since_prune: usize,
}

#[derive(Default)]
pub struct InMemoryRateLimiter {
    state: Mutex<MemoryState>,
}

impl InMemoryRateLimiter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn check_at(
        &self,
        key: &str,
        limit: u32,
        window: Duration,
        now: Instant,
    ) -> Result<RateLimitDecision, RateLimitError> {
        self.check_with_clock(key, limit, window, || now)
    }

    fn check_with_clock(
        &self,
        key: &str,
        limit: u32,
        window: Duration,
        clock: impl FnOnce() -> Instant,
    ) -> Result<RateLimitDecision, RateLimitError> {
        validate_input(key, limit, window)?;
        let mut state = self.state.lock().map_err(|_| {
            RateLimitError::BackendUnavailable("memory rate limiter lock is poisoned".to_string())
        })?;
        let now = clock();
        let bucket = state
            .buckets
            .entry(key.to_string())
            .or_insert_with(|| Bucket {
                timestamps: VecDeque::new(),
                window,
            });
        bucket.window = window;
        let timestamps = &mut bucket.timestamps;
        while timestamps
            .front()
            .is_some_and(|&timestamp| now.saturating_duration_since(timestamp) >= window)
        {
            timestamps.pop_front();
        }

        let allowed = timestamps.len() < limit as usize;
        if allowed {
            timestamps.push_back(now);
        }
        let reset_after = timestamps.front().map_or(Duration::ZERO, |&oldest| {
            window.saturating_sub(now.saturating_duration_since(oldest))
        });
        let decision = RateLimitDecision {
            allowed,
            limit,
            remaining: if allowed {
                limit - timestamps.len() as u32
            } else {
                0
            },
            reset_after_secs: reset_after
                .as_secs()
                .saturating_add(u64::from(reset_after.subsec_nanos() != 0)),
            degraded: false,
        };

        state.checks_since_prune += 1;
        if state.checks_since_prune == PRUNE_INTERVAL {
            state.buckets.retain(|_, bucket| {
                bucket
                    .timestamps
                    .back()
                    .is_some_and(|&latest| now.saturating_duration_since(latest) < bucket.window)
            });
            state.checks_since_prune = 0;
        }
        Ok(decision)
    }
}

impl RateLimiter for InMemoryRateLimiter {
    fn backend_name(&self) -> &'static str {
        "memory"
    }

    fn check<'a>(
        &'a self,
        key: &'a str,
        limit: u32,
        window: Duration,
    ) -> BoxFuture<'a, Result<RateLimitDecision, RateLimitError>> {
        Box::pin(async move { self.check_with_clock(key, limit, window, Instant::now) })
    }

    fn health_check<'a>(&'a self) -> BoxFuture<'a, RateLimiterHealth> {
        Box::pin(async move {
            RateLimiterHealth {
                backend: self.backend_name(),
                healthy: true,
                degraded: false,
                detail: None,
            }
        })
    }
}

pub struct ResilientRateLimiter {
    primary: Arc<dyn RateLimiter>,
    fallback: Arc<InMemoryRateLimiter>,
    policy: RateLimitFailurePolicy,
}

impl ResilientRateLimiter {
    pub fn new(
        primary: Arc<dyn RateLimiter>,
        fallback: Arc<InMemoryRateLimiter>,
        policy: RateLimitFailurePolicy,
    ) -> Self {
        Self {
            primary,
            fallback,
            policy,
        }
    }
}

impl RateLimiter for ResilientRateLimiter {
    fn backend_name(&self) -> &'static str {
        self.primary.backend_name()
    }

    fn check<'a>(
        &'a self,
        key: &'a str,
        limit: u32,
        window: Duration,
    ) -> BoxFuture<'a, Result<RateLimitDecision, RateLimitError>> {
        Box::pin(async move {
            let err = match self.primary.check(key, limit, window).await {
                result @ (Ok(_) | Err(RateLimitError::InvalidInput(_))) => return result,
                Err(err @ RateLimitError::BackendUnavailable(_)) => err,
            };
            tracing::warn!(backend = self.backend_name(), policy = ?self.policy, error = %err, "Rate limiter backend unavailable");
            match self.policy {
                RateLimitFailurePolicy::FailOpen => Ok(RateLimitDecision {
                    allowed: true,
                    limit,
                    remaining: limit.saturating_sub(1),
                    reset_after_secs: window.as_secs().max(1),
                    degraded: true,
                }),
                RateLimitFailurePolicy::FailClosed => Err(err),
                RateLimitFailurePolicy::FallbackLocal => {
                    let mut decision = self.fallback.check(key, limit, window).await?;
                    decision.degraded = true;
                    Ok(decision)
                }
            }
        })
    }

    fn health_check<'a>(&'a self) -> BoxFuture<'a, RateLimiterHealth> {
        Box::pin(async move {
            let mut health = self.primary.health_check().await;
            if !health.healthy {
                health.degraded = self.policy != RateLimitFailurePolicy::FailClosed;
            }
            health
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_enforces_limit_and_isolates_keys() {
        let limiter = InMemoryRateLimiter::new();
        let w = Duration::from_secs(10);
        let now = Instant::now();
        assert!(limiter.check_at("k1", 1, w, now).unwrap().allowed);
        assert!(!limiter.check_at("k1", 1, w, now).unwrap().allowed);
        assert!(limiter.check_at("k2", 1, w, now).unwrap().allowed);
        assert!(limiter.check_at("", 1, w, now).is_err());
    }
}
