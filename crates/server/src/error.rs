use ai_core::{EmbeddingError, HybridSearchError};
use ai_db::{AgentRunRepoError, ChunkRepoError, TenantRepoError};
use axum::{
    Json,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("{0}")]
    NotFound(String),

    #[error("{0}")]
    BadRequest(String),

    #[error("{0}")]
    Unauthorized(String),

    #[error("{0}")]
    Forbidden(String),

    #[error("{0}")]
    PaymentRequired(String),

    #[error("{message}")]
    TooManyRequests {
        message: String,
        retry_after_secs: u64,
    },

    #[error("{0}")]
    Conflict(String),

    #[error("{0}")]
    ServiceUnavailable(String),

    #[error("Internal server error")]
    Internal(#[from] anyhow::Error),

    #[error("Database error")]
    Database(#[from] sqlx::Error),
}

impl From<ai_core::RateLimitError> for AppError {
    fn from(error: ai_core::RateLimitError) -> Self {
        match error {
            ai_core::RateLimitError::InvalidInput(message) => Self::BadRequest(message),
            ai_core::RateLimitError::BackendUnavailable(message) => {
                Self::ServiceUnavailable(message)
            }
        }
    }
}

impl From<EmbeddingError> for AppError {
    fn from(err: EmbeddingError) -> Self {
        match err {
            EmbeddingError::MissingApiKey => {
                Self::ServiceUnavailable("embedding provider API key is not configured".to_string())
            }
            EmbeddingError::RateLimited { .. } => {
                tracing::warn!(error = %err, "Embedding provider rate limited request");
                Self::ServiceUnavailable(
                    "embedding provider is rate limited; please retry shortly".to_string(),
                )
            }
            EmbeddingError::InvalidInput(msg) => Self::BadRequest(msg),
            EmbeddingError::DimensionMismatch {
                expected, actual, ..
            } => Self::BadRequest(format!(
                "embedding dimension mismatch: expected {expected}, got {actual}"
            )),
            EmbeddingError::Network(ref detail) => {
                tracing::error!(error = %detail, "Network error calling embedding provider");
                Self::ServiceUnavailable(
                    "embedding provider is temporarily unreachable; please retry".to_string(),
                )
            }
            EmbeddingError::Upstream {
                status,
                ref message,
            } if matches!(status, 408 | 500..=599) => {
                tracing::error!(status, error = %message, "Transient upstream embedding failure");
                Self::ServiceUnavailable(
                    "embedding provider is temporarily unavailable; please retry".to_string(),
                )
            }
            other => Self::Internal(other.into()),
        }
    }
}

impl From<ChunkRepoError> for AppError {
    fn from(err: ChunkRepoError) -> Self {
        match err {
            ChunkRepoError::InvalidChunk { .. }
            | ChunkRepoError::InvalidQuery(_)
            | ChunkRepoError::DimensionMismatch { .. }
            | ChunkRepoError::NonFiniteEmbedding { .. } => Self::BadRequest(err.to_string()),
            ChunkRepoError::StaleSyncPlan => {
                Self::Conflict("document changed during ingestion; please retry".to_string())
            }
            ChunkRepoError::Database(db_err) => Self::Database(db_err),
        }
    }
}

impl From<AgentRunRepoError> for AppError {
    fn from(err: AgentRunRepoError) -> Self {
        match err {
            AgentRunRepoError::InvalidInput(msg) => Self::BadRequest(msg),
            AgentRunRepoError::NotFound(msg) => Self::NotFound(msg),
            AgentRunRepoError::InvalidState(msg) => Self::Conflict(msg),
            AgentRunRepoError::Database(db_err) => Self::Database(db_err),
        }
    }
}

impl From<TenantRepoError> for AppError {
    fn from(err: TenantRepoError) -> Self {
        match err {
            TenantRepoError::InvalidInput(msg) => Self::BadRequest(msg),
            TenantRepoError::Conflict(msg) => Self::Conflict(msg),
            TenantRepoError::NotFound(msg) => Self::NotFound(msg),
            TenantRepoError::InsufficientBalance(msg) => Self::PaymentRequired(msg),
            TenantRepoError::Database(db_err) => Self::Database(db_err),
        }
    }
}

impl From<HybridSearchError> for AppError {
    fn from(err: HybridSearchError) -> Self {
        match err {
            HybridSearchError::InvalidQuery(msg) => Self::BadRequest(msg),
            HybridSearchError::Embedding(emb_err) => Self::from(emb_err),
            HybridSearchError::VectorChannel(detail) => {
                tracing::error!(error = %detail, "Hybrid search vector channel failed");
                Self::ServiceUnavailable("vector search channel failed; please retry".to_string())
            }
            HybridSearchError::KeywordChannel(detail) => {
                tracing::error!(error = %detail, "Hybrid search keyword channel failed");
                Self::ServiceUnavailable("keyword search channel failed; please retry".to_string())
            }
            HybridSearchError::BothChannelsFailed { vector, keyword } => {
                tracing::error!(
                    vector_error = %vector,
                    keyword_error = %keyword,
                    "Both hybrid search channels failed"
                );
                Self::ServiceUnavailable(
                    "hybrid search is temporarily unavailable; please retry".to_string(),
                )
            }
        }
    }
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    code: &'static str,
    message: String,
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, code, message) = match &self {
            AppError::Database(sqlx::Error::RowNotFound) => (
                StatusCode::NOT_FOUND,
                "NOT_FOUND",
                "resource not found".to_string(),
            ),
            AppError::Database(sqlx::Error::PoolTimedOut) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "SERVICE_UNAVAILABLE",
                "database connection pool exhausted; please retry".to_string(),
            ),
            AppError::Database(sqlx::Error::Database(db_err))
                if db_err.code().as_deref() == Some("23503") =>
            {
                (
                    StatusCode::NOT_FOUND,
                    "NOT_FOUND",
                    "referenced resource not found".to_string(),
                )
            }
            AppError::Database(err) => {
                tracing::error!(error = ?err, "Database error occurred");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "DATABASE_ERROR",
                    "A database error occurred".to_string(),
                )
            }
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, "NOT_FOUND", msg.clone()),
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, "BAD_REQUEST", msg.clone()),
            AppError::Unauthorized(msg) => (StatusCode::UNAUTHORIZED, "UNAUTHORIZED", msg.clone()),
            AppError::Forbidden(msg) => (StatusCode::FORBIDDEN, "FORBIDDEN", msg.clone()),
            AppError::PaymentRequired(msg) => (
                StatusCode::PAYMENT_REQUIRED,
                "PAYMENT_REQUIRED",
                msg.clone(),
            ),
            AppError::TooManyRequests { message, .. } => (
                StatusCode::TOO_MANY_REQUESTS,
                "TOO_MANY_REQUESTS",
                message.clone(),
            ),
            AppError::Conflict(msg) => (StatusCode::CONFLICT, "CONFLICT", msg.clone()),
            AppError::ServiceUnavailable(msg) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "SERVICE_UNAVAILABLE",
                msg.clone(),
            ),
            AppError::Internal(err) => {
                tracing::error!(error = ?err, "Internal server error occurred");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "INTERNAL_ERROR",
                    "An unexpected internal error occurred".to_string(),
                )
            }
        };

        let body = Json(ErrorResponse {
            error: ErrorDetail { code, message },
        });

        let mut response = (status, body).into_response();
        if let AppError::TooManyRequests {
            retry_after_secs, ..
        } = &self
            && let Ok(val) = HeaderValue::from_str(&retry_after_secs.to_string())
        {
            response.headers_mut().insert(header::RETRY_AFTER, val);
        }
        response
    }
}

pub type AppResult<T> = Result<T, AppError>;
