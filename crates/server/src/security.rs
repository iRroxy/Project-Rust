use crate::{analytics::UsageRecorder, state::AppState};
use axum::{
    Router,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, header},
    middleware::Next,
    response::Response,
};
use hyper::server::conn::http1::Builder;
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use std::{future::Future, sync::Arc, time::Duration};
use tokio::{net::TcpListener, task::JoinSet};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use uuid::Uuid;

pub const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const PERMISSIONS_POLICY: HeaderName = HeaderName::from_static("permissions-policy");
const X_PERMITTED_CROSS_DOMAIN_POLICIES: HeaderName =
    HeaderName::from_static("x-permitted-cross-domain-policies");

const NOSNIFF_VALUE: HeaderValue = HeaderValue::from_static("nosniff");
const DENY_VALUE: HeaderValue = HeaderValue::from_static("DENY");
const NO_REFERRER_VALUE: HeaderValue = HeaderValue::from_static("no-referrer");
const PERMISSIONS_POLICY_VALUE: HeaderValue =
    HeaderValue::from_static("camera=(), microphone=(), geolocation=()");
const NONE_VALUE: HeaderValue = HeaderValue::from_static("none");
const HSTS_VALUE: HeaderValue = HeaderValue::from_static("max-age=31536000; includeSubDomains");

const MAX_REQUEST_ID_LEN: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestId(pub Arc<str>);

impl RequestId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn is_valid_request_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_REQUEST_ID_LEN
        && value.bytes().all(|byte| {
            matches!(
                byte,
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b':'
            )
        })
}

pub(crate) fn client_request_id(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(&X_REQUEST_ID)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|candidate| is_valid_request_id(candidate))
}

pub async fn security_headers_middleware(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Response {
    let request_id = RequestId(Arc::from(Uuid::new_v4().to_string()));
    req.extensions_mut().insert(request_id.clone());

    let mut response = next.run(req).await;
    let headers = response.headers_mut();

    if let Ok(value) = HeaderValue::from_str(request_id.as_str()) {
        headers.insert(X_REQUEST_ID, value);
    }
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, NOSNIFF_VALUE);
    headers.insert(header::X_FRAME_OPTIONS, DENY_VALUE);
    headers.insert(header::REFERRER_POLICY, NO_REFERRER_VALUE);
    headers.insert(PERMISSIONS_POLICY, PERMISSIONS_POLICY_VALUE);
    headers.insert(X_PERMITTED_CROSS_DOMAIN_POLICIES, NONE_VALUE);

    if state.config.is_production() {
        headers.insert(header::STRICT_TRANSPORT_SECURITY, HSTS_VALUE);
    }

    response
}

/// Serve the HTTP router and bound post-signal connection draining with `drain_timeout`.
pub async fn serve_with_drain_timeout<F>(
    listener: TcpListener,
    app: Router,
    shutdown: F,
    drain_timeout: Duration,
    tasks: TaskTracker,
    usage: Option<UsageRecorder>,
) -> std::io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let draining = CancellationToken::new();
    let mut connections = JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            biased;
            _ = &mut shutdown => break,
            _ = connections.join_next(), if !connections.is_empty() => {},
            accepted = listener.accept() => {
                let socket = match accepted {
                    Ok((socket, _)) => socket,
                    Err(error) => {
                        tracing::warn!(%error, "HTTP accept failed");
                        tokio::select! {
                            _ = &mut shutdown => break,
                            _ = tokio::time::sleep(Duration::from_millis(100)) => continue,
                        }
                    }
                };
                let service = TowerToHyperService::new(app.clone());
                let draining = draining.clone();
                connections.spawn(async move {
                    let builder = Builder::new();
                    let connection = builder.serve_connection(TokioIo::new(socket), service);
                    tokio::pin!(connection);
                    let result = tokio::select! {
                        result = &mut connection => result,
                        _ = draining.cancelled() => {
                            connection.as_mut().graceful_shutdown();
                            connection.await
                        }
                    };
                    if let Err(error) = result {
                        tracing::debug!(%error, "HTTP connection closed with an error");
                    }
                });
            }
        }
    }
    drop(listener);
    draining.cancel();
    if tokio::time::timeout(drain_timeout, async {
        while connections.join_next().await.is_some() {}
    })
    .await
    .is_err()
    {
        tracing::warn!(?drain_timeout, "Forcing remaining HTTP connections closed");
        connections.shutdown().await;
    }

    tasks.close();
    let cleanup_timeout = Duration::from_secs(10);
    if tokio::time::timeout(cleanup_timeout, tasks.wait())
        .await
        .is_err()
    {
        tracing::error!(
            remaining = tasks.len(),
            "Background tasks exceeded shutdown cleanup deadline"
        );
    }
    if let Some(usage) = usage {
        if tokio::time::timeout(cleanup_timeout, usage.flush())
            .await
            .is_err()
        {
            tracing::warn!("Usage flush exceeded shutdown cleanup deadline");
        }
        tracing::info!(
            dropped_usage_events = usage.dropped_events(),
            "Usage recorder drained"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, tests::test_config};
    use axum::{body::Body, http::StatusCode};
    use tower::ServiceExt;

    #[tokio::test]
    async fn security_headers_and_request_id_applied() {
        let mut cfg = test_config(None);
        cfg.app_env = "production".into();
        cfg.auth_required = true;
        cfg.cors_allow_origins = vec!["https://app.example.com/".into()];
        let db = ai_db::connect_lazy(&cfg.database_url).unwrap();
        let app = build_app(AppState::new(cfg, db));

        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::X_FRAME_OPTIONS], "DENY");
        assert_eq!(
            resp.headers()[header::STRICT_TRANSPORT_SECURITY],
            "max-age=31536000; includeSubDomains"
        );
        assert!(Uuid::parse_str(resp.headers()["x-request-id"].to_str().unwrap()).is_ok());
    }
}
