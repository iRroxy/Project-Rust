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
    use axum::{
        body::{Body, Bytes},
        http::{Method, StatusCode},
        routing::get,
    };
    use futures_util::stream;
    use std::convert::Infallible;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::Notify,
    };
    use tower::ServiceExt;

    fn test_app(app_env: &str, auth_required: bool) -> Router {
        let mut config = test_config(None);
        config.app_env = app_env.to_string();
        config.auth_required = auth_required;
        if config.is_production() {
            config.cors_allow_origins = vec!["https://app.example.com/".into()];
        }
        let db = ai_db::connect_lazy(&config.database_url).unwrap();
        build_app(AppState::new(config, db))
    }

    fn assert_common_security_headers(headers: &HeaderMap) {
        assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(headers[header::X_FRAME_OPTIONS], "DENY");
        assert_eq!(headers[header::REFERRER_POLICY], "no-referrer");
        assert_eq!(
            headers["permissions-policy"],
            "camera=(), microphone=(), geolocation=()"
        );
        assert_eq!(headers["x-permitted-cross-domain-policies"], "none");
        let request_id = headers["x-request-id"].to_str().unwrap();
        assert!(!request_id.is_empty());
    }

    #[tokio::test]
    async fn security_headers_applied_across_ok_auth_error_and_not_found() {
        let dev_app = test_app("development", true);

        for (uri, expected_status) in [
            ("/api/health", StatusCode::OK),
            ("/api/conversations", StatusCode::UNAUTHORIZED),
            ("/does-not-exist", StatusCode::NOT_FOUND),
        ] {
            let response = dev_app
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected_status, "uri={uri}");
            assert_common_security_headers(response.headers());
            assert!(
                !response
                    .headers()
                    .contains_key(header::STRICT_TRANSPORT_SECURITY),
                "HSTS must not be set outside production"
            );
            assert!(
                Uuid::parse_str(response.headers()["x-request-id"].to_str().unwrap()).is_ok(),
                "missing inbound X-Request-Id should generate UUIDv4"
            );
        }

        let prod_app = test_app("production", true);
        let prod_resp = prod_app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(prod_resp.status(), StatusCode::OK);
        assert_common_security_headers(prod_resp.headers());
        assert_eq!(
            prod_resp.headers()[header::STRICT_TRANSPORT_SECURITY],
            "max-age=31536000; includeSubDomains"
        );
    }

    #[tokio::test]
    async fn request_id_is_server_generated_and_exposed_to_cors() {
        let app = test_app("development", false);

        let valid_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .header("x-request-id", "  req-trace_123.45:edge  ")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let server_id = valid_resp.headers()["x-request-id"].to_str().unwrap();
        assert_eq!(Uuid::parse_str(server_id).unwrap().get_version_num(), 4);
        let mut headers = HeaderMap::new();
        headers.insert(
            X_REQUEST_ID,
            HeaderValue::from_static("  req-trace_123.45:edge  "),
        );
        assert_eq!(client_request_id(&headers), Some("req-trace_123.45:edge"));
        let repeated = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .header(X_REQUEST_ID, "req-trace_123.45:edge")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(repeated.headers()["x-request-id"], server_id);

        let unsafe_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .header("x-request-id", "bad id with spaces!")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let regenerated = unsafe_resp.headers()["x-request-id"].to_str().unwrap();
        assert_ne!(regenerated, "bad id with spaces!");
        assert!(Uuid::parse_str(regenerated).is_ok());

        let too_long = "a".repeat(MAX_REQUEST_ID_LEN + 1);
        let long_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .header("x-request-id", too_long.as_str())
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(Uuid::parse_str(long_resp.headers()["x-request-id"].to_str().unwrap()).is_ok());

        let preflight = app
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/api/health")
                    .header(header::ORIGIN, "http://localhost:3000")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
                    .header(header::ACCESS_CONTROL_REQUEST_HEADERS, "x-request-id")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let allow_headers = preflight.headers()[header::ACCESS_CONTROL_ALLOW_HEADERS]
            .to_str()
            .unwrap()
            .to_ascii_lowercase();
        assert!(allow_headers.contains("x-request-id"));
    }

    #[tokio::test]
    async fn production_cors_matches_canonical_browser_origin() {
        let response = test_app("production", true)
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/api/health")
                    .header(header::ORIGIN, "https://app.example.com")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN],
            "https://app.example.com"
        );
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn serve_with_drain_timeout_completes_fast_inflight_request(db: ai_db::PgPool) {
        use crate::{auth::TenantContext, billing::TokenReservationGuard};
        use axum::response::sse::{Event, Sse};
        use serde_json::json;
        use tokio_stream::wrappers::ReceiverStream;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown_notify = Arc::new(Notify::new());
        let waiter = shutdown_notify.clone();

        let state = AppState::new(test_config(None), db.clone());
        let tasks = state.background_tasks.clone();
        let usage = state.usage_recorder.clone();
        let finish_stream = Arc::new(Notify::new());
        let release = finish_stream.clone();
        let finish_settlement = Arc::new(Notify::new());
        let settle = finish_settlement.clone();
        let app = Router::new().route(
            "/slow-ok",
            get(move || async move {
                let guard = TokenReservationGuard::reserve(
                    &state,
                    &TenantContext::dev_default(),
                    100,
                    "shutdown-settlement".into(),
                    json!({}),
                )
                .await
                .unwrap();
                let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(2);
                state.background_tasks.spawn(async move {
                    sender
                        .send(Ok(Event::default().data("started")))
                        .await
                        .unwrap();
                    release.notified().await;
                    sender
                        .send(Ok(Event::default().data("drained-ok")))
                        .await
                        .unwrap();
                    drop(sender);
                    settle.notified().await;
                    guard.commit(8, json!({})).await.unwrap();
                });
                Sse::new(ReceiverStream::new(receiver))
            }),
        );

        let server_task = tokio::spawn(async move {
            serve_with_drain_timeout(
                listener,
                app,
                async move { waiter.notified().await },
                Duration::from_secs(2),
                tasks,
                Some(usage),
            )
            .await
        });

        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /slow-ok HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut raw = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !raw.ends_with(b"data: started\n\n\r\n") {
                raw.push(stream.read_u8().await.unwrap());
            }
        })
        .await
        .unwrap();
        shutdown_notify.notify_one();
        finish_stream.notify_one();
        tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut raw))
            .await
            .unwrap()
            .unwrap();
        let response_text = String::from_utf8_lossy(&raw);
        assert!(response_text.contains("200 OK"), "response={response_text}");
        assert!(response_text.contains("drained-ok"));

        assert!(!server_task.is_finished());
        finish_settlement.notify_one();
        server_task.await.unwrap().unwrap();
        let ledger = sqlx::query_as::<_, (String, i64)>(
            "SELECT entry_type, delta FROM token_ledger WHERE reference_id = $1 ORDER BY entry_type",
        ).bind("shutdown-settlement").fetch_all(&db).await.unwrap();
        assert_eq!(
            ledger,
            [
                ("commit".into(), 0),
                ("refund".into(), 92),
                ("reserve".into(), -100)
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn serve_with_drain_timeout_forces_exit_for_hung_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown_notify = Arc::new(Notify::new());
        let waiter = shutdown_notify.clone();

        let app = Router::new().route(
            "/hung-stream",
            get(|| async move {
                let s = stream::pending::<Result<Bytes, Infallible>>();
                Body::from_stream(s)
            }),
        );

        let server_task = tokio::spawn(async move {
            serve_with_drain_timeout(
                listener,
                app,
                async move { waiter.notified().await },
                Duration::from_millis(120),
                TaskTracker::new(),
                None,
            )
            .await
        });

        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /hung-stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();

        let mut buf = [0u8; 256];
        let n = stream.read(&mut buf).await.unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));

        let started = std::time::Instant::now();
        shutdown_notify.notify_one();

        let mut tail = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut tail))
            .await
            .expect("client must observe TCP EOF")
            .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(2), server_task)
            .await
            .expect("server shutdown must not hang past drain timeout")
            .unwrap();
        assert!(result.is_ok());
        assert!(started.elapsed() >= Duration::from_millis(100));
    }
}
