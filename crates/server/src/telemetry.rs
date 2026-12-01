use crate::state::AppState;
use ai_core::{HybridSearchResult, ModelTier};
use axum::{
    extract::{MatchedPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::{
    collections::BTreeMap,
    fmt::{self, Write},
    hint::black_box,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI64, Ordering},
    },
    time::Instant,
};

const HTTP_BUCKETS: [f64; 13] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const RAG_BUCKETS: [f64; 11] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];
const TTFT_BUCKETS: [f64; 10] = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0];

#[derive(Default)]
pub struct TelemetryConfig {
    pub metrics_auth_token: Option<String>,
}

impl fmt::Debug for TelemetryConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TelemetryConfig")
            .field(
                "metrics_auth_token",
                &self.metrics_auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

#[derive(Clone, Copy)]
pub enum LlmEndpoint {
    Chat,
    RagChatStream,
    ConversationChat,
    ConversationChatStream,
    AgentChatStream,
    AgentRun,
    AgentRunStream,
    AgentRunApprove,
}

impl LlmEndpoint {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::RagChatStream => "rag_chat_stream",
            Self::ConversationChat => "conversation_chat",
            Self::ConversationChatStream => "conversation_chat_stream",
            Self::AgentChatStream => "agent_chat_stream",
            Self::AgentRun => "agent_run",
            Self::AgentRunStream => "agent_run_stream",
            Self::AgentRunApprove => "agent_run_approve",
        }
    }
}

#[derive(Clone, Copy)]
pub enum LlmOutcome {
    Ok,
    Error,
    Interrupted,
}

impl LlmOutcome {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn from_stream<E>(result: &Result<bool, E>) -> Self {
        match result {
            Ok(true) => Self::Ok,
            Ok(false) => Self::Interrupted,
            Err(_) => Self::Error,
        }
    }
}

#[derive(Default)]
pub struct TelemetryRegistry {
    samples: Mutex<Samples>,
    in_flight: AtomicI64,
}

#[derive(Clone, Default)]
struct Samples {
    http_requests: BTreeMap<(&'static str, String, u16), u64>,
    http_duration: BTreeMap<(&'static str, String), Histogram<13>>,
    rag_duration: BTreeMap<&'static str, Histogram<11>>,
    llm_ttft: BTreeMap<(&'static str, &'static str), Histogram<10>>,
    llm_requests: BTreeMap<(&'static str, &'static str, &'static str), u64>,
    tokens: BTreeMap<(&'static str, &'static str), u64>,
}

#[derive(Clone)]
struct Histogram<const N: usize> {
    buckets: [u64; N],
    count: u64,
    sum: f64,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Self {
            buckets: [0; N],
            count: 0,
            sum: 0.0,
        }
    }
}

impl<const N: usize> Histogram<N> {
    fn observe(&mut self, bounds: &[f64; N], seconds: f64) {
        let bucket = bounds.partition_point(|&bound| bound < seconds);
        if let Some(count) = self.buckets.get_mut(bucket) {
            *count += 1;
        }
        self.count += 1;
        self.sum += seconds;
    }

    fn render(&self, out: &mut String, name: &str, labels: &[(&str, &str)], bounds: &[f64; N]) {
        let bucket_name = format!("{name}_bucket");
        let mut cumulative = 0;
        for (bound, count) in bounds.iter().zip(self.buckets) {
            cumulative += count;
            let bound = bound.to_string();
            let mut bucket_labels = labels.to_vec();
            bucket_labels.push(("le", &bound));
            sample(out, &bucket_name, &bucket_labels, cumulative);
        }
        let mut bucket_labels = labels.to_vec();
        bucket_labels.push(("le", "+Inf"));
        sample(out, &bucket_name, &bucket_labels, self.count);
        sample(out, &format!("{name}_sum"), labels, self.sum);
        sample(out, &format!("{name}_count"), labels, self.count);
    }
}

fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}").unwrap();
}

fn sample(out: &mut String, name: &str, labels: &[(&str, &str)], value: impl fmt::Display) {
    out.push_str(name);
    if !labels.is_empty() {
        out.push('{');
        for (i, (key, value)) in labels.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            write!(out, "{key}=\"").unwrap();
            for c in value.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '"' => out.push_str("\\\""),
                    '\n' => out.push_str("\\n"),
                    _ => out.push(c),
                }
            }
            out.push('"');
        }
        out.push('}');
    }
    writeln!(out, " {value}").unwrap();
}

impl TelemetryRegistry {
    fn samples(&self) -> std::sync::MutexGuard<'_, Samples> {
        self.samples.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn enter_http(&self) -> InFlight<'_> {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight(&self.in_flight)
    }

    fn record_http(&self, method: &'static str, route: &str, status: u16, seconds: f64) {
        let mut samples = self.samples();
        *samples
            .http_requests
            .entry((method, route.to_owned(), status))
            .or_default() += 1;
        samples
            .http_duration
            .entry((method, route.to_owned()))
            .or_default()
            .observe(&HTTP_BUCKETS, seconds);
    }

    pub fn observe_rag(&self, result: &HybridSearchResult) {
        let mut samples = self.samples();
        for (stage, ms) in [
            ("vector", Some(result.vector_channel_ms)),
            ("keyword", Some(result.keyword_channel_ms)),
            ("rrf", Some(result.rrf_time_ms)),
            ("rerank", result.rerank_time_ms),
            ("total", Some(result.total_time_ms)),
        ] {
            if let Some(ms) = ms {
                samples
                    .rag_duration
                    .entry(stage)
                    .or_default()
                    .observe(&RAG_BUCKETS, ms / 1000.0);
            }
        }
    }

    pub fn start_llm(self: &Arc<Self>, endpoint: LlmEndpoint, tier: ModelTier) -> LlmRequest {
        LlmRequest {
            registry: Arc::clone(self),
            endpoint: endpoint.as_str(),
            tier: match tier {
                ModelTier::Fast => "fast",
                ModelTier::Reasoning => "reasoning",
            },
            started: Instant::now(),
            outcome: LlmOutcome::Interrupted,
            first_token_recorded: false,
            usage: None,
        }
    }

    pub fn render_prometheus(&self) -> String {
        let samples = self.samples().clone();
        let mut out = String::new();

        let name = "ai_saas_http_requests_total";
        family(
            &mut out,
            name,
            "counter",
            "HTTP responses by route and status.",
        );
        for ((method, route, status), value) in &samples.http_requests {
            let status_class = format!("{}xx", status / 100);
            sample(
                &mut out,
                name,
                &[
                    ("method", method),
                    ("route", route),
                    ("status_class", &status_class),
                    ("status", &status.to_string()),
                ],
                value,
            );
        }

        let name = "ai_saas_http_request_duration_seconds";
        family(
            &mut out,
            name,
            "histogram",
            "HTTP request handling duration in seconds.",
        );
        for ((method, route), histogram) in &samples.http_duration {
            histogram.render(
                &mut out,
                name,
                &[("method", method), ("route", route)],
                &HTTP_BUCKETS,
            );
        }

        let name = "ai_saas_http_requests_in_flight";
        family(
            &mut out,
            name,
            "gauge",
            "HTTP requests currently being handled.",
        );
        sample(&mut out, name, &[], self.in_flight.load(Ordering::Relaxed));

        let name = "ai_saas_rag_stage_duration_seconds";
        family(
            &mut out,
            name,
            "histogram",
            "RAG retrieval stage duration in seconds.",
        );
        for (stage, histogram) in &samples.rag_duration {
            histogram.render(&mut out, name, &[("stage", stage)], &RAG_BUCKETS);
        }

        let name = "ai_saas_llm_ttft_seconds";
        family(
            &mut out,
            name,
            "histogram",
            "Seconds to the first non-empty assistant delta.",
        );
        for ((endpoint, tier), histogram) in &samples.llm_ttft {
            histogram.render(
                &mut out,
                name,
                &[("endpoint", endpoint), ("tier", tier)],
                &TTFT_BUCKETS,
            );
        }

        let name = "ai_saas_llm_requests_total";
        family(
            &mut out,
            name,
            "counter",
            "LLM-backed requests by endpoint, tier and outcome.",
        );
        for ((endpoint, tier, outcome), value) in &samples.llm_requests {
            sample(
                &mut out,
                name,
                &[("endpoint", endpoint), ("tier", tier), ("outcome", outcome)],
                value,
            );
        }

        let name = "ai_saas_tokens_consumed_total";
        family(
            &mut out,
            name,
            "counter",
            "Estimated tokens consumed by endpoint and direction.",
        );
        for ((endpoint, direction), value) in &samples.tokens {
            sample(
                &mut out,
                name,
                &[("endpoint", endpoint), ("direction", direction)],
                value,
            );
        }
        out
    }
}

struct InFlight<'a>(&'a AtomicI64);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct LlmRequest {
    registry: Arc<TelemetryRegistry>,
    endpoint: &'static str,
    tier: &'static str,
    started: Instant,
    outcome: LlmOutcome,
    first_token_recorded: bool,
    usage: Option<(u64, u64)>,
}

impl LlmRequest {
    pub fn first_token(&mut self) {
        if !self.first_token_recorded {
            let seconds = self.started.elapsed().as_secs_f64();
            self.registry
                .samples()
                .llm_ttft
                .entry((self.endpoint, self.tier))
                .or_default()
                .observe(&TTFT_BUCKETS, seconds);
            self.first_token_recorded = true;
        }
    }

    pub fn finish(mut self, outcome: LlmOutcome, input_tokens: i64, output_tokens: i64) {
        self.outcome = outcome;
        self.usage = Some((input_tokens.max(0) as u64, output_tokens.max(0) as u64));
    }
}

impl Drop for LlmRequest {
    fn drop(&mut self) {
        let mut samples = self.registry.samples();
        *samples
            .llm_requests
            .entry((self.endpoint, self.tier, self.outcome.as_str()))
            .or_default() += 1;
        if let Some((input, output)) = self.usage {
            for (direction, value) in [
                ("input", input),
                ("output", output),
                ("total", input + output),
            ] {
                *samples
                    .tokens
                    .entry((self.endpoint, direction))
                    .or_default() += value;
            }
        }
    }
}

fn token_matches(expected: &[u8], supplied: &[u8]) -> bool {
    let mut difference = expected.len() ^ supplied.len();
    // Visit every configured byte, with no early exit based on the matching prefix.
    for (i, &byte) in expected.iter().enumerate() {
        difference |= usize::from(byte ^ supplied.get(i).copied().unwrap_or_default());
        difference = black_box(difference);
    }
    difference == 0
}

pub async fn metrics_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(expected) = &state.config.telemetry.metrics_auth_token {
        let bearer = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("Bearer"))
            .map(|(_, token)| token.trim_start_matches(' '));
        if !bearer.is_some_and(|token| token_matches(expected.as_bytes(), token.as_bytes())) {
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer realm=\"metrics\"")],
            )
                .into_response();
        }
    }

    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            ),
            (header::CACHE_CONTROL, "no-store"),
        ],
        state.telemetry.render_prometheus(),
    )
        .into_response()
}

pub async fn http_metrics_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let matched_path = req.extensions().get::<MatchedPath>().cloned();
    let route = matched_path
        .as_ref()
        .map_or("unmatched", MatchedPath::as_str);
    let method = match req.method().as_str() {
        "GET" => "GET",
        "HEAD" => "HEAD",
        "POST" => "POST",
        "PUT" => "PUT",
        "DELETE" => "DELETE",
        "CONNECT" => "CONNECT",
        "OPTIONS" => "OPTIONS",
        "TRACE" => "TRACE",
        "PATCH" => "PATCH",
        _ => "OTHER",
    };
    let _in_flight = state.telemetry.enter_http();
    let started = Instant::now();
    let response = next.run(req).await;
    state.telemetry.record_http(
        method,
        route,
        response.status().as_u16(),
        started.elapsed().as_secs_f64(),
    );
    response
}

pub async fn fallback_not_found() -> StatusCode {
    StatusCode::NOT_FOUND
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, rag::tests as rag_fixtures, tests::test_config};
    use axum::{
        Router,
        body::Body,
        http::{Method, Request},
    };
    use http_body_util::BodyExt;
    use serde_json::json;
    use tower::ServiceExt;
    use uuid::Uuid;

    const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

    fn app(token: Option<&str>) -> Router {
        let mut config = test_config(None);
        config.auth_required = true;
        config.telemetry.metrics_auth_token = token.map(str::to_owned);
        let db = ai_db::connect_lazy(&config.database_url).unwrap();
        build_app(AppState::new(config, db))
    }

    async fn get_metrics(app: &Router, authorization: Option<&str>) -> Response {
        let mut request = Request::builder().uri("/metrics");
        if let Some(authorization) = authorization {
            request = request.header(header::AUTHORIZATION, authorization);
        }
        app.clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn body_text(response: Response) -> String {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[test]
    fn exposition_has_metadata_for_empty_families_and_sorts_series() {
        let registry = TelemetryRegistry::default();
        let empty = registry.render_prometheus();
        for (name, kind) in [
            ("http_requests_total", "counter"),
            ("http_request_duration_seconds", "histogram"),
            ("http_requests_in_flight", "gauge"),
            ("rag_stage_duration_seconds", "histogram"),
            ("llm_ttft_seconds", "histogram"),
            ("llm_requests_total", "counter"),
            ("tokens_consumed_total", "counter"),
        ] {
            assert!(empty.contains(&format!("# HELP ai_saas_{name} ")));
            assert!(empty.contains(&format!("# TYPE ai_saas_{name} {kind}\n")));
        }
        assert_eq!(
            empty
                .lines()
                .filter(|line| !line.starts_with('#'))
                .collect::<Vec<_>>(),
            ["ai_saas_http_requests_in_flight 0"]
        );

        registry.record_http("POST", "/second", 500, 0.1);
        registry.record_http("GET", "/first", 200, 0.05);
        registry.record_http("GET", "/first", 200, 0.05);
        let rendered = registry.render_prometheus();
        let counters: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("ai_saas_http_requests_total{"))
            .collect();
        assert_eq!(
            counters,
            [
                r#"ai_saas_http_requests_total{method="GET",route="/first",status_class="2xx",status="200"} 2"#,
                r#"ai_saas_http_requests_total{method="POST",route="/second",status_class="5xx",status="500"} 1"#,
            ]
        );
        assert!(rendered.ends_with('\n'));
        assert_eq!(rendered, registry.render_prometheus());
    }

    #[test]
    fn label_values_escape_quotes_backslashes_and_newlines() {
        let mut out = String::new();
        sample(&mut out, "sample", &[("route", "/\\\"\n")], 1);
        assert_eq!(out, concat!(r#"sample{route="/\\\"\n"} 1"#, "\n"));
    }

    #[test]
    fn histogram_buckets_are_cumulative_and_include_boundary_and_overflow() {
        let mut histogram = Histogram::default();
        let bounds = [0.125, 0.25, 0.5];
        for seconds in [0.125, 0.25, 0.375, 1.0] {
            histogram.observe(&bounds, seconds);
        }
        let mut out = String::new();
        histogram.render(&mut out, "duration", &[("stage", "total")], &bounds);
        assert_eq!(
            out,
            concat!(
                "duration_bucket{stage=\"total\",le=\"0.125\"} 1\n",
                "duration_bucket{stage=\"total\",le=\"0.25\"} 2\n",
                "duration_bucket{stage=\"total\",le=\"0.5\"} 3\n",
                "duration_bucket{stage=\"total\",le=\"+Inf\"} 4\n",
                "duration_sum{stage=\"total\"} 1.75\n",
                "duration_count{stage=\"total\"} 4\n",
            )
        );
    }

    #[test]
    fn in_flight_guards_release_independently() {
        let registry = TelemetryRegistry::default();
        {
            let _first = registry.enter_http();
            let second = registry.enter_http();
            assert!(
                registry
                    .render_prometheus()
                    .contains("ai_saas_http_requests_in_flight 2\n")
            );
            drop(second);
            assert!(
                registry
                    .render_prometheus()
                    .contains("ai_saas_http_requests_in_flight 1\n")
            );
        }
        assert!(
            registry
                .render_prometheus()
                .contains("ai_saas_http_requests_in_flight 0\n")
        );
    }

    #[test]
    fn llm_requests_record_first_token_once_and_report_unfinished_requests() {
        let registry = Arc::new(TelemetryRegistry::default());
        let mut request = registry.start_llm(LlmEndpoint::RagChatStream, ModelTier::Fast);
        request.first_token();
        request.first_token();
        request.finish(LlmOutcome::Ok, 5, 3);
        drop(registry.start_llm(LlmEndpoint::RagChatStream, ModelTier::Reasoning));

        let rendered = registry.render_prometheus();
        assert!(rendered.contains(
            "ai_saas_llm_ttft_seconds_count{endpoint=\"rag_chat_stream\",tier=\"fast\"} 1\n"
        ));
        assert!(rendered.contains(
            "ai_saas_llm_requests_total{endpoint=\"rag_chat_stream\",tier=\"reasoning\",outcome=\"interrupted\"} 1\n"
        ));
        assert!(rendered.contains(
            "ai_saas_tokens_consumed_total{endpoint=\"rag_chat_stream\",direction=\"total\"} 8\n"
        ));
    }

    #[tokio::test]
    async fn stream_reports_first_non_empty_chunk_and_keeps_partial_output_on_error() {
        let first_tokens = Arc::new(AtomicI64::new(0));
        let observed = Arc::clone(&first_tokens);
        let stream = tokio_stream::iter((0..4).map(move |index| match index {
            0 => Ok(String::new()),
            1 => {
                assert_eq!(observed.load(Ordering::Relaxed), 0);
                Ok("first".to_owned())
            }
            2 => {
                assert_eq!(observed.load(Ordering::Relaxed), 1);
                Ok(" second".to_owned())
            }
            _ => Err(anyhow::anyhow!("upstream failed")),
        }));
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let mut reply = String::new();
        let result = crate::stream::stream_reply(&tx, Box::pin(stream), None, &mut reply, || {
            first_tokens.fetch_add(1, Ordering::Relaxed);
        })
        .await;
        assert!(result.is_err());
        assert_eq!(reply, "first second");
        assert_eq!(first_tokens.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn metrics_auth_is_optional_and_independent_of_tenant_auth() {
        let open = get_metrics(&app(None), None).await;
        assert_eq!(open.status(), StatusCode::OK);
        assert_eq!(open.headers()[header::CONTENT_TYPE], CONTENT_TYPE);
        assert_eq!(open.headers()[header::CACHE_CONTROL], "no-store");

        let protected = app(Some("metrics-secret"));
        for authorization in [
            None,
            Some("Basic metrics-secret"),
            Some("Bearer metrics-secrex"),
            Some("Bearer metrics-secre"),
            Some("Bearer metrics-secret-extra"),
        ] {
            let denied = get_metrics(&protected, authorization).await;
            assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(
                denied.headers()[header::WWW_AUTHENTICATE],
                "Bearer realm=\"metrics\""
            );
        }
        let allowed = get_metrics(&protected, Some("Bearer metrics-secret")).await;
        assert_eq!(allowed.status(), StatusCode::OK);
        assert_eq!(allowed.headers()[header::CONTENT_TYPE], CONTENT_TYPE);
        assert_eq!(allowed.headers()[header::CACHE_CONTROL], "no-store");
        assert!(!body_text(allowed).await.contains("metrics-secret"));
    }

    #[tokio::test]
    async fn http_metrics_use_templates_and_one_unmatched_label() {
        let app_with_requests = app(None);
        let conversation_id = Uuid::new_v4().to_string();
        let messages_path = format!("/api/conversations/{conversation_id}/messages");
        for (method, path, status) in [
            (Method::GET, "/api/health", StatusCode::OK),
            (Method::GET, &messages_path, StatusCode::UNAUTHORIZED),
            (
                Method::GET,
                "/api/nonexistent/secret-id-999",
                StatusCode::NOT_FOUND,
            ),
            (
                Method::from_bytes(b"PRIVATE-METHOD").unwrap(),
                "/api/nonexistent/secret-id-999",
                StatusCode::NOT_FOUND,
            ),
        ] {
            let request = Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .unwrap();
            let response = app_with_requests.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), status, "{path}");
        }
        let rendered = body_text(get_metrics(&app_with_requests, None).await).await;
        for expected in [
            r#"method="GET",route="/api/health",status_class="2xx",status="200"} 1"#,
            r#"method="GET",route="/api/conversations/{id}/messages",status_class="4xx",status="401"} 1"#,
            r#"method="GET",route="unmatched",status_class="4xx",status="404"} 1"#,
            r#"method="OTHER",route="unmatched",status_class="4xx",status="404"} 1"#,
        ] {
            assert!(
                rendered
                    .lines()
                    .any(|line| line.starts_with("ai_saas_http_requests_total{")
                        && line.ends_with(expected)),
                "Missing {expected} in:\n{rendered}"
            );
        }
        assert!(!rendered.contains(&conversation_id));
        assert!(!rendered.contains("secret-id-999"));
        assert!(!rendered.contains("PRIVATE-METHOD"));
        let other_instance = body_text(get_metrics(&app(None), None).await).await;
        assert!(!other_instance.contains("route="));
    }

    #[tokio::test]
    async fn rag_stream_records_retrieval_ttft_outcome_and_tokens_without_ids() {
        let conversation_id = Uuid::new_v4().to_string();
        let document_id = Uuid::new_v4().to_string();
        let chunk = |index, content| {
            rag_fixtures::sample_chunk(
                &format!("chunk-{index}"),
                &document_id,
                index,
                content,
                0.9,
                json!({}),
            )
        };
        let first = chunk(0, "RRF combines rankings.");
        let second = chunk(1, "Hybrid search finds relevant documents.");
        let (app, _, upstream) = rag_fixtures::spawn_rag_test_app(
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"RRF \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"combines ranks.\"}}]}\n\n",
                "data: [DONE]\n\n",
            ),
            vec![first.clone(), second],
            vec![first],
            ai_core::ContextBudgetConfig::default(),
        )
        .await;
        let request = Request::builder()
            .method(Method::POST)
            .uri("/api/chat/rag/stream")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "prompt": format!("How does RRF work? Conversation {conversation_id}"),
                    "rag": { "rerank": true }
                })
                .to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let events = body_text(response).await;
        assert!(events.contains("event: citations"));
        assert!(events.contains("event: delta"));
        assert!(events.contains("event: done"));
        upstream.abort();

        let rendered = body_text(get_metrics(&app, None).await).await;
        for stage in ["vector", "keyword", "rrf", "rerank", "total"] {
            assert!(rendered.contains(&format!(
                "ai_saas_rag_stage_duration_seconds_count{{stage=\"{stage}\"}} 1\n"
            )));
        }
        assert!(rendered.contains(
            "ai_saas_llm_ttft_seconds_count{endpoint=\"rag_chat_stream\",tier=\"fast\"} 1\n"
        ));
        assert!(rendered.contains(
            "ai_saas_llm_requests_total{endpoint=\"rag_chat_stream\",tier=\"fast\",outcome=\"ok\"} 1\n"
        ));
        let tokens = |direction| {
            let prefix = format!(
                "ai_saas_tokens_consumed_total{{endpoint=\"rag_chat_stream\",direction=\"{direction}\"}} "
            );
            rendered
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap()
                .parse::<i64>()
                .unwrap()
        };
        assert!(tokens("input") > 0);
        assert_eq!(
            tokens("output"),
            crate::billing::count_tokens("RRF combines ranks.")
        );
        assert_eq!(tokens("total"), tokens("input") + tokens("output"));
        for id in [
            ai_db::DEFAULT_TENANT_ID.to_string(),
            conversation_id,
            document_id,
        ] {
            assert!(!rendered.contains(&id));
        }
    }
}
