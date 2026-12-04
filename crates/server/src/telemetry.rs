use crate::state::AppState;
pub use crate::state::TelemetryConfig;
use ai_core::{HybridSearchResult, ModelTier};
use anyhow::Context as _;
use axum::{
    extract::{MatchedPath, Request, State},
    http::{HeaderMap, StatusCode, Uri, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use opentelemetry::trace::{TraceContextExt as _, TracerProvider as _};
use opentelemetry_otlp::{WithExportConfig as _, WithHttpConfig as _};
use opentelemetry_sdk::{Resource, trace::SdkTracerProvider};
use std::{
    collections::BTreeMap,
    fmt::{self, Write},
    hash::{DefaultHasher, Hash, Hasher},
    hint::black_box,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI64, Ordering},
    },
    time::Instant,
};
use tracing::Instrument as _;
use tracing_opentelemetry::OpenTelemetrySpanExt as _;
use tracing_subscriber::{
    EnvFilter, Layer as _, filter::filter_fn, layer::SubscriberExt as _,
    util::SubscriberInitExt as _,
};

const HTTP_BUCKETS: [f64; 13] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const RAG_BUCKETS: [f64; 11] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];
const TTFT_BUCKETS: [f64; 10] = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0];

pub struct TelemetryGuard(Option<SdkTracerProvider>);

impl TelemetryGuard {
    /// Shut down the batch processor and export its remaining spans.
    pub fn shutdown(&mut self) {
        if let Some(provider) = self.0.take()
            && let Err(error) = provider.shutdown()
        {
            tracing::warn!(%error, "Failed to shut down OpenTelemetry tracer provider");
        }
    }
}

impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(crate) fn validate_otlp_endpoint(endpoint: &str) -> anyhow::Result<()> {
    otlp_traces_endpoint(endpoint).map(|_| ())
}

/// Resolve the OTLP HTTP base URL to the traces endpoint, preserving any query.
fn otlp_traces_endpoint(endpoint: &str) -> anyhow::Result<Uri> {
    let uri: Uri = endpoint.parse().context("invalid OTLP endpoint URI")?;
    anyhow::ensure!(
        matches!(uri.scheme_str(), Some("http" | "https")) && uri.host().is_some(),
        "OTLP endpoint must be an absolute HTTP or HTTPS URI"
    );
    let path = uri.path().trim_end_matches('/');
    let path = if path.ends_with("/v1/traces") {
        path.to_owned()
    } else {
        format!("{path}/v1/traces")
    };
    let path_and_query = match uri.query() {
        Some(query) => format!("{path}?{query}"),
        None => path,
    };
    let mut parts = uri.into_parts();
    parts.path_and_query = Some(path_and_query.parse()?);
    Ok(Uri::from_parts(parts)?)
}

pub fn build_otlp_tracer_provider(
    config: &TelemetryConfig,
) -> anyhow::Result<Option<SdkTracerProvider>> {
    let Some(endpoint) = config
        .otlp_endpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Ok(None);
    };

    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_protocol(opentelemetry_otlp::Protocol::HttpBinary)
        .with_endpoint(otlp_traces_endpoint(endpoint)?.to_string())
        .with_headers(config.otlp_headers.iter().cloned().collect())
        .build()
        .context("failed to build OTLP HTTP trace exporter")?;

    let resource = Resource::builder()
        .with_service_name(config.service_name.clone())
        .build();

    // This SDK batch processor exports on its own thread, which allows it to
    // use the blocking HTTP client without occupying a Tokio worker.
    Ok(Some(
        SdkTracerProvider::builder()
            .with_resource(resource)
            .with_batch_exporter(exporter)
            .build(),
    ))
}

pub fn init_tracing(config: &TelemetryConfig) -> anyhow::Result<TelemetryGuard> {
    ai_core::install_w3c_propagator();
    let subscriber = tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,ai_server=debug".into()))
        .with(tracing_subscriber::fmt::layer());

    let provider = build_otlp_tracer_provider(config)?;
    if let Some(provider) = &provider {
        let tracer = provider.tracer("ai-server");
        // Keep existing log events, which can contain upstream error bodies, out of OTLP.
        let spans = tracing_opentelemetry::layer()
            .with_tracer(tracer)
            .with_filter(filter_fn(|metadata| metadata.is_span()));
        subscriber
            .with(spans)
            .try_init()
            .context("failed to initialize tracing subscriber with OpenTelemetry")?;
        opentelemetry::global::set_tracer_provider(provider.clone());
    } else {
        subscriber
            .try_init()
            .context("failed to initialize tracing subscriber")?;
    }
    Ok(TelemetryGuard(provider))
}

#[derive(Clone, Copy)]
pub enum LlmEndpoint {
    Analyze,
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
            Self::Analyze => "analyze",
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
    pub(crate) const fn as_str(self) -> &'static str {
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

const HTTP_SAMPLE_SHARDS: usize = 16;

type HttpRoutes = BTreeMap<Arc<str>, BTreeMap<&'static str, HttpRouteSamples>>;

#[derive(Default)]
pub struct TelemetryRegistry {
    http: [Mutex<HttpRoutes>; HTTP_SAMPLE_SHARDS],
    samples: Mutex<Samples>,
    in_flight: AtomicI64,
}

#[derive(Clone, Default)]
struct HttpRouteSamples {
    status_counts: BTreeMap<u16, u64>,
    duration: Histogram<13>,
}

#[derive(Clone, Default)]
struct Samples {
    rag_duration: BTreeMap<&'static str, Histogram<11>>,
    llm_ttft: BTreeMap<(&'static str, &'static str), Histogram<10>>,
    llm_requests: BTreeMap<(&'static str, &'static str, &'static str), u64>,
    tokens: BTreeMap<(&'static str, &'static str), u64>,
    cache_requests: BTreeMap<(&'static str, &'static str), u64>,
    cache_saved_tokens: BTreeMap<&'static str, u64>,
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
        let mut hasher = DefaultHasher::new();
        route.hash(&mut hasher);
        let shard = &self.http[hasher.finish() as usize % HTTP_SAMPLE_SHARDS];
        let mut routes = shard.lock().unwrap_or_else(|error| error.into_inner());
        // MatchedPath supplies the route template. Store its label once per
        // route, then look it up by borrowed string on the request path.
        let methods = if let Some(methods) = routes.get_mut(route) {
            methods
        } else {
            routes.entry(Arc::from(route)).or_default()
        };
        let samples = methods.entry(method).or_default();
        *samples.status_counts.entry(status).or_default() += 1;
        samples.duration.observe(&HTTP_BUCKETS, seconds);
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

    pub(crate) fn observe_semantic_cache(
        &self,
        span: &tracing::Span,
        endpoint: LlmEndpoint,
        status: crate::semantic_cache::CacheStatus,
        saved_tokens: u64,
    ) {
        span.record("cache.status", status.as_str());
        span.record("cache.saved_tokens", saved_tokens);
        let mut samples = self.samples();
        *samples
            .cache_requests
            .entry((endpoint.as_str(), status.as_str()))
            .or_default() += 1;
        if matches!(status, crate::semantic_cache::CacheStatus::Hit) {
            *samples
                .cache_saved_tokens
                .entry(endpoint.as_str())
                .or_default() += saved_tokens;
        }
    }

    pub fn render_prometheus(&self) -> String {
        let mut http = Vec::new();
        for shard in &self.http {
            let routes = shard.lock().unwrap_or_else(|error| error.into_inner());
            for (route, methods) in routes.iter() {
                for (&method, samples) in methods {
                    http.push((method, Arc::clone(route), samples.clone()));
                }
            }
        }
        http.sort_unstable_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));

        let mut out = String::new();

        let name = "ai_saas_http_requests_total";
        family(
            &mut out,
            name,
            "counter",
            "HTTP responses by route and status.",
        );
        for (method, route, samples) in &http {
            for (status, value) in &samples.status_counts {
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
        }

        let name = "ai_saas_http_request_duration_seconds";
        family(
            &mut out,
            name,
            "histogram",
            "HTTP request handling duration in seconds.",
        );
        for (method, route, samples) in &http {
            samples.duration.render(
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

        let samples = self.samples().clone();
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
        let name = "ai_semantic_cache_requests_total";
        family(
            &mut out,
            name,
            "counter",
            "Semantic cache requests by endpoint and status.",
        );
        for ((endpoint, status), value) in &samples.cache_requests {
            sample(
                &mut out,
                name,
                &[("endpoint", endpoint), ("status", status)],
                value,
            );
        }

        let name = "ai_semantic_cache_saved_tokens_total";
        family(
            &mut out,
            name,
            "counter",
            "Estimated LLM tokens saved by semantic cache hits.",
        );
        for (endpoint, value) in &samples.cache_saved_tokens {
            sample(&mut out, name, &[("endpoint", endpoint)], value);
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
    let request_id = req
        .extensions()
        .get::<crate::security::RequestId>()
        .map(crate::security::RequestId::as_str)
        .unwrap_or("");
    let span = tracing::info_span!(
        "http.request",
        otel.name = %format_args!("{method} {route}"),
        otel.kind = "server",
        http.request.method = method,
        http.route = route,
        request_id = request_id,
        client_request_id = tracing::field::Empty,
        http.response.status_code = tracing::field::Empty,
    );
    if let Some(client_id) = crate::security::client_request_id(req.headers()) {
        span.record("client_request_id", client_id);
    }
    if state.config.telemetry.otlp_endpoint.is_some() && !span.is_disabled() {
        let parent = ai_core::extract_context_from_headers(|key| {
            req.headers().get(key).and_then(|value| value.to_str().ok())
        });
        if parent.span().span_context().is_valid()
            && let Err(error) = span.set_parent(parent)
        {
            tracing::debug!(%error, "Unable to set the HTTP span's remote parent");
        }
    }
    let response = next.run(req).instrument(span.clone()).await;
    span.record("http.response.status_code", response.status().as_u16());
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
    use crate::{build_app, tests::test_config};
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    #[test]
    fn prometheus_escaping_and_otlp_disabled_when_blank() {
        let cfg = TelemetryConfig::from_lookup(|k| {
            (k == "OTEL_EXPORTER_OTLP_ENDPOINT").then(|| " ".into())
        });
        assert_eq!(cfg.otlp_endpoint, None);
        assert!(build_otlp_tracer_provider(&cfg).unwrap().is_none());

        let reg = TelemetryRegistry::default();
        let body = reg.render_prometheus();
        assert!(body.contains("ai_saas_http_requests_total"));
    }

    #[tokio::test]
    async fn metrics_auth_enforces_optional_bearer_token() {
        let mut cfg = test_config(None);
        cfg.auth_required = true;
        cfg.telemetry.metrics_auth_token = Some("metrics-secret-token".into());
        let db = ai_db::connect_lazy(&cfg.database_url).unwrap();
        let app = build_app(AppState::new(cfg, db));

        let denied = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        let ok = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header(header::AUTHORIZATION, "Bearer metrics-secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
    }
}
