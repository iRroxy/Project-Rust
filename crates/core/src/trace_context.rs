//! W3C Trace Context propagation utilities (`traceparent` / `tracestate`).
//!
//! Bridges `tracing` spans (via `tracing_opentelemetry::OpenTelemetrySpanExt`) with
//! OpenTelemetry W3C `TraceContextPropagator` so inbound HTTP requests and outbound
//! `reqwest` calls share a single distributed trace without coupling `ai-core` to any
//! specific exporter or server framework.

use opentelemetry::{
    Context, global,
    propagation::{Extractor, Injector, TextMapPropagator},
    trace::{TraceContextExt, TraceFlags},
};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use tracing_opentelemetry::OpenTelemetrySpanExt;

/// Install the W3C [`TraceContextPropagator`] as the process-wide OpenTelemetry text map propagator.
pub fn install_w3c_propagator() {
    global::set_text_map_propagator(TraceContextPropagator::new());
}

struct HeaderGetterExtractor<'a, F>(F, std::marker::PhantomData<&'a ()>);

impl<'a, F> Extractor for HeaderGetterExtractor<'a, F>
where
    F: Fn(&str) -> Option<&'a str>,
{
    fn get(&self, key: &str) -> Option<&str> {
        (self.0)(key)
    }

    fn keys(&self) -> Vec<&str> {
        Vec::new()
    }
}

struct ReqwestHeaderInjector<'a>(&'a mut HeaderMap);

impl Injector for ReqwestHeaderInjector<'_> {
    fn set(&mut self, key: &str, value: String) {
        if value.is_empty() {
            return;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(key.as_bytes()),
            HeaderValue::from_str(&value),
        ) {
            self.0.insert(name, val);
        }
    }
}

/// Extract an OpenTelemetry [`Context`] from incoming headers using W3C Trace Context (`traceparent` / `tracestate`).
///
/// Returns an empty [`Context`] when no valid `traceparent` header is present.
pub fn extract_context_from_headers<'a, F>(getter: F) -> Context
where
    F: Fn(&str) -> Option<&'a str>,
{
    let propagator = TraceContextPropagator::new();
    let extractor = HeaderGetterExtractor(getter, std::marker::PhantomData);
    propagator.extract(&extractor)
}

/// Inject the active OpenTelemetry context from [`tracing::Span::current()`] into outbound `reqwest` headers
/// as W3C `traceparent` (and `tracestate` when non-empty).
///
/// This is a zero-overhead no-op when no active valid OpenTelemetry span context exists (for example,
/// when no `tracing-opentelemetry` subscriber layer is installed).
pub fn inject_current_context_into_reqwest(headers: &mut HeaderMap) {
    let cx = tracing::Span::current().context();
    inject_context_into_reqwest(&cx, headers);
}

/// Inject a specific OpenTelemetry [`Context`] into outbound `reqwest` headers
/// as W3C `traceparent` (and `tracestate` when non-empty).
///
/// No-op when `cx` does not carry a valid OpenTelemetry span context.
pub fn inject_context_into_reqwest(cx: &Context, headers: &mut HeaderMap) {
    if !cx.span().span_context().is_valid() {
        return;
    }
    let propagator = TraceContextPropagator::new();
    let mut injector = ReqwestHeaderInjector(headers);
    propagator.inject_context(cx, &mut injector);
}

/// Format the active OpenTelemetry span from [`tracing::Span::current()`] as a W3C `traceparent`
/// header value (`00-<trace_id>-<span_id>-<flags>`), or `None` if no valid OTel span context is active.
pub fn current_traceparent() -> Option<String> {
    let cx = tracing::Span::current().context();
    let span = cx.span();
    let span_context = span.span_context();
    if !span_context.is_valid() {
        return None;
    }
    Some(format!(
        "00-{}-{}-{:02x}",
        span_context.trace_id(),
        span_context.span_id(),
        span_context.trace_flags() & TraceFlags::SAMPLED
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opentelemetry::trace::{SpanContext, SpanId, TraceId, TracerProvider};
    use opentelemetry_sdk::trace::SdkTracerProvider;
    use std::collections::HashMap;
    use tracing_subscriber::layer::SubscriberExt;

    #[test]
    fn extract_and_inject_roundtrip_preserves_trace_id_and_tracestate() {
        install_w3c_propagator();

        let incoming_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736";
        let incoming_parent_id = "00f067aa0ba902b7";
        let incoming_traceparent = format!("00-{incoming_trace_id}-{incoming_parent_id}-01");
        let incoming_tracestate = "congo=t61rcWkgMzE";

        let raw_headers = HashMap::from([
            ("traceparent", incoming_traceparent.as_str()),
            ("tracestate", incoming_tracestate),
        ]);

        let extracted = extract_context_from_headers(|key| raw_headers.get(key).copied());
        let sc = extracted.span().span_context().clone();
        assert!(sc.is_valid());
        assert_eq!(sc.trace_id().to_string(), incoming_trace_id);
        assert_eq!(sc.span_id().to_string(), incoming_parent_id);
        assert!(sc.is_sampled());
        assert_eq!(sc.trace_state().header(), incoming_tracestate);

        let mut outbound = HeaderMap::new();
        inject_context_into_reqwest(&extracted, &mut outbound);

        assert_eq!(
            outbound.get("traceparent").and_then(|v| v.to_str().ok()),
            Some(incoming_traceparent.as_str())
        );
        assert_eq!(
            outbound.get("tracestate").and_then(|v| v.to_str().ok()),
            Some(incoming_tracestate)
        );
    }

    #[test]
    fn extract_invalid_or_missing_headers_returns_empty_context() {
        let empty = HashMap::<&str, &str>::new();
        let cx = extract_context_from_headers(|k| empty.get(k).copied());
        assert!(!cx.span().span_context().is_valid());

        let invalid = HashMap::from([("traceparent", "not-a-valid-traceparent")]);
        let cx_invalid = extract_context_from_headers(|k| invalid.get(k).copied());
        assert!(!cx_invalid.span().span_context().is_valid());
    }

    #[test]
    fn inject_current_context_is_noop_without_active_otel_layer() {
        // Default test subscriber has no tracing_opentelemetry layer.
        let span = tracing::info_span!("noop_span");
        let _guard = span.enter();

        assert!(current_traceparent().is_none());

        let mut headers = HeaderMap::new();
        inject_current_context_into_reqwest(&mut headers);
        assert!(headers.get("traceparent").is_none());
        assert!(headers.get("tracestate").is_none());
    }

    #[test]
    fn inject_current_context_propagates_child_span_under_otel_layer() {
        let provider = SdkTracerProvider::builder().build();
        let tracer = provider.tracer("ai-core-test");
        let subscriber =
            tracing_subscriber::registry().with(tracing_opentelemetry::layer().with_tracer(tracer));

        let parent_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736";
        let parent_span_id = "00f067aa0ba902b7";
        let parent_headers = HashMap::from([(
            "traceparent",
            format!("00-{parent_trace_id}-{parent_span_id}-01"),
        )]);
        let parent_cx =
            extract_context_from_headers(|key| parent_headers.get(key).map(String::as_str));

        tracing::subscriber::with_default(subscriber, || {
            let root = tracing::info_span!("http.request");
            root.set_parent(parent_cx)
                .expect("set_parent should succeed");
            let _enter = root.enter();

            let traceparent =
                current_traceparent().expect("active OTel span should format traceparent");
            let parts: Vec<&str> = traceparent.split('-').collect();
            assert_eq!(parts.len(), 4);
            assert_eq!(parts[0], "00");
            assert_eq!(parts[1], parent_trace_id);
            assert_ne!(parts[2], parent_span_id);
            assert_ne!(parts[2], "0000000000000000");

            let mut outbound = HeaderMap::new();
            inject_current_context_into_reqwest(&mut outbound);
            assert_eq!(
                outbound.get("traceparent").and_then(|v| v.to_str().ok()),
                Some(traceparent.as_str())
            );
            // Empty tracestate should not be emitted.
            assert!(outbound.get("tracestate").is_none());
        });

        let invalid_sc = SpanContext::new(
            TraceId::INVALID,
            SpanId::INVALID,
            TraceFlags::default(),
            false,
            Default::default(),
        );
        let invalid_cx = Context::new().with_remote_span_context(invalid_sc);
        let mut headers = HeaderMap::new();
        inject_context_into_reqwest(&invalid_cx, &mut headers);
        assert!(headers.is_empty());
    }
}
