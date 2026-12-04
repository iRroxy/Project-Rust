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

    #[test]
    fn extract_handles_valid_and_missing_headers() {
        let mut h = HeaderMap::new();
        assert!(
            !extract_context_from_headers(|k| h.get(k).and_then(|v| v.to_str().ok()))
                .span()
                .span_context()
                .is_valid()
        );
        h.insert(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
                .parse()
                .unwrap(),
        );
        assert!(
            extract_context_from_headers(|k| h.get(k).and_then(|v| v.to_str().ok()))
                .span()
                .span_context()
                .is_valid()
        );
    }
}
