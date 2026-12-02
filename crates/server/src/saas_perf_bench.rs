use std::{
    future::Future,
    net::Ipv4Addr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use ai_core::{
    EmbeddingError, EmbeddingProvider, ModelSelection, ModelSelectionError, RateLimitFailurePolicy,
    llm::ChatMessage,
    provider::{BoxFuture, ModelProvider, TokenStream},
};
use ai_db::{PgPool, TenantRepository};
use eventsource_stream::Eventsource;
use futures_util::{StreamExt, stream};
use reqwest::{Client, RequestBuilder, Response, StatusCode, header};
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle, time::timeout};
use uuid::Uuid;

use crate::{
    auth::{generate_api_key, issue_access_token},
    build_app,
    rag::{RagStreamDone, StreamCitations},
    rate_limit::{RateLimitBackend, RateLimitConfig, build_rate_limiter},
    semantic_cache::X_CACHE,
    state::{AppConfig, AppState, EmbeddingConfig},
    tests::test_config,
};

const GENEROUS_RPM: i32 = 10_000;
const TIGHT_LIMIT: i32 = 3;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const ME: &str = "/api/auth/me";
const ECHO: &str = "/api/echo";
const RAG: &str = "/api/chat/rag/stream";

struct BenchEmbeddings;

impl EmbeddingProvider for BenchEmbeddings {
    fn provider_name(&self) -> &str {
        "bench"
    }

    fn model_name(&self) -> &str {
        "bench-topics"
    }

    fn dimensions(&self) -> usize {
        ai_db::EMBEDDING_DIMENSIONS
    }

    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, EmbeddingError>> {
        Box::pin(async {
            Ok(texts
                .iter()
                .map(|text| {
                    let mut vector = vec![0.0; self.dimensions()];
                    vector[0] = 1.0;
                    // Documents retrieve for every topic. Distinct topics have cosine similarity
                    // 0.5, while a paraphrase with the same topic maps to the same vector.
                    if let Some(topic) = text
                        .split_whitespace()
                        .find_map(|word| word.strip_prefix("topic")?.parse::<usize>().ok())
                    {
                        vector[1 + topic] = 1.0;
                    }
                    vector
                })
                .collect())
        })
    }
}

struct BenchModel {
    delay: Duration,
    calls: AtomicUsize,
}

impl ModelProvider for BenchModel {
    fn resolve_model(&self, _: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
        Ok("bench-model".to_owned())
    }

    fn chat_completion<'a>(
        &'a self,
        _: &'a [ChatMessage<'a>],
        _: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<String>> {
        Box::pin(async { anyhow::bail!("benchmark expects streaming RAG") })
    }

    fn structured_completion<'a>(
        &'a self,
        _: &'a str,
        _: &'a Value,
        _: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<Value>> {
        Box::pin(async { anyhow::bail!("benchmark expects streaming RAG") })
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage<'a>],
        _: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let marker = messages[0]
                .content
                .split_whitespace()
                .find(|word| word.starts_with("tenantmarker"))
                .expect("retrieved context must contain a tenant marker");
            let topic = messages
                .last()
                .unwrap()
                .content
                .split_whitespace()
                .last()
                .unwrap();
            let reply = format!("{marker} {topic} [^1].");
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            Ok(Box::pin(stream::once(async { Ok(reply) })) as TokenStream)
        })
    }
}

fn limiter_config() -> RateLimitConfig {
    let redis_url = match std::env::var("REDIS_URL") {
        Ok(url) => Some(url),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => panic!("invalid REDIS_URL environment variable: {error}"),
    };
    RateLimitConfig {
        backend: if redis_url.is_some() {
            RateLimitBackend::Redis
        } else {
            RateLimitBackend::Memory
        },
        redis_url,
        // A requested Redis run must fail if Redis becomes unavailable.
        failure_policy: RateLimitFailurePolicy::FailClosed,
        key_prefix: format!("day117:{}", Uuid::new_v4()),
        ..Default::default()
    }
}

fn gateway_config(rate_limit: RateLimitConfig) -> AppConfig {
    AppConfig {
        llm_model: "bench-model".to_owned(),
        jwt_secret: Some("day117-benchmark-jwt-secret-at-least-32-bytes".to_owned()),
        auth_required: true,
        embedding: EmbeddingConfig {
            provider: Some("mock".to_owned()),
            ..Default::default()
        },
        rate_limit,
        ..test_config(None)
    }
}

struct Server {
    base: String,
    shutdown: Option<oneshot::Sender<()>>,
    task: JoinHandle<std::io::Result<()>>,
}

impl Server {
    async fn start(state: AppState) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (shutdown, stopping) = oneshot::channel();
        let task = tokio::spawn(async move {
            axum::serve(listener, build_app(state))
                .with_graceful_shutdown(async {
                    let _ = stopping.await;
                })
                .await
        });
        Self {
            base,
            shutdown: Some(shutdown),
            task,
        }
    }

    fn request(&self, client: &Client, method: reqwest::Method, path: &str) -> RequestBuilder {
        client.request(method, format!("{}{path}", self.base))
    }

    async fn verify_backend(&self, client: &Client, config: &RateLimitConfig) {
        let response = send(self.request(client, reqwest::Method::GET, "/api/health")).await;
        let health = read_json(response, StatusCode::OK).await;
        let backend = &health["rate_limiter"];
        let expected = if config.redis_url.is_some() {
            "redis"
        } else {
            "memory"
        };
        println!(
            "rate_limiter_backend={expected} window_secs={}",
            config.window_secs
        );
        assert_eq!(backend["backend"], expected);
        assert_eq!(backend["healthy"], true, "{backend}");
        assert_eq!(backend["degraded"], false, "{backend}");
    }

    async fn stop(mut self) {
        self.shutdown.take().unwrap().send(()).unwrap();
        timeout(REQUEST_TIMEOUT, &mut self.task)
            .await
            .expect("gateway shutdown timed out")
            .unwrap()
            .unwrap();
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Clone, Copy)]
enum Auth {
    Jwt,
    ApiKey,
}

impl Auth {
    fn mixed(index: usize) -> Self {
        if index.is_multiple_of(2) {
            Self::Jwt
        } else {
            Self::ApiKey
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Jwt => "jwt",
            Self::ApiKey => "api_key",
        }
    }
}

struct Tenant {
    id: Uuid,
    jwt: String,
    api_key: String,
    document: String,
    marker: String,
}

impl Tenant {
    fn authorize(&self, request: RequestBuilder, auth: Auth) -> RequestBuilder {
        match auth {
            Auth::Jwt => request.bearer_auth(&self.jwt),
            Auth::ApiKey => request.header("x-api-key", &self.api_key),
        }
    }
}

struct Gateway {
    state: AppState,
    model: Arc<BenchModel>,
    server: Server,
    client: Client,
    tenants: Vec<Tenant>,
}

impl Gateway {
    async fn start(pool: PgPool, tenant_count: usize, delay: Duration) -> Self {
        let model = Arc::new(BenchModel {
            delay,
            calls: AtomicUsize::new(0),
        });
        let state = AppState::with_provider(gateway_config(limiter_config()), pool, model.clone())
            .with_embedding_provider(Arc::new(BenchEmbeddings));
        let server = Server::start(state.clone()).await;
        let client = Client::builder()
            .no_proxy()
            .pool_max_idle_per_host(32)
            .timeout(REQUEST_TIMEOUT)
            .build()
            .unwrap();
        server
            .verify_backend(&client, &state.config.rate_limit)
            .await;

        let mut tenants = Vec::with_capacity(tenant_count);
        for index in 0..tenant_count {
            let slug = format!("day117-{index}");
            let signup = TenantRepository::create_tenant_with_owner(
                &state.db,
                &slug,
                &slug,
                &format!("{slug}@example.test"),
                "unused-for-benchmark-credentials",
                1_000_000,
            )
            .await
            .unwrap();
            let id = signup.tenant.id;
            set_rpm(&state.db, id, GENEROUS_RPM).await;
            let (jwt, _) = issue_access_token(&state.config, &signup.user).unwrap();
            let (api_key, prefix, hash) = generate_api_key();
            TenantRepository::create_api_key(
                &state.db,
                id,
                signup.user.id,
                "benchmark",
                &prefix,
                &hash,
            )
            .await
            .unwrap();

            let tenant = Tenant {
                id,
                jwt,
                api_key,
                document: format!("perf-doc-{index}"),
                marker: format!("tenantmarker{index}"),
            };
            let content = format!(
                "# Benchmark handbook\n\nThe benchmark handbook identifies {} as the workspace record. \
                 The handbook explains the benchmark indexing and retrieval procedure.",
                tenant.marker,
            );
            let ingest = send(
                tenant.authorize(
                    server
                        .request(&client, reqwest::Method::POST, "/api/documents/ingest")
                        .json(&json!({
                            "document_id": tenant.document,
                            "filename": "handbook.md",
                            "content": content
                        })),
                    Auth::Jwt,
                ),
            )
            .await;
            let body = read_json(ingest, StatusCode::OK).await;
            assert_eq!(body["document_id"], tenant.document);
            assert!(body["embedded_chunks"].as_u64().unwrap() > 0);
            tenants.push(tenant);
        }
        Self {
            state,
            model,
            server,
            client,
            tenants,
        }
    }

    async fn me(&self, index: usize, auth: Auth) {
        let tenant = &self.tenants[index];
        let response = send(tenant.authorize(
            self.server.request(&self.client, reqwest::Method::GET, ME),
            auth,
        ))
        .await;
        let body = read_json(response, StatusCode::OK).await;
        assert_eq!(body["tenant"]["id"], tenant.id.to_string());
        assert_eq!(body["auth_method"], auth.name());
    }

    async fn rag(&self, index: usize, topic: usize, auth: Auth, hit: bool, paraphrase: bool) {
        let tenant = &self.tenants[index];
        let prompt = if paraphrase {
            format!("Please consult the benchmark handbook topic{topic}")
        } else {
            format!("benchmark handbook topic{topic}")
        };
        let response = send(
            tenant.authorize(
                self.server
                    .request(&self.client, reqwest::Method::POST, RAG)
                    .json(&json!({ "prompt": prompt })),
                auth,
            ),
        )
        .await;
        let expected_cache = if hit { "HIT" } else { "MISS" };
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "tenant {index} topic {topic}"
        );
        assert_eq!(
            response.headers()[X_CACHE],
            expected_cache,
            "tenant {index} topic {topic}"
        );

        let events = response.bytes_stream().eventsource();
        tokio::pin!(events);
        let mut packet = None;
        let mut done = None;
        let mut text = String::new();
        while let Some(event) = events.next().await {
            let event = event.expect("RAG SSE must parse");
            match event.event.as_str() {
                "citations" => {
                    assert!(packet.is_none());
                    packet = Some(serde_json::from_str::<StreamCitations>(&event.data).unwrap());
                }
                "delta" => text.push_str(&serde_json::from_str::<String>(&event.data).unwrap()),
                "done" => {
                    assert!(done.is_none());
                    done = Some(serde_json::from_str::<RagStreamDone>(&event.data).unwrap());
                }
                _ => panic!("unexpected RAG SSE event {}: {}", event.event, event.data),
            }
        }
        let packet = packet.expect("missing citations event");
        let done = done.expect("missing done event");
        assert_eq!(done.cache_hit, hit);
        assert_eq!(done.saved_tokens > 0, hit);
        assert_eq!(done.referenced_citations, [1]);
        assert_eq!(text, format!("{} topic{topic} [^1].", tenant.marker));
        assert!(packet.retrieval_meta.vector_candidates > 0);
        assert!(packet.retrieval_meta.keyword_candidates > 0);
        assert!(!packet.citations.is_empty());
        assert_eq!(packet.citations, done.citations);
        for citation in packet.citations {
            assert_eq!(citation.document_id, tenant.document);
            assert!(citation.content.contains(&tenant.marker));
        }
    }

    async fn reconcile(&self) {
        self.state.usage_recorder.flush().await;
        assert_eq!(self.state.usage_recorder.dropped_events(), 0);
        for tenant in &self.tenants {
            let response = send(
                tenant.authorize(
                    self.server
                        .request(&self.client, reqwest::Method::GET, "/api/billing/summary"),
                    Auth::Jwt,
                ),
            )
            .await;
            let body = read_json(response, StatusCode::OK).await;
            assert_eq!(body["reconciled"], true, "tenant {}", tenant.id);
            assert!(body["ledger_summary"]["total_spent"].as_i64().unwrap() > 0);
        }
    }

    async fn tight_burst(&self, requests_per_tenant: usize, window_secs: u64) -> Batch<bool> {
        for tenant in &self.tenants {
            set_rpm(&self.state.db, tenant.id, TIGHT_LIMIT).await;
        }
        // Give the adjusted tenants an empty window without clearing shared Redis data or
        // sleeping through the prior stage's full window.
        let config = RateLimitConfig {
            key_prefix: format!("day117:tight:{}", Uuid::new_v4()),
            window_secs,
            ..self.state.config.rate_limit.clone()
        };
        let mut tight_state = self.state.clone();
        tight_state.config = Arc::new(gateway_config(config.clone()));
        let server =
            Server::start(tight_state.with_rate_limiter(build_rate_limiter(&config))).await;
        server.verify_backend(&self.client, &config).await;
        let count = requests_per_tenant * self.tenants.len();
        let batch = run_batch(count, count, |i| {
            echo(
                &server,
                &self.client,
                &self.tenants[i % self.tenants.len()],
                Auth::mixed(i / self.tenants.len()),
                TIGHT_LIMIT,
            )
        })
        .await;
        assert!(
            batch.elapsed < Duration::from_secs(window_secs),
            "burst crossed its window"
        );
        for tenant in 0..self.tenants.len() {
            let allowed = batch
                .results
                .iter()
                .skip(tenant)
                .step_by(self.tenants.len())
                .filter(|&&allowed| allowed)
                .count();
            assert_eq!(
                allowed, TIGHT_LIMIT as usize,
                "tenant {tenant} admission count"
            );
        }
        assert!(
            batch.percentile(99) < Duration::from_secs(2),
            "tight burst did not respond promptly"
        );

        if window_secs == 1 {
            tokio::time::sleep(Duration::from_secs(window_secs)).await;
            assert!(
                echo(
                    &server,
                    &self.client,
                    &self.tenants[0],
                    Auth::Jwt,
                    TIGHT_LIMIT
                )
                .await
            );
        }
        for tenant in &self.tenants {
            set_rpm(&self.state.db, tenant.id, GENEROUS_RPM).await;
        }
        server.stop().await;
        batch
    }

    async fn stop(self) {
        drop(self.client);
        self.server.stop().await;
        let pool = self.state.db.clone();
        drop(self.state);
        pool.close().await;
    }
}

async fn set_rpm(pool: &PgPool, tenant_id: Uuid, rpm: i32) {
    sqlx::query("UPDATE tenants SET rpm_limit = $1 WHERE id = $2")
        .bind(rpm)
        .bind(tenant_id)
        .execute(pool)
        .await
        .unwrap();
}

async fn send(request: RequestBuilder) -> Response {
    let response = request.send().await.expect("gateway HTTP request failed");
    assert!(
        !response.status().is_server_error(),
        "gateway returned {} for {}",
        response.status(),
        response.url()
    );
    assert!(!response.headers().contains_key("x-ratelimit-degraded"));
    response
}

async fn read_json(response: Response, status: StatusCode) -> Value {
    let actual = response.status();
    let body = response
        .bytes()
        .await
        .expect("could not drain gateway response");
    assert_eq!(actual, status, "{}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).expect("invalid gateway JSON")
}

async fn echo(server: &Server, client: &Client, tenant: &Tenant, auth: Auth, limit: i32) -> bool {
    let response = send(
        tenant.authorize(
            server
                .request(client, reqwest::Method::POST, ECHO)
                .json(&json!({ "message": "benchmark" })),
            auth,
        ),
    )
    .await;
    assert_eq!(
        response.headers()["x-ratelimit-limit"],
        limit.to_string().as_str()
    );
    let status = response.status();
    if status == StatusCode::TOO_MANY_REQUESTS {
        let retry: u64 = response.headers()[header::RETRY_AFTER]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(retry > 0);
        assert_eq!(response.headers()["x-ratelimit-remaining"], "0");
        response.bytes().await.unwrap();
        false
    } else {
        let body = read_json(response, StatusCode::OK).await;
        assert_eq!(body["reply"], "Echo: benchmark");
        true
    }
}

struct Batch<T> {
    elapsed: Duration,
    latencies: Vec<Duration>,
    results: Vec<T>,
}

impl<T> Batch<T> {
    fn percentile(&self, percentile: usize) -> Duration {
        self.latencies[(self.latencies.len() * percentile).div_ceil(100) - 1]
    }

    fn report(&self, stage: &str, concurrency: usize, throttled: usize) {
        println!(
            "| {stage} | {concurrency} | {} | {:.2} | {:.3} | {:.3} | {:.3} | {throttled} | 0 |",
            self.results.len(),
            self.results.len() as f64 / self.elapsed.as_secs_f64(),
            self.percentile(50).as_secs_f64() * 1000.0,
            self.percentile(95).as_secs_f64() * 1000.0,
            self.percentile(99).as_secs_f64() * 1000.0,
        );
    }
}

async fn run_batch<T, F: Future<Output = T>>(
    count: usize,
    concurrency: usize,
    request: impl Fn(usize) -> F,
) -> Batch<T> {
    let started = Instant::now();
    let mut samples = stream::iter(0..count)
        .map(|index| {
            let request = request(index);
            async move {
                let started = Instant::now();
                let result = request.await;
                (index, started.elapsed(), result)
            }
        })
        .buffer_unordered(concurrency)
        .collect::<Vec<_>>()
        .await;
    let elapsed = started.elapsed();
    samples.sort_unstable_by_key(|&(index, _, _)| index);
    let (mut latencies, results): (Vec<_>, Vec<_>) = samples
        .into_iter()
        .map(|(_, latency, result)| (latency, result))
        .unzip();
    latencies.sort_unstable();
    Batch {
        elapsed,
        latencies,
        results,
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn saas_gateway_concurrent_smoke(pool: PgPool) {
    timeout(Duration::from_secs(5), async {
        const TENANTS: usize = 4;
        const PER_TENANT: usize = 8;
        const REQUESTS: usize = TENANTS * PER_TENANT;
        let gateway = Gateway::start(pool, TENANTS, Duration::ZERO).await;
        run_batch(TENANTS * 2, TENANTS * 2, |i| {
            gateway.me(i % TENANTS, Auth::mixed(i / TENANTS))
        })
        .await;
        // Identical prompts across tenants require distinct cached answers and citations.
        run_batch(TENANTS, TENANTS, |i| {
            gateway.rag(i, 0, Auth::Jwt, false, false)
        })
        .await;
        run_batch(REQUESTS, REQUESTS, |i| {
            gateway.rag(i % TENANTS, 0, Auth::mixed(i / TENANTS), true, true)
        })
        .await;
        assert_eq!(gateway.model.calls.load(Ordering::Relaxed), TENANTS);
        gateway.reconcile().await;
        let quota = gateway.tight_burst(PER_TENANT, 1).await;
        assert_eq!(
            quota.results.iter().filter(|&&allowed| !allowed).count(),
            TENANTS * (PER_TENANT - TIGHT_LIMIT as usize)
        );
        gateway.stop().await;
    })
    .await
    .expect("concurrent smoke workload exceeded five seconds");
}

#[sqlx::test(migrations = "../../migrations")]
#[ignore = "explicit v0.4.0 SaaS gateway release performance baseline"]
async fn saas_gateway_release_benchmark(pool: PgPool) {
    // SQLx tests otherwise use a current-thread runtime, hiding worker contention.
    tokio::task::spawn_blocking(move || {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(BENCHMARK_RUNTIME_THREADS)
            .enable_all()
            .build()
            .unwrap()
            .block_on(run_release_benchmark(pool));
    })
    .await
    .unwrap();
}

const BENCHMARK_RUNTIME_THREADS: usize = 4;

async fn run_release_benchmark(pool: PgPool) {
    const TENANTS: usize = 8;
    const WORKERS: usize = 32;
    const AUTH_REQUESTS: usize = 1024;
    const TOPICS: usize = 16;

    let gateway = Gateway::start(pool, TENANTS, Duration::from_millis(80)).await;
    run_batch(WORKERS, WORKERS, |i| {
        gateway.me(i % TENANTS, Auth::mixed(i / TENANTS))
    })
    .await;
    run_batch(TENANTS, TENANTS, |i| {
        gateway.rag(i, TOPICS, Auth::Jwt, false, false)
    })
    .await;
    gateway.state.usage_recorder.flush().await;
    let idle = memory_sample().await;

    let jwt = run_batch(AUTH_REQUESTS, WORKERS, |i| {
        gateway.me(i % TENANTS, Auth::Jwt)
    })
    .await;
    let api_key = run_batch(AUTH_REQUESTS, WORKERS, |i| {
        gateway.me(i % TENANTS, Auth::ApiKey)
    })
    .await;
    let allowed = run_batch(AUTH_REQUESTS, WORKERS, |i| {
        echo(
            &gateway.server,
            &gateway.client,
            &gateway.tenants[i % TENANTS],
            Auth::Jwt,
            GENEROUS_RPM,
        )
    })
    .await;
    assert!(allowed.results.iter().all(|&allowed| allowed));
    let tight = gateway.tight_burst(8, 60).await;
    let throttled = tight.results.iter().filter(|&&allowed| !allowed).count();
    assert_eq!(throttled, TENANTS * (8 - TIGHT_LIMIT as usize));

    let rag_requests = TENANTS * TOPICS;
    let miss = run_batch(rag_requests, WORKERS, |i| {
        gateway.rag(
            i % TENANTS,
            i / TENANTS,
            Auth::mixed(i / TENANTS),
            false,
            false,
        )
    })
    .await;
    assert_eq!(
        gateway.model.calls.load(Ordering::Relaxed),
        TENANTS + rag_requests
    );
    let hit = run_batch(rag_requests, WORKERS, |i| {
        gateway.rag(
            i % TENANTS,
            i / TENANTS,
            Auth::mixed(i / TENANTS),
            true,
            false,
        )
    })
    .await;
    assert_eq!(
        gateway.model.calls.load(Ordering::Relaxed),
        TENANTS + rag_requests
    );
    let peak = memory_sample().await;
    gateway.reconcile().await;
    gateway.stop().await;
    let post_load = memory_sample().await;

    println!("\n### v0.4.0 SaaS gateway benchmark");
    println!(
        "tenants={TENANTS} runtime_threads={BENCHMARK_RUNTIME_THREADS} mock_upstream_ms=80 cold_topics_per_tenant={TOPICS}"
    );
    println!(
        "Auth verification uses HS256 JWT or BLAKE3 API-key digest with a PostgreSQL last_used_at update. Argon2 is used for passwords."
    );
    println!(
        "| Stage | Concurrency | Requests | QPS | P50 ms | P95 ms | P99 ms | HTTP 429 | Errors |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    jwt.report("1. JWT /api/auth/me", WORKERS, 0);
    api_key.report("1. API key /api/auth/me", WORKERS, 0);
    allowed.report("2. Allowed echo burst", WORKERS, 0);
    tight.report("2. Tight echo burst", TENANTS * 8, throttled);
    miss.report("3. Hybrid RAG cold miss", WORKERS, 0);
    hit.report("3. Semantic cache warm hit", WORKERS, 0);
    println!(
        "miss_p50_over_hit_p50={:.2} warm_hits={rag_requests}/{rag_requests} cross_tenant_bleed=0 reconciled={TENANTS}/{TENANTS}",
        miss.percentile(50).as_secs_f64() / hit.percentile(50).as_secs_f64(),
    );

    match (idle, peak, post_load) {
        (Some(idle), Some(peak), Some(post_load)) => {
            println!(
                "process_memory_mib idle_mb={:.2} peak_mb={:.2} post_load_mb={:.2} warmup_high_water_mb={:.2}",
                mib(idle.rss),
                mib(peak.high_water),
                mib(post_load.rss),
                mib(idle.high_water)
            );
            // Allow allocator and runtime headroom while catching large retention regressions.
            const MAX_RETAINED_BYTES: u64 = 64 * 1024 * 1024;
            assert!(
                post_load.rss.saturating_sub(idle.rss) <= MAX_RETAINED_BYTES,
                "post-load RSS exceeded warm idle by more than 64 MiB"
            );
        }
        _ => println!("process_memory_mib unavailable on this platform"),
    }
}

struct MemorySample {
    rss: u64,
    high_water: u64,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.0
}

async fn memory_sample() -> Option<MemorySample> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        Some(
            tokio::task::spawn_blocking(read_process_memory)
                .await
                .unwrap()
                .expect("failed to sample benchmark process memory"),
        )
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    None
}

// The OS high-water mark includes warmup and any earlier allocation in the test process.
#[cfg(target_os = "windows")]
fn read_process_memory() -> Option<MemorySample> {
    use std::{os::windows::process::CommandExt, process::Command};
    let command = format!(
        "$p = Get-Process -Id {}; $p.WorkingSet64; $p.PeakWorkingSet64",
        std::process::id()
    );
    let output = Command::new("powershell.exe")
        .creation_flags(0x0800_0000)
        .args(["-NoProfile", "-NonInteractive", "-Command", &command])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut lines = stdout.lines();
    Some(MemorySample {
        rss: lines.next()?.trim().parse().ok()?,
        high_water: lines.next()?.trim().parse().ok()?,
    })
}

#[cfg(target_os = "linux")]
fn read_process_memory() -> Option<MemorySample> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let bytes = |field| {
        let kb: u64 = status
            .lines()
            .find_map(|line| line.strip_prefix(field))?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        Some(kb * 1024)
    };
    Some(MemorySample {
        rss: bytes("VmRSS:")?,
        high_water: bytes("VmHWM:")?,
    })
}
