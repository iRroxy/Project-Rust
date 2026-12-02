use super::*;
use axum::Router;
use futures_util::future::join_all;
use reqwest::Client;
use std::{sync::atomic::AtomicUsize, time::Instant};
use tokio::{net::TcpListener, sync::Semaphore, task::JoinHandle, time::timeout};

struct ToolGate {
    entered: Semaphore,
    release: Semaphore,
}

fn fixture(
    pool: PgPool,
    plans: usize,
    gate: Option<Arc<ToolGate>>,
) -> (Router, Arc<ScriptedAgentProvider>, Arc<AtomicUsize>) {
    #[derive(Deserialize, schemars::JsonSchema)]
    struct RecordArgs {
        value: String,
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let tool_calls = Arc::clone(&calls);
    let mut tools = ToolRegistry::new();
    tools
        .register_typed(
            "guarded_record",
            "Record a test value in memory",
            ToolRiskLevel::RequiresApproval,
            move |args: RecordArgs| {
                let calls = Arc::clone(&tool_calls);
                let gate = gate.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    if let Some(gate) = gate {
                        gate.entered.add_permits(1);
                        gate.release.acquire().await.unwrap().forget();
                    }
                    Ok(ToolOutput::text(args.value))
                }
            },
        )
        .unwrap();
    let plan = json!({"result": {
        "plan_id": "hitl-fixture", "goal": "Record a value",
        "steps": [{"id": "write", "title": "Record a value", "tool_name": "guarded_record",
            "arguments": {"value": "verified"}, "read_only": false, "done_criteria": "Recorded"}]
    }});
    let provider = ScriptedAgentProvider::with_planner(vec![plan; plans], vec!["Recorded."; plans]);
    let app = build_app(
        AppState::with_provider(test_config(), pool, provider.clone()).with_agent_tools(tools),
    );
    (app, provider, calls)
}

struct HttpFixture {
    client: Client,
    base: String,
    task: JoinHandle<()>,
}

impl HttpFixture {
    async fn start(app: Router) -> Self {
        Self::start_with_headers(app, Default::default()).await
    }

    async fn start_with_headers(app: Router, headers: reqwest::header::HeaderMap) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let client = Client::builder()
            .no_proxy()
            .default_headers(headers)
            .timeout(Duration::from_secs(20))
            .build()
            .unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { client, base, task }
    }

    async fn start_stream(&self, goal: &str) -> String {
        self.client
            .post(format!("{}/api/agent/runs/stream", self.base))
            .json(&json!({ "goal": goal }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap()
    }

    async fn decide(&self, run: Uuid, approval: Uuid, action: &str) -> reqwest::Response {
        self.client
            .post(format!("{}/api/agent/runs/{run}/{action}", self.base))
            .json(&json!({ "approval_id": approval }))
            .send()
            .await
            .unwrap()
    }

    async fn detail(&self, run: Uuid) -> AgentRunDetail {
        self.client
            .get(format!("{}/api/agent/runs/{run}", self.base))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }
}

impl Drop for HttpFixture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn event_payload(stream: &str, event: &str) -> Value {
    for frame in stream.split("\n\n") {
        let mut lines = frame.lines();
        if lines.next().and_then(|line| line.strip_prefix("event: ")) == Some(event) {
            return serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                .unwrap();
        }
    }
    panic!("expected SSE event {event} in {stream}");
}

fn pending_ids(stream: &str) -> (Uuid, Uuid) {
    let start = event_payload(stream, "run_started");
    let approval = event_payload(stream, "approval_required");
    assert_eq!(start["run_id"], approval["run_id"]);
    assert_eq!(approval["arguments"], json!({"value": "verified"}));
    (
        serde_json::from_value(approval["run_id"].clone()).unwrap(),
        serde_json::from_value(approval["approval_id"].clone()).unwrap(),
    )
}

async fn concurrent_hitl(pool: PgPool, concurrency: usize, report: bool) {
    let signup = TenantRepository::create_tenant_with_owner(
        &pool,
        "hitl-load",
        "HITL load test",
        "hitl@example.test",
        "unused-password-hash",
        1_000_000,
    )
    .await
    .unwrap();
    sqlx::query("UPDATE tenants SET rpm_limit = $1 WHERE id = $2")
        .bind(i32::try_from(concurrency * 4).unwrap())
        .bind(signup.tenant.id)
        .execute(&pool)
        .await
        .unwrap();
    let (key, prefix, hash) = crate::auth::generate_api_key();
    TenantRepository::create_api_key(
        &pool,
        signup.tenant.id,
        signup.user.id,
        "HITL load test",
        &prefix,
        &hash,
    )
    .await
    .unwrap();
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-api-key", key.parse().unwrap());
    let (app, _, tool_calls) = fixture(pool.clone(), concurrency, None);
    let http = HttpFixture::start_with_headers(app, headers).await;
    let workload_started = Instant::now();
    let pauses = join_all((0..concurrency).map(|index| {
        let http = &http;
        async move {
            let started = Instant::now();
            let ids = pending_ids(&http.start_stream(&format!("load-{index}")).await);
            (ids, started.elapsed())
        }
    }))
    .await;
    assert_eq!(tool_calls.load(Ordering::SeqCst), 0);
    let paused_count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM agent_runs WHERE status = 'awaiting_approval'")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(paused_count as usize, concurrency);

    let decisions = join_all(
        pauses
            .iter()
            .enumerate()
            .map(|(index, &((run, approval), _))| {
                let http = &http;
                async move {
                    let (first, second) = match index % 4 {
                        1 => ("reject", "reject"),
                        2 => ("approve", "reject"),
                        _ => ("approve", "approve"),
                    };
                    let started = Instant::now();
                    let (left, right) = tokio::join!(
                        http.decide(run, approval, first),
                        http.decide(run, approval, second)
                    );
                    let elapsed = started.elapsed();
                    let mut winner = None;
                    for (action, response) in [(first, left), (second, right)] {
                        match response.status() {
                            StatusCode::OK => assert!(
                                winner.replace(action).is_none(),
                                "only one decision may commit"
                            ),
                            StatusCode::CONFLICT => {}
                            status => panic!(
                                "{run} / {action} returned {status}: {}",
                                response.text().await.unwrap()
                            ),
                        }
                    }
                    (
                        winner.expect("one decision must commit") == "approve",
                        elapsed,
                    )
                }
            }),
    )
    .await;
    let approved = decisions.iter().filter(|(approved, _)| *approved).count();
    assert_eq!(tool_calls.load(Ordering::SeqCst), approved);

    for (&((run, approval), _), &(approved, _)) in pauses.iter().zip(&decisions) {
        let detail = http.detail(run).await;
        assert_eq!(detail.run.id, run);
        let expected_status = if approved { "completed" } else { "failed" };
        assert_eq!(detail.run.status, expected_status);
        assert_eq!(detail.run.state_json["state"], expected_status);
        assert!(detail.pending_approval.is_none());
        assert_eq!(detail.steps.len(), 1);
        assert_eq!(detail.steps[0].run_id, run);
        assert_eq!(
            detail.steps[0].status,
            if approved { "completed" } else { "rejected" }
        );
        assert_eq!(
            detail.run.final_answer.as_deref(),
            approved.then_some("Recorded.")
        );
        let stored: (i64, Option<String>) = sqlx::query_as(
            "SELECT count(*), max(status) FILTER (WHERE id = $2) FROM agent_approvals WHERE run_id = $1",
        ).bind(run).bind(approval).fetch_one(&pool).await.unwrap();
        assert_eq!(
            stored,
            (
                1,
                Some(if approved { "approved" } else { "rejected" }.to_owned())
            )
        );
    }

    if report {
        println!(
            "HITL baseline: {concurrency} runs, {approved} approved, {} rejected, {concurrency} conflicting duplicate decisions, {:.2} ms total",
            concurrency - approved,
            workload_started.elapsed().as_secs_f64() * 1_000.0
        );
        print_latency(
            "pause",
            pauses.iter().map(|(_, elapsed)| *elapsed).collect(),
        );
        print_latency(
            "decision pair",
            decisions.iter().map(|(_, elapsed)| *elapsed).collect(),
        );
        if let Some(bytes) = peak_working_set() {
            println!(
                "Peak working set (server + HTTP client): {:.2} MiB",
                bytes as f64 / 1_048_576.0
            );
        }
    }
}

fn print_latency(stage: &str, mut samples: Vec<Duration>) {
    samples.sort_unstable();
    let percentile = |percent: usize| {
        samples[(samples.len() * percent).div_ceil(100) - 1].as_secs_f64() * 1_000.0
    };
    println!(
        "{stage}: p50={:.2} ms, p95={:.2} ms, p99={:.2} ms",
        percentile(50),
        percentile(95),
        percentile(99)
    );
}

fn peak_working_set() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let command = format!("(Get-Process -Id {}).PeakWorkingSet64", std::process::id());
        let output = std::process::Command::new("powershell.exe")
            .creation_flags(0x0800_0000)
            .args(["-NoProfile", "-NonInteractive", "-Command", &command])
            .output()
            .ok()?;
        String::from_utf8_lossy(&output.stdout).trim().parse().ok()
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb: u64 = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    None
}

#[sqlx::test(migrations = "../../migrations")]
async fn concurrent_decisions_preserve_hitl_checkpoints(pool: PgPool) {
    concurrent_hitl(pool, 16, false).await;
}

#[sqlx::test(migrations = "../../migrations")]
#[ignore = "explicit HITL performance baseline"]
async fn hitl_load_baseline(pool: PgPool) {
    concurrent_hitl(pool, 128, true).await;
}

#[sqlx::test(migrations = "../../migrations")]
async fn checkpoint_failure_rolls_back_steps_approval_and_rejection(pool: PgPool) {
    let (app, _, tool_calls) = fixture(pool.clone(), 2, None);
    let http = HttpFixture::start(app).await;
    sqlx::query("ALTER TABLE agent_runs ADD CONSTRAINT inject_pause_failure CHECK (status <> 'awaiting_approval')")
        .execute(&pool).await.unwrap();

    let stream = http.start_stream("inject pause write failure").await;
    let run =
        serde_json::from_value(event_payload(&stream, "run_started")["run_id"].clone()).unwrap();
    assert_eq!(
        event_payload(&stream, "error")["error"]["code"],
        "AGENT_CHECKPOINT_ERROR"
    );
    let failed = http.detail(run).await;
    assert_eq!(failed.run.status, "failed");
    assert_eq!(failed.run.state_json["state"], "failed");
    assert!(failed.steps.is_empty() && failed.pending_approval.is_none());
    let durable_approvals: i64 =
        sqlx::query_scalar("SELECT count(*) FROM agent_approvals WHERE run_id = $1")
            .bind(run)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(durable_approvals, 0);
    sqlx::query("ALTER TABLE agent_runs DROP CONSTRAINT inject_pause_failure")
        .execute(&pool)
        .await
        .unwrap();

    let (run, approval) = pending_ids(&http.start_stream("inject rejection write failure").await);
    sqlx::query("ALTER TABLE agent_runs ADD CONSTRAINT inject_reject_failure CHECK (status <> 'failed') NOT VALID")
        .execute(&pool).await.unwrap();
    assert_eq!(
        http.decide(run, approval, "reject").await.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let paused = http.detail(run).await;
    assert_eq!(paused.run.status, "awaiting_approval");
    assert_eq!(paused.pending_approval.unwrap().id, approval);
    assert_eq!(paused.steps[0].status, "awaiting_approval");
    sqlx::query("ALTER TABLE agent_runs DROP CONSTRAINT inject_reject_failure")
        .execute(&pool)
        .await
        .unwrap();
    assert_eq!(
        http.decide(run, approval, "reject").await.status(),
        StatusCode::OK
    );
    let rejected = http.detail(run).await;
    assert_eq!(rejected.run.status, "failed");
    assert_eq!(rejected.steps[0].status, "rejected");
    assert!(rejected.pending_approval.is_none());
    assert_eq!(tool_calls.load(Ordering::SeqCst), 0);
}

#[sqlx::test(migrations = "../../migrations")]
async fn approved_run_finishes_after_request_cancellation(pool: PgPool) {
    let gate = Arc::new(ToolGate {
        entered: Semaphore::new(0),
        release: Semaphore::new(0),
    });
    let (app, _, tool_calls) = fixture(pool, 1, Some(gate.clone()));
    let http = HttpFixture::start(app.clone()).await;
    let (run, approval) = pending_ids(&http.start_stream("cancel approval response").await);
    let request = Request::post(format!("/api/agent/runs/{run}/approve"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({ "approval_id": approval }).to_string()))
        .unwrap();
    let response = tokio::spawn(app.oneshot(request));
    timeout(Duration::from_secs(5), gate.entered.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    let executing = http.detail(run).await;
    assert_eq!(executing.run.status, "executing");
    assert_eq!(executing.run.state_json["state"], "executing");
    assert!(executing.pending_approval.is_none());
    response.abort();
    assert!(response.await.unwrap_err().is_cancelled());
    gate.release.add_permits(1);
    timeout(Duration::from_secs(5), async {
        loop {
            let detail = http.detail(run).await;
            if detail.run.status == "completed" {
                assert_eq!(detail.steps[0].status, "completed");
                assert_eq!(detail.run.final_answer.as_deref(), Some("Recorded."));
                break;
            }
            assert_eq!(detail.run.status, "executing");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("approved execution must continue after the request is cancelled");
    assert_eq!(
        http.decide(run, approval, "approve").await.status(),
        StatusCode::CONFLICT
    );
    assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
}

#[sqlx::test(migrations = "../../migrations")]
async fn synthesis_failure_after_approval_still_saves_terminal_state(pool: PgPool) {
    let (app, provider, tool_calls) = fixture(pool, 1, None);
    provider
        .chat_replies
        .lock()
        .unwrap()
        .push_front(Err(anyhow::anyhow!("injected synthesis failure")));
    let http = HttpFixture::start(app).await;
    let (run, approval) = pending_ids(&http.start_stream("fail final synthesis").await);
    assert_eq!(
        http.decide(run, approval, "approve").await.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let failed = http.detail(run).await;
    assert_eq!(failed.run.status, "failed");
    assert_eq!(failed.run.state_json["state"], "failed");
    assert_eq!(failed.steps[0].status, "completed");
    assert_eq!(failed.steps[0].output.as_deref(), Some("verified"));
    assert!(failed.pending_approval.is_none());
    assert_eq!(
        http.decide(run, approval, "approve").await.status(),
        StatusCode::CONFLICT
    );
    assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
}
