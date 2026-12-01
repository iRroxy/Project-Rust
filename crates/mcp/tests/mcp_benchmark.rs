use ai_agent::ToolRegistry;
use ai_mcp::{
    ImplementationInfo, JsonRpcRequest, McpClient, McpServer, RequestId, StdioMcpClient,
    register_mcp_knowledge_tools,
};
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;
use tokio::task::JoinSet;

fn percentile_ms(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(target_os = "windows")]
fn process_rss_mb(pid: u32) -> Option<f64> {
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!("(Get-Process -Id {pid}).WorkingSet64"),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let bytes: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(target_os = "linux")]
fn process_rss_mb(pid: u32) -> Option<f64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb as f64 / 1024.0);
        }
    }
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn process_rss_mb(_pid: u32) -> Option<f64> {
    None
}

#[tokio::test]
async fn benchmark_stdio_roundtrip_latency_and_memory_footprint() {
    #[cfg(debug_assertions)]
    const STDIO_RSS_BUDGET_MB: f64 = 32.0;
    #[cfg(debug_assertions)]
    const PROFILE_NAME: &str = "debug";
    #[cfg(not(debug_assertions))]
    const STDIO_RSS_BUDGET_MB: f64 = 15.0;
    #[cfg(not(debug_assertions))]
    const PROFILE_NAME: &str = "release";

    let bin = env!("CARGO_BIN_EXE_ai-mcp-stdio");
    let client = StdioMcpClient::spawn(bin, std::iter::empty::<&str>())
        .await
        .expect("spawn ai-mcp-stdio binary");

    let pid = client.child_pid().expect("child PID should be available");
    let idle_mb = process_rss_mb(pid).expect("measure idle WorkingSet memory");

    // Warm up stdio pipes
    for _ in 0..5 {
        client.ping().await.unwrap();
    }

    let iterations = 150;
    let mut latencies_ms = Vec::with_capacity(iterations);
    let burst_start = Instant::now();

    for i in 0..iterations {
        let t0 = Instant::now();
        if i % 2 == 0 {
            client.ping().await.unwrap();
        } else {
            let res = client
                .call_tool(
                    "parse_code_ast",
                    json!({
                        "source": "pub fn bench_fn(x: usize) -> usize { x * 2 }",
                        "language": "rust"
                    }),
                )
                .await
                .unwrap();
            assert!(!res.is_error);
        }
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let burst_secs = burst_start.elapsed().as_secs_f64();
    let active_mb = process_rss_mb(pid).expect("measure active WorkingSet memory");
    drop(client);

    latencies_ms.sort_by(f64::total_cmp);
    let p50 = percentile_ms(&latencies_ms, 0.50);
    let p95 = percentile_ms(&latencies_ms, 0.95);
    let p99 = percentile_ms(&latencies_ms, 0.99);
    let rps = iterations as f64 / burst_secs;

    println!(
        "[mcp-stdio-bench] profile={PROFILE_NAME} budget={STDIO_RSS_BUDGET_MB:.1}MB iterations={iterations} rps={rps:.1} p50={p50:.3}ms p95={p95:.3}ms p99={p99:.3}ms idle_rss={idle_mb:.2}MB active_rss={active_mb:.2}MB"
    );

    assert!(
        idle_mb < STDIO_RSS_BUDGET_MB,
        "ai-mcp-stdio ({PROFILE_NAME}) idle memory {idle_mb:.2} MB exceeded {STDIO_RSS_BUDGET_MB:.1} MB budget"
    );
    assert!(
        active_mb < STDIO_RSS_BUDGET_MB,
        "ai-mcp-stdio ({PROFILE_NAME}) active memory {active_mb:.2} MB exceeded {STDIO_RSS_BUDGET_MB:.1} MB budget"
    );
    assert!(
        p99 < 50.0,
        "ai-mcp-stdio p99 roundtrip latency {p99:.3} ms exceeded 50 ms budget"
    );
}

#[tokio::test]
async fn benchmark_concurrent_inprocess_mcp_throughput() {
    let mut registry = ToolRegistry::new();
    register_mcp_knowledge_tools(&mut registry, None).unwrap();
    let server = Arc::new(
        McpServer::new(ImplementationInfo::new("ai-mcp-bench", "0.2.0"), registry)
            .with_require_initialized(false),
    );

    let workers = 8;
    let per_worker = 50;
    let total = workers * per_worker;
    let started = Instant::now();
    let mut set = JoinSet::new();

    for w in 0..workers {
        let srv = Arc::clone(&server);
        set.spawn(async move {
            let mut local_latencies = Vec::with_capacity(per_worker);
            for i in 0..per_worker {
                let id = (w * per_worker + i) as i64;
                let t0 = Instant::now();
                let resp = srv
                    .handle_request(JsonRpcRequest::request(
                        RequestId::Number(id),
                        "tools/call",
                        Some(json!({
                            "name": "parse_code_ast",
                            "arguments": {
                                "source": format!("pub fn worker_{w}_{i}() -> i32 {{ {i} }}"),
                                "language": "rust"
                            }
                        })),
                    ))
                    .await
                    .expect("JSON-RPC response");
                assert!(resp.error.is_none());
                local_latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            local_latencies
        });
    }

    let mut all_latencies = Vec::with_capacity(total);
    while let Some(res) = set.join_next().await {
        all_latencies.extend(res.unwrap());
    }
    let elapsed = started.elapsed().as_secs_f64();
    all_latencies.sort_by(f64::total_cmp);
    let p50 = percentile_ms(&all_latencies, 0.50);
    let p99 = percentile_ms(&all_latencies, 0.99);
    let rps = total as f64 / elapsed;

    println!(
        "[mcp-inprocess-concurrent] total={total} workers={workers} rps={rps:.1} p50={p50:.3}ms p99={p99:.3}ms"
    );
    assert_eq!(all_latencies.len(), total);
}
