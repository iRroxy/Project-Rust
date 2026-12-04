# v0.4.0 SaaS 网关性能基线

## 概述与压测范围

本次 `--release` 压测记录 v0.4.0 SaaS 商业化网关在真实 PostgreSQL 17 和 Redis 7 下的并发性能基线，覆盖 `/api/auth/me` 的两种鉴权方式、Redis 限流突刺、Hybrid RAG 冷缓存未命中和语义缓存预热后的命中路径。热点路径审计检查了连接初始化、数据库行更新、请求缓冲及用量事件队列。

## 测试环境与压测参数

- 宿主环境为 Windows，使用本地回环 TCP (`127.0.0.1`)、Rust `--release` 编译配置和 Tokio 多线程运行时（4 个 worker threads，`runtime_threads=4`）。
- 数据层使用 Docker 临时 PostgreSQL 17 (`pgvector/pgvector:pg17`) 和 Docker 临时 Redis 7 (`redis:7-alpine`)。Redis 限流使用滑动窗口 Lua 脚本，`window_secs=60`，故障策略为 `FailClosed`。允许突发和收紧限额两轮均确认了 `rate_limiter_backend=redis window_secs=60`。
- 负载参数为 `tenants=8`、`cold_topics_per_tenant=16`，模拟上游 LLM 延迟为 `mock_upstream_ms=80`。测试使用 mock embedding provider，向量检索走真实 PostgreSQL `pgvector`。

## 复现命令

启动上述 PostgreSQL 和 Redis 实例后，在仓库根目录运行相应命令。

### PowerShell

```powershell
$env:SQLX_OFFLINE = 'true'
$env:DATABASE_URL = 'postgres://ai_saas:ai_saas_dev@127.0.0.1:5432/ai_saas'
$env:REDIS_URL = 'redis://127.0.0.1:6379'
cargo test --release -p ai-server saas_gateway_release_benchmark -- --ignored --nocapture
```

### Bash / POSIX shell

```sh
SQLX_OFFLINE=true DATABASE_URL=postgres://ai_saas:ai_saas_dev@127.0.0.1:5432/ai_saas REDIS_URL=redis://127.0.0.1:6379 cargo test --release -p ai-server saas_gateway_release_benchmark -- --ignored --nocapture
```

CI 的 `cargo test --verbose` 默认包含快速并发冒烟测试 `saas_gateway_concurrent_smoke`。该测试覆盖 4 租户 × 每租户 8 并发，负载须在 `< 5s` 内完成，由代码中的 5 秒超时约束。CI 未设置 `REDIS_URL`，因此冒烟测试使用内存限流后端。

### 优化前后对比（推荐）

仓库提供跨平台运行器 [benchmark-e2e.mjs](../scripts/benchmark-e2e.mjs)，支持预热、多轮测量、原始日志留存、JSON/Markdown 汇总和 before/after 对比。运行前需启动 PostgreSQL 17 + `pgvector` 与 Redis 7，并设置 `DATABASE_URL`、`REDIS_URL`。脚本只记录连接是否配置，不输出连接串。

```sh
# 在当前优化后的工作区运行
node scripts/benchmark-e2e.mjs run --label after --runs 3 --warmup 1

# 可选：在独立基线 worktree 中运行同一脚本
git worktree add ../Project-Rust-baseline 8c71ca8
node scripts/benchmark-e2e.mjs run \
  --repo ../Project-Rust-baseline \
  --label before \
  --runs 3 \
  --warmup 1

# 对比两个输出目录，生成 Markdown 报告
node scripts/benchmark-e2e.mjs compare \
  artifacts/benchmarks/<before-dir> \
  artifacts/benchmarks/<after-dir> \
  --out artifacts/benchmarks/comparison.md
```

每轮输出包含 `warmup-*.log`、`run-*.log`、`summary.json` 和 `report.md`。默认结果位于 `artifacts/benchmarks/`，已加入 `.gitignore`。对比表使用每轮中位数；QPS 正向变化为提升，延迟和内存负向变化为改善。为了获得稳定结论，before/after 应使用相同测试环境、数据库版本、Redis 配置、运行时线程数和负载参数，并尽量在空闲机器上交替运行。

## 实测性能基线

| Stage | Concurrency | Requests | QPS | P50 ms | P95 ms | P99 ms | HTTP 429 | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. JWT /api/auth/me | 32 | 1024 | 1124.45 | 26.645 | 35.402 | 36.580 | 0 | 0 |
| 1. API key /api/auth/me | 32 | 1024 | 574.94 | 53.256 | 69.761 | 78.800 | 0 | 0 |
| 2. Allowed echo burst | 32 | 1024 | 2413.61 | 13.356 | 15.156 | 16.226 | 0 | 0 |
| 2. Tight echo burst | 64 | 64 | 749.88 | 44.376 | 61.249 | 67.614 | 40 | 0 |
| 3. Hybrid RAG cold miss | 32 | 128 | 83.13 | 358.596 | 431.185 | 436.543 | 0 | 0 |
| 3. Semantic cache warm hit | 32 | 128 | 133.83 | 224.725 | 257.246 | 272.058 | 0 | 0 |

校验汇总为 `miss_p50_over_hit_p50=1.60`、`warm_hits=128/128`、`cross_tenant_bleed=0`、`reconciled=8/8`，基准测试通过。

## 关键工程解读

- **JWT 与 Scoped API Key 鉴权**。JWT 的无状态 HS256 验签路径达到 `1124.45 QPS`，P50 为 `26.645 ms`。API Key 先计算 BLAKE3 摘要，再通过 PostgreSQL 匹配有效 Key。基线版本每次成功匹配都会更新 `last_used_at`，高并发共享同一 Key 时会形成行级写锁竞争，因此该路径测得 `574.94 QPS`，P50 为 `53.256 ms`。当前实现已将 `last_used_at` 刷新节流为每个 Key 最多每分钟一次；用户密码哈希和校验仍使用 Argon2。
- **Hybrid RAG 冷缓存未命中与语义缓存命中**。冷路径和热路径的 P50 分别为 `358.596 ms` 和 `224.725 ms`，P50 加速比为 `1.60x`。预热请求全部命中（`128/128`），跨租户串音为 `0`。本次负载使用 `80 ms` 模拟上游 LLM、本地 Docker PostgreSQL 17 的 `pgvector` 检索，热路径仍包含并发命中时的 `hit_count` 行更新。在生产中，若外部 LLM 的首字或全量响应耗时达到 1–5 秒甚至更长，缓存命中跳过上游调用带来的延迟收益有望显著放大。
- **限流高并发突刺**。允许突发达到 `2413.61 QPS`，P50 为 `13.356 ms`。收紧 RPM 阈值后，64 个并发请求中精确拦截 40 个并返回 `HTTP 429`，服务端错误为 `0`。

## 进程内存（RSS / WorkingSet）与泄漏排查

Windows 下从压测进程采样 `WorkingSet64` 和 `PeakWorkingSet64`。输出字段保留 `_mb` 后缀，数值单位为 MiB。

| 指标 | 实测值 | 采样含义 |
| --- | ---: | --- |
| `idle_mb` | 59.48 MiB | 预热结束后的空闲工作集 |
| `warmup_high_water_mb` | 59.48 MiB | 预热结束时的工作集高水位 |
| `peak_mb` | 92.00 MiB | 并发负载阶段结束时读到的工作集高水位 |
| `post_load_mb` | 46.50 MiB | 对账和服务停止后的工作集 |

压测结束后工作集回落至低于预热后的空闲基线。本轮采样未发现连接或缓存导致的常驻内存持续增长或泄漏迹象，结论适用于本次负载与采样窗口。

## 热点路径锁竞争与内存驻留审计结论

- **`rate_limit.rs`**。本次审计发现的 Redis 冷启动竞态已在当前代码中修复。此前，高并发首次访问 `RedisRateLimiter::connection()` 时，多个任务可能分别发起连接。当前通过 `RwLock<Arc<RedisConnectAttempt>>` 保存共享尝试，`RedisConnectAttempt` 是 `OnceCell<Result<ConnectionManager, RateLimitError>>`。同一批调用共享一次初始化及其结果。失败后会重置该尝试，后续请求可以重新连接。内存降级后端通过同步 `Mutex` 保护各租户共享的计数状态和定期清理。Redis Lua 脚本在放行请求时调用 `PEXPIRE` 刷新键的窗口 TTL，使闲置键自动过期。
- **`auth.rs`**。JWT 使用 HS256，API Key 使用 BLAKE3 摘要，Argon2 用于用户密码。基线版本每次成功匹配有效 API Key 都会更新 PostgreSQL 的 `last_used_at`，同一个 Key 的高频并发写入存在行级锁竞争；当前实现已节流刷新频率。
- **`semantic_cache.rs`**。缓存查询和写入各有 2 秒超时，查询准备数据和响应缓冲限于请求作用域。缓存命中时 PostgreSQL 更新 `hit_count`，同一条目并发命中存在行级写锁竞争。查询通过 `expires_at > NOW()` 过滤过期条目，仓库已提供 `purge_expired` 清理方法，当前尚未配置生产后台定时清理。
- **`analytics.rs`**。`UsageRecorder` 使用容量为 256 的有界队列，通过 `try_send` 非阻塞入队。队列满或关闭时会丢弃事件并递增 `dropped_events`。后台写入设有 1 秒超时，写入失败或超时也计入 `dropped_events`。队列容量限制了内存占用，入队操作不会阻塞请求主链路。

## 相关文档与源码

- SaaS 网关行为与配置见 [SAAS.md](SAAS.md)。
- 部署与依赖配置见 [DEPLOYMENT.md](DEPLOYMENT.md)。
- 压测及冒烟测试实现见 [saas_perf_bench.rs](../crates/server/src/saas_perf_bench.rs)。
