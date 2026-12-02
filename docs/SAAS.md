# SaaS 多租户、计费与可观测性运维手册 (`docs/SAAS.md`)

> 适用版本：`v0.4.0`（Rust Axum 网关 + PostgreSQL 17 `pgvector` + Redis 7 滑窗限流 + Next.js 工作台）  
> 相关文档：[生产部署与公网访问指南](DEPLOYMENT.md) · [MCP 服务接入指南](MCP.md) · [Docker Compose 编排](../docker-compose.yml) · [生产环境变量模板](../.env.production.example)

---

## 1. 多租户架构与认证隔离模型

### 1.1 租户、角色与双凭证体系
系统以 `tenants` 表作为一级隔离边界，每个工作区独立拥有套餐等级（`plan_tier`）、Token 余额（`token_balance`）、每分钟限流配额（`rpm_limit`）以及知识库失效版本号（`kb_epoch`）：

| 维度 | 说明 |
| --- | --- |
| **RBAC 角色** | `owner`（工作区创建者）、`admin`（可管理成员、API Key 与计费充值意图）、`member`（普通读写与对话成员） |
| **JWT 凭证** | `POST /api/auth/register` 与 `POST /api/auth/login` 签发 HS256 JWT，通过 `Authorization: Bearer <jwt>` 传递，有效期受 `JWT_TTL_SECS`（默认 `86400` 秒）控制 |
| **Scoped API Key** | 通过 `POST /api/auth/api-keys` 生成并仅返回一次明文；服务端只存储哈希与前缀，请求头通过 `X-API-Key: <key>` 或 `Authorization: Bearer <key>` 鉴权，支持即时吊销（`DELETE /api/auth/api-keys/{id}`） |
| **行级租户隔离** | `conversations`、`document_chunks`、`agent_runs`、`user_memories`、`semantic_cache`、`usage_events`、`token_ledger`、`billing_intents` 全部按 `tenant_id` 强外键与查询过滤隔离 |

### 1.2 服务端点与默认端口矩阵

- **Docker Compose 全栈默认端口**：
  - 前端 Web（`nextjs-web`）：`http://127.0.0.1:8080`
  - Rust API 网关（`rust-server`）：默认 `http://127.0.0.1:3000`，Compose 发布映射为 `127.0.0.1:${SERVER_PORT:-3000}:3000`。容器内 `PORT` 固定为 `3000`，与 `Dockerfile.server` 的 `EXPOSE 3000` 和健康检查一致。
  - PostgreSQL 17（`postgres`）：`127.0.0.1:5432`
  - Redis 7（`redis`）：`127.0.0.1:6379`
- **本地分离开发常用端口**：Rust `ai-server` 绑定 `127.0.0.1:3001`，Next.js `npm run dev` 绑定 `127.0.0.1:3000`。

| 路由 | 方法 | 鉴权与作用域 | 用途 |
| --- | --- | --- | --- |
| `/api/health` | `GET` | 公开 | 健康检查（环境标识、系统资源、限流器健康状态） |
| `/api/models` | `GET` | 公开 | 查看可用模型路由（Fast / Reasoning Tier） |
| `/metrics` | `GET` | 可选 Bearer（`METRICS_AUTH_TOKEN`） | Prometheus OpenMetrics 文本暴露端点 |
| `/api/auth/register` | `POST` | 公开 | 注册新工作区（初始赠送 `100,000` Tokens、`30 RPM`、`free`） |
| `/api/auth/login` | `POST` | 公开 | 邮箱密码登录签发 JWT |
| `/api/auth/me` | `GET` | 租户凭证 | 获取当前租户、用户信息及鉴权方式 |
| `/api/auth/members` | `GET` / `POST` | 租户管理权限 | 查询工作区成员列表 / 新增成员 |
| `/api/auth/api-keys` | `GET` / `POST` | 租户管理权限 | 查询 / 签发 API Key |
| `/api/auth/api-keys/{id}` | `DELETE` | 租户管理权限 | 即时吊销指定 API Key |
| `/api/billing/summary` | `GET` | 租户凭证 | 返回租户余额、账本汇总、对账状态 `reconciled` 与套餐目录 |
| `/api/billing/ledger` | `GET` | 租户凭证 | 分页查询 `token_ledger` 流水（支持 `entry_type` 过滤） |
| `/api/billing/intents` | `GET` / `POST` | 租户管理权限 | 查询 / 创建幂等充值意图（`package_id`、`Idempotency-Key`） |
| `/api/webhooks/billing` | `POST` | HMAC-SHA256 签名（`X-Billing-Signature`） | 接收支付回调并原子入账 / 升级套餐（请求体上限 `256 KB`） |
| `/api/analytics/overview` | `GET` | 租户凭证 | 租户近 `days` 天请求量、Token 消耗、成本估算、平均延迟、缓存命中率 |
| `/api/analytics/daily` | `GET` | 租户凭证 | 按 UTC 日聚合请求与缓存趋势，无事件的日期补零 |
| `/api/analytics/models` | `GET` | 租户凭证 | 按模型聚合调用与成本明细（支持 `days`、`limit`） |
| `/api/analytics/tools` | `GET` | 租户凭证 | 按工具聚合调用次数与耗时明细（支持 `days`、`limit`） |
| `/mcp` | `GET` / `POST` | `MCP_AUTH_TOKEN` Bearer | MCP（Model Context Protocol）JSON-RPC 与 SSE 接入点 |

---

## 2. 环境变量清单与 Fail-Closed 生产启动红线

### 2.1 环境变量分类速查

| 分类 | 变量名 | 默认值 / 示例 | 生产说明 |
| --- | --- | --- | --- |
| **运行与停机** | `APP_ENV` | `production`（Compose 默认） | 仅接受 `development`、`test` 或 `production`，忽略大小写。直接启动时未设置则使用 `development` |
| | `HOST` / `PORT` | `0.0.0.0` / `3000`（Compose 容器内） | 直接启动可配置监听地址与端口。Compose 使用 `SERVER_PORT` 配置宿主机端口 |
| | `RUN_MIGRATIONS` | `true` | 启动时自动执行嵌入式 PostgreSQL SQL 迁移 |
| | `SHUTDOWN_DRAIN_TIMEOUT_SECS` | `15` | 收到 `Ctrl+C`/`SIGTERM` 后等待在途连接排空的上限秒数（必须 `> 0`） |
| | `RUST_LOG` | `info,ai_server=info,tower_http=warn` | Tracing 日志级别过滤器 |
| **数据库** | `DATABASE_URL` | `postgres://ai_saas:...@postgres:5432/ai_saas` | 必填非空；对应 PostgreSQL 17 + `pgvector` |
| **认证与网关安全** | `AUTH_REQUIRED` | `true` | 生产环境**必须**为 `true` |
| | `JWT_SECRET` | 至少 32 字节随机串 | 生产禁止空值、不足 32 字节或开发默认串 |
| | `JWT_TTL_SECS` | `86400` | 必须 `> 0` |
| | `MCP_AUTH_TOKEN` | 非空强密钥 | 生产**必须**非空 |
| | `CORS_ALLOW_ORIGINS` | `https://app.example.com` | 生产必须显式填写逗号分隔的规范 `https://` 源，可带端口。拒绝 `http://`、`*`、路径、查询参数、片段、用户信息、`localhost`（含子域）、环回和未指定地址，包括 `127.0.0.1`、`[::1]`、`0.0.0.0` 和 IPv4 映射地址 `[::ffff:127.0.0.1]`。允许末尾单个 `/`，并将其规范化去除 |
| **Redis 限流** | `REDIS_URL` | `redis://redis:6379` | Docker Compose 自动连接内置 `redis` 服务 |
| | `RATE_LIMIT_BACKEND` | `auto`（生产推荐 `redis`） | 可选 `auto` / `redis` / `memory` |
| | `RATE_LIMIT_WINDOW_SECS` | `60` | 滑动窗口长度（秒） |
| | `RATE_LIMIT_FAILURE_POLICY` | `fallback_local` | 可选 `fallback_local` / `fail_open` / `fail_closed` |
| | `REDIS_CONNECT_TIMEOUT_MS` / `REDIS_RESPONSE_TIMEOUT_MS` / `REDIS_RETRIES` | `1500` / `500` / `2` | Redis 连接、响应超时与重试次数 |
| | `RATE_LIMIT_KEY_PREFIX` | `ai_saas:rl` | Redis 限流键命名空间前缀 |
| **计费回调** | `BILLING_WEBHOOK_SECRET` | 至少 32 字节随机串 | 生产禁止空值、不足 32 字节或开发默认串 |
| | `BILLING_WEBHOOK_TOLERANCE_SECS` | `300` | HMAC 时间戳允许最大偏差（秒） |
| **大模型与语义检索** | `LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL` | `https://api.deepseek.com/v1` / 密钥 / `deepseek-chat` | 生产环境 `LLM_API_KEY` **必须**非空（禁止回退 Mock 模型） |
| | `LLM_REASONING_MODEL` / `LLM_REASONING_API_BASE` / `LLM_REASONING_API_KEY` | 可选 | 推理级模型路由配置 |
| | `EMBEDDING_PROVIDER` / `EMBEDDING_API_BASE` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `openai` / `1536` | 文档入库与语义缓存使用向量化。生产使用 OpenAI embeddings 时必须填写非空 `EMBEDDING_API_KEY`，即使 `SEMANTIC_CACHE_ENABLED=false`。使用 Ollama 时显式设置 `EMBEDDING_PROVIDER=ollama` 并配置可达的 API 地址与模型。显式选择 `mock` 同样免密钥，适用于本地测试 |
| | `RERANKER_PROVIDER` / `RERANKER_API_BASE` / `RERANKER_API_KEY` / `RERANKER_MODEL` | 可选 | 二阶段候选重排配置 |
| **语义缓存** | `SEMANTIC_CACHE_ENABLED` | `true` | 全局开关 |
| | `SEMANTIC_CACHE_SIMILARITY` | `0.92` | 余弦相似度命中阈值（下界由 `ai-db` 约束） |
| | `SEMANTIC_CACHE_TTL_SECS` | `86400` | 缓存条目过期秒数 |
| **可观测性** | `METRICS_AUTH_TOKEN` | 可选（若设置则生产需 `>= 16` 字符） | 设置后抓取 `/metrics` 必须携带 Bearer Token |
| | `OTEL_EXPORTER_OTLP_ENDPOINT` | 可选合法 `http://` 或 `https://` URI | 例：`http://otel-collector:4318` |
| | `OTEL_EXPORTER_OTLP_HEADERS` | 可选 `k1=v1,k2=v2` | 上报 OTLP 收集器附加鉴权头 |
| | `OTEL_SERVICE_NAME` | `ai-server` | OTLP Resource `service.name` |
| **前端构建** | `NEXT_PUBLIC_API_BASE` | `https://api.example.com` | `nextjs-web` 构建时写入浏览器代码的 API 基址。修改后运行 `docker compose up -d --build` |

生产部署从仓库根目录执行 `cp .env.production.example .env`，再填写部署值。Compose 使用 `${CORS_ALLOW_ORIGINS:-}`，省略白名单时传入空值，生产启动校验会拒绝启动。使用 `.env.example` 做本地 Compose 开发时，设置 `APP_ENV=development` 并把浏览器实际访问的前端源加入白名单，例如 `http://127.0.0.1:8080`。

### 2.2 Fail-Closed 启动门禁、安全响应头与连接排空

1. **启动前门禁（`AppConfig::validate_for_startup`）**  
   进程在连接 PostgreSQL 和绑定监听端口前校验配置。显式填写的非空数值、布尔值或枚举值格式错误或超出允许范围时，启动校验会记录违规项并以退出码 `1` 退出。可选解析项的空白值视作未设置，显式设置空白 `APP_ENV` 会报错。
2. **全局安全响应头与服务端 `X-Request-Id`**

   所有响应（包含 `200` / `401` / `402` / `404` / `429` / `503` 与流式 SSE）均自动附加：
   - `X-Content-Type-Options: nosniff`
   - `X-Frame-Options: DENY`
   - `Referrer-Policy: no-referrer`
   - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
   - `X-Permitted-Cross-Domain-Policies: none`
   - `Strict-Transport-Security: max-age=31536000; includeSubDomains`（仅 `APP_ENV=production`）
   - 服务端为每次请求生成独立的 UUIDv4，在 `http.request` span 中记录为 `request_id`，通过响应头 `X-Request-Id` 返回，并经 CORS `Access-Control-Expose-Headers` 暴露给浏览器。合法的入站 `X-Request-Id`（去除首尾空白后长度 `1..=128`，字符属于 `[A-Za-z0-9._:-]`）仅记录为同一 span 的 `client_request_id`，响应 ID 始终由服务端控制。
3. **双信号优雅停机与有界排空**  
   收到 `Ctrl+C` 或 Unix `SIGTERM` 后停止接收新连接，并在 `SHUTDOWN_DRAIN_TIMEOUT_SECS`（默认 `15` 秒）内排空在途 HTTP 请求与 SSE 响应。超时会取消剩余连接任务并主动关闭连接。随后分别等待受跟踪的后台任务（含计费结算）和用量队列刷写，每步最多 `10` 秒。Compose 当前为 `stop_grace_period: 25s`。如需容纳默认排空及两步完整清理，应将部署的停机宽限期设为超过 `35s`。

---

## 3. 分布式限流与 `pgvector` 语义缓存运维

### 3.1 滑动窗口限流策略
- Redis Lua 原子滑窗基于服务端 `redis.call('TIME')` 维护每个租户 `rpm_limit` 窗口计数，避免跨网关实例时钟漂移。
- Compose 为 Redis 设置 `--maxmemory 256mb --maxmemory-policy noeviction`。内存耗尽时需要额外内存的写入会报错，滑窗限流键的生命周期仍由限流逻辑控制。
- 响应固定返回 `X-RateLimit-Limit`、`X-RateLimit-Remaining`、`X-RateLimit-Reset`；被限流时返回 `429 Too Many Requests` 与 `Retry-After`。
- 当 Redis 不可达且配置 `RATE_LIMIT_FAILURE_POLICY=fallback_local` 时自动降级至本地内存限流并打标 `X-RateLimit-Degraded: true`；配置 `fail_closed` 则直接返回 `503 Service Unavailable`。

### 3.2 `pgvector` 语义缓存隔离与失效机制
- 缓存查找键严格限定 `(tenant_id, cache_scope, model, kb_epoch)` 四维隔离，跨租户与跨模型永不串读。
- 命中快路径响应头携带 `X-Cache: HIT`、`X-Cache-Saved-Tokens` 与四位小数 `X-Cache-Similarity`，并在事务中全额退还本次请求预扣 Tokens，同时将 `latency_ms` 与节省金额计入 `usage_events`。
- 请求包含历史消息、显式跳过缓存或触发工具调用时会绕过缓存。
- 上传文档（`POST /api/documents/ingest`）时同步分块，删除文档（`DELETE /api/documents/{*document_id}`）时移除分块。分块同步或实际删除和 `tenants.kb_epoch` 递增在同一个 PostgreSQL 事务中完成。事务提交后旧版本的知识库缓存失效。事务失败时两项变更一起回滚。

---

## 4. 计费账本、套餐目录与 HMAC Webhook 验签调试指引

### 4.1 套餐与充值包目录（与 `crates/server/src/billing.rs` 实时一致）

| `package_id` | 名称 | 目标等级 (`target_plan`) | 赠送 / 充值 Tokens | RPM 上限 | 标价 |
| --- | --- | --- | --- | --- | --- |
| `topup_100k` | Starter Token Top-Up | 保留原等级（最低 `free`） | `+100,000` | 保留原上限（`>= 30`） | `$5.00 USD` |
| `pro_monthly` | Pro Plan | `pro` | `+1,000,000` | `120 RPM` | `$29.00 USD` |
| `enterprise_pack` | Enterprise Pack | `enterprise` | `+5,000,000` | `600 RPM` | `$129.00 USD` |

- `TokenReservationGuard` 覆盖 `/api/analyze`、`/api/chat`、`/api/chat/rag/stream`、`/api/conversations/{id}/messages` 和 `/api/agent/*` 中执行模型推理的请求。调用模型前通过账本行锁预扣额度，余额不足返回 `402 Payment Required`。成功时按计量的输入与输出 Token 执行 `commit` 并结清差额。缓存命中、上游失败或流式请求在产生输出前断连时，按对应路径执行 `refund`。断连时已有输出的流按用量结算。
- 工作台定价页会在「账单与配额」中预选用户点击的套餐。只有工作区 Owner 或 Admin 可以创建充值或升级意图。生产中，意图创建后等待付款确认，支付服务商的签名 Webhook 确认后才入账或升级。

### 4.2 Webhook 请求体与 HMAC-SHA256 签名规范
- **请求端点**：`POST /api/webhooks/billing`（`Content-Type: application/json`，最大请求体 `256 KB`）
- **签名请求头**：`X-Billing-Signature: t=<unix_timestamp>,v1=<hmac_sha256_hex>`
- **签名原文格式**：`<unix_timestamp>.<exact_raw_utf8_body_bytes>`（注意中间是英文句点 `.`，**必须严格使用与 HTTP 请求完全一致的原始字节流**，哪怕尾部换行或空格差异都会触发 `401`）
- **允许时间偏移**：`|now - timestamp| <= BILLING_WEBHOOK_TOLERANCE_SECS`（默认 `300` 秒）
- **支持事件类型**：`event_type` 仅接受 `"checkout.completed"` 或 `"payment.succeeded"`，并按 `event_id` 去重保证并发重放幂等。

#### 本地 / 测试环境 Python 验签与模拟充值命令示例

以下逻辑已与 `crates/server/src/billing.rs` 单测内置 HMAC 测试向量（`secret = "billing-webhook-test-signing-secret"`, `t = 1700000000`, `body = b"{ }\n"`）逐字节核验一致：

```python
import hashlib, hmac, json, time, urllib.request

BASE_URL = "http://127.0.0.1:3000"  # 本地直连调试可改为 http://127.0.0.1:3001
SECRET = "replace-with-your-32byte-billing-webhook-secret"
TENANT_ID = "00000000-0000-0000-0000-000000000000"  # 替换为真实 tenant_id

payload = {
    "event_id": f"evt_manual_{int(time.time())}",
    "event_type": "payment.succeeded",
    "provider": "manual_cli",
    "tenant_id": TENANT_ID,
    "package_id": "pro_monthly",
}
raw_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
ts = int(time.time())
mac = hmac.new(SECRET.encode("utf-8"), f"{ts}.".encode("utf-8") + raw_body, hashlib.sha256).hexdigest()
sig_header = f"t={ts},v1={mac}"

req = urllib.request.Request(
    f"{BASE_URL}/api/webhooks/billing",
    data=raw_body,
    headers={
        "Content-Type": "application/json",
        "X-Billing-Signature": sig_header,
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=10) as resp:
    print(resp.status, resp.read().decode("utf-8"))
```

也可先生成签名再用 `curl` 验证幂等重放（连续发送两次相同 `event_id`，第二次返回 `"duplicate": true` 且余额不重复增加）：

```bash
RAW_BODY='{"event_id":"evt_cli_demo_001","event_type":"checkout.completed","tenant_id":"<TENANT_UUID>","package_id":"topup_100k"}'
TS=$(date +%s)
SIG=$(printf '%s.%s' "$TS" "$RAW_BODY" | openssl dgst -sha256 -hmac "$BILLING_WEBHOOK_SECRET" -hex | awk '{print $NF}')

curl -sS -X POST "http://127.0.0.1:3000/api/webhooks/billing" \
  -H "Content-Type: application/json" \
  -H "X-Billing-Signature: t=${TS},v1=${SIG}" \
  --data-raw "$RAW_BODY"
```

---

## 5. 可观测性：Prometheus、OpenTelemetry 与租户用量看板

### 5.1 Prometheus 暴露指标全集（`GET /metrics`）

| 指标名 | 类型 | 标签（Labels） | 含义 |
| --- | --- | --- | --- |
| `ai_saas_http_requests_total` | `counter` | `method`, `route`, `status_class`, `status` | 网关 HTTP 请求总数（采用 Axum 路由模板防止高基数） |
| `ai_saas_http_request_duration_seconds` | `histogram` | `method`, `route` | HTTP 请求端到端响应耗时 |
| `ai_saas_http_requests_in_flight` | `gauge` | — | 当前正在处理的在途 HTTP 请求数 |
| `ai_saas_rag_stage_duration_seconds` | `histogram` | `stage` | Hybrid RAG 各检索阶段耗时分布 |
| `ai_saas_llm_ttft_seconds` | `histogram` | `endpoint`, `tier` | 首字非空 Delta 返回耗时（TTFT） |
| `ai_saas_llm_requests_total` | `counter` | `endpoint`, `tier`, `outcome` | 上游 LLM 调用统计（`ok` / `error` / `interrupted`） |
| `ai_saas_tokens_consumed_total` | `counter` | `endpoint`, `direction` | Token 消耗计数（`input` / `output` / `total`） |
| `ai_semantic_cache_requests_total` | `counter` | `endpoint`, `status` | 语义缓存查找状态（`hit` / `miss` / `bypass`） |
| `ai_semantic_cache_saved_tokens_total` | `counter` | `endpoint` | 语义缓存命中累计节省的 Token 总数 |

### 5.2 `prometheus.yml` 抓取配置模板

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: "rust-ai-saas"
    metrics_path: /metrics
    scrape_interval: 15s
    # 若在网关设置了 METRICS_AUTH_TOKEN，请取消下方注释并填入相同密钥：
    # authorization:
    #   type: Bearer
    #   credentials: "replace-with-your-metrics-auth-token"
    static_configs:
      - targets: ["rust-server:3000"]
```

### 5.3 OpenTelemetry OTLP 分布式追踪配置
- 设置 `OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318` 后，`telemetry::init_tracing` 会自动补齐 `/v1/traces` 路径并使用后台批量导出线程通过 OTLP HTTP/protobuf 上报 Span（日志事件默认过滤不上报 OTLP，避免上游错误正文敏感信息外泄）。
- 网关支持 W3C `traceparent` 与 `tracestate` 透传。`http_metrics_middleware` 将服务端 `request_id`、可选的 `client_request_id` 和上游追踪上下文关联到 `http.request` span，便于跟踪下游 RAG 检索、Embedding HTTP 调用、LLM 请求和异步 SSE 任务。

### 5.4 租户多维用量分析 API 查询示例

`/api/analytics/daily?days=N` 使用 PostgreSQL `generate_series` 返回截至今天的连续 `N` 个 UTC 日桶，无事件的日期各项数值为零。工作台图表按实际加载的数据区间标注天数，零值显示为零高度。

请求处理通过有界 `UsageRecorder` 队列非阻塞提交事件，由后台写入 `usage_events`。队列满或写入失败时可能丢弃事件并计数。用量分析接口在查询前刷写已排队的事件，优雅停机时也会刷写。Token 扣费与退款由计费账本单独处理。

```bash
# 查看近 30 天概览（总请求、Tokens、预估微美元成本、平均延迟与语义缓存命中率）
curl -sS -H "Authorization: Bearer $JWT_TOKEN" \
  "http://127.0.0.1:3000/api/analytics/overview?days=30"

# 按日走势 / 模型分布 / 工具调用明细
curl -sS -H "Authorization: Bearer $JWT_TOKEN" \
  "http://127.0.0.1:3000/api/analytics/daily?days=30"
curl -sS -H "Authorization: Bearer $JWT_TOKEN" \
  "http://127.0.0.1:3000/api/analytics/models?days=30&limit=10"
curl -sS -H "Authorization: Bearer $JWT_TOKEN" \
  "http://127.0.0.1:3000/api/analytics/tools?days=30&limit=10"
```

---

## 6. 常见故障排查手册 (Troubleshooting Runbook)

| 现象 / 状态码 | 根因定位方向 | 排查与修复步骤 |
| --- | --- | --- |
| **容器重启，退出码 `1`，日志含 `Startup configuration validation failed`** | 启动配置校验失败 | 按日志检查 `.env` 中的 `APP_ENV` 和格式错误或超出范围的值。生产环境按 §2 核对鉴权配置、HTTPS CORS 白名单、`LLM_API_KEY`、`MCP_AUTH_TOKEN`、OpenAI embeddings 的 `EMBEDDING_API_KEY` 及正数的停机超时 |
| **业务接口返回 `401 Unauthorized`** | 缺失或过期 JWT / 已吊销 API Key / 开发模式误开 `AUTH_REQUIRED=true` | 用 `curl -H "Authorization: Bearer <jwt>" /api/auth/me` 或 `-H "X-API-Key: <key>"` 校验凭证；核对日志中的 `X-Request-Id`；若在生产切换 `JWT_SECRET`，历史 JWT 会立即失效需重新登录 |
| **`/api/webhooks/billing` 返回 `401` 或 `400`** | 签名原始字节不一致、时间戳偏差超限或包体格式非法 | 检查反代是否改写 raw body（必须按原始 UTF-8 字节计算）；确认签名格式 `t=<ts>,v1=<hex>`；校准发包机与服务器 NTP 时钟差在 `BILLING_WEBHOOK_TOLERANCE_SECS` 内；确认 `event_type` 与 `package_id` 为受支持值且包体 `< 256 KB` |
| **接口返回 `402 Payment Required`** | 租户可用余额不足 | 查询 `GET /api/billing/summary` 确认 `token_balance` 与 `reconciled`；在前端工作台打开「账单与配额」或调用 `POST /api/billing/intents` + Webhook 完成充值 |
| **大量 `429` 或 `503` 伴随 `X-RateLimit-Degraded: true`** | 触达 `rpm_limit` 或 Redis 连接异常 | 调用 `GET /api/health` 查看 `rate_limiter` 状态与 Redis 延迟；检查 `docker compose ps` 中 `redis` 容器健康度及 `REDIS_URL`；按业务 SLA 选择 `fallback_local` 或 `fail_closed` |
| **语义缓存长期 `MISS` 或 `BYPASS`** | 查询与已有缓存差异大、处于多轮历史对话、触发工具调用或刚更新知识库 | 查看响应头 `X-Cache`；文档新增/删除会自动递增 `kb_epoch` 使旧缓存失效属预期行为；若需放宽匹配，可在压测评估后微调 `SEMANTIC_CACHE_SIMILARITY`（如 `0.90`~`0.95`） |
| **发布停机耗时较长或日志出现 `Forcing remaining HTTP connections closed`** | 在途请求或 SSE 长连接达到排空上限 | 核查上游推理耗时及后台任务或用量刷写超时日志。调整 `SHUTDOWN_DRAIN_TIMEOUT_SECS` 时，将连接排空和之后的两步清理都计入 `stop_grace_period` |
