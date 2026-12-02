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
  - Rust API 网关（`rust-server`）：`http://127.0.0.1:3000`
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
| `/api/analytics/daily` | `GET` | 租户凭证 | 按日聚合请求与缓存趋势 |
| `/api/analytics/models` | `GET` | 租户凭证 | 按模型聚合调用与成本明细（支持 `days`、`limit`） |
| `/api/analytics/tools` | `GET` | 租户凭证 | 按工具聚合调用次数与耗时明细（支持 `days`、`limit`） |
| `/mcp` | `GET` / `POST` | `MCP_AUTH_TOKEN` Bearer | MCP（Model Context Protocol）JSON-RPC 与 SSE 接入点 |

---

## 2. 环境变量清单与 Fail-Closed 生产启动红线

### 2.1 环境变量分类速查

| 分类 | 变量名 | 默认值 / 示例 | 生产说明 |
| --- | --- | --- | --- |
| **运行与停机** | `APP_ENV` | `production` | 设为 `production` 激活全量 Fail-Closed 安全检查 |
| | `HOST` / `PORT` | `0.0.0.0` / `3000` | 网关监听地址与端口 |
| | `RUN_MIGRATIONS` | `true` | 启动时自动执行嵌入式 PostgreSQL SQL 迁移 |
| | `SHUTDOWN_DRAIN_TIMEOUT_SECS` | `15` | 收到 `Ctrl+C`/`SIGTERM` 后等待在途连接排空的上限秒数（必须 `> 0`） |
| | `RUST_LOG` | `info,ai_server=info,tower_http=warn` | Tracing 日志级别过滤器 |
| **数据库** | `DATABASE_URL` | `postgres://ai_saas:...@postgres:5432/ai_saas` | 必填非空；对应 PostgreSQL 17 + `pgvector` |
| **认证与网关安全** | `AUTH_REQUIRED` | `true` | 生产环境**必须**为 `true` |
| | `JWT_SECRET` | 至少 32 字节随机串 | 生产禁止空值、不足 32 字节或开发默认串 |
| | `JWT_TTL_SECS` | `86400` | 必须 `> 0` |
| | `MCP_AUTH_TOKEN` | 非空强密钥 | 生产**必须**非空 |
| | `CORS_ALLOW_ORIGINS` | `https://app.example.com` | 逗号分隔源列表；生产禁用 `*`、路径/Query、`localhost`、`127.0.0.1`、`[::1]`、`0.0.0.0` |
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
| | `EMBEDDING_PROVIDER` / `EMBEDDING_API_BASE` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `openai` / `1536` | 文档入库与语义缓存向量化提供方 |
| | `RERANKER_PROVIDER` / `RERANKER_API_BASE` / `RERANKER_API_KEY` / `RERANKER_MODEL` | 可选 | 二阶段候选重排配置 |
| **语义缓存** | `SEMANTIC_CACHE_ENABLED` | `true` | 全局开关 |
| | `SEMANTIC_CACHE_SIMILARITY` | `0.92` | 余弦相似度命中阈值（下界由 `ai-db` 约束） |
| | `SEMANTIC_CACHE_TTL_SECS` | `86400` | 缓存条目过期秒数 |
| **可观测性** | `METRICS_AUTH_TOKEN` | 可选（若设置则生产需 `>= 16` 字符） | 设置后抓取 `/metrics` 必须携带 Bearer Token |
| | `OTEL_EXPORTER_OTLP_ENDPOINT` | 可选合法 `http://` 或 `https://` URI | 例：`http://otel-collector:4318` |
| | `OTEL_EXPORTER_OTLP_HEADERS` | 可选 `k1=v1,k2=v2` | 上报 OTLP 收集器附加鉴权头 |
| | `OTEL_SERVICE_NAME` | `ai-server` | OTLP Resource `service.name` |
| **前端构建** | `NEXT_PUBLIC_API_BASE` | `https://api.example.com` | Next.js 构建/运行期指向网关的公网地址 |

### 2.2 Fail-Closed 启动门禁、安全响应头与连接排空

1. **启动前门禁（`AppConfig::validate_for_startup`）**  
   进程在连接 PostgreSQL 与绑定监听端口之前即执行全量校验；任意一项不合规会打印逐条违规清单并以退出码 `1` 立即退出（Fail-Closed）。
2. **全局安全响应头与 `X-Request-Id` 透传**  
   所有响应（包含 `200` / `401` / `402` / `404` / `429` / `503` 与流式 SSE）均自动附加：
   - `X-Content-Type-Options: nosniff`
   - `X-Frame-Options: DENY`
   - `Referrer-Policy: no-referrer`
   - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
   - `X-Permitted-Cross-Domain-Policies: none`
   - `Strict-Transport-Security: max-age=31536000; includeSubDomains`（仅 `APP_ENV=production`）
   - `X-Request-Id`：若入站请求头合法（长度 `1..=128` 且字符属于 `[A-Za-z0-9._:-]`）则原样透传并写入 `http.request` Span；否则自动签发 UUIDv4 并通过 CORS `Access-Control-Expose-Headers` 暴露给浏览器。
3. **双信号优雅停机与有界排空**  
   同时监听 `Ctrl+C` 与 Unix `SIGTERM`；触发后停止接收新连接并在 `SHUTDOWN_DRAIN_TIMEOUT_SECS`（默认 `15` 秒）内等待在途请求与流式响应排空，超时则输出告警日志并强制结束进程，避免 SSE 长连接卡死容器滚动更新。`docker-compose.yml` 中 `stop_grace_period: 25s` 为排空保留充足余量。

---

## 3. 分布式限流与 `pgvector` 语义缓存运维

### 3.1 滑动窗口限流策略
- Redis Lua 原子滑窗基于服务端 `redis.call('TIME')` 维护每个租户 `rpm_limit` 窗口计数，避免跨网关实例时钟漂移。
- 响应固定返回 `X-RateLimit-Limit`、`X-RateLimit-Remaining`、`X-RateLimit-Reset`；被限流时返回 `429 Too Many Requests` 与 `Retry-After`。
- 当 Redis 不可达且配置 `RATE_LIMIT_FAILURE_POLICY=fallback_local` 时自动降级至本地内存限流并打标 `X-RateLimit-Degraded: true`；配置 `fail_closed` 则直接返回 `503 Service Unavailable`。

### 3.2 `pgvector` 语义缓存隔离与失效机制
- 缓存查找键严格限定 `(tenant_id, cache_scope, model, kb_epoch)` 四维隔离，跨租户与跨模型永不串读。
- 命中快路径响应头携带 `X-Cache: HIT`、`X-Cache-Saved-Tokens` 与四位小数 `X-Cache-Similarity`，并在事务中全额退还本次请求预扣 Tokens，同时将 `latency_ms` 与节省金额计入 `usage_events`。
- 当单轮请求包含历史消息、上游强制跳过（如 opt-out）或发生工具调用时自动绕过缓存；当租户上传新文档（`/api/documents/ingest`）或删除文档（`DELETE /api/documents/{*document_id}`）时自动递增该租户 `tenants.kb_epoch`，使旧版知识库缓存瞬时失效。

---

## 4. 计费账本、套餐目录与 HMAC Webhook 验签调试指引

### 4.1 套餐与充值包目录（与 `crates/server/src/billing.rs` 实时一致）

| `package_id` | 名称 | 目标等级 (`target_plan`) | 赠送 / 充值 Tokens | RPM 上限 | 标价 |
| --- | --- | --- | --- | --- | --- |
| `topup_100k` | Starter Token Top-Up | 保留原等级（最低 `free`） | `+100,000` | 保留原上限（`>= 30`） | `$5.00 USD` |
| `pro_monthly` | Pro Plan | `pro` | `+1,000,000` | `120 RPM` | `$29.00 USD` |
| `enterprise_pack` | Enterprise Pack | `enterprise` | `+5,000,000` | `600 RPM` | `$129.00 USD` |

- **原子账本状态流转**：普通对话与 Agent 请求执行前通过 `FOR UPDATE` 行锁预扣上限额度（`reserve`）；流式完成后按真实消费执行多退少补结算（`commit` / `refund`）；客户端断连或流失败按守恒原则结算已生成部分或全额退款；余额不足立即返回 `402 Payment Required` 且无任何半成品脏写入。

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
- 网关支持 W3C `traceparent` 与 `tracestate` 透传：`http_metrics_middleware` 挂载于外层，将入站 `request_id` 与上游 Span 上下文贯穿至 RAG 检索、Embedding HTTP 调用、上游 LLM 请求及 `tokio::spawn` 异步 SSE 任务。

### 5.4 租户多维用量分析 API 查询示例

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
| **容器重启，退出码 `1`，日志含 `Startup configuration validation failed`** | Day 112 Fail-Closed 启动门禁拦截 | 逐条对照日志输出的违规项检查 `.env`：`APP_ENV=production` 下核验 `AUTH_REQUIRED=true`、`JWT_SECRET`/`BILLING_WEBHOOK_SECRET` 均不少于 32 字节且非开发默认值、`CORS_ALLOW_ORIGINS` 为明确 HTTPS 域名（禁用 `*` 与 `localhost`/`127.0.0.1`）、`LLM_API_KEY` 与 `MCP_AUTH_TOKEN` 非空、`SHUTDOWN_DRAIN_TIMEOUT_SECS > 0` |
| **业务接口返回 `401 Unauthorized`** | 缺失或过期 JWT / 已吊销 API Key / 开发模式误开 `AUTH_REQUIRED=true` | 用 `curl -H "Authorization: Bearer <jwt>" /api/auth/me` 或 `-H "X-API-Key: <key>"` 校验凭证；核对日志中的 `X-Request-Id`；若在生产切换 `JWT_SECRET`，历史 JWT 会立即失效需重新登录 |
| **`/api/webhooks/billing` 返回 `401` 或 `400`** | 签名原始字节不一致、时间戳偏差超限或包体格式非法 | 检查反代是否改写 raw body（必须按原始 UTF-8 字节计算）；确认签名格式 `t=<ts>,v1=<hex>`；校准发包机与服务器 NTP 时钟差在 `BILLING_WEBHOOK_TOLERANCE_SECS` 内；确认 `event_type` 与 `package_id` 为受支持值且包体 `< 256 KB` |
| **接口返回 `402 Payment Required`** | 租户可用余额不足 | 查询 `GET /api/billing/summary` 确认 `token_balance` 与 `reconciled`；在前端工作台打开「账单与配额」或调用 `POST /api/billing/intents` + Webhook 完成充值 |
| **大量 `429` 或 `503` 伴随 `X-RateLimit-Degraded: true`** | 触达 `rpm_limit` 或 Redis 连接异常 | 调用 `GET /api/health` 查看 `rate_limiter` 状态与 Redis 延迟；检查 `docker compose ps` 中 `redis` 容器健康度及 `REDIS_URL`；按业务 SLA 选择 `fallback_local` 或 `fail_closed` |
| **语义缓存长期 `MISS` 或 `BYPASS`** | 查询与已有缓存差异大、处于多轮历史对话、触发工具调用或刚更新知识库 | 查看响应头 `X-Cache`；文档新增/删除会自动递增 `kb_epoch` 使旧缓存失效属预期行为；若需放宽匹配，可在压测评估后微调 `SEMANTIC_CACHE_SIMILARITY`（如 `0.90`~`0.95`） |
| **发布停机耗时较长或日志出现 `drain timeout exceeded`** | 存在长连接 SSE 或上游推理未结束达到排空上限 | 按单次最长 SSE 响应适当上调 `SHUTDOWN_DRAIN_TIMEOUT_SECS`，并保证 `docker-compose.yml` 中 `stop_grace_period` 始终比排空超时大 `5~10` 秒 |
