# 生产部署与公网访问指南 (Production Deployment Guide)

> 相关文档：[SaaS 多租户、计费与可观测性运维手册](SAAS.md) · [MCP 服务接入指南](MCP.md) · [生产环境变量模板](../.env.production.example)

本项目支持两种主流生产部署方式：
1. **云服务器一键部署**：使用 [docker-compose.yml](../docker-compose.yml) 完整编排 `postgres`（`pgvector:pg17`）+ `redis`（`redis:7-alpine`）+ `rust-server` + `nextjs-web`
2. **前后端解耦部署**：后端与数据库/Redis 部署在 Railway / Fly.io / 自有 VPS，前端无服务器部署在 Vercel / Cloudflare Pages

---

## 上线前必查：生产安全红线清单（Fail-Closed）

`ai-server` 在连接数据库和绑定端口前校验配置，校验失败时以退出码 `1` 退出。显式填写的非空数值、布尔值或枚举值格式错误或超出允许范围时会导致校验失败。可选解析项的空白值视作未设置，显式设置空白 `APP_ENV` 会报错。

- [ ] **明确运行环境**。`APP_ENV` 仅接受 `development`、`test` 或 `production`，忽略大小写。直接启动时默认 `development`，Compose 默认 `production`。以下检查适用于生产环境。
- [ ] **强制开启鉴权**：`AUTH_REQUIRED=true`
- [ ] **强随机密钥（建议均用 `openssl rand -hex 32` 生成，至少 32 字节）**：
  - `JWT_SECRET`（禁止留空或使用开发默认值）
  - `BILLING_WEBHOOK_SECRET`（禁止留空或使用开发默认值）
  - `MCP_AUTH_TOKEN`（生产非空强口令）
- [ ] **收紧跨域白名单**。`CORS_ALLOW_ORIGINS` 必须显式填写逗号分隔的规范 `https://` 源，例如 `https://app.example.com`，可带端口。拒绝 `http://`、`*`、路径、查询参数、片段、用户信息、`localhost`（含子域）、环回和未指定地址，包括 `127.0.0.1`、`[::1]`、`0.0.0.0` 和 IPv4 映射地址 `[::ffff:127.0.0.1]`。允许末尾单个 `/`，并将其规范化去除。
- [ ] **配置模型服务**。填写有效的 `LLM_API_KEY`。`EMBEDDING_PROVIDER` 默认使用 `openai`，生产使用 OpenAI embeddings 时必须填写非空 `EMBEDDING_API_KEY`，即使 `SEMANTIC_CACHE_ENABLED=false`。使用 Ollama 时显式设置 `EMBEDDING_PROVIDER=ollama` 并配置可达的 API 地址与模型。显式选择 `mock` 同样免密钥，适用于本地测试。
- [ ] **停机排空与指标保护**：保持 `SHUTDOWN_DRAIN_TIMEOUT_SECS=15`（`> 0`）；若暴露公网或不可信内网，建议配置不少于 16 字符的 `METRICS_AUTH_TOKEN`

详细多租户、限流降级、HMAC 验签与 Prometheus/OTel 抓取规则请查阅 [SaaS 多租户、计费与可观测性运维手册](SAAS.md)。

---

## 方案一：Docker Compose 全栈一键部署（推荐）

适用于任意 Linux 云服务器（Ubuntu/Debian 22.04+）：

### 1. 准备服务器环境
```bash
# 安装 Docker 与 Docker Compose 插件
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
```

### 2. 克隆项目与配置生产环境变量
```bash
git clone https://github.com/iRroxy/Project-Rust.git
cd Project-Rust

cp .env.production.example .env
# 按上线清单填写密钥、CORS 白名单及模型服务配置
nano .env
```

Compose 使用 `${CORS_ALLOW_ORIGINS:-}`，省略白名单时传入空值，生产启动校验会拒绝启动。使用 `.env.example` 做本地 Compose 开发时，设置 `APP_ENV=development` 并显式允许浏览器访问的前端源，例如 `http://127.0.0.1:8080`。

### 3. 校验编排配置并启动全栈
```bash
# 上线前先离线校验 Compose 配置与环境变量插值无误
docker compose config --quiet

# 构建并后台启动（启动顺序：postgres & redis healthy -> rust-server healthy -> nextjs-web）
docker compose up -d --build
```

架构说明：
- **`postgres`（`pgvector/pgvector:pg17`）**：挂载持久化卷 `postgres_data`，通过 `pg_isready` 健康检查后放行后端启动。
- **`redis`（`redis:7-alpine`）**启用 AOF 持久化，挂载 `redis_data` 卷，使用 `--maxmemory 256mb --maxmemory-policy noeviction`（`256mb noeviction`）。内存耗尽时需要额外内存的写入会报错，滑窗限流键不会因内存压力被静默淘汰。
- **`rust-server`** 以非 root `appuser` 运行，使用只读根文件系统、`/tmp` 的 `tmpfs` 和 `cap_drop: ALL`。容器内 `PORT` 固定为 `3000`，与 `Dockerfile.server` 的 `EXPOSE 3000` 和 `/api/health` 健康检查一致。Compose 配置 `stop_signal: SIGTERM` 和 `stop_grace_period: 25s`。
- **`nextjs-web`** 待 `rust-server` 就绪后启动。`NEXT_PUBLIC_API_BASE` 在构建时写入浏览器代码。修改 `.env` 中的值后运行 `docker compose up -d --build`。

启动后：
- 前端运行在 `127.0.0.1:8080`（建议前置 Nginx / Caddy 反代并终止 HTTPS TLS 证书）
- 后端 API 与 `/metrics` 默认发布到 `127.0.0.1:3000`。通过 `SERVER_PORT` 修改宿主机端口，映射为 `127.0.0.1:${SERVER_PORT:-3000}:3000`。

### 4. 网关与工作台的运行行为

- 每个网关响应均携带服务端生成的 UUIDv4 `X-Request-Id`，对应 `http.request` span 的 `request_id`。合法的入站 `X-Request-Id` 仅作为 `client_request_id` 记录在同一 span，客户端无法指定响应 ID。
- `TokenReservationGuard` 在 `/api/analyze`、`/api/chat`、`/api/chat/rag/stream`、`/api/conversations/{id}/messages` 和 `/api/agent/*` 的模型推理路径预扣额度。余额不足返回 `402 Payment Required`，其余请求按结果执行 `commit` 或 `refund`。工作台定价页会预选用户点击的套餐。Owner 或 Admin 可创建计费意图，生产入账或升级须经支付服务商的签名 Webhook 确认。
- `POST /api/documents/ingest` 和 `DELETE /api/documents/{*document_id}` 在同一个 PostgreSQL 事务中修改文档分块并递增 `tenants.kb_epoch`，变更提交时旧版本知识库缓存失效。
- `/api/analytics/daily` 用 PostgreSQL `generate_series` 返回连续的 UTC 日桶，无事件的日期补零。工作台图表按实际加载的区间标注天数，零值显示为零高度。有界 `UsageRecorder` 在后台写入用量事件，请求处理非阻塞入队，分析接口在查询前刷写队列，优雅停机时也会刷写。
- 收到 `SIGTERM` 或 `Ctrl+C` 后，网关停止接收新连接，等待在途 HTTP 和 SSE 连接排空。`SHUTDOWN_DRAIN_TIMEOUT_SECS`（默认 `15` 秒）到期会主动取消任务并关闭剩余连接。之后分别等待包括计费结算在内的后台任务和用量队列刷写，每步最多 `10` 秒。当前 Compose 宽限期为 `25s`。如需容纳默认排空及两步完整清理，应将部署的停机宽限期设为超过 `35s`。

---

## 方案二：Vercel 前端 + Railway / Fly.io 后端解耦部署

### 1. 部署后端 (Railway / Fly.io)
- **Railway**：连接本 GitHub 仓库，选择根目录下的 [Dockerfile.server](../Dockerfile.server) 进行部署；在 Railway 后台同时添加 **PostgreSQL（支持 `pgvector`）** 与 **Redis** 服务插件，并在 Variables 中配置：
  - `APP_ENV`: `production`
  - `AUTH_REQUIRED`: `true`
  - `DATABASE_URL`: `${{Postgres.DATABASE_URL}}`
  - `REDIS_URL`: `${{Redis.REDIS_URL}}`
  - `RATE_LIMIT_BACKEND`: `redis`
  - `JWT_SECRET`: 至少 32 字节随机密钥
  - `BILLING_WEBHOOK_SECRET`: 至少 32 字节随机密钥
  - `MCP_AUTH_TOKEN`: 强随机 MCP Bearer Token
  - `LLM_API_KEY`: 您的真实大模型 API 密钥
  - `EMBEDDING_API_KEY`：使用默认的 `EMBEDDING_PROVIDER=openai` 时必填。若使用 Ollama，则显式设置 `EMBEDDING_PROVIDER=ollama`，并填写可达的 `EMBEDDING_API_BASE` 和 `EMBEDDING_MODEL`。
  - `CORS_ALLOW_ORIGINS`: `https://your-frontend.vercel.app`
  - `SHUTDOWN_DRAIN_TIMEOUT_SECS`: `15`

### 2. 部署前端到 Vercel
- 在 Vercel 后台点击 **Import Project**，选择本仓库；
- **Root Directory** 设置为 `web`；
- **Environment Variables** 添加：
  - `NEXT_PUBLIC_API_BASE`: `https://your-railway-backend.up.railway.app`
- 点击 **Deploy**，约 1 分钟即可完成全自动 CI/CD 上线。
- 修改 `NEXT_PUBLIC_API_BASE` 后重新构建并部署前端，使浏览器代码使用新地址。

---

## 方案三：本地开发公网临时访问 (Cloudflare Tunnel / ngrok)

如果想用手机随时体验本地运行的全栈服务：

```powershell
# 使用 cloudflared 临时穿透本地开发网关或前端
cloudflared tunnel --url http://127.0.0.1:3000
```
将生成的公网域名分享给手机浏览器即可直接访问。
