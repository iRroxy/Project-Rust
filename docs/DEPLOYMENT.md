# 生产部署与公网访问指南 (Production Deployment Guide)

> 相关文档：[SaaS 多租户、计费与可观测性运维手册](SAAS.md) · [MCP 服务接入指南](MCP.md) · [生产环境变量模板](../.env.production.example)

本项目支持两种主流生产部署方式：
1. **云服务器一键部署**：使用 [docker-compose.yml](../docker-compose.yml) 完整编排 `postgres`（`pgvector:pg17`）+ `redis`（`redis:7-alpine`）+ `rust-server` + `nextjs-web`
2. **前后端解耦部署**：后端与数据库/Redis 部署在 Railway / Fly.io / 自有 VPS，前端无服务器部署在 Vercel / Cloudflare Pages

---

## 上线前必查：生产安全红线清单（Fail-Closed）

当 `APP_ENV=production` 时，`ai-server` 会在连接数据库和绑定端口前自动执行配置启动校验，任一红线不满足都会以退出码 `1` 拒绝启动：

- [ ] **强制开启鉴权**：`AUTH_REQUIRED=true`
- [ ] **强随机密钥（建议均用 `openssl rand -hex 32` 生成，至少 32 字节）**：
  - `JWT_SECRET`（禁止留空或使用开发默认值）
  - `BILLING_WEBHOOK_SECRET`（禁止留空或使用开发默认值）
  - `MCP_AUTH_TOKEN`（生产非空强口令）
- [ ] **收紧跨域白名单**：`CORS_ALLOW_ORIGINS` 必须显式配置前端公网来源（如 `https://app.example.com`），**禁止**使用 `*` 通配符、`localhost`、`127.0.0.1`、`[::1]`、`0.0.0.0` 或带路径的 URL
- [ ] **关闭上游 LLM Mock**：配置有效的 `LLM_API_KEY`（必要时同时配置 `EMBEDDING_API_KEY`）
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
# 编辑配置强密码、JWT_SECRET、BILLING_WEBHOOK_SECRET、MCP_AUTH_TOKEN、LLM_API_KEY 与真实 CORS_ALLOW_ORIGINS
nano .env
```

### 3. 校验编排配置并启动全栈
```bash
# 上线前先离线校验 Compose 配置与环境变量插值无误
docker compose config --quiet

# 构建并后台启动（启动顺序：postgres & redis healthy -> rust-server healthy -> nextjs-web）
docker compose up -d --build
```

架构说明：
- **`postgres`（`pgvector/pgvector:pg17`）**：挂载持久化卷 `postgres_data`，通过 `pg_isready` 健康检查后放行后端启动。
- **`redis`（`redis:7-alpine`）**：启用 AOF 持久化与 `256mb allkeys-lru` 内存淘汰策略，挂载独立卷 `redis_data`，支撑分布式滑窗限流。
- **`rust-server`**：非 root `appuser` + 只读根文件系统（`/tmp` `tmpfs`）+ `cap_drop: ALL`，开启 `/api/health` 健康检查，并配置 `stop_signal: SIGTERM` 与 `stop_grace_period: 25s` 配合 15s 优雅连接排空。
- **`nextjs-web`**：待 `rust-server` 就绪后启动。

启动后：
- 前端运行在 `127.0.0.1:8080`（建议前置 Nginx / Caddy 反代并终止 HTTPS TLS 证书）
- 后端 API 与 `/metrics` 运行在 `127.0.0.1:3000`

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
  - `CORS_ALLOW_ORIGINS`: `https://your-frontend.vercel.app`
  - `SHUTDOWN_DRAIN_TIMEOUT_SECS`: `15`

### 2. 部署前端到 Vercel
- 在 Vercel 后台点击 **Import Project**，选择本仓库；
- **Root Directory** 设置为 `web`；
- **Environment Variables** 添加：
  - `NEXT_PUBLIC_API_BASE`: `https://your-railway-backend.up.railway.app`
- 点击 **Deploy**，约 1 分钟即可完成全自动 CI/CD 上线。

---

## 方案三：本地开发公网临时访问 (Cloudflare Tunnel / ngrok)

如果想用手机随时体验本地运行的全栈服务：

```powershell
# 使用 cloudflared 临时穿透本地开发网关或前端
cloudflared tunnel --url http://127.0.0.1:3000
```
将生成的公网域名分享给手机浏览器即可直接访问。
