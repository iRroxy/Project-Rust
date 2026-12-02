# 第 4 个月（Day 91 – Day 120）每日 45 分钟实战打卡表
## 目标：SaaS 商业化与生产网关底座（多租户 JWT/API Key 鉴权、Redis 滑动窗口限流与 Token 预扣费、支付 Webhook、OpenTelemetry/Prometheus 可观测性与语义缓存）

> **使用说明（每天 <1 小时铁律）**
> 1. **时间分配**：每次打开电脑只专注 **40~45 分钟**。前 10 分钟快速浏览当日技术要点，中间 30 分钟动手编码并通过测试，最后 5 分钟提交 `git commit`。
> 2. **完成标志**：每完成一天，将 `[ ]` 改为 `[x]`。
> 3. **本月最终交付物**：具备 **多租户鉴权与严格数据隔离 + Redis Lua 限流 + Token 余额原子预扣费账本 + HMAC 支付 Webhook + Prometheus/OpenTelemetry 可观测性 + pgvector 语义缓存** 的生产级 AI SaaS 平台（Tag: `v0.4.0`）。

---

## 第十三周（Day 91 – Day 97）：SaaS 多租户数据模型、JWT/API Key 鉴权与严格数据隔离

**本周目标**：在不破坏现有开发测试流程（Dev 默认工作区平滑回退，生产 Fail-Closed）的前提下，落地完整的多租户、用户、API Key 体系及全链路租户隔离。

- [x] **Day 91：多租户 PostgreSQL Schema 设计与 `TenantRepository` (`crates/db`)**
  - **10 min 速览**：梳理 `tenants`、`users`、`api_keys`、`token_ledger` 四张核心商业化表的关系，以及默认租户种子 (`00000000-0000-0000-0000-000000000000`) 与幂等账本唯一索引设计。
  - **30 min 实战**：
    1. 新增迁移 `migrations/20261201090000_add_multitenant_auth_and_billing.sql`（含 `plan_tier`、`token_balance >= 0` 检查约束与余额流水表）。
    2. 在 `crates/db/src/tenants.rs` 实现 `TenantRepository`（事务性租户+Owner注册与赠送初始额度、Blake3 API Key 哈希鉴权、严格按 `tenant_id` 作用域吊销 Key）。
    3. 编写 `#[sqlx::test]` 验证注册去重冲突、跨租户吊销隔离与账本记录。
  - **验收 Commit**：`git commit -m "feat(db): add multi-tenant auth, api_keys, and token_ledger schema and repository"`

- [x] **Day 92：Argon2 密码安全散列、JWT 签发与 API Key 管理端点 (`crates/server`)**
  - **10 min 速览**：掌握 `spawn_blocking` 隔离 CPU 密集型 Argon2id 哈希以避免阻塞 Tokio 工作线程，以及 `sk_live_` 前缀 + Blake3 原文单向存储模式。
  - **30 min 实战**：
    1. 在 `AppConfig` 增加 `JWT_SECRET`、`JWT_TTL_SECS`、`AUTH_REQUIRED`（生产默认 `true` Fail-Closed；非生产默认 `false`）及 `Debug` 脱敏。
    2. 新增 `crates/server/src/auth.rs`，实现 `/api/auth/register`、`/api/auth/login`、`/api/auth/me` 与 `/api/auth/api-keys`（创建/列表/吊销）。
    3. 编写单元测试与 PG 17 集成测试覆盖注册登录、重复邮箱 `409`、错误密码 `401` 与跨租户吊销拒绝。
  - **验收 Commit**：`git commit -m "feat(auth): implement Argon2 password hashing, JWT login, and API key management"`

- [x] **Day 93：Axum `TenantContext` Extractor 与 Tower 统一鉴权中间件**
  - **10 min 速览**：理解 `FromRequestParts` 请求扩展复用模式，确保单次请求内 `Bearer JWT` / `X-API-Key` 仅解析与查库一次。
  - **30 min 实战**：
    1. 在 `crates/server/src/auth.rs` 实现 `TenantContext`、`AuthenticatedTenant` Extractor 与 `tenant_auth_middleware`。
    2. 明确故障语义：显式携带无效/过期/已吊销凭据时始终返回 `401 Unauthorized`，绝不回退默认租户。
    3. 在 `main.rs` 挂载中间件并允许 `X-API-Key` CORS 请求头，跑通匿名开发模式与强制鉴权模式集成测试。
  - **验收 Commit**：`git commit -m "feat(auth): add TenantContext extractor and tenant_auth_middleware"`

- [x] **Day 94：核心业务表 `tenant_id` 外键迁移与查询层租户隔离**
  - **10 min 速览**：梳理所有业务表（`conversations`、`document_chunks`、`agent_runs`、`user_memories`）向多租户平滑迁移与复合主键/索引调整方案。
  - **30 min 实战**：
    1. 新增 SQLx 迁移为业务表补充 `tenant_id` 列（默认回填至 `DEFAULT_TENANT_ID`）与租户前缀索引。
    2. 更新 `crates/db` 查询与仓储方法，全部强制接收 `tenant_id: Uuid` 过滤条件。
    3. 更新并跑通全量 `#[sqlx::test]` 验证租户间会话、知识库切片与 Agent 运行彻底隔离。
  - **验收 Commit**：`git commit -m "feat(db): scope conversations, chunks, agent runs, and memories by tenant_id"`

- [x] **Day 95：服务端路由接入 `TenantContext` 与 RBAC 角色权限守卫**
  - **10 min 速览**：划分 `Owner` / `Admin` / `Member` 权限边界，防止越权访问与误操作计费/成员配置。
  - **30 min 实战**：
    1. 为 `/api/conversations*`、`/api/documents*`、`/api/search*`、`/api/agent*` 注入 `TenantContext` 并将租户 ID 下沉到持久层与记忆键作用域。
    2. 实现声明式角色守卫（如 `Owner`/`Admin` 才可管理全租户 API Key 或计费配置）。
    3. 编写 API 级联调测试验证不同租户读取/删除对方资源均返回 `404`/`403`。
  - **验收 Commit**：`git commit -m "feat(server): enforce tenant isolation and RBAC guards across API routes"`

- [x] **Day 96：Next.js SaaS 鉴权状态、登录/注册页与 API Key 控制台**
  - **10 min 速览**：设计前端无刷新 Token/API Key 管理状态与工作台顶部租户切换/额度徽标。
  - **30 min 实战**：
    1. 在 `web/` 新增登录/注册视图与 `Settings -> API Keys` 管理抽屉或页面（支持创建一次性复制、脱敏前缀展示与一键吊销）。
    2. 为全局 `fetch` 与 SSE 客户端注入 `Authorization: Bearer` 凭据并优雅处理 `401` 重定向。
    3. 启动前后端联调并使用真实浏览器完成注册 → 登录 → 生成/吊销 API Key → 对话全流程 E2E 验收。
  - **验收 Commit**：`git commit -m "feat(web): add SaaS auth flow and API key management console"`

- [x] **Day 97（周末复盘）：第十三周 IDOR 越权渗透测试与多租户隔离审计**
  - **45 min 实战**：
    1. 编写跨租户 IDOR 自动化对抗测试套件（覆盖会话、消息、文档删除、混合检索、MCP 资源与 HITL Approve/Reject 断点）。
    2. 验证关闭 `DevDefault` 回退后的生产配置门禁（缺失 `JWT_SECRET` Fail-Closed）。
  - **验收 Commit**：`git commit -m "test(security): add cross-tenant IDOR isolation audit suite"`

---

## 第十四周（Day 98 – Day 104）：Redis 滑动窗口限流、Token 原子预扣费与支付 Webhook 闭环

**本周目标**：构建生产级高并发限流与金融级可回滚 Token 计费账本，跑通订阅充值闭环。

- [x] **Day 98：抽象 `RateLimiter` 端口并接入 `redis`（死信降级与本地内存实现）**
  - **10 min 速览**：设计对象安全限流端口 `RateLimiter`，支持内存开发后端与 Redis 生产后端无缝切换及可配置降级策略。
  - **30 min 实战**：
    1. 在 `crates/core` 或 `crates/server` 定义 `RateLimiter` Trait 与 `RateLimitDecision`（`allowed`, `remaining`, `reset_after_secs`）。
    2. 接入 `redis` 异步连接管理器（连接池配置 + 健康检查探针）与零依赖本地内存滑窗实现。
  - **验收 Commit**：`git commit -m "feat(gateway): abstract RateLimiter port with Redis and in-memory backends"`

- [x] **Day 99：基于 Redis Lua 脚本的分布式滑动窗口限流与 Tower 中间件**
  - **10 min 速览**：掌握 Redis ZSET + Lua 原子滑动窗口算法，消除 `INCR + EXPIRE` 边界突发流量漏洞。
  - **30 min 实战**：
    1. 编写单次往返原子 Redis Lua 滑动窗口脚本，读取租户 `rpm_limit` 动态限流。
    2. 实现 Tower `rate_limit_middleware`，超限时返回标准 `429 Too Many Requests` + `Retry-After` + `X-RateLimit-*` 响应头。
  - **验收 Commit**：`git commit -m "feat(gateway): implement atomic Redis Lua sliding-window rate limiter middleware"`

- [x] **Day 100：Token 余额原子预扣费状态流转（Reserve → Commit / Refund）**
  - **10 min 速览**：解决 SSE 流式推理场景下「预估上限预扣 → 实际消耗结算 → 客户端断连/失败退回差额」的一致性难题。
  - **30 min 实战**：
    1. 在 `TenantRepository` 实现带 `FOR UPDATE` 行锁 + `reference_id` 幂等保护的 `reserve_tokens`、`commit_tokens`、`refund_tokens`。
    2. 在 `/api/conversations/{id}/chat/stream` 与 `/api/agent/*` 请求前执行预扣（不足返回 `402 Payment Required`），流结束或中断后精确退还多扣额度。
  - **验收 Commit**：`git commit -m "feat(billing): implement atomic reserve-commit-refund token ledger"`

- [x] **Day 101：租户账本查询、套餐配额与自助充值演示 API**
  - **10 min 速览**：梳理前端额度展示与账本对账所需的分页和聚合视图设计。
  - **30 min 实战**：
    1. 实现 `GET /api/billing/summary`（当前套餐、`token_balance`、`rpm_limit`）与 `GET /api/billing/ledger`。
    2. 实现幂等下单 Intent 创建端点与结构化流水明细返回。
  - **验收 Commit**：`git commit -m "feat(billing): add tenant billing summary and token ledger endpoints"`

- [x] **Day 102：支付平台 Webhook（HMAC-SHA256 签名校验 + 幂等事件去重）**
  - **10 min 速览**：掌握 Stripe / LemonSqueezy 风格 Webhook 的防重放时间戳校验、常量时间 HMAC 比对与 `payment_events` 幂等表设计。
  - **30 min 实战**：
    1. 新增 `payment_events` 迁移与 `POST /api/webhooks/billing` 端点（读取原始请求字节流校验 `HMAC-SHA256`）。
    2. 同事务完成事件去重入库、租户套餐升级（`plan_tier` / `rpm_limit`）与 Token 余额 `purchase` 流水到账。
  - **验收 Commit**：`git commit -m "feat(billing): add HMAC-verified idempotent payment webhook handler"`

- [x] **Day 103：前端配额耗尽/限流交互引导、账本抽屉与套餐升级闭环**
  - **10 min 速览**：设计 `402` 余额不足与 `429` 限流冷却倒计时的无打扰 UI 提示与账本明细视图。
  - **30 min 实战**：
    1. 在前端展示实时 Token 余额与账本明细卡片，拦截 `402`/`429` 并显示清晰引导。
    2. 用真实浏览器完成从余额耗尽触发 `402` 到 Webhook 入账后恢复对话的端到端测试。
  - **验收 Commit**：`git commit -m "feat(web): add quota status, rate-limit feedback, and billing ledger UI"`

- [x] **Day 104（周末复盘）：并发余额竞态压测（Zero Overdraft）与 Webhook 重放测试**
  - **45 min 实战**：
    1. 编写 64 并发流式请求同时抢扣有限余额的数据库并发测试，断言最终余额恒大于等于 0 且总流水绝对守恒。
    2. 测试重复投递与篡改签名的支付 Webhook（断言精准去重与 `401` 拒绝）。
  - **验收 Commit**：`git commit -m "test(billing): add zero-overdraft concurrency and webhook idempotency tests"`

---

## 第十五周（Day 105 – Day 111）：AI 可观测性（Prometheus / OpenTelemetry）与 `pgvector` 语义缓存

**本周目标**：让每一次 LLM/RAG/Agent 请求都有全链路指标与 Span 追踪，并用高频语义缓存将重复查询耗时与成本降至毫秒级。

- [x] **Day 105：Prometheus 指标采集（QPS / TTFT / RAG 阶段延迟 / Token 消耗）与 `/metrics`**
  - **10 min 速览**：定义清晰的低基数 Prometheus Counter/Histogram 指标体系，避免用高基数租户/会话 ID 污染标签。
  - **30 min 实战**：
    1. 新增 `crates/server/src/telemetry.rs`，暴露 `GET /metrics`（支持可选监控 Bearer 鉴权与标准 Prometheus 文本格式）。
    2. 埋点 HTTP 请求状态、RAG 检索/RRF/Rerank 耗时直方图、LLM 首字延迟（TTFT）与消耗 Token 计数。
  - **验收 Commit**：`git commit -m "feat(telemetry): add Prometheus metrics instrumentation and /metrics endpoint"`

- [x] **Day 106：OpenTelemetry Span 全链路追踪导出（`tracing-opentelemetry`）**
  - **10 min 速览**：梳理 `tracing` Subscriber 与 `opentelemetry-otlp` exporter 的非阻塞异步批处理集成。
  - **30 min 实战**：
    1. 为 RAG、Agent Plan/Step、Embedding 与上游 LLM 调用注入结构化 Span 属性与 W3C `traceparent` 传播。
    2. 支持通过 `OTEL_EXPORTER_OTLP_ENDPOINT` 动态开关 OTLP 导出（未配置时零开销回退标准结构化日志）。
  - **验收 Commit**：`git commit -m "feat(telemetry): wire OpenTelemetry tracing spans and optional OTLP export"`

- [x] **Day 107：PostgreSQL `pgvector` 语义缓存表设计与向量命中引擎**
  - **10 min 速览**：分析语义缓存（Semantic Cache）的相似度阈值（如 cosine ≥ 0.96）、模型/知识库版本与租户严格隔离原则。
  - **30 min 实战**：
    1. 新增 `semantic_cache` 迁移（`tenant_id`、`embedding vector(1536)` + HNSW 索引、`model_identity`、`kb_epoch`、`expires_at`、`hit_count`）。
    2. 在 `crates/db` 实现 `SemanticCacheRepository` 与缓存读取/写入/过期清理逻辑。
  - **验收 Commit**：`git commit -m "feat(cache): add tenant-scoped pgvector semantic cache schema and repository"`

- [ ] **Day 108：网关接入语义缓存快路径（0 LLM 成本毫秒级命中与知识库变更自动失效）**
  - **10 min 速览**：处理流式与非流式问答的语义缓存回放（直接按 SSE 帧快速吐出缓存结果 + 引用），并在文档入库时推进 `kb_epoch` 防止脏读。
  - **30 min 实战**：
    1. 在 `/api/chat/rag/stream` 与 `/api/conversations/{id}/chat/stream` 集成可控的语义缓存快路径（返回 `X-Cache: HIT/MISS` 与节省 Token 计数）。
    2. 在 `/api/documents/ingest` 成功后自动递增租户 `kb_epoch` 使旧缓存自然失效。
  - **验收 Commit**：`git commit -m "feat(server): integrate semantic cache fast-path with automatic KB invalidation"`

- [ ] **Day 109：多维度用量统计与成本分析聚合 API (`/api/analytics`)**
  - **10 min 速览**：利用 SQL 时间桶（`date_trunc`）与索引聚合输出低延迟用量趋势。
  - **30 min 实战**：
    1. 实现 `GET /api/analytics/overview`（总请求数、Token 消耗、缓存命中率、P95 延迟与估算节省成本）。
    2. 实现按日/按模型/按工具拆分的明细查询端点，全部严格绑定 `TenantContext`。
  - **验收 Commit**：`git commit -m "feat(analytics): add tenant usage, cache hit-rate, and cost analytics endpoints"`

- [ ] **Day 110：Next.js `/analytics` 可观测性与缓存命中率分析看板**
  - **10 min 速览**：设计简洁高对比度的 SaaS 用量仪表盘（请求趋势、Token 余额消耗、语义缓存命中节省卡片）。
  - **30 min 实战**：
    1. 新建 `web/src/app/analytics/page.tsx` 与图表/指标卡片组件并接入 `/api/analytics/overview`。
    2. 真实浏览器端到端验证空数据、真实对话/缓存命中后的数据刷新与移动端自适应布局。
  - **验收 Commit**：`git commit -m "feat(web): build SaaS usage and semantic cache analytics dashboard"`

- [ ] **Day 111（周末复盘）：语义缓存命中延迟基准与零跨租户污染验证**
  - **45 min 实战**：
    1. 对比缓存命中 vs 上游 LLM 推理延迟及 Token 消耗基线（记录 P50/P99 加速比）。
    2. 验证跨租户完全相同提问、不同 `model` 及文档更新后均 100% 不串读旧缓存。
  - **验收 Commit**：`git commit -m "test(cache): verify semantic cache speedup, tenant isolation, and invalidation"`

---

## 第十六周（Day 112 – Day 120）：生产网关加固、全栈部署、`v0.4.0` 收官发布与后续可选异步 Agent

**本周目标**：补齐生产级安全头、配置校验与 Docker Compose 全栈编排，完成商业化全链路压测并发布 `v0.4.0`。

- [ ] **Day 112：生产网关安全加固（Fail-Closed 配置启动校验、安全响应头与优雅停机排空）**
  - **10 min 速览**：梳理生产环境启动红线（禁止空 `JWT_SECRET` / 宽松 CORS / 缺失 Webhook 密钥）与连接排空超时。
  - **30 min 实战**：
    1. 启动前运行 `AppConfig::validate_for_startup()`，在 `APP_ENV=production` 下严格 Fail-Closed。
    2. 补齐安全响应头中间件、Request ID 透传与连接排空超时保障。
  - **验收 Commit**：`git commit -m "chore(security): enforce production config startup guards and security headers"`

- [ ] **Day 113：Docker Compose 生产级全栈更新（新增 Redis 服务与环境变量模板升级）**
  - **10 min 速览**：检查容器网络健康检查依赖顺序、最小权限运行时参数与 Redis 持久化配置。
  - **30 min 实战**：
    1. 更新 `docker-compose.yml`、`.env.production.example` 与 `Dockerfile.server`（接入 `redis:7-alpine` 服务、JWT/Billing/OTel 环境变量）。
    2. 验证 `docker compose config` 校验及镜像构建脚本无报错。
  - **验收 Commit**：`git commit -m "chore(deploy): update Docker Compose full-stack with Redis and SaaS env vars"`

- [ ] **Day 114：SaaS 产品官网 Landing Page & Pricing 套餐展示页（`web/`）**
  - **10 min 速览**：打磨首屏价值主张、核心架构亮点与 Free / Pro / Enterprise 套餐对比页，保持与工作台一致的设计语言。
  - **30 min 实战**：
    1. 在 `web/` 补全 `/pricing` 与产品导航入口，清晰串联注册试用、工作台（`/`）、文档调试（`/documents`）与用量看板（`/analytics`）。
    2. 真实浏览器验收桌面/移动端排版、对比度与页面跳转闭环。
  - **验收 Commit**：`git commit -m "feat(web): add SaaS pricing page and unified product navigation"`

- [ ] **Day 115：编写 SaaS 多租户、计费与可观测性运维手册 (`docs/SAAS.md`)**
  - **10 min 速览**：沉淀环境变量清单、HMAC Webhook 验签调试指引、Prometheus 抓取配置与故障排查手册。
  - **30 min 实战**：
    1. 编写 `docs/SAAS.md` 并核对所有端口、接口路径与命令行示例均已在仓库实测。
    2. 更新 `docs/DEPLOYMENT.md` 串联新增 Redis 与生产密钥检查项。
  - **验收 Commit**：`git commit -m "docs: add SaaS multi-tenancy, billing, and observability operations guide"`

- [ ] **Day 116：端到端商业化闭环集成测试（注册 → API Key → 限流 → 预扣费 → Webhook 充值 → 缓存）**
  - **45 min 实战**：
    1. 在 `crates/server` 编写单测链路贯穿「注册领免费额度 → 生成 API Key → 对话扣费与缓存命中 → 触发限流/402 → Webhook 充值升级 → 余额恢复」完整商业化生命期。
    2. 结合真实 PostgreSQL 17（及可选 Redis）跑通全量测试。
  - **验收 Commit**：`git commit -m "test(e2e): add full SaaS tenant lifecycle integration test"`

- [ ] **Day 117：全链路高并发压测（网关鉴权 + 限流 + RAG/语义缓存）与性能基线记录**
  - **45 min 实战**：
    1. 编写 `--release` 并发压测测试，记录多租户 JWT/API Key 鉴权开销、滑动窗口限流 QPS 及语义缓存 P50/P99 耗时与常驻内存基线。
    2. 检查无明显锁争用与内存泄漏风险。
  - **验收 Commit**：`git commit -m "test(perf): record v0.4.0 SaaS gateway and semantic cache release benchmarks"`

- [ ] **Day 118：全仓静态检查、SQLx 离线缓存与前端构建全量体检**
  - **45 min 实战**：
    1. 运行 `cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo sqlx prepare --workspace --check`。
    2. 运行全量 `cargo test --workspace` 与 `web` `tsc` / `lint` / `next build`。
  - **验收 Commit**：`git commit -m "chore: verify full workspace quality gates for v0.4.0"`

- [ ] **Day 119：同步更新根目录 `README.md` (`v0.4.0` SaaS 架构图、商业化特性与最新压测基线)**
  - **45 min 实战**：
    1. 同步升级 `Cargo.toml`、`web/package.json` 版本至 `0.4.0`。
    2. 更新 `README.md`（中英文）补充 SaaS 鉴权/计费/可观测性/语义缓存架构与实测指标，并重跑 `ai-eval` 黄金基线验证。
  - **验收 Commit**：`git commit -m "docs: update README and manifests for v0.4.0 SaaS milestone"`

- [ ] **Day 120（第四月收官里程碑）：发布 Git Tag `v0.4.0`（可选后续：异步后台 Agent）**
  - **45 min 实战**：
    1. 复核全仓库构建、测试与文档链接零坏链，打上正式本地 Git Tag：`git tag -a v0.4.0`。
    2. （收官后评估按需扩展：**异步后台 Agent** — `AgentRunManager`、`202 Accepted`、断线重连 `GET /api/agent/runs/{id}/events` 与 `POST /api/agent/runs/{id}/cancel`）。
  - **验收 Commit**：`git commit -m "release: finalize v0.4.0 SaaS commercialization and production gateway"`
