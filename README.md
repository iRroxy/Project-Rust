# Project Rust — AI Native Full-Stack SaaS, Hybrid RAG Engine & Agent Platform

<div align="center">

![Version](https://img.shields.io/badge/Version-v0.4.0-brightgreen)
![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust)
![Axum](https://img.shields.io/badge/Axum-0.8-blue?logo=rust)
![Next.js](https://img.shields.io/badge/Next.js-16%20(App%20Router)-black?logo=next.js)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-v4-38bdf8?logo=tailwindcss)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17%20(pgvector%20%2B%20GIN)-336791?logo=postgresql)
![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis)
![License](https://img.shields.io/badge/License-MIT-green)

**基于 Rust (`Axum` + `Tokio` + `SQLx` + `Tree-sitter` + `Rayon`) 与 Next.js 16 (`App Router` + `shadcn/ui`) 打造的高并发、低内存 AI 原生全栈 SaaS 底座、工业级混合检索 RAG 引擎与确定性 Agent + MCP 平台。**

[中文文档](#中文文档) | [English Documentation](#english-documentation)

</div>

---

<a name="中文文档"></a>
## 中文文档

### 1. 系统、RAG 与 Agent 架构总览

```mermaid
flowchart TD
    subgraph Client ["前端工作台 (Next.js 16 / React 19 / shadcn/ui)"]
        ChatUI["流式对话 & 知识库 RAG 开关"]
        AgentUI["Agent 模式: Plan 进度条 / Tool Trace / HITL 审批面板"]
        Citations["可点击 [^1][^2] 引用角标 & 溯源抽屉"]
        DocStudio["文档 / 代码 AST 解析 & 分块调参台"]
        GenUI["Generative UI 强类型结构化卡片"]
        AccountUI["/login · /settings/api-keys · /pricing · /analytics"]
    end

    subgraph SaaS ["v0.4.0 SaaS 多租户网关"]
        Gateway["Axum 0.8 / CORS / 请求超时"]
        Auth["租户鉴权 · JWT HS256 / Scoped API Key BLAKE3 · Argon2 密码"]
        RateLimit["租户限流 · Redis 7 Lua 滑动窗口 · FailClosed 或内存降级"]
        Reservation["推理 Token 预扣 · 按实际用量结算 / 退款"]
        Billing["套餐与充值意图 · HMAC-SHA256 Webhook 验签 / 幂等入账"]
        Cache["租户语义缓存 · pgvector / kb_epoch"]
        Telemetry["Prometheus GET /metrics · OTel W3C traceparent · 租户用量"]
    end

    subgraph Ingest ["纯 Rust 高并发解析与分块引擎 (ai-parser)"]
        Scanner["ignore + Rayon 并行仓库扫描"]
        Parser["pulldown-cmark (SIMD) & Tree-sitter AST"]
        Chunker["BPE TokenCounter (tiktoken-rs) 语义/AST 分块"]
        Blake3["Blake3 内容指纹 & 增量 Diff"]
    end

    subgraph Core ["RAG 核心 (ai-server + ai-core)"]
        Rewriter["QueryRewriter (查询改写与检索意图路由)"]
        EmbedPipe["BatchEmbeddingPipeline (Semaphore + 退避重试)"]
        Hybrid["HybridSearchService (tokio::join! 双路并发召回)"]
        Rerank["RRF (k=60) + Reranker (HttpReranker / LocalLexicalReranker)"]
        Context["ContextAssembler (BPE 严格防爆窗 + [Doc N] 注入)"]
        Router["ModelRouter (Fast / Reasoning) + tokio::select! 即时取消"]
    end

    subgraph AgentMCP ["Agent 引擎、MCP 协议与评测 (ai-agent + ai-mcp + ai-eval)"]
        FSM["确定性 AgentState FSM + PlanAndExecuteEngine + ParallelStepRunner"]
        Tools["TypedTool Registry (schemars + jsonschema) & 自纠错循环"]
        Memory["长期记忆提取与按相似度召回 (Blake3 去重)"]
        MCPServer["纯 Rust MCP Server (ai-mcp-stdio / 鉴权 POST+GET /mcp)"]
        EvalCLI["rag-eval 离线黄金集多策略评测 CLI"]
    end

    subgraph Storage ["持久化与检索底座 (ai-db / PostgreSQL 17)"]
        PgVec[("pgvector HNSW<br/>vector(1536) 余弦检索")]
        PgFTS[("tsvector + GIN<br/>BM25 / ts_rank_cd 全文检索")]
        PgRel[("conversations / messages<br/>Blake3 原子同步 & GC")]
        PgAgent[("agent_runs / agent_steps / agent_approvals<br/>HITL 检查点 & user_memories")]
        PgSaaS[("tenants / token_ledger / billing_intents<br/>payment_events / semantic_cache / usage_events")]
    end

    subgraph Upstream ["大模型与向量服务商"]
        LLM["OpenAI / DeepSeek 兼容 Chat + Tool Calling SSE"]
        Emb["OpenAI / Ollama Embedding API"]
    end

    DocStudio -->|POST /api/documents/ingest| Gateway
    AccountUI --> Gateway
    Gateway -->|受保护路由| Auth --> RateLimit
    Gateway -->|POST /api/webhooks/billing| Billing
    RateLimit -->|计费查询与意图| Billing --> PgSaaS
    Gateway -.-> Telemetry
    Telemetry -->|后台记录用量| PgSaaS
    Telemetry -.->|租户用量| AccountUI
    RateLimit --> Scanner --> Parser --> Chunker --> Blake3
    Blake3 -->|跳过未变更 Chunk / 清理过期向量| PgRel
    Blake3 -->|仅新增/变更 Chunk| EmbedPipe --> Emb
    EmbedPipe -->|UNNEST 原子批量 Upsert| PgVec

    ChatUI -->|POST /api/conversations/:id/chat/stream| Gateway
    RateLimit -->|模型推理请求| Reservation --> PgSaaS
    Reservation -->|适用的 RAG 请求| Cache
    Cache <-->|租户范围查找 / 写入| PgSaaS
    Cache -->|未命中或绕过| Rewriter --> Hybrid
    Cache -.->|命中时返回缓存回答与引用| ChatUI
    Cache -.->|命中时全额退款| Reservation
    Reservation -->|普通对话| Router
    Hybrid -->|Dense 向量路| PgVec
    Hybrid -->|BM25 全文路| PgFTS
    PgVec --> Rerank
    PgFTS --> Rerank
    Rerank --> Context --> Router --> LLM
    Router -.->|1. citations 首包| Citations
    Router -.->|2. delta 毫秒流式| ChatUI
    Router -.->|3. done + referenced_citations| Citations
    Reservation -->|POST /api/analyze| GenUI

    AgentUI -->|"/api/agent/runs/stream + approve/reject"| Gateway
    Reservation -->|Agent 推理| FSM --> Tools
    FSM <-->|事务型检查点与长期记忆| PgAgent
    Tools <-->|StdioMcpClient / 知识库检索| MCPServer
    MCPServer <--> Hybrid
    Gateway -.->|"plan / step_started / approval_required"| AgentUI
    EvalCLI -->|离线基准测试| Hybrid
```

#### Agent Human-in-the-Loop (HITL) 确定性状态机

```mermaid
stateDiagram-v2
    [*] --> Idle: "AgentState::idle(goal)"
    Idle --> Planning: "StartPlanning"
    Planning --> Completed: "PlanCompletedImmediately"
    Planning --> Executing: "PlanReady(first_step_id)"
    Executing --> AwaitingApproval: "RequestApproval(pending)"
    AwaitingApproval --> Executing: "Approve(matching approval_id)"
    AwaitingApproval --> Failed: "Reject(matching approval_id)"
    Executing --> Executing: "StepSucceeded(next_step_id)"
    Executing --> Completed: "StepSucceeded(None, answer)"
    Executing --> Reflecting: "StepFailed(reflections < max)"
    Executing --> Failed: "StepFailed(reflections >= max)"
    Reflecting --> Executing: "ReflectionRevised(next_step_id)"
    Reflecting --> Failed: "ReflectionAborted"
    Planning --> Cancelled: "Cancel"
    Executing --> Cancelled: "Cancel"
    AwaitingApproval --> Cancelled: "Cancel"
    Reflecting --> Cancelled: "Cancel"
    Completed --> [*]
    Failed --> [*]
    Cancelled --> [*]
```

---

### 2. 核心里程碑能力（`v0.1.0` → `v0.2.0` → `v0.3.0` → `v0.4.0`）

#### Month 1 (`v0.1.0`) — 高并发流式对话与全栈底座
- **极速双向取消 SSE 流控**：基于 `tokio::select!` 监听客户端断连，用户点击「停止生成」或关闭标签页时毫秒级释放上游 LLM 长连接，并将已生成片段附带 `[Interrupted]` 安全落库。
- **多模型分层路由 (`ModelRouter`)**：原生支持 `fast` 与 `reasoning` 档位分发，支持同主机连接池复用与跨主机 API Key 隔离。
- **强类型 Generative UI**：通过 `schemars` 自动派生 JSON Schema，服务端严格校验后反序列化为 `TechReport` 结构体，前端渲染结构化评分与优缺点卡片。

#### Month 2 (`v0.2.0`) — 纯 Rust 高性能混合检索 RAG 引擎
1. **AST 与 Markdown 语义解析 (`crates/parser`)**：
   - 使用 `pulldown-cmark`（SIMD 加速）保留多级标题面包屑与完整围栏代码块；使用 `tree-sitter` 精准提取 Rust、TypeScript、TSX、Python 的函数/类/结构体/Trait 符号及其精确行号范围。
   - 内建 `tiktoken-rs`（`cl100k_base` / `o200k_base` 单例缓存）精确计算 BPE Token，配合 `Rayon` 并行切块并支持流式窗口重叠。
2. **严格限流的高并发 Embedding 管道 (`crates/core`)**：
   - 抽象对象安全 `EmbeddingProvider` Trait（兼容 OpenAI `text-embedding-3-small`、本地 Ollama `nomic-embed-text` 及零依赖确定性 Mock）。
   - `BatchEmbeddingPipeline` 通过 `Arc<tokio::sync::Semaphore>` 限制并发上限，结合释放信号量后的指数退避 + 抖动重试与 `Retry-After` 响应头解析，防止触发上游 429 限流。
3. **PostgreSQL 17 混合存储底座 (`crates/db`)**：
   - `pgvector` HNSW 索引（`vector(1536)` + 余弦距离 `<=>`）与 `GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED` + GIN 倒排索引同库共存，零额外部署运维负担。
   - `ChunkRepository::batch_insert_chunks` 采用 `UNNEST(...)` + `ON CONFLICT (document_id, content_hash) DO UPDATE` 批量原子写入，并在 Rust 层预去重避免 PostgreSQL `SQLSTATE 21000`。
   - **Blake3 增量同步与自动垃圾回收 (GC)**：同步按内容哈希和 Embedding 配置复用向量，并在事务中刷新元数据、删除旧区块和确认目标区块齐全；向量检索也按当前 Embedding 配置过滤，避免跨模型混检。更换 Embedding 模型后重新导入文档即可更新向量，旧版本未记录模型的向量也会在首次重新导入时更新。
4. **双路并发召回 + 纯 Rust RRF 融合重排 + 防爆窗上下文组装**：
   - `HybridSearchService` 使用 `tokio::join!` 零等待并发执行向量与关键词双路召回，支持单路容错降级与分路耗时遥测。
   - 纯 Rust `rrf_merge` 按公式 $RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$（默认 $k = 60$）对双路排名做无尺度依赖融合重排，并通过 200 轮随机属性测试验证单调性、通道对称性与去重不变量。
   - RAG 按配置的 BPE 预算保留最近的对话历史，预留回复空间，并按 RRF 优先级加入可容纳的文档片段。当前问题本身超出预算时返回 HTTP 400。
5. **带溯源引用的 SSE 流式协议与前端交互抽屉**：
   - 后端在 SSE 首包推送 `event: citations`（携带 `Vec<CitationMeta>`、上下文 Token 预算与检索耗时），随后流式推送带 `[^1]`、`[^2]` 标记的 `event: delta`，尾包 `event: done` 汇总实际被引用的角标索引。会话式 RAG 随助手消息保存引用快照，重新打开会话后仍可查看来源。
   - Next.js 工作台新增「知识库 RAG」模式，将正文内有效 `[^N]` 渲染为可点击数字角标（自动跳过代码块），点击后滑出无障碍侧边抽屉（桌面端右侧抽屉 / 移动端底部 Sheet），展示文件路径、代码行号、RRF/余弦/BM25 得分与带行号的原始片段。

#### Month 3 (`v0.3.0`) — RAG 评测、Tool Calling、纯 Rust MCP Server 与 HITL 确定性 Agent
1. **RAG 查询路由、重排与黄金评测 CLI (`crates/core` + `crates/eval`)**：
   - `QueryRewriter` 通过结构化输出识别检索意图（`Factoid` / `CodeLookup` / `Conceptual` / `Chitchat`）并改写稀疏查询；`Reranker` Trait 统一支持外部HTTP重排（`HttpReranker`）与零外部依赖的本地词法重排（`LocalLexicalReranker`）。
   - `rag-eval` CLI 与 25 条仓库黄金数据集（`crates/eval/datasets/repo_golden_v1.jsonl`）同库落地，支持 `validate` / `schema` / `run` 三类命令输出 `Recall@K`、`Precision@K`、`MRR`、`nDCG@K`、关键词覆盖率及延迟分位。
2. **强类型 Tool Calling 与自纠错执行循环 (`crates/agent`)**：
   - `TypedTool<Args>` 自动派生 `schemars` JSON Schema 并运行 `jsonschema` 入参校验，内置只读知识库工具 `search_knowledge_base`、`list_document_chunks` 与 `parse_code_symbols`。
   - `ToolLoopExecutor` 实现安全的多步 ReAct 循环：校验失败将结构化错误回传模型触发自纠错，并强制实施 `MAX_STEPS`、连续失败上限与单次工具超时守卫。
3. **纯 Rust Model Context Protocol 服务端与客户端 (`crates/mcp` + `ai-server /mcp`)**：
   - 零重型 SDK 实现标准 JSON-RPC 2.0 MCP 协议，同时支持 `ai-mcp-stdio`（`stdout` 严格纯净 JSON-RPC 行帧）与 `ai-server` 远程 `/mcp`（`POST` + `GET` SSE 协商，常量时间对比 `MCP_AUTH_TOKEN` 且生产环境默认 Fail-Closed）。
   - 提供 `StdioMcpClient` 与 `McpToolAdapter` 将 MCP 工具桥接挂载至 `ToolRegistry`，详细配置见 [docs/MCP.md](docs/MCP.md)。
4. **确定性 Agent 状态机、DAG 并行执行、HITL 检查点与长期记忆 (`crates/agent` + `crates/db` + `crates/server` + `web`)**：
   - 纯函数确定性状态机 `step(AgentState, AgentEvent) -> Result<AgentTransition, InvalidTransitionError>`，通过 512 组种子随机事件序列属性测试严格守卫终态锁死与审批门禁不变式。
   - `PlanAndExecuteEngine` 支持 Kahn 拓扑校验的结构化 `ExecutionPlan` DAG、`ReflectionDecision` 失败反思重试与基于 `tokio::task::JoinSet` + `Semaphore` 的独立只读步骤并发调度（`ParallelStepRunner`）。
   - `ToolRiskLevel::RequiresApproval` 命中敏感工具时原子写入 `agent_runs` / `agent_steps` / `agent_approvals` 检查点，前端展示计划进度条与审批确认卡片，通过 `/approve` 或 `/reject` 精确恢复或终止运行，并在 `approval` 并发冲突下通过 `WHERE status = 'pending'` 保证单次执行不重入。
   - 基于 `user_memories`（`vector(1536)` + HNSW 索引 + `Blake3` 文本哈希去重）实现显式授权的长期记忆结构化提取与同密钥跨会话向量召回。

#### Month 4 (`v0.4.0`) — SaaS 多租户网关、商业化计费、语义缓存与生产可观测性

- **租户鉴权与隔离**。邮箱密码使用 Argon2 校验，登录签发 HS256 JWT。Scoped API Key 明文仅在签发时返回，服务端保存 BLAKE3 摘要与前缀，支持即时吊销。会话、知识库、账本和用量按 `tenant_id` 查询。
- **Redis 7 原子滑窗**。Lua 脚本使用 Redis 服务端时间执行租户 RPM 配额，超限返回 `429`。Redis 不可用时，`RATE_LIMIT_FAILURE_POLICY=fail_closed` 返回 `503`，`fallback_local` 使用进程内限流。
- **Token 预扣与计费账本**。推理前预扣额度，余额不足返回 `402`。成功后按实际用量结算，缓存命中全额退款，流式中断按是否已产生输出结算或退款。Owner 或 Admin 可创建充值意图，生产入账和升级由 HMAC-SHA256 签名 Webhook 幂等确认。
- **租户级语义缓存**。`pgvector` 查找按租户、缓存作用域、模型和 `kb_epoch` 隔离。文档分块变更与 `kb_epoch` 更新在同一个事务中提交，使旧缓存失效。
- **可观测性与工作台**。`GET /metrics` 暴露 HTTP、RAG、TTFT、Token 和缓存指标，可用 `METRICS_AUTH_TOKEN` 保护。OpenTelemetry 支持 W3C `traceparent` / `tracestate`，并可配置 OTLP 导出。工作台提供 `/login`、`/settings/api-keys`、`/pricing` 和 `/analytics`，用量事件在后台写入 PostgreSQL。

配置与运行行为见 [docs/SAAS.md](docs/SAAS.md)，生产部署见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)，并发压测见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

---

### 3. Benchmark 与评测实测表现（`--release`）

#### 3.1 Month 2 RAG 核心管道压测（`crates/core/tests/rag_pipeline_benchmark.rs`）

| 压测维度 | 测试规模 / 配置 | 实测指标 |
| :--- | :--- | :--- |
| **100 文件全量解析 + BPE 切块** | 50 Rust + 35 Markdown + 10 TS + 5 Python（4,740 行 / 142.6 KB → 515 Chunks / 64,625 Tokens） | **73.55 ms**（**7,002 chunks/s**，Rayon 并行） |
| **高并发批量 Embedding 管道** | 515 Chunks，1536 维，Batch=32，Semaphore 并发=8（本地 Mock Embedding） | **1.32 ms**（17 batches，389,768 chunks/s） |
| **纯 Rust RRF 融合重排** | 1,000 次迭代，50 向量 + 50 关键词候选融合 Top-10（$k=60$） | **p50 = 150.7 µs** \| p95 = 175.7 µs \| p99 = 234.8 µs |
| **32 路并发双路检索 + RRF** | 32 并发查询，内存向量检索 + 内存 BM25，通过 `tokio::join!` 并发调度 | 向量 p50 = **0.82 ms** \| 关键词 p50 = **0.16 ms** \| 混合+RRF p50 = **1.23 ms** |
| **Token 预算感知上下文组装** | 8192 Window，精确 BPE 计数 + `[Doc N]` 格式化 + `CitationMeta` 提取 | **p50 = 1.66 ms** \| p99 = 2.22 ms |
| **32 路并发端到端 RAG SSE TTFT** | 内存双路召回 → RRF → 上下文组装 → 本地模拟模型 HTTP SSE 首字 | **p50 = 17.45 ms** \| p99 = 29.03 ms \| **1,080.4 QPS** |
| **全链路堆内存曲线** | 100 文件索引 + 515 × 1536 维向量 + 32 路并发查询 | 索引后 **22.78 MB** \| 全程峰值 **26.63 MB** |
| **网关常驻内存（Month 1）** | 生产空载 / 10 路并发 SSE 长连接 | 空载 **~15 MB** \| 10 路并发峰值 **~16.9 MB** |

#### 3.2 RAG 黄金评测、MCP 与 HITL 并发压测实测

1. **`rag-eval` 离线检索基线**（25 条仓库黄金用例，`crates/` + `README.md` 共 95 文件 / 2,337 Chunks，Top-5，$k=60$）：

| 检索策略 | 用例数 | Recall@5 | Precision@5 | MRR | nDCG@5 | Keyword Cov | p50 (ms) | p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 25 | 0.660 | 0.160 | 0.468 | 0.478 | 0.713 | 2.15 | 2.47 |
| `keyword` | 25 | 0.820 | 0.200 | 0.767 | 0.764 | 0.847 | 0.11 | 0.23 |
| `hybrid` | 25 | 0.800 | 0.192 | 0.669 | 0.673 | 0.847 | 2.25 | 2.56 |
| `hybrid-rerank` | 25 | 0.860 | 0.208 | 0.691 | 0.721 | 0.867 | 2.41 | 3.06 |

2. **纯 Rust MCP 与 128 路并发 HITL 状态机压测（PostgreSQL 17）**：

| 压测维度 | 测试规模 / 配置 | 实测指标 |
| :--- | :--- | :--- |
| **MCP 进程内高并发吞吐** | 8 并发 Worker 共 400 次 `tools/call`（`crates/mcp/tests/mcp_benchmark.rs`） | **86,892.3 req/s** \| p50 = **0.009 ms** \| p99 = **0.023 ms** |
| **MCP Stdio 进程往返与内存** | `ai-mcp-stdio` 子进程 150 次 roundtrip 基准 | **6,373.0 req/s** \| p50 = **0.151 ms** \| p99 = **0.261 ms** \| Idle **8.30 MB** / Active **8.72 MB** |
| **128 路并发 HITL 挂起与竞争决策** | 128 并发运行（64 approve + 64 reject + 128 并发冲突请求，`pgvector:pg17` 实库事务） | 总耗时 **1,937.32 ms** \| Pause p50 = **284.80 ms** / p99 = **377.69 ms** \| Decision Pair p50 = **737.67 ms** / p99 = **838.98 ms** \| 峰值工作集 **50.93 MiB**（零重复执行） |

自行复现命令：
```powershell
$env:SQLX_OFFLINE="true"
cargo test -p ai-core --test rag_pipeline_benchmark --release -- --nocapture
cargo run --release -p ai-eval --bin rag-eval -- run --dataset crates/eval/datasets/repo_golden_v1.jsonl --corpus crates --corpus README.md --top-k 5 --format markdown
cargo test -p ai-mcp --test mcp_benchmark --release -- --nocapture
# 需连接 PostgreSQL 17（DATABASE_URL 已配置）
cargo test -p ai-server --release agent::tests::hitl::hitl_load_baseline -- --ignored --nocapture
```

#### 3.3 v0.4.0 SaaS 网关高并发与语义缓存基线（--release，PostgreSQL 17 + Redis 7）

基线在 Windows 回环网络上运行，使用 Docker PostgreSQL 17（`pgvector`）和 Redis 7（Lua 滑窗，`FailClosed`）。RAG 同时覆盖 8 个租户，使用 Mock Embedding 和 `80 ms` 模拟 LLM 上游。环境、负载与采样口径见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

| 场景 | 并发 | 请求数 | QPS | P50 (ms) | P99 (ms) | HTTP 429 | 错误数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JWT `/api/auth/me` | 32 | 1024 | 1124.45 | 26.645 | 36.580 | 0 | 0 |
| API Key `/api/auth/me`（BLAKE3 摘要 + PostgreSQL 写入 `last_used_at`） | 32 | 1024 | 574.94 | 53.256 | 78.800 | 0 | 0 |
| Redis Lua Allowed echo burst | 32 | 1024 | 2413.61 | 13.356 | 16.226 | 0 | 0 |
| Redis Lua Tight echo burst | 64 | 64 | 749.88 | 44.376 | 67.614 | 40 | 0 |
| Hybrid RAG 冷缓存未命中 | 32 | 128 | 83.13 | 358.596 | 436.543 | 0 | 0 |
| Semantic Cache 热缓存命中 | 32 | 128 | 133.83 | 224.725 | 272.058 | 0 | 0 |

缓存与账本校验为 `miss_p50_over_hit_p50=1.60`、`warm_hits=128/128`、`cross_tenant_bleed=0`、`reconciled=8/8`。压测进程工作集（WorkingSet）为 `idle 59.48 MiB`、`peak 92.00 MiB`、`post_load 46.50 MiB`。

启动 PostgreSQL 17 和 Redis 7，并按压测文档配置 `DATABASE_URL` 与 `REDIS_URL` 后，在仓库根目录运行。

```powershell
$env:SQLX_OFFLINE = "true"
cargo test --release -p ai-server saas_gateway_release_benchmark -- --ignored --nocapture
```

---

### 4. Workspace 目录结构

```text
Project-Rust/
├── crates/
│   ├── agent/    # TypedTool / ToolRegistry / ToolLoopExecutor / AgentState FSM / DAG Planner / JoinSet 并行步进 / 长期记忆提取
│   ├── core/     # ModelRouter / QueryRewriter / EmbeddingProvider / BatchEmbeddingPipeline / HybridSearchService / RRF / Reranker / ContextAssembler
│   ├── db/       # SQLx 连接池 / pgvector HNSW / tsvector GIN / ChunkRepository (Blake3 GC) / AgentRunRepository / UserMemoryRepository
│   ├── eval/     # rag-eval 离线黄金集评测 CLI、IR 指标计算（Recall@K / MRR / nDCG@K）与基准测试
│   ├── mcp/      # 纯 Rust JSON-RPC 2.0 MCP Server (ai-mcp-stdio) 与 StdioMcpClient 适配器
│   ├── parser/   # Markdown (pulldown-cmark SIMD) + Tree-sitter AST + BPE TokenCounter + Blake3 Diff + Rayon 分块
│   └── server/   # Axum HTTP/SSE SaaS 网关（租户鉴权、限流、计费、语义缓存、用量与指标、RAG、Agent、MCP）
├── migrations/   # PostgreSQL 17 迁移（会话/消息、检索索引、Agent、租户、计费账本与支付事件、语义缓存、用量事件）
├── web/          # Next.js 工作台（RAG、Agent、AST、/login、/settings/api-keys、/pricing、/analytics）
├── desktop-nsh/  # Native Shell 桌面工作台（Win32/Direct2D，SaaS 账号、对话、文档入库、账本及离线演示）
└── docs/         # SAAS.md、BENCHMARKS.md、DEPLOYMENT.md、MCP.md
```

---

### 5. 快速开始 (Quick Start)

#### 方式 A：本地开发（PostgreSQL 17 + pgvector Docker + 本地前后端）

```powershell
# 1. 克隆仓库
git clone https://github.com/iRroxy/Project-Rust.git
cd Project-Rust

# 2. 启动带 pgvector 扩展的 PostgreSQL 17 并运行迁移
powershell -ExecutionPolicy Bypass -File .\scripts\start-db.ps1
sqlx migrate run

# 3. 启动 Rust 后端（开发模式未配置 API Key 时自动启用本地 Mock）
cargo run -p ai-server

# 4. 在新终端启动 Next.js 前端
cd web
npm install
npm run dev -- --port 3001
```
- 前端工作台：`http://localhost:3001`（AST 解析与分块调参页：`/documents`）
- 后端 API：`http://127.0.0.1:3000`

#### 方式 B：Docker Compose 全栈一键部署

```powershell
Copy-Item .env.production.example .env
# 按部署指南填写 .env 中的生产密钥、模型服务配置与 HTTPS CORS 白名单
docker compose up -d --build
```
访问 `http://localhost:8080` 即可体验完整流式对话、知识库 RAG 溯源与 Agent Plan/HITL 工作流！

#### 方式 C：Native Shell 桌面端（desktop-nsh）

在 Windows 上安装 `nsh 0.7.2`，从仓库根目录运行：

```powershell
cd desktop-nsh
nsh check
nsh test
nsh build
nsh dev
```

按方式 A 启动本机 `ai-server` 后，在「账号与连接」中使用邮箱登录、注册工作区或输入已有的工作区 API Key。桌面端连接 `http://127.0.0.1:3000`，同步工作区、会话和账本，支持 RAG 引用、Agent 运行、文本入库和待结算的充值或升级意向。

无需登录即可体验本地演示，后端不可达时也可使用。已认证的操作会显示服务端或网络错误，退出登录即可返回演示。详见 [desktop-nsh/README.md](desktop-nsh/README.md)。

---

### 6. 核心 API 接口一览

| 方法 | 路径 | 功能说明 |
| :--- | :--- | :--- |
| **GET** | `/api/health` | 服务健康检查与限流器状态 |
| **GET** | `/api/models` | 查询可用模型与路由档位（`fast` / `reasoning`） |
| **POST** | `/api/conversations` | 创建新会话 |
| **GET** | `/api/conversations` | 会话列表查询 |
| **DELETE** | `/api/conversations/{id}` | 级联删除会话及历史消息 |
| **GET** | `/api/conversations/{id}/messages` | 获取指定会话的历史消息（时间正序） |
| **POST** | `/api/conversations/{id}/chat` | 多轮同步对话（支持 `use_rag: true`） |
| **POST** | `/api/conversations/{id}/chat/stream` | **核心 SSE 流式对话（支持 `use_rag: true` 首包推送 `citations` + 即时取消 + 落库）** |
| **POST** | `/api/chat/rag/stream` | 无状态 RAG SSE 流式问答（`citations` → `delta` → `done`） |
| **POST** | `/api/agent/chat/stream` | 流式工具调用，支持按请求启用长期记忆 |
| **POST** | `/api/agent/runs` | 同步启动 Plan-and-Execute（遇到需审批工具时返回挂起检查点） |
| **POST** | `/api/agent/runs/stream` | 流式发送执行计划、步骤状态和人工审批请求 |
| **GET** | `/api/agent/runs/{id}` | 查询运行状态、已执行步骤和待审批请求 |
| **POST** | `/api/agent/runs/{id}/approve`、`/api/agent/runs/{id}/reject` | 对指定 `approval_id` 批准恢复或拒绝本次运行 |
| **POST / GET** | `/mcp` | 远程 Streamable HTTP / SSE MCP 协议端点（支持 `MCP_AUTH_TOKEN` Bearer 鉴权） |
| **POST** | `/api/analyze` | 强类型 JSON Schema 结构化深度分析 |
| **POST** | `/api/documents/parse` | 单文档 Markdown / Rust / TS / TSX / Python AST 解析与 Blake3 指纹 |
| **POST** | `/api/documents/parse-batch` | Rayon 并行批量文档解析 |
| **POST** | `/api/documents/chunk` | 语义/AST 分块与实时参数调优预览 |
| **POST** | `/api/documents/ingest` | **全链路增量入库（解析 → 分块 → Blake3 Diff → 限流批量嵌入 → 原子 Upsert & 过期 GC）** |
| **POST** | `/api/search/vector` | `pgvector` HNSW 语义余弦检索 |
| **POST** | `/api/search/hybrid` | 双路并发召回（`pgvector` + `tsvector` GIN）与纯 Rust RRF 融合重排 |
| **POST** | `/api/auth/register` | 创建工作区并签发 JWT |
| **POST** | `/api/auth/login` | 邮箱密码登录并签发 JWT |
| **GET** | `/api/auth/me` | 获取当前租户、身份与凭证类型 |
| **GET / POST** | `/api/auth/members` | 列出或新增工作区成员 |
| **GET / POST** | `/api/auth/api-keys` | 列出或签发租户的 Scoped API Key |
| **DELETE** | `/api/auth/api-keys/{id}` | 吊销指定 API Key |
| **GET** | `/api/billing/summary` | 获取 Token 余额、账本汇总、对账状态与套餐目录 |
| **GET** | `/api/billing/ledger` | 分页查询 Token 账本流水 |
| **GET / POST** | `/api/billing/intents` | 查询或创建充值及升级意图 |
| **POST** | `/api/webhooks/billing` | 校验支付通知的 HMAC 签名，并幂等地完成入账与套餐升级 |
| **GET** | `/api/analytics/overview` | 租户用量概览、预估成本、延迟与缓存命中率 |
| **GET** | `/api/analytics/daily`、`/api/analytics/models`、`/api/analytics/tools` | UTC 每日用量、模型分布与工具调用明细 |
| **GET** | `/metrics` | Prometheus 文本指标，可用 `METRICS_AUTH_TOKEN` 启用 Bearer 鉴权 |

`/api/agent/chat/stream` 可接收可选的 `memory` 对象。客户端生成并私下保存随机 UUID v4，在 `memory.key` 中复用它，即可跨对话召回该密钥下的相关记忆。只有同时传入 `memory.remember: true` 时，服务端才会在成功回答后尝试从本次用户消息提取偏好、项目约束或历史决策。相同文本按 Blake3 指纹去重。省略 `memory` 即关闭读写。

支付通知使用 `X-Billing-Signature: t=<Unix 秒>,v1=<十六进制 HMAC>`。发送端使用 `BILLING_WEBHOOK_SECRET` 对时间戳、一个英文句点和原始请求体的拼接结果计算 HMAC-SHA256。生产环境要求密钥至少 32 字节，缺少有效密钥时返回 `503`。`BILLING_WEBHOOK_TOLERANCE_SECS` 默认允许时间戳与服务器时钟相差 300 秒。

JSON 请求需要 `event_id`、`tenant_id` 和 `event_type`，事件类型支持 `checkout.completed` 与 `payment.succeeded`。提供 `intent_id` 时以该订单记录的套餐为准，否则须提供 `package_id`。`provider` 省略时默认为 `billing_webhook`。重试时保留事件 ID 和原始请求体字节，需要时用新时间戳重新签名。首次入账返回 `processed`，相同事件重投返回 `duplicate`，同一事件 ID 对应不同原始请求体或另一事件试图完成已关闭订单时返回 `409`。

长期记忆使用服务端配置的结构化输出模型和 `1536` 维 embedding。传入 `remember: true` 会把当前消息提交给配置的 LLM 进行提取。切换 embedding 模型后，召回只使用与当前模型匹配的记录。

工作台的 **Agent 模式** 会实时显示计划、并行的只读步骤和已处理的步骤数。遇到需要审批的工具时，先查看工具名和完整参数，再选择批准执行或拒绝并结束。同一个浏览器标签页刷新后可从数据库恢复最近一次运行和待审批项。

---

<a name="english-documentation"></a>
## English Documentation

The Windows Native Shell workbench connects to local `ai-server` using email login, workspace registration, or a scoped API key. It syncs conversations and billing, runs RAG and Agent turns, ingests text documents, and creates billing intents that await webhook settlement. The signed-out demo also runs offline. [Native Shell workbench setup](desktop-nsh/README.md)

**Project Rust (`v0.4.0`)** is a production-grade, ultra-low-memory **AI Native Full-Stack SaaS, High-Performance Hybrid RAG Engine & Deterministic Agent/MCP Platform** built with **Rust (`Axum 0.8` + `Tokio` + `SQLx` + `Tree-sitter` + `Rayon`)**, **PostgreSQL 17 (`pgvector` HNSW + `tsvector` GIN)**, and **Next.js 16 (`App Router` + `Tailwind CSS v4` + `shadcn/ui`)**.

### Key SaaS Capabilities

- **Tenant authentication and access control.** HS256 JWTs and scoped API keys identify the tenant. Passwords use Argon2, and API keys are stored as BLAKE3 digests with a display prefix. The workbench exposes `/login` and `/settings/api-keys`.
- **Tenant rate limits and billing.** Redis 7 applies a Lua sliding window with configurable fail-closed or in-memory fallback behavior. Inference reserves tokens against the tenant balance and settles through the ledger. The `/pricing` page selects a package for a billing intent. In production, an idempotent HMAC-SHA256 webhook confirms credits and plan upgrades.
- **Semantic cache and observability.** PostgreSQL `pgvector` cache lookups are scoped by tenant, cache scope, model and knowledge-base epoch. Hits refund the reservation. `GET /metrics` exposes Prometheus metrics, OpenTelemetry carries W3C trace context, and `/analytics` shows tenant usage.

### RAG, Agent and MCP

- **Zero-Copy Document & Multi-Language AST Ingestion (`ai-parser`)**:
  - SIMD-accelerated Markdown parsing (`pulldown-cmark`) preserving nested heading breadcrumbs and intact fenced code blocks.
  - Syntax-aware AST chunking via `tree-sitter` for Rust, TypeScript, TSX, and Python with exact source line ranges (`line_start`–`line_end`).
  - Exact BPE token budgeting via `tiktoken-rs` (`cl100k_base` / `o200k_base` cached singletons) and parallel batch processing with `Rayon`.
- **Rate-Limited Batch Embeddings & Blake3 Incremental Sync (`ai-core` + `ai-db`)**:
  - Object-safe `EmbeddingProvider` abstraction supporting OpenAI, local Ollama, and deterministic offline mocks.
  - `BatchEmbeddingPipeline` enforces strict upstream concurrency with `tokio::sync::Semaphore`, permit-free exponential backoff + jitter, and `Retry-After` handling.
  - Atomic PostgreSQL `UNNEST` bulk upserts (`ON CONFLICT (document_id, content_hash) DO UPDATE`) paired with **Blake3 incremental diffing & stale-chunk GC** (`ChunkRepository::sync_document_chunks` / `clean_stale_chunks`)—skipping unchanged chunks and purging obsolete vectors in a single transaction.
- **Query Routing, Concurrent Dual-Channel Hybrid Search, Reranking & RAG Evaluation (`ai-core` + `ai-eval`)**:
  - `QueryRewriter` classifies retrieval intent (`Factoid`, `CodeLookup`, `Conceptual`, `Chitchat`) and rewrites sparse queries before recall.
  - `HybridSearchService` executes dense `pgvector` HNSW search (scoped to the active embedding identity) and PostgreSQL `tsvector`/GIN BM25-style keyword search concurrently via `tokio::join!` with single-channel graceful degradation.
  - Pure-Rust Reciprocal Rank Fusion (`rrf_merge`, default `k = 60`) plus pluggable `Reranker` (`HttpReranker` and `LocalLexicalReranker`) and budget-aware `ContextAssembler` generating traceable `[Doc N: Title (Lstart-Lend)]` labels.
  - Offline `rag-eval` CLI (`crates/eval`) evaluates retrieval strategies against golden datasets (`crates/eval/datasets/repo_golden_v1.jsonl`) reporting Recall@K, Precision@K, MRR, nDCG@K, and latency percentiles.
- **Pure-Rust MCP Server & Client (`crates/mcp` + `/mcp`)**:
  - Zero-SDK JSON-RPC 2.0 MCP implementation supporting `ai-mcp-stdio` (`stdout` strictly reserved for protocol frames) and authenticated HTTP/SSE `/mcp` endpoints with constant-time `MCP_AUTH_TOKEN` verification and fail-closed production defaults. See [docs/MCP.md](docs/MCP.md).
- **Deterministic HITL Agent FSM, Parallel DAG Execution & Long-Term Memory (`crates/agent` + `crates/db` + `web`)**:
  - Pure deterministic `AgentState` FSM (`step(state, event)`) verified across 512 randomized seeds to uphold terminal-state immutability and approval invariants.
  - DAG `PlanAndExecuteEngine` with Kahn topological validation, `ReflectionDecision` recovery, `ParallelStepRunner` (`JoinSet` + `Semaphore` waves for independent read-only steps), and PostgreSQL-backed HITL checkpoints (`agent_runs`, `agent_steps`, `agent_approvals`) surfaced in the Next.js Agent Plan & Approval UI.
  - Explicit opt-in long-term memory extraction & pgvector recall (`user_memories`) deduplicated by Blake3 content hashes.

### Release Benchmark Highlights (`v0.4.0`, `--release`)

| Benchmark / Evaluation Suite | Measured Result |
| :--- | :--- |
| **Tenant authentication, 32 concurrent requests** | JWT **1124.45 QPS**, P50 **26.645 ms**, P99 **36.580 ms** \| API key **574.94 QPS**, P50 **53.256 ms**, P99 **78.800 ms** |
| **Redis Lua sliding window** | Allowed echo burst **2413.61 QPS** \| Tight burst **749.88 QPS**, **40 HTTP 429** out of 64 requests, zero errors |
| **Hybrid RAG and semantic cache, 80 ms mock upstream** | Cold miss **83.13 QPS**, P50 **358.596 ms** \| Warm hit **133.83 QPS**, P50 **224.725 ms** \| **128/128** warm hits and **0** cross-tenant responses |
| **Benchmark process working set** | Idle **59.48 MiB** \| Peak **92.00 MiB** \| Post-load **46.50 MiB** |
| **Parallel AST + Markdown Chunking (100 files, 515 chunks)** | **73.55 ms** (**7,002 chunks/s**) |
| **Pure-Rust RRF Fusion (50 + 50 → Top-10, 1,000 runs)** | **p50 = 150.7 µs** \| p99 = 234.8 µs |
| **32x Concurrent Dual-Channel Recall + RRF / RAG SSE TTFT** | Hybrid+RRF **p50 = 1.23 ms** \| E2E TTFT **p50 = 17.45 ms** (**1,080.4 QPS**) |
| **`rag-eval` 25-Case Golden Baseline (95 files / 2,337 chunks, Top-5)** | `hybrid` Recall@5 = **0.800**, MRR = **0.669** \| `hybrid-rerank` Recall@5 = **0.860**, MRR = **0.691** \| `keyword` Recall@5 = **0.820** |
| **Pure-Rust MCP (`ai-mcp-stdio` / 8-worker in-process)** | Stdio **6,373.0 req/s**, p50 = **0.151 ms**, RSS **8.30–8.72 MB** \| In-process **86,892.3 req/s** |
| **128x Concurrent HITL Pause / Decision Stress (`pgvector:pg17`)** | **1,937.32 ms** total (64 approved, 64 rejected, 128 conflicts) \| Pause p50 = **284.80 ms** \| Peak WS **50.93 MiB** |

See the [SaaS operations guide](docs/SAAS.md), [benchmark setup and results](docs/BENCHMARKS.md), [production deployment guide](docs/DEPLOYMENT.md), and [MCP integration guide](docs/MCP.md).
