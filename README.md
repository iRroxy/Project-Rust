# Project Rust — AI Native Full-Stack SaaS & High-Performance RAG Engine

<div align="center">

![Version](https://img.shields.io/badge/Version-v0.2.0-brightgreen)
![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust)
![Axum](https://img.shields.io/badge/Axum-0.8-blue?logo=rust)
![Next.js](https://img.shields.io/badge/Next.js-16%20(App%20Router)-black?logo=next.js)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-v4-38bdf8?logo=tailwindcss)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17%20(pgvector%20%2B%20GIN)-336791?logo=postgresql)
![License](https://img.shields.io/badge/License-MIT-green)

**基于 Rust (`Axum` + `Tokio` + `SQLx` + `Tree-sitter` + `Rayon`) 与 Next.js 16 (`App Router` + `shadcn/ui`) 打造的高并发、低内存 AI 原生全栈 SaaS 底座与工业级混合检索 RAG 引擎。**

[中文文档](#中文文档) | [English Documentation](#english-documentation)

</div>

---

<a name="中文文档"></a>
## 中文文档

### 1. 系统与 RAG 引擎架构总览

```mermaid
flowchart TD
    subgraph Client ["前端工作台 (Next.js 16 / React 19 / shadcn/ui)"]
        ChatUI["流式对话 & 知识库 RAG 开关"]
        Citations["可点击 [^1][^2] 引用角标 & 溯源抽屉"]
        DocStudio["文档 / 代码 AST 解析 & 分块调参台"]
        GenUI["Generative UI 强类型结构化卡片"]
    end

    subgraph Ingest ["纯 Rust 高并发解析与分块引擎 (ai-parser)"]
        Scanner["ignore + Rayon 并行仓库扫描"]
        Parser["pulldown-cmark (SIMD) & Tree-sitter AST"]
        Chunker["BPE TokenCounter (tiktoken-rs) 语义/AST 分块"]
        Blake3["Blake3 内容指纹 & 增量 Diff"]
    end

    subgraph Core ["RAG 核心与网关层 (ai-server + ai-core)"]
        Gateway["Axum 0.8 路由 / CORS / 超时与限流"]
        EmbedPipe["BatchEmbeddingPipeline (Semaphore + 退避重试)"]
        Hybrid["HybridSearchService (tokio::join! 双路并发召回)"]
        RRF["纯 Rust RRF 融合重排 (k=60)"]
        Context["ContextAssembler (BPE 严格防爆窗 + [Doc N] 注入)"]
        Router["ModelRouter (Fast / Reasoning) + tokio::select! 即时取消"]
    end

    subgraph Storage ["持久化与检索底座 (ai-db / PostgreSQL 17)"]
        PgVec[("pgvector HNSW<br/>vector(1536) 余弦检索")]
        PgFTS[("tsvector + GIN<br/>BM25 / ts_rank_cd 全文检索")]
        PgRel[("conversations / messages<br/>Blake3 原子同步 & GC")]
    end

    subgraph Upstream ["大模型与向量服务商"]
        LLM["OpenAI / DeepSeek 兼容 Chat SSE"]
        Emb["OpenAI / Ollama Embedding API"]
    end

    DocStudio -->|POST /api/documents/ingest| Gateway
    Gateway --> Scanner --> Parser --> Chunker --> Blake3
    Blake3 -->|跳过未变更 Chunk / 清理过期向量| PgRel
    Blake3 -->|仅新增/变更 Chunk| EmbedPipe --> Emb
    EmbedPipe -->|UNNEST 原子批量 Upsert| PgVec

    ChatUI -->|POST /api/conversations/:id/chat/stream| Gateway
    Gateway --> Hybrid
    Hybrid -->|Dense 向量路| PgVec
    Hybrid -->|BM25 全文路| PgFTS
    PgVec --> RRF
    PgFTS --> RRF
    RRF --> Context --> Router --> LLM
    Router -.->|1. event: citations 首包| Citations
    Router -.->|2. event: delta 毫秒流式| ChatUI
    Router -.->|3. event: done + referenced_citations| Citations
    Gateway -->|POST /api/analyze| GenUI
```

---

### 2. 核心里程碑能力（`v0.1.0` → `v0.2.0`）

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

---

### 3. Benchmark 实测表现（`--release`）

以下数据来自本仓库可复现压测套件（`crates/core/tests/rag_pipeline_benchmark.rs` 与 Month 1 SSE 压测）：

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

自行复现全链路压测命令：
```powershell
$env:SQLX_OFFLINE="true"
cargo test -p ai-core --test rag_pipeline_benchmark --release -- --nocapture
```

---

### 4. Workspace 目录结构

```text
Project-Rust/
├── crates/
│   ├── parser/   # Markdown (pulldown-cmark SIMD) + Tree-sitter AST + BPE TokenCounter + Blake3 Diff + Rayon 分块
│   ├── core/     # ModelRouter / EmbeddingProvider / BatchEmbeddingPipeline / HybridSearchService / RRF / ContextAssembler
│   ├── db/       # SQLx 连接池 + pgvector HNSW + tsvector GIN + ChunkRepository 批量 Upsert & Blake3 GC
│   └── server/   # Axum 0.8 HTTP/SSE 网关（对话流、RAG Citations SSE、混合检索、文档解析与增量入库）
├── migrations/   # PostgreSQL 17 迁移脚本（会话/消息表、pgvector HNSW、tsvector GIN）
├── web/          # Next.js 16 + React 19 + Tailwind CSS v4 + shadcn/ui 前端工作台与 AST/分块调试台
└── docs/         # 部署文档（docs/DEPLOYMENT.md）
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
npm run dev
```
- 前端工作台：`http://localhost:3000`（AST 解析与分块调参页：`/documents`）
- 后端 API：`http://127.0.0.1:3000`

#### 方式 B：Docker Compose 全栈一键部署

```powershell
cp .env.production.example .env
docker compose up -d --build
```
访问 `http://localhost:8080` 即可体验完整流式对话与知识库 RAG 溯源！

---

### 6. 核心 API 接口一览

| 方法 | 路径 | 功能说明 |
| :--- | :--- | :--- |
| **GET** | `/api/health` | 服务健康检查与当前引擎版本 |
| **GET** | `/api/models` | 查询可用模型与路由档位（`fast` / `reasoning`） |
| **POST** | `/api/conversations` | 创建新会话 |
| **GET** | `/api/conversations` | 会话列表查询 |
| **DELETE** | `/api/conversations/{id}` | 级联删除会话及历史消息 |
| **GET** | `/api/conversations/{id}/messages` | 获取指定会话的历史消息（时间正序） |
| **POST** | `/api/conversations/{id}/chat` | 多轮同步对话（支持 `use_rag: true`） |
| **POST** | `/api/conversations/{id}/chat/stream` | **核心 SSE 流式对话（支持 `use_rag: true` 首包推送 `citations` + 即时取消 + 落库）** |
| **POST** | `/api/chat/rag/stream` | 无状态 RAG SSE 流式问答（`citations` → `delta` → `done`） |
| **POST** | `/api/agent/chat/stream` | 流式工具调用，支持按请求启用长期记忆 |
| **POST** | `/api/agent/runs/stream` | 流式发送执行计划、步骤状态和人工审批请求 |
| **GET** | `/api/agent/runs/{id}` | 查询运行状态、已执行步骤和待审批请求 |
| **POST** | `/api/agent/runs/{id}/approve`、`/api/agent/runs/{id}/reject` | 对指定 `approval_id` 批准恢复或拒绝本次运行 |
| **POST** | `/api/analyze` | 强类型 JSON Schema 结构化深度分析 |
| **POST** | `/api/documents/parse` | 单文档 Markdown / Rust / TS / TSX / Python AST 解析与 Blake3 指纹 |
| **POST** | `/api/documents/parse-batch` | Rayon 并行批量文档解析 |
| **POST** | `/api/documents/chunk` | 语义/AST 分块与实时参数调优预览 |
| **POST** | `/api/documents/ingest` | **全链路增量入库（解析 → 分块 → Blake3 Diff → 限流批量嵌入 → 原子 Upsert & 过期 GC）** |
| **POST** | `/api/search/vector` | `pgvector` HNSW 语义余弦检索 |
| **POST** | `/api/search/hybrid` | 双路并发召回（`pgvector` + `tsvector` GIN）与纯 Rust RRF 融合重排 |

`/api/agent/chat/stream` 可接收可选的 `memory` 对象。客户端生成并私下保存随机 UUID v4，在 `memory.key` 中复用它，即可跨对话召回该密钥下的相关记忆。只有同时传入 `memory.remember: true` 时，服务端才会在成功回答后尝试从本次用户消息提取偏好、项目约束或历史决策。相同文本按 Blake3 指纹去重。省略 `memory` 即关闭读写。

长期记忆使用服务端配置的结构化输出模型和 `1536` 维 embedding。传入 `remember: true` 会把当前消息提交给配置的 LLM 进行提取。切换 embedding 模型后，召回只使用与当前模型匹配的记录。

工作台的 **Agent 模式** 会实时显示计划、并行的只读步骤和已处理的步骤数。遇到需要审批的工具时，先查看工具名和完整参数，再选择批准执行或拒绝并结束。同一个浏览器标签页刷新后可从数据库恢复最近一次运行和待审批项。

---

<a name="english-documentation"></a>
## English Documentation

**Project Rust (`v0.2.0`)** is a production-grade, ultra-low-memory **AI Native Full-Stack SaaS & High-Performance Hybrid RAG Engine** built with **Rust (`Axum 0.8` + `Tokio` + `SQLx` + `Tree-sitter` + `Rayon`)**, **PostgreSQL 17 (`pgvector` HNSW + `tsvector` GIN)**, and **Next.js 16 (`App Router` + `Tailwind CSS v4` + `shadcn/ui`)**.

### Key Capabilities

- **Zero-Copy Document & Multi-Language AST Ingestion (`ai-parser`)**:
  - SIMD-accelerated Markdown parsing (`pulldown-cmark`) preserving nested heading breadcrumbs and intact fenced code blocks.
  - Syntax-aware AST chunking via `tree-sitter` for Rust, TypeScript, TSX, and Python with exact source line ranges (`line_start`–`line_end`).
  - Exact BPE token budgeting via `tiktoken-rs` (`cl100k_base` / `o200k_base` cached singletons) and parallel batch processing with `Rayon`.
- **Rate-Limited Batch Embeddings & Blake3 Incremental Sync (`ai-core` + `ai-db`)**:
  - Object-safe `EmbeddingProvider` abstraction supporting OpenAI, local Ollama, and deterministic offline mocks.
  - `BatchEmbeddingPipeline` enforces strict upstream concurrency with `tokio::sync::Semaphore`, permit-free exponential backoff + jitter, and `Retry-After` handling.
  - Atomic PostgreSQL `UNNEST` bulk upserts (`ON CONFLICT (document_id, content_hash) DO UPDATE`) paired with **Blake3 incremental diffing & stale-chunk GC** (`ChunkRepository::sync_document_chunks` / `clean_stale_chunks`)—skipping unchanged chunks and purging obsolete vectors in a single transaction.
- **Concurrent Dual-Channel Hybrid Search, Pure-Rust RRF & Budget-Aware Context Assembly**:
  - `HybridSearchService` executes dense `pgvector` HNSW search (scoped to the active embedding identity) and PostgreSQL `tsvector`/GIN BM25-style keyword search concurrently via `tokio::join!` with single-channel graceful degradation.
  - Pure-Rust Reciprocal Rank Fusion (`rrf_merge`, default `k = 60`) merges heterogeneous ranks without fragile score normalization, verified by 200-trial randomized property tests.
  - RAG fits recent history and retrieved sources within the configured BPE budget, rejects oversized queries, and adds traceable `[Doc N: Title (Lstart-Lend)]` labels.
- **Grounded SSE Citations Protocol & Interactive Source Drawer (`ai-server` + `web`)**:
  - Emits `event: citations` (structured `CitationMeta[]` + token budget & latency telemetry) before `event: delta` tokens stream, and confirms referenced `[^N]` markers in `event: done`.
  - Instant upstream LLM cancellation via `tokio::select!` on client disconnect/abort, saving token spend while persisting partial output safely with `[Interrupted]`.
  - Next.js 16 workbench renders clickable inline `[^1]`/`[^2]` citation pills and opens an accessible slide-over source preview drawer (responsive bottom sheet on mobile) displaying file paths, code line numbers, RRF/vector/BM25 scores, and raw snippets.

### Release Benchmark Summary (`v0.2.0`, `--release`)

Measured via `cargo test -p ai-core --test rag_pipeline_benchmark --release -- --nocapture` on a 100-file mixed repository corpus (50 Rust, 35 Markdown, 10 TypeScript, 5 Python; 4,740 lines → 515 chunks / 64,625 BPE tokens):

| Pipeline Stage | Result |
| :--- | :--- |
| **Parallel AST + Markdown Chunking (100 files)** | **73.55 ms** (**7,002 chunks/s**) |
| **Pure-Rust RRF Fusion (50 + 50 → Top-10, 1,000 runs)** | **p50 = 150.7 µs** \| p95 = 175.7 µs \| p99 = 234.8 µs |
| **32x Concurrent Dual-Channel Recall + RRF** | Vector p50 = **0.82 ms** \| Keyword p50 = **0.16 ms** \| Hybrid+RRF p50 = **1.23 ms** |
| **BPE Token-Budget Context Assembly** | **p50 = 1.66 ms** \| p99 = 2.22 ms |
| **32x Concurrent End-to-End RAG SSE TTFT** | **p50 = 17.45 ms** \| p99 = 29.03 ms \| **1,080.4 QPS** |
| **Heap Memory Profile (100-file index + 32x queries)** | Indexed **22.78 MB** \| Peak **26.63 MB** |

For production deployment instructions, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
