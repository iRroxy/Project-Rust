//! End-to-end 100-file RAG throughput, latency (TTFT / vector / keyword / RRF / context),
//! and heap memory profiling benchmark (Month 2 Day 59).
//!
//! Run with live report output:
//! ```bash
//! cargo test -p ai-core --test rag_pipeline_benchmark --release -- --nocapture
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ai_core::llm::ChatMessage;
use ai_core::provider::BoxFuture;
use ai_core::{
    BatchEmbeddingConfig, BatchEmbeddingPipeline, ContextAssembler, ContextBudgetConfig,
    DEFAULT_RRF_K, EmbeddingProvider, HybridSearchError, HybridSearchRequest, HybridSearchService,
    KeywordRetriever, KeywordSearchParams, LlmClient, MockEmbeddingProvider, ModelProvider,
    ModelSelection, RetrievedChunk, VectorRetriever, VectorSearchParams, rrf_merge,
};
use ai_parser::{DocumentChunker, DocumentChunkerConfig, TokenizerEncoding};
use axum::{Json, Router, routing::post};
use futures_util::StreamExt;
use rayon::prelude::*;
use tokio::task::JoinSet;

/// Global heap-tracking allocator wrapping [`System`] to record live and peak heap usage
/// across every stage of the RAG ingestion and concurrent query pipeline.
struct TrackingAllocator;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_OPS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: TrackingAllocator = TrackingAllocator;

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            ALLOC_OPS.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

fn live_mb() -> f64 {
    LIVE_BYTES.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

fn peak_mb() -> f64 {
    PEAK_BYTES.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

fn reset_peak_to_live() {
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES.store(live, Ordering::Relaxed);
}

#[derive(Clone)]
struct IndexedChunk {
    chunk: RetrievedChunk,
    embedding: Vec<f32>,
}

/// In-memory exact cosine-similarity retriever implementing [`VectorRetriever`].
struct InMemoryVectorIndex {
    entries: Arc<Vec<IndexedChunk>>,
}

impl VectorRetriever for InMemoryVectorIndex {
    fn search_vectors<'a>(
        &'a self,
        params: VectorSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        let entries = Arc::clone(&self.entries);
        Box::pin(async move {
            let mut scored: Vec<(f64, usize)> = Vec::with_capacity(entries.len());
            for (idx, entry) in entries.iter().enumerate() {
                if let Some(ref doc_filter) = params.document_id
                    && entry.chunk.document_id != *doc_filter
                {
                    continue;
                }
                let sim = cosine_similarity(&params.query_vector, &entry.embedding);
                if sim >= f64::from(params.min_similarity) {
                    scored.push((sim, idx));
                }
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored.truncate(params.limit);

            Ok(scored
                .into_iter()
                .map(|(score, idx)| {
                    let mut c = entries[idx].chunk.clone();
                    c.score = score;
                    c
                })
                .collect())
        })
    }
}

/// In-memory BM25 inverted-index keyword retriever implementing [`KeywordRetriever`].
struct InMemoryBm25Index {
    entries: Arc<Vec<IndexedChunk>>,
    postings: HashMap<String, Vec<(usize, u32)>>,
    doc_lengths: Vec<f64>,
    avg_doc_len: f64,
}

impl InMemoryBm25Index {
    fn build(entries: Arc<Vec<IndexedChunk>>) -> Self {
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut doc_lengths = Vec::with_capacity(entries.len());
        let mut total_terms = 0_usize;

        for (doc_idx, entry) in entries.iter().enumerate() {
            let mut tf: HashMap<String, u32> = HashMap::new();
            let mut len = 0_usize;
            for tok in tokenize_terms(&entry.chunk.content) {
                *tf.entry(tok).or_insert(0) += 1;
                len += 1;
            }
            total_terms += len;
            doc_lengths.push(len as f64);
            for (term, freq) in tf {
                postings.entry(term).or_default().push((doc_idx, freq));
            }
        }

        let avg_doc_len = if entries.is_empty() {
            1.0
        } else {
            (total_terms as f64 / entries.len() as f64).max(1.0)
        };

        Self {
            entries,
            postings,
            doc_lengths,
            avg_doc_len,
        }
    }
}

impl KeywordRetriever for InMemoryBm25Index {
    fn search_keywords<'a>(
        &'a self,
        params: KeywordSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let query_terms = tokenize_terms(&params.query_text);
            if query_terms.is_empty() {
                return Ok(Vec::new());
            }

            let n_docs = self.entries.len() as f64;
            let k1 = 1.2_f64;
            let b = 0.75_f64;
            let mut scores: HashMap<usize, f64> = HashMap::new();

            for term in query_terms {
                let Some(posting_list) = self.postings.get(&term) else {
                    continue;
                };
                let df = posting_list.len() as f64;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();

                for &(doc_idx, tf) in posting_list {
                    if let Some(ref doc_filter) = params.document_id
                        && self.entries[doc_idx].chunk.document_id != *doc_filter
                    {
                        continue;
                    }
                    let dl = self.doc_lengths[doc_idx];
                    let tf_f = f64::from(tf);
                    let denom = tf_f + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    let bm25 = idf * ((tf_f * (k1 + 1.0)) / denom);
                    *scores.entry(doc_idx).or_insert(0.0) += bm25;
                }
            }

            let mut ranked: Vec<(f64, usize)> = scores
                .into_iter()
                .map(|(doc_idx, score)| (score, doc_idx))
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ranked.truncate(params.limit);

            Ok(ranked
                .into_iter()
                .map(|(score, idx)| {
                    let mut c = self.entries[idx].chunk.clone();
                    c.score = score;
                    c
                })
                .collect())
        })
    }
}

fn tokenize_terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| tok.len() >= 2)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = ((pct / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

struct CorpusFile {
    path: String,
    content: String,
}

/// Build a realistic 100-file open-source style repository corpus (50 Rust, 35 Markdown, 15 TS/Python).
fn generate_100_file_repository() -> Vec<CorpusFile> {
    let mut files = Vec::with_capacity(100);

    // 50 Rust source modules
    for i in 0..50 {
        let mut src = String::with_capacity(3200);
        src.push_str(&format!(
            "//! Subsystem module `mod_{i:02}` for distributed RAG indexing and vector scheduling.\n\n\
             use std::collections::HashMap;\n\n\
             pub struct PipelineWorker{i:02} {{\n    pub worker_id: usize,\n    pub capacity: usize,\n}}\n\n"
        ));
        for f in 0..6 {
            src.push_str(&format!(
                "/// Execute hybrid shard routing stage {f} for worker_{i:02} (error code ERR_SHARD_{i:02}_{f}).\n\
                 pub fn route_shard_{i:02}_{f}(weights: &[f64], rrf_k: usize) -> f64 {{\n\
                     let mut acc = 0.0_f64;\n\
                     for (rank, &w) in weights.iter().enumerate() {{\n\
                         acc += w / ((rrf_k + rank + 1) as f64);\n\
                     }}\n\
                     acc\n\
                 }}\n\n"
            ));
        }
        files.push(CorpusFile {
            path: format!("crates/engine/src/worker_{i:02}.rs"),
            content: src,
        });
    }

    // 35 Markdown architecture & runbook docs
    for i in 0..35 {
        let mut doc = String::with_capacity(3400);
        doc.push_str(&format!("# Architecture Design Doc #{i:02}\n\n"));
        for s in 0..4 {
            doc.push_str(&format!(
                "## Section {s}: Service Component DOC_{i:02}_SEC_{s}\n\n\
                 This specification documents pgvector HNSW tuning (`m=16`, `ef_construction=64`), \
                 PostgreSQL `tsvector` GIN full-text recall, Blake3 incremental chunk deduplication, \
                 and Reciprocal Rank Fusion (`k=60`) for subsystem `DOC_{i:02}_SEC_{s}`.\n\n\
                 ```rust\n\
                 pub fn verify_doc_{i:02}_sec_{s}(top_k: usize) -> usize {{\n\
                     top_k.clamp(1, 50)\n\
                 }}\n\
                 ```\n\n"
            ));
        }
        files.push(CorpusFile {
            path: format!("docs/design/spec_{i:02}.md"),
            content: doc,
        });
    }

    // 10 TypeScript + 5 Python modules
    for i in 0..10 {
        let src = format!(
            "export interface CitationPreview{i:02} {{\n\
               index: number;\n\
               filePath: string;\n\
               rrfScore: number;\n\
             }}\n\n\
             export function formatCitationBadge_{i:02}(item: CitationPreview{i:02}): string {{\n\
               return `[${{item.index}}] ${{item.filePath}} (${{item.rrfScore.toFixed(4)}})`;\n\
             }}\n"
        );
        files.push(CorpusFile {
            path: format!("web/src/features/citation_{i:02}.ts"),
            content: src,
        });
    }

    for i in 0..5 {
        let src = format!(
            "def evaluate_recall_at_k_{i:02}(retrieved: list[str], relevant: set[str], k: int = 10) -> float:\n\
             \"\"\"Compute Recall@K metric for evaluation suite py_eval_{i:02}.\"\"\"\n\
                 if not relevant:\n\
                     return 0.0\n\
                 hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)\n\
                 return hits / len(relevant)\n"
        );
        files.push(CorpusFile {
            path: format!("scripts/eval/metric_{i:02}.py"),
            content: src,
        });
    }

    assert_eq!(files.len(), 100);
    files
}

struct QueryLatencyRecord {
    vector_ms: f64,
    keyword_ms: f64,
    hybrid_total_ms: f64,
    context_ms: f64,
    ttft_ms: f64,
    citations_count: usize,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bench_100_file_full_rag_pipeline_latency_and_memory() {
    reset_peak_to_live();
    let mem_baseline_mb = live_mb();

    // -------------------------------------------------------------------------
    // Stage 1: Generate 100-file repository corpus
    // -------------------------------------------------------------------------
    let corpus = generate_100_file_repository();
    let total_bytes: usize = corpus.iter().map(|f| f.content.len()).sum();
    let total_lines: usize = corpus.iter().map(|f| f.content.lines().count()).sum();
    let mem_after_corpus_mb = live_mb();

    // -------------------------------------------------------------------------
    // Stage 2: Parallel AST + Markdown parsing & BPE chunking (Rayon)
    // -------------------------------------------------------------------------
    let chunker = DocumentChunker::new(DocumentChunkerConfig {
        max_tokens: 384,
        overlap_tokens: 48,
        min_chunk_tokens: 32,
        encoding: TokenizerEncoding::Cl100kBase,
        include_context_headers: true,
    });

    let chunk_started = Instant::now();
    let parsed_chunks: Vec<_> = corpus
        .par_iter()
        .flat_map(|file| {
            chunker
                .chunk_file(&file.path, &file.path, &file.content)
                .expect("benchmark corpus must parse and chunk cleanly")
        })
        .collect();
    let chunk_elapsed_ms = chunk_started.elapsed().as_secs_f64() * 1000.0;
    let total_chunks = parsed_chunks.len();
    let total_tokens: usize = parsed_chunks.iter().map(|c| c.token_count).sum();
    let chunk_mb_per_sec = (total_bytes as f64 / (1024.0 * 1024.0)) / (chunk_elapsed_ms / 1000.0);
    let mem_after_chunk_mb = live_mb();

    assert!(
        total_chunks >= 200,
        "expected >= 200 chunks across 100 files, got {total_chunks}"
    );

    // -------------------------------------------------------------------------
    // Stage 3: Rate-limited concurrent batch embedding (1536-dim vectors)
    // -------------------------------------------------------------------------
    let embedding_provider: Arc<dyn EmbeddingProvider> = Arc::new(MockEmbeddingProvider::new(1536));
    let pipeline = BatchEmbeddingPipeline::new(
        Arc::clone(&embedding_provider),
        BatchEmbeddingConfig::default()
            .with_batch_size(32)
            .with_max_concurrency(8),
    );

    let embed_started = Instant::now();
    let (paired, embed_stats) = pipeline
        .embed_items(parsed_chunks, |c| c.content.as_str())
        .await
        .expect("batch embedding pipeline must succeed");
    let embed_elapsed_ms = embed_started.elapsed().as_secs_f64() * 1000.0;
    let embed_chunks_per_sec = total_chunks as f64 / (embed_elapsed_ms / 1000.0);

    // Build dual-channel in-memory indexes (cosine vector + BM25 inverted index)
    let indexed: Arc<Vec<IndexedChunk>> = Arc::new(
        paired
            .into_iter()
            .enumerate()
            .map(|(i, (chunk, embedding))| IndexedChunk {
                chunk: RetrievedChunk {
                    id: format!("chunk-{i:05}"),
                    document_id: chunk.file_id,
                    chunk_index: chunk.chunk_index as i32,
                    content: chunk.content,
                    metadata: serde_json::to_value(&chunk.metadata).unwrap(),
                    content_hash: chunk.content_hash,
                    token_count: chunk.token_count as i32,
                    score: 0.0,
                },
                embedding,
            })
            .collect(),
    );
    let vector_index = Arc::new(InMemoryVectorIndex {
        entries: Arc::clone(&indexed),
    });
    let keyword_index = Arc::new(InMemoryBm25Index::build(Arc::clone(&indexed)));
    let mem_after_index_mb = live_mb();

    // -------------------------------------------------------------------------
    // Stage 4: Pure RRF Reranking Micro-Benchmark (1,000 iterations, 50+50 -> Top 10)
    // -------------------------------------------------------------------------
    let rrf_vec_sample: Vec<RetrievedChunk> =
        indexed.iter().take(50).map(|e| e.chunk.clone()).collect();
    let rrf_kw_sample: Vec<RetrievedChunk> = indexed
        .iter()
        .skip(25)
        .take(50)
        .map(|e| e.chunk.clone())
        .collect();

    let mut rrf_us_samples = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let t0 = Instant::now();
        let fused = rrf_merge(&rrf_vec_sample, &rrf_kw_sample, DEFAULT_RRF_K, 10);
        rrf_us_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(fused.len(), 10);
    }
    let rrf_p50_us = percentile_ms(&rrf_us_samples, 50.0);
    let rrf_p95_us = percentile_ms(&rrf_us_samples, 95.0);
    let rrf_p99_us = percentile_ms(&rrf_us_samples, 99.0);

    // -------------------------------------------------------------------------
    // Stage 5: 32 Concurrent End-to-End RAG Queries + Live HTTP SSE TTFT Profiling
    // -------------------------------------------------------------------------
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mock_llm_app = Router::new().route(
        "/chat/completions",
        post(|Json(_body): Json<serde_json::Value>| async move {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Grounded answer referencing [^1] \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"and verified against [^2].\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            ([("content-type", "text/event-stream")], sse)
        }),
    );
    let llm_server_task = tokio::spawn(async move {
        axum::serve(listener, mock_llm_app).await.unwrap();
    });

    let hybrid_service = Arc::new(HybridSearchService::new(
        Arc::clone(&embedding_provider),
        vector_index,
        keyword_index,
    ));
    let assembler = Arc::new(ContextAssembler::new(
        ContextBudgetConfig::default()
            .with_context_window(8192)
            .with_reserved_response(1024),
    ));
    let llm_client: Arc<dyn ModelProvider> = Arc::new(LlmClient::new(
        format!("http://{addr}"),
        "bench-local-key".to_string(),
        "bench-rag-model".to_string(),
    ));

    let query_workload: Vec<(String, String)> = (0..32)
        .map(|i| {
            if i % 2 == 0 {
                let m = (i * 3) % 50;
                (
                    format!("Explain ERR_SHARD_{m:02}_2 and route_shard_{m:02}_2"),
                    format!("crates/engine/src/worker_{m:02}.rs"),
                )
            } else {
                let d = (i * 2) % 35;
                (
                    format!("How does DOC_{d:02}_SEC_1 configure pgvector HNSW and RRF?"),
                    format!("docs/design/spec_{d:02}.md"),
                )
            }
        })
        .collect();

    let concurrent_started = Instant::now();
    let mut join_set = JoinSet::new();

    for (query, expected_doc) in query_workload {
        let hybrid = Arc::clone(&hybrid_service);
        let ctx_asm = Arc::clone(&assembler);
        let llm = Arc::clone(&llm_client);

        join_set.spawn(async move {
            let q_start = Instant::now();

            let search_req = HybridSearchRequest::new(&query).with_limits(20, 20);
            let search = hybrid
                .search_rrf(search_req, DEFAULT_RRF_K, 6)
                .await
                .expect("hybrid search must succeed");

            let ctx_start = Instant::now();
            let assembled = ctx_asm.assemble(&query, 0, &search.hits);
            let context_ms = ctx_start.elapsed().as_secs_f64() * 1000.0;

            assert!(
                !assembled.citations.is_empty(),
                "query '{query}' must produce citations"
            );
            assert!(
                assembled
                    .citations
                    .iter()
                    .take(3)
                    .any(|c| c.document_id == expected_doc),
                "expected target doc '{expected_doc}' in Top-3 citations for query '{query}', got {:?}",
                assembled
                    .citations
                    .iter()
                    .take(3)
                    .map(|c| &c.document_id)
                    .collect::<Vec<_>>()
            );

            let messages = [
                ChatMessage {
                    role: "system",
                    content: &assembled.system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: &query,
                },
            ];

            let mut stream = llm
                .chat_stream(&messages, ModelSelection::Default)
                .await
                .expect("chat_stream must succeed");

            let first_token = stream
                .next()
                .await
                .expect("stream must emit at least one token")
                .expect("first token must not error");
            let ttft_ms = q_start.elapsed().as_secs_f64() * 1000.0;
            assert!(!first_token.is_empty());

            // Drain remaining stream cleanly
            while let Some(tok) = stream.next().await {
                let _ = tok.expect("stream chunk ok");
            }

            QueryLatencyRecord {
                vector_ms: search.vector_channel_ms,
                keyword_ms: search.keyword_channel_ms,
                hybrid_total_ms: search.total_time_ms,
                context_ms,
                ttft_ms,
                citations_count: assembled.citations.len(),
            }
        });
    }

    let mut records = Vec::with_capacity(32);
    while let Some(res) = join_set.join_next().await {
        records.push(res.expect("query task panicked"));
    }
    let concurrent_elapsed_ms = concurrent_started.elapsed().as_secs_f64() * 1000.0;
    let qps = records.len() as f64 / (concurrent_elapsed_ms / 1000.0);

    llm_server_task.abort();

    let vec_ms: Vec<f64> = records.iter().map(|r| r.vector_ms).collect();
    let kw_ms: Vec<f64> = records.iter().map(|r| r.keyword_ms).collect();
    let hybrid_ms: Vec<f64> = records.iter().map(|r| r.hybrid_total_ms).collect();
    let ctx_ms: Vec<f64> = records.iter().map(|r| r.context_ms).collect();
    let ttft_ms: Vec<f64> = records.iter().map(|r| r.ttft_ms).collect();
    let avg_citations =
        records.iter().map(|r| r.citations_count).sum::<usize>() as f64 / records.len() as f64;

    let mem_after_queries_mb = live_mb();
    let mem_peak_mb = peak_mb();
    let total_allocs = ALLOC_OPS.load(Ordering::Relaxed);

    println!("\n======================================================================");
    println!("  Day 59 End-to-End 100-File RAG Pipeline Benchmark & Memory Profile");
    println!("======================================================================");
    println!(
        "Corpus         : 100 files ({total_lines} lines, {:.2} KB) -> {total_chunks} chunks ({total_tokens} BPE tokens)",
        total_bytes as f64 / 1024.0
    );
    println!(
        "Ingest/Chunk   : {chunk_elapsed_ms:.2} ms ({chunk_mb_per_sec:.2} MB/s, {:.0} chunks/s)",
        total_chunks as f64 / (chunk_elapsed_ms / 1000.0)
    );
    println!(
        "Batch Embed    : {embed_elapsed_ms:.2} ms ({embed_chunks_per_sec:.0} chunks/s, {} batches, 1536 dims)",
        embed_stats.total_batches
    );
    println!(
        "Pure RRF (50+50): p50={rrf_p50_us:.1} us | p95={rrf_p95_us:.1} us | p99={rrf_p99_us:.1} us"
    );
    println!(
        "32x Concurrent : wall={concurrent_elapsed_ms:.2} ms | throughput={qps:.1} QPS | avg_citations={avg_citations:.1}"
    );
    println!(
        "  Vector Ch    : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        percentile_ms(&vec_ms, 50.0),
        percentile_ms(&vec_ms, 95.0),
        percentile_ms(&vec_ms, 99.0)
    );
    println!(
        "  Keyword Ch   : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        percentile_ms(&kw_ms, 50.0),
        percentile_ms(&kw_ms, 95.0),
        percentile_ms(&kw_ms, 99.0)
    );
    println!(
        "  Hybrid+RRF   : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        percentile_ms(&hybrid_ms, 50.0),
        percentile_ms(&hybrid_ms, 95.0),
        percentile_ms(&hybrid_ms, 99.0)
    );
    println!(
        "  Context Asm  : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        percentile_ms(&ctx_ms, 50.0),
        percentile_ms(&ctx_ms, 95.0),
        percentile_ms(&ctx_ms, 99.0)
    );
    println!(
        "  End2End TTFT : p50={:.2} ms | p95={:.2} ms | p99={:.2} ms",
        percentile_ms(&ttft_ms, 50.0),
        percentile_ms(&ttft_ms, 95.0),
        percentile_ms(&ttft_ms, 99.0)
    );
    println!(
        "Heap Curve     : baseline={mem_baseline_mb:.2} MB -> corpus={mem_after_corpus_mb:.2} MB -> chunked={mem_after_chunk_mb:.2} MB -> indexed={mem_after_index_mb:.2} MB -> post-32xQ={mem_after_queries_mb:.2} MB | peak={mem_peak_mb:.2} MB ({total_allocs} allocs)"
    );
    println!("======================================================================\n");

    // Regression guards (safe across debug & release CI environments)
    assert!(
        rrf_p99_us < 10_000.0,
        "RRF p99 latency unexpectedly high: {rrf_p99_us:.1} us"
    );
    assert!(
        mem_peak_mb < 256.0,
        "100-file RAG benchmark peak heap unexpectedly high: {mem_peak_mb:.2} MB"
    );
}
