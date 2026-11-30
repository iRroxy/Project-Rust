use ai_agent::{
    AgentLoopEvent, DocumentChunkEntry, DocumentChunkStore, InMemoryChunkStore, ToolCallStatus,
    ToolExecutionError, ToolLoopConfig, ToolLoopError, ToolLoopExecutor, ToolRegistry,
    register_builtin_knowledge_tools,
};
use ai_core::embedding::{EmbeddingProvider, MockEmbeddingProvider};
use ai_core::hybrid_search::{
    HybridSearchError, KeywordRetriever, KeywordSearchParams, RetrievedChunk, VectorRetriever,
    VectorSearchParams,
};
use ai_core::provider::BoxFuture;
use ai_core::reranker::LocalLexicalReranker;
use ai_core::{AgentMessage, HybridSearchService, LlmClient, ModelProvider, ModelSelection};
use axum::{Json, Router, body::Bytes, http::StatusCode, routing::post};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

struct ServerGuard(tokio::task::JoinHandle<()>);

impl Drop for ServerGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

type RequestAssert = Box<dyn Fn(&Value) + Send + Sync>;

struct MockTurn {
    response: Value,
    assert_request: Option<RequestAssert>,
}

async fn spawn_openai_mock(
    turns: Vec<MockTurn>,
) -> (Arc<dyn ModelProvider>, Arc<Mutex<Vec<Value>>>, ServerGuard) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local test port");
    let addr = listener.local_addr().unwrap();

    let queue = Arc::new(Mutex::new(VecDeque::from(turns)));
    let recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let queue_clone = Arc::clone(&queue);
    let recorded_clone = Arc::clone(&recorded);

    let app = Router::new().route(
        "/chat/completions",
        post(move |Json(payload): Json<Value>| {
            let queue_clone = Arc::clone(&queue_clone);
            let recorded_clone = Arc::clone(&recorded_clone);
            async move {
                recorded_clone.lock().unwrap().push(payload.clone());
                let turn = queue_clone
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("unexpected extra HTTP call to mock LLM");
                if let Some(check) = turn.assert_request {
                    check(&payload);
                }
                (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    Bytes::from(serde_json::to_vec(&turn.response).unwrap()),
                )
            }
        }),
    );

    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client: Arc<dyn ModelProvider> = Arc::new(LlmClient::new(
        format!("http://{addr}"),
        "local-test-only".to_string(),
        "gpt-4o-mini".to_string(),
    ));

    (client, recorded, ServerGuard(handle))
}

fn tool_call_payload(id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments
                    }
                }]
            }
        }]
    })
}

fn final_answer_payload(content: &str) -> Value {
    json!({
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "content": content,
                "tool_calls": null
            }
        }]
    })
}

struct StubVectorRetriever(Vec<RetrievedChunk>);
impl VectorRetriever for StubVectorRetriever {
    fn search_vectors<'a>(
        &'a self,
        params: VectorSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let mut hits = self.0.clone();
            hits.truncate(params.limit);
            Ok(hits)
        })
    }
}

struct StubKeywordRetriever(Vec<RetrievedChunk>);
impl KeywordRetriever for StubKeywordRetriever {
    fn search_keywords<'a>(
        &'a self,
        params: KeywordSearchParams,
    ) -> BoxFuture<'a, Result<Vec<RetrievedChunk>, HybridSearchError>> {
        Box::pin(async move {
            let mut hits = self.0.clone();
            hits.truncate(params.limit);
            Ok(hits)
        })
    }
}

fn build_full_builtin_registry() -> ToolRegistry {
    let rust_snippet = "pub fn rrf_merge(k: usize, top_n: usize) -> usize { k + top_n }";
    let chunk = RetrievedChunk {
        id: "chunk-rrf-1".to_string(),
        document_id: "crates/core/src/rrf.rs".to_string(),
        chunk_index: 0,
        content: rust_snippet.to_string(),
        metadata: json!({ "file_path": "crates/core/src/rrf.rs", "symbol": "rrf_merge" }),
        content_hash: "blake3-rrf-1".to_string(),
        token_count: 24,
        score: 0.92,
    };

    let embeddings: Arc<dyn EmbeddingProvider> = Arc::new(MockEmbeddingProvider::new(1536));
    let hybrid_search = Arc::new(
        HybridSearchService::new(
            embeddings,
            Arc::new(StubVectorRetriever(vec![chunk.clone()])),
            Arc::new(StubKeywordRetriever(vec![chunk])),
        )
        .with_reranker(Arc::new(LocalLexicalReranker::default())),
    );

    let chunk_store: Arc<dyn DocumentChunkStore> =
        Arc::new(InMemoryChunkStore::from_entries(vec![DocumentChunkEntry {
            id: "chunk-rrf-1".to_string(),
            document_id: "crates/core/src/rrf.rs".to_string(),
            chunk_index: 0,
            content: rust_snippet.to_string(),
            metadata: json!({ "file_path": "crates/core/src/rrf.rs" }),
            content_hash: "blake3-rrf-1".to_string(),
            token_count: 24,
        }]));

    let mut registry = ToolRegistry::new();
    register_builtin_knowledge_tools(&mut registry, Some(hybrid_search), Some(chunk_store))
        .expect("register all 3 builtin knowledge tools");
    registry
}

#[tokio::test]
async fn multi_tool_orchestration_search_parse_and_synthesize_over_http() {
    let registry = build_full_builtin_registry();
    assert_eq!(registry.len(), 3);

    let rust_snippet = "pub fn rrf_merge(k: usize, top_n: usize) -> usize { k + top_n }";
    let turns = vec![
        MockTurn {
            response: tool_call_payload(
                "call_search_1",
                "search_knowledge_base",
                r#"{"query":"hybrid RRF","top_k":2}"#,
            ),
            assert_request: Some(Box::new(|req| {
                let tools = req["tools"].as_array().expect("tools array must be sent");
                assert_eq!(tools.len(), 3);
            })),
        },
        MockTurn {
            response: tool_call_payload(
                "call_parse_2",
                "parse_code_symbols",
                &json!({ "source": rust_snippet, "filename": "crates/core/src/rrf.rs" })
                    .to_string(),
            ),
            assert_request: Some(Box::new(|req| {
                let msgs = req["messages"].as_array().unwrap();
                let last = msgs.last().unwrap();
                assert_eq!(last["role"], "tool");
                assert_eq!(last["tool_call_id"], "call_search_1");
                assert!(last["content"].as_str().unwrap().contains("rrf_merge"));
            })),
        },
        MockTurn {
            response: final_answer_payload(
                "Found `rrf_merge(k: usize, top_n: usize) -> usize` in `crates/core/src/rrf.rs`.",
            ),
            assert_request: Some(Box::new(|req| {
                let msgs = req["messages"].as_array().unwrap();
                let last = msgs.last().unwrap();
                assert_eq!(last["role"], "tool");
                assert_eq!(last["tool_call_id"], "call_parse_2");
                let tool_json: Value =
                    serde_json::from_str(last["content"].as_str().unwrap()).unwrap();
                assert_eq!(tool_json["language"], "rust");
                assert_eq!(tool_json["symbols"][0]["name"], "rrf_merge");
            })),
        },
    ];

    let (client, recorded, _guard) = spawn_openai_mock(turns).await;
    let executor = ToolLoopExecutor::new(client, registry, ToolLoopConfig::default());
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

    let result = executor
        .run_with_events(
            vec![
                AgentMessage::system("Search first, parse symbols, then summarize."),
                AgentMessage::user("Explain how hybrid RRF is implemented."),
            ],
            ModelSelection::Default,
            Some(&ev_tx),
        )
        .await
        .expect("multi-tool orchestration should succeed");

    assert_eq!(result.steps, 3);
    assert_eq!(result.trace.len(), 2);
    assert_eq!(result.trace[0].tool_name, "search_knowledge_base");
    assert_eq!(result.trace[0].status, ToolCallStatus::Succeeded);
    assert_eq!(result.trace[1].tool_name, "parse_code_symbols");
    assert_eq!(result.trace[1].status, ToolCallStatus::Succeeded);
    assert!(result.answer.contains("rrf_merge"));
    assert_eq!(recorded.lock().unwrap().len(), 3);

    let mut events = Vec::new();
    while let Ok(ev) = ev_rx.try_recv() {
        events.push(ev);
    }
    assert_eq!(events.len(), 5);
    assert!(matches!(
        events[0],
        AgentLoopEvent::ToolCall { step: 1, .. }
    ));
    assert!(matches!(
        events[1],
        AgentLoopEvent::ToolResult {
            step: 1,
            status: ToolCallStatus::Succeeded,
            ..
        }
    ));
    assert!(matches!(
        events[2],
        AgentLoopEvent::ToolCall { step: 2, .. }
    ));
    assert!(matches!(
        events[3],
        AgentLoopEvent::ToolResult {
            step: 2,
            status: ToolCallStatus::Succeeded,
            ..
        }
    ));
    assert!(matches!(
        events[4],
        AgentLoopEvent::FinalAnswer { step: 3, .. }
    ));
}

#[tokio::test]
async fn self_correction_over_http_recovers_from_invalid_json_and_schema_violation() {
    let registry = build_full_builtin_registry();
    let turns = vec![
        MockTurn {
            response: tool_call_payload("c_bad_json", "search_knowledge_base", "{bad_json"),
            assert_request: None,
        },
        MockTurn {
            response: tool_call_payload("c_missing_query", "search_knowledge_base", "{}"),
            assert_request: Some(Box::new(|req| {
                let last = req["messages"].as_array().unwrap().last().unwrap();
                assert_eq!(last["role"], "tool");
                assert_eq!(last["tool_call_id"], "c_bad_json");
                assert!(
                    last["content"]
                        .as_str()
                        .unwrap()
                        .contains("VALIDATION_ERROR")
                );
            })),
        },
        MockTurn {
            response: tool_call_payload(
                "c_valid",
                "search_knowledge_base",
                r#"{"query":"RRF","top_k":1}"#,
            ),
            assert_request: Some(Box::new(|req| {
                let last = req["messages"].as_array().unwrap().last().unwrap();
                assert_eq!(last["role"], "tool");
                assert_eq!(last["tool_call_id"], "c_missing_query");
                assert!(
                    last["content"]
                        .as_str()
                        .unwrap()
                        .contains("VALIDATION_ERROR")
                );
            })),
        },
        MockTurn {
            response: final_answer_payload("Recovered and found `rrf_merge`."),
            assert_request: Some(Box::new(|req| {
                let last = req["messages"].as_array().unwrap().last().unwrap();
                assert_eq!(last["tool_call_id"], "c_valid");
                assert!(last["content"].as_str().unwrap().contains("rrf_merge"));
            })),
        },
    ];

    let (client, _recorded, _guard) = spawn_openai_mock(turns).await;
    let executor = ToolLoopExecutor::new(
        client,
        registry,
        ToolLoopConfig::default().with_max_consecutive_failures(3),
    );

    let result = executor
        .run(
            vec![AgentMessage::user("Find RRF implementation")],
            ModelSelection::Default,
        )
        .await
        .expect("executor should self-correct and succeed");

    assert_eq!(result.steps, 4);
    assert_eq!(
        result.trace.iter().map(|r| r.status).collect::<Vec<_>>(),
        vec![
            ToolCallStatus::Retrying,
            ToolCallStatus::Retrying,
            ToolCallStatus::Succeeded,
        ]
    );
    assert_eq!(result.trace[2].consecutive_failures, 0);
}

#[tokio::test]
async fn loop_guards_enforce_max_steps_consecutive_failures_and_unknown_tool() {
    // 1. max_steps circuit breaker
    let (client_steps, _rec1, _g1) = spawn_openai_mock(vec![
        MockTurn {
            response: tool_call_payload("s1", "search_knowledge_base", r#"{"query":"RRF"}"#),
            assert_request: None,
        },
        MockTurn {
            response: tool_call_payload("s2", "search_knowledge_base", r#"{"query":"RRF"}"#),
            assert_request: None,
        },
    ])
    .await;
    let exec_steps = ToolLoopExecutor::new(
        client_steps,
        build_full_builtin_registry(),
        ToolLoopConfig::default().with_max_steps(2),
    );
    let err_steps = exec_steps
        .run(vec![AgentMessage::user("loop")], ModelSelection::Default)
        .await
        .expect_err("must stop at max_steps=2");
    assert_eq!(err_steps, ToolLoopError::MaxStepsExceeded { max_steps: 2 });

    // 2. consecutive failures circuit breaker
    let (client_fail, _rec2, _g2) = spawn_openai_mock(vec![
        MockTurn {
            response: tool_call_payload("f1", "list_document_chunks", "{}"),
            assert_request: None,
        },
        MockTurn {
            response: tool_call_payload("f2", "list_document_chunks", "{}"),
            assert_request: None,
        },
    ])
    .await;
    let exec_fail = ToolLoopExecutor::new(
        client_fail,
        build_full_builtin_registry(),
        ToolLoopConfig::default().with_max_consecutive_failures(2),
    );
    let err_fail = exec_fail
        .run(
            vec![AgentMessage::user("fail repeatedly")],
            ModelSelection::Default,
        )
        .await
        .expect_err("must stop on consecutive failures");
    assert!(matches!(
        err_fail,
        ToolLoopError::ConsecutiveToolFailures {
            ref tool,
            failures: 2,
            ..
        } if tool == "list_document_chunks"
    ));

    // 3. unknown/hallucinated tool fails fast
    let (client_unknown, _rec3, _g3) = spawn_openai_mock(vec![MockTurn {
        response: tool_call_payload("u1", "nonexistent_tool", "{}"),
        assert_request: None,
    }])
    .await;
    let exec_unknown = ToolLoopExecutor::new(
        client_unknown,
        build_full_builtin_registry(),
        ToolLoopConfig::default(),
    );
    let err_unknown = exec_unknown
        .run(
            vec![AgentMessage::user("call hallucinated tool")],
            ModelSelection::Default,
        )
        .await
        .expect_err("unknown tool must fail immediately");
    assert!(matches!(
        err_unknown,
        ToolLoopError::ToolFailed {
            ref tool,
            error: ToolExecutionError::NotFound(_)
        } if tool == "nonexistent_tool"
    ));
}
