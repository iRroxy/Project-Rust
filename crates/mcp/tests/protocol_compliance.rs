use ai_agent::{DocumentChunkEntry, InMemoryChunkStore, ToolRegistry};
use ai_mcp::{
    INVALID_PARAMS, INVALID_REQUEST, ImplementationInfo, InMemoryDocumentCatalog, JsonRpcRequest,
    KbDocumentResourceProvider, MCP_PROTOCOL_VERSION, METHOD_NOT_FOUND, McpServer, PARSE_ERROR,
    RequestId, SERVER_NOT_INITIALIZED, register_mcp_knowledge_tools, serve_stdio,
};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::task::JoinSet;

fn build_compliance_server(require_initialized: bool) -> Arc<McpServer> {
    let mut registry = ToolRegistry::new();
    register_mcp_knowledge_tools(&mut registry, None).unwrap();

    let store = Arc::new(InMemoryChunkStore::from_entries(vec![DocumentChunkEntry {
        id: "c1".to_string(),
        document_id: "arch-guide".to_string(),
        chunk_index: 0,
        content: "Rust MCP server architecture notes.".to_string(),
        metadata: json!({ "file_path": "docs/MCP.md" }),
        content_hash: "hash-arch".to_string(),
        token_count: 10,
    }]));
    let catalog = Arc::new(InMemoryDocumentCatalog::new(vec!["arch-guide".to_string()]));
    let resources = Arc::new(KbDocumentResourceProvider::new(store).with_catalog(catalog));

    Arc::new(
        McpServer::new(
            ImplementationInfo::new("ai-mcp-compliance", "0.2.0"),
            registry,
        )
        .with_resources(resources)
        .with_require_initialized(require_initialized),
    )
}

#[tokio::test]
async fn rejects_uninitialized_requests_but_allows_ping() {
    let server = build_compliance_server(true);

    let ping = server
        .handle_request(JsonRpcRequest::request(RequestId::Number(1), "ping", None))
        .await
        .expect("ping returns response");
    assert_eq!(ping.result, Some(json!({})));

    for (idx, (method, params)) in [
        ("tools/list", None),
        (
            "tools/call",
            Some(json!({ "name": "parse_code_ast", "arguments": { "source": "fn a() {}", "language": "rust" } })),
        ),
        ("resources/list", None),
        (
            "resources/read",
            Some(json!({ "uri": "kb://documents/arch-guide" })),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let resp = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(idx as i64 + 10),
                method,
                params,
            ))
            .await
            .expect("uninitialized request returns error response");
        assert_eq!(resp.error.unwrap().code, SERVER_NOT_INITIALIZED);
    }

    let init = server
        .handle_request(JsonRpcRequest::request(
            RequestId::Number(99),
            "initialize",
            Some(json!({ "protocolVersion": MCP_PROTOCOL_VERSION })),
        ))
        .await
        .unwrap();
    assert!(init.error.is_none());
    assert!(server.is_initialized());
}

#[tokio::test]
async fn enforces_standard_jsonrpc_error_codes() {
    let server = build_compliance_server(false);

    // -32700 Parse error (id: null)
    let parse_err = server.handle_line("{not valid json").await.unwrap();
    assert!(parse_err.id.is_none());
    assert_eq!(parse_err.error.unwrap().code, PARSE_ERROR);

    // -32600 Invalid Request (wrong version & empty method)
    let bad_ver = server
        .handle_request(JsonRpcRequest {
            jsonrpc: "1.0".to_string(),
            id: Some(RequestId::Number(1)),
            method: "ping".to_string(),
            params: None,
        })
        .await
        .unwrap();
    assert_eq!(bad_ver.error.unwrap().code, INVALID_REQUEST);

    let blank_method = server
        .handle_request(JsonRpcRequest::request(RequestId::Number(2), "   ", None))
        .await
        .unwrap();
    assert_eq!(blank_method.error.unwrap().code, INVALID_REQUEST);

    // -32601 Method not found
    let missing_method = server
        .handle_request(JsonRpcRequest::request(
            RequestId::String("m-404".to_string()),
            "prompts/get",
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        missing_method.id,
        Some(RequestId::String("m-404".to_string()))
    );
    assert_eq!(missing_method.error.unwrap().code, METHOD_NOT_FOUND);

    // -32602 Invalid params across tools/call and resources/read
    for (method, params) in [
        ("tools/call", None),
        (
            "tools/call",
            Some(json!({ "name": "nonexistent_tool", "arguments": {} })),
        ),
        (
            "tools/call",
            Some(json!({ "name": "parse_code_ast", "arguments": {} })),
        ),
        ("resources/read", None),
        (
            "resources/read",
            Some(json!({ "uri": "http://example.com/bad" })),
        ),
        (
            "resources/read",
            Some(json!({ "uri": "kb://documents/does-not-exist" })),
        ),
    ] {
        let resp = server
            .handle_request(JsonRpcRequest::request(
                RequestId::Number(30),
                method,
                params,
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.error.as_ref().map(|e| e.code),
            Some(INVALID_PARAMS),
            "expected -32602 for {method}"
        );
    }
}

#[tokio::test]
async fn notifications_emit_no_response_frames() {
    let server = build_compliance_server(true);

    for method in [
        "notifications/initialized",
        "notifications/cancelled",
        "notifications/unknown_event",
    ] {
        assert!(
            server
                .handle_request(JsonRpcRequest::notification(method, Some(json!({}))))
                .await
                .is_none(),
            "notification '{method}' must never return a response"
        );
    }

    // Verify silence over actual stdio line framing
    let (mut client_in, server_in) = tokio::io::duplex(2048);
    let (server_out, client_out) = tokio::io::duplex(2048);
    let srv = Arc::clone(&server);
    let task = tokio::spawn(async move {
        serve_stdio(srv, BufReader::new(server_in), server_out)
            .await
            .unwrap();
    });

    for line in [
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": { "requestId": 1 } }),
        json!({ "jsonrpc": "2.0", "id": 7, "method": "ping" }),
    ] {
        client_in
            .write_all(format!("{}\n", serde_json::to_string(&line).unwrap()).as_bytes())
            .await
            .unwrap();
    }
    client_in.flush().await.unwrap();
    drop(client_in);

    let mut out_lines = BufReader::new(client_out).lines();
    let mut replies = Vec::new();
    while let Some(line) = out_lines.next_line().await.unwrap() {
        replies.push(serde_json::from_str::<Value>(&line).unwrap());
    }
    task.await.unwrap();

    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0]["id"], 7);
    assert_eq!(replies[0]["result"], json!({}));
}

#[tokio::test]
async fn handles_concurrent_requests_without_crosstalk() {
    let server = build_compliance_server(false);
    let mut set = JoinSet::new();

    for i in 0..32_i64 {
        let srv = Arc::clone(&server);
        set.spawn(async move {
            let (req, expected_tag) = match i % 3 {
                0 => (
                    JsonRpcRequest::request(
                        RequestId::Number(i),
                        "tools/call",
                        Some(json!({
                            "name": "parse_code_ast",
                            "arguments": {
                                "source": format!("pub fn fn_{i}() -> i32 {{ {i} }}"),
                                "language": "rust"
                            }
                        })),
                    ),
                    format!("fn_{i}"),
                ),
                1 => (
                    JsonRpcRequest::request(
                        RequestId::Number(i),
                        "resources/read",
                        Some(json!({ "uri": "kb://documents/arch-guide" })),
                    ),
                    "arch-guide".to_string(),
                ),
                _ => (
                    JsonRpcRequest::request(RequestId::Number(i), "ping", None),
                    "{}".to_string(),
                ),
            };

            let resp = srv.handle_request(req).await.expect("correlated response");
            (i, expected_tag, resp)
        });
    }

    let mut seen = 0;
    while let Some(joined) = set.join_next().await {
        let (expected_id, expected_tag, resp) = joined.unwrap();
        assert_eq!(resp.id, Some(RequestId::Number(expected_id)));
        assert!(resp.error.is_none());
        let serialized = serde_json::to_string(&resp.result.unwrap()).unwrap();
        assert!(
            serialized.contains(&expected_tag),
            "response {expected_id} missing '{expected_tag}': {serialized}"
        );
        seen += 1;
    }
    assert_eq!(seen, 32);
}
