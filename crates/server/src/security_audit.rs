use std::{
    net::{IpAddr, Ipv4Addr},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use ai_agent::{Tool, ToolExecutionError, ToolOutput, ToolRegistry, ToolRiskLevel, ToolSpec};
use ai_core::{
    AgentMessage, EmbeddingError, EmbeddingProvider, ModelSelection, ModelSelectionError,
    llm::{ChatMessage, ToolChatResponse, ToolChoice, ToolDefinition},
    provider::{BoxFuture, ModelProvider, TokenStream},
};
use ai_db::{ChunkRepository, EMBEDDING_DIMENSIONS, PgPool, TenantRepository, UserRecord};
use axum::{
    Router,
    body::Body,
    http::{Method, Request, StatusCode, header},
    response::Response,
};
use eventsource_stream::Eventsource;
use http_body_util::{BodyDataStream, BodyExt};
use serde_json::{Value, json};
use tokio_stream::StreamExt;
use tower::ServiceExt;
use uuid::Uuid;

use crate::{
    auth::issue_access_token,
    build_app,
    error::AppError,
    state::{AppConfig, AppState, EmbeddingConfig, RerankerConfig},
};

const JWT_SECRET: &str = "day-97-test-jwt-secret-with-at-least-32-bytes";
const DEV_JWT_SECRET: &str = "dev-insecure-jwt-secret-change-me-at-least-32-bytes";
const DOC_QUERY: &str = "heliotrope";
const ALPHA_DOC: &str = "The heliotrope roadmap contains alpha-only launch details.";
const BETA_DOC: &str = "The heliotrope roadmap contains beta-only support details.";
const MEMORY_FACT: &str = "I prefer the private heliotrope codename.";
const GUARDED_TOOL: &str = "audit_guarded_tool";
const REPLY: &str = "Deterministic audit reply.";

struct FixedEmbeddings;

impl EmbeddingProvider for FixedEmbeddings {
    fn provider_name(&self) -> &str {
        "audit"
    }

    fn model_name(&self) -> &str {
        "fixed"
    }

    fn dimensions(&self) -> usize {
        EMBEDDING_DIMENSIONS
    }

    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, EmbeddingError>> {
        Box::pin(async move {
            let mut vector = vec![0.0; EMBEDDING_DIMENSIONS];
            vector[0] = 1.0;
            Ok(vec![vector; texts.len()])
        })
    }
}

#[derive(Default)]
struct AuditModel {
    rag_prompts: Mutex<Vec<String>>,
    agent_prompts: Mutex<Vec<String>>,
}

impl ModelProvider for AuditModel {
    fn resolve_model(&self, _selection: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
        Ok("audit".to_string())
    }

    fn chat_completion<'a>(
        &'a self,
        _messages: &'a [ChatMessage<'a>],
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<String>> {
        Box::pin(async { Ok(REPLY.to_string()) })
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage<'a>],
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
        self.rag_prompts.lock().unwrap().push(
            messages
                .iter()
                .map(|message| message.content)
                .collect::<Vec<_>>()
                .join("\n"),
        );
        Box::pin(async { Ok(Box::pin(tokio_stream::once(Ok(REPLY.to_string()))) as TokenStream) })
    }

    fn structured_completion<'a>(
        &'a self,
        prompt: &'a str,
        _schema: &'a Value,
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<Value>> {
        Box::pin(async move {
            if prompt.contains(MEMORY_FACT) {
                return Ok(json!({"result": {"memories": [
                    {"kind": "preference", "content": MEMORY_FACT}
                ]}}));
            }
            Ok(json!({"result": {
                "plan_id": "audit-plan",
                "goal": "Run the guarded fixture",
                "steps": [{
                    "id": "guarded-step",
                    "title": "Run the guarded fixture",
                    "tool_name": GUARDED_TOOL,
                    "arguments": {},
                    "depends_on": [],
                    "read_only": false,
                    "done_criteria": "Fixture executed"
                }]
            }}))
        })
    }

    fn chat_with_tools<'a>(
        &'a self,
        messages: &'a [AgentMessage],
        _tools: &'a [ToolDefinition],
        _tool_choice: Option<&'a ToolChoice>,
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<ToolChatResponse>> {
        let prompt = serde_json::to_string(messages).unwrap();
        let answer = if prompt.contains(MEMORY_FACT) {
            MEMORY_FACT
        } else {
            REPLY
        };
        self.agent_prompts.lock().unwrap().push(prompt);
        Box::pin(async move {
            Ok(ToolChatResponse {
                content: Some(answer.to_string()),
                tool_calls: Vec::new(),
                finish_reason: Some("stop".to_string()),
            })
        })
    }
}

struct CountingTool {
    spec: ToolSpec,
    calls: Arc<AtomicUsize>,
}

impl Tool for CountingTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn execute(&self, _args: Value) -> BoxFuture<'_, Result<ToolOutput, ToolExecutionError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("Fixture executed"))
        })
    }
}

fn audit_config() -> AppConfig {
    AppConfig {
        app_env: "development".to_string(),
        host: IpAddr::V4(Ipv4Addr::LOCALHOST),
        port: 0,
        run_migrations: false,
        shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
        cors_allow_origins: Vec::new(),
        llm_api_base: "http://127.0.0.1:1".to_string(),
        llm_api_key: String::new(),
        llm_model: "audit".to_string(),
        llm_reasoning_model: None,
        llm_reasoning_api_base: None,
        llm_reasoning_api_key: None,
        mcp_auth_token: None,
        jwt_secret: Some(JWT_SECRET.to_string()),
        jwt_ttl_secs: 3600,
        auth_required: true,
        embedding: EmbeddingConfig::default(),
        semantic_cache: crate::state::SemanticCacheConfig::default(),
        reranker: RerankerConfig::default(),
        rate_limit: crate::rate_limit::RateLimitConfig::default(),
        billing: crate::state::BillingConfig::default(),
        telemetry: crate::telemetry::TelemetryConfig::default(),
        database_url: String::new(),
        config_errors: Vec::new(),
    }
}

fn audit_state(pool: PgPool, config: AppConfig, model: Arc<AuditModel>) -> AppState {
    AppState::with_provider(config, pool, model).with_embedding_provider(Arc::new(FixedEmbeddings))
}

enum Credential {
    Jwt(String),
    ApiKey(String),
}

impl Credential {
    fn for_user(config: &AppConfig, user: &UserRecord) -> Self {
        Self::Jwt(issue_access_token(config, user).unwrap().0)
    }

    fn api_key(response: &Value) -> Self {
        Self::ApiKey(response["api_key"].as_str().unwrap().to_string())
    }
}

async fn send(
    app: &Router,
    method: Method,
    path: &str,
    credential: Option<&Credential>,
    payload: Option<Value>,
    expected: StatusCode,
) -> Response {
    let mut request = Request::builder().method(method.clone()).uri(path);
    request = match credential {
        Some(Credential::Jwt(token)) => {
            request.header(header::AUTHORIZATION, format!("Bearer {token}"))
        }
        Some(Credential::ApiKey(key)) => request.header("x-api-key", key),
        None => request,
    };
    let body = match payload {
        Some(payload) => {
            request = request.header(header::CONTENT_TYPE, "application/json");
            Body::from(payload.to_string())
        }
        None => Body::empty(),
    };
    let response = app
        .clone()
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap();
    if response.status() != expected {
        let actual = response.status();
        let body = tokio::time::timeout(Duration::from_secs(5), response.into_body().collect())
            .await
            .ok()
            .and_then(Result::ok)
            .map(|body| body.to_bytes())
            .unwrap_or_default();
        panic!(
            "{method} {path}: expected {expected}, got {actual}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    response
}

async fn json_body(response: Response) -> Value {
    let body = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&body).unwrap()
}

async fn get_json(app: &Router, path: &str, credential: &Credential) -> Value {
    json_body(
        send(
            app,
            Method::GET,
            path,
            Some(credential),
            None,
            StatusCode::OK,
        )
        .await,
    )
    .await
}

async fn post_json(
    app: &Router,
    path: &str,
    credential: &Credential,
    payload: Value,
    expected: StatusCode,
) -> Value {
    json_body(
        send(
            app,
            Method::POST,
            path,
            Some(credential),
            Some(payload),
            expected,
        )
        .await,
    )
    .await
}

async fn sse_events(response: Response) -> Vec<(String, Value)> {
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    tokio::time::timeout(Duration::from_secs(20), async {
        let mut stream = BodyDataStream::new(response.into_body()).eventsource();
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            let event = event.unwrap();
            assert_ne!(event.event, "error", "{}", event.data);
            events.push((event.event, serde_json::from_str(&event.data).unwrap()));
        }
        assert_eq!(events.last().map(|(name, _)| name.as_str()), Some("done"));
        events
    })
    .await
    .expect("SSE response did not finish")
}

fn event_payload<'a>(events: &'a [(String, Value)], event: &str) -> &'a Value {
    &events.iter().find(|(name, _)| name == event).unwrap().1
}

async fn create_owner(pool: &PgPool, slug: &str) -> UserRecord {
    TenantRepository::create_tenant_with_owner(
        pool,
        slug,
        slug,
        &format!("owner@{slug}.test"),
        "unused-test-password-hash",
        ai_db::DEFAULT_FREE_STARTER_TOKENS,
    )
    .await
    .unwrap()
    .user
}

struct AuditFixture {
    app: Router,
    model: Arc<AuditModel>,
    alpha: UserRecord,
    alpha_jwt: Credential,
    beta: UserRecord,
    beta_jwt: Credential,
    beta_key: Credential,
}

impl AuditFixture {
    async fn new(pool: &PgPool, tools: Option<ToolRegistry>) -> Self {
        let config = audit_config();
        let alpha = create_owner(pool, "audit-alpha").await;
        let beta = create_owner(pool, "audit-beta").await;
        let alpha_jwt = Credential::for_user(&config, &alpha);
        let beta_jwt = Credential::for_user(&config, &beta);
        let model = Arc::new(AuditModel::default());
        let mut state = audit_state(pool.clone(), config, Arc::clone(&model));
        if let Some(tools) = tools {
            state = state.with_agent_tools(tools);
        }
        let app = build_app(state);
        let beta_key = Credential::api_key(&create_api_key(&app, &beta_jwt).await);
        Self {
            app,
            model,
            alpha,
            alpha_jwt,
            beta,
            beta_jwt,
            beta_key,
        }
    }

    fn beta_credentials(&self) -> [&Credential; 2] {
        [&self.beta_jwt, &self.beta_key]
    }
}

async fn create_api_key(app: &Router, owner: &Credential) -> Value {
    post_json(
        app,
        "/api/auth/api-keys",
        owner,
        json!({"name": "audit key"}),
        StatusCode::CREATED,
    )
    .await
}

async fn ingest(app: &Router, owner: &Credential, doc_id: &str, content: &str) {
    let result = post_json(
        app,
        "/api/documents/ingest",
        owner,
        json!({
            "document_id": doc_id, "filename": "roadmap.md", "content": content,
            "min_chunk_tokens": 1
        }),
        StatusCode::OK,
    )
    .await;
    assert!(result["total_chunks"].as_u64().unwrap() > 0);
}

async fn search(
    app: &Router,
    credential: &Credential,
    path: &str,
    document_id: Option<&str>,
) -> Value {
    let result = post_json(
        app,
        path,
        credential,
        json!({
            "query": DOC_QUERY, "document_id": document_id
        }),
        StatusCode::OK,
    )
    .await;
    assert!(result["vector_error"].is_null(), "{result}");
    assert!(result["keyword_error"].is_null(), "{result}");
    result
}

fn assert_document_hit(result: &Value, doc_id: &str, content: &str) {
    let hits = result["hits"].as_array().unwrap();
    assert!(
        hits.iter().any(|hit| {
            let chunk = hit.get("chunk").unwrap_or(hit);
            chunk["document_id"] == doc_id && chunk["content"].as_str().unwrap().contains(content)
        }),
        "missing expected hit: {result}"
    );
}

fn mcp_payload(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
}

async fn mcp_call(app: &Router, credential: &Credential, method: &str, params: Value) -> Value {
    let result = post_json(
        app,
        "/mcp",
        credential,
        mcp_payload(method, params),
        StatusCode::OK,
    )
    .await;
    assert_eq!(result["id"], 1);
    result
}

async fn mcp_search(app: &Router, credential: &Credential) -> Value {
    let response = mcp_call(
        app,
        credential,
        "tools/call",
        json!({
            "name": "rag_hybrid_search", "arguments": {"query": DOC_QUERY}
        }),
    )
    .await;
    assert!(response["error"].is_null(), "{response}");
    assert_ne!(response["result"]["isError"], true, "{response}");
    let result: Value =
        serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(result.get("degraded_channels").is_none(), "{result}");
    result
}

#[sqlx::test(migrations = "../../migrations")]
async fn conversation_messages_and_stream_are_tenant_scoped(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let owner = &fixture.alpha_jwt;
    let conversation = post_json(
        app,
        "/api/conversations",
        owner,
        json!({"title": "Alpha private conversation"}),
        StatusCode::CREATED,
    )
    .await;
    let id = conversation["id"].as_str().unwrap();
    let base = format!("/api/conversations/{id}");
    let messages = format!("{base}/messages");
    let chat = format!("{base}/chat");
    let stream = format!("{chat}/stream");
    post_json(
        app,
        &chat,
        owner,
        json!({"prompt": "Alpha-only conversation message"}),
        StatusCode::OK,
    )
    .await;
    let before = get_json(app, &messages, owner).await;
    assert_eq!(before.as_array().unwrap().len(), 2);
    assert!(
        before
            .to_string()
            .contains("Alpha-only conversation message")
    );

    for credential in fixture.beta_credentials() {
        for (method, path, payload) in [
            (Method::GET, &messages, None),
            (Method::POST, &chat, Some(json!({"prompt": "Beta chat"}))),
            (
                Method::POST,
                &stream,
                Some(json!({"prompt": "Beta stream"})),
            ),
            (Method::DELETE, &base, None),
        ] {
            let result = json_body(
                send(
                    app,
                    method,
                    path,
                    Some(credential),
                    payload,
                    StatusCode::NOT_FOUND,
                )
                .await,
            )
            .await;
            assert!(
                !result
                    .to_string()
                    .contains("Alpha-only conversation message")
            );
        }
        assert_eq!(
            get_json(app, "/api/conversations", credential).await,
            json!([])
        );
    }

    let list = get_json(app, "/api/conversations", owner).await;
    assert_eq!(list[0]["id"], id);
    assert_eq!(get_json(app, &messages, owner).await, before);
}

#[sqlx::test(migrations = "../../migrations")]
async fn document_delete_checks_role_and_preserves_same_id_in_other_tenants(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let doc_id = "confidential/roadmap.md";
    let path = format!("/api/documents/{doc_id}");
    ingest(app, &fixture.alpha_jwt, doc_id, ALPHA_DOC).await;
    let original = ChunkRepository::list_chunks_by_document(&pool, fixture.alpha.tenant_id, doc_id)
        .await
        .unwrap();
    assert!(!original.is_empty());

    let member = TenantRepository::add_user_to_tenant(
        &pool,
        fixture.alpha.tenant_id,
        "member@audit-alpha.test",
        "unused-test-password-hash",
        "member",
    )
    .await
    .unwrap();
    let member_jwt = Credential::for_user(&audit_config(), &member);
    send(
        app,
        Method::DELETE,
        &path,
        Some(&member_jwt),
        None,
        StatusCode::FORBIDDEN,
    )
    .await;
    for credential in fixture.beta_credentials() {
        send(
            app,
            Method::DELETE,
            &path,
            Some(credential),
            None,
            StatusCode::NOT_FOUND,
        )
        .await;
    }
    send(
        app,
        Method::DELETE,
        "/api/documents/%20%20",
        Some(&fixture.alpha_jwt),
        None,
        StatusCode::BAD_REQUEST,
    )
    .await;

    let search_path = "/api/search/hybrid";
    let alpha_hit = search(app, &fixture.alpha_jwt, search_path, Some(doc_id)).await;
    assert_document_hit(&alpha_hit, doc_id, ALPHA_DOC);

    ingest(app, &fixture.beta_jwt, doc_id, BETA_DOC).await;
    let after = ChunkRepository::list_chunks_by_document(&pool, fixture.alpha.tenant_id, doc_id)
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(after).unwrap(),
        serde_json::to_value(original).unwrap()
    );
    let alpha_hit = search(app, &fixture.alpha_jwt, search_path, Some(doc_id)).await;
    assert_document_hit(&alpha_hit, doc_id, ALPHA_DOC);
    assert!(!alpha_hit.to_string().contains(BETA_DOC));

    send(
        app,
        Method::DELETE,
        &path,
        Some(&fixture.alpha_jwt),
        None,
        StatusCode::NO_CONTENT,
    )
    .await;
    assert!(
        ChunkRepository::list_chunks_by_document(&pool, fixture.alpha.tenant_id, doc_id)
            .await
            .unwrap()
            .is_empty()
    );
    let beta_hit = search(app, &fixture.beta_key, search_path, Some(doc_id)).await;
    assert_document_hit(&beta_hit, doc_id, BETA_DOC);
    assert!(!beta_hit.to_string().contains(ALPHA_DOC));
}

#[tokio::test]
async fn document_delete_route_preserves_static_post_routes() {
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://test:test@127.0.0.1:1/test")
        .unwrap();
    let mut config = audit_config();
    config.auth_required = false;
    let app = build_app(audit_state(pool, config, Arc::new(AuditModel::default())));
    let document = json!({"filename": "test.md", "content": ALPHA_DOC});
    for (path, payload, response_field) in [
        ("/api/documents/parse", document.clone(), "document"),
        ("/api/documents/chunk", document.clone(), "chunks"),
        (
            "/api/documents/parse-batch",
            json!({"files": [document]}),
            "parsed",
        ),
    ] {
        let result = json_body(
            send(
                &app,
                Method::POST,
                path,
                None,
                Some(payload),
                StatusCode::OK,
            )
            .await,
        )
        .await;
        assert!(!result[response_field].is_null(), "{result}");
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn search_and_rag_never_retrieve_another_tenants_corpus(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let doc_id = "alpha-search-corpus";
    ingest(app, &fixture.alpha_jwt, doc_id, ALPHA_DOC).await;

    for path in ["/api/search/vector", "/api/search/hybrid"] {
        for filter in [None, Some(doc_id)] {
            let own = search(app, &fixture.alpha_jwt, path, filter).await;
            assert_document_hit(&own, doc_id, ALPHA_DOC);
            if path.ends_with("hybrid") {
                assert!(own["keyword_candidate_count"].as_u64().unwrap() > 0);
                assert!(own["vector_candidate_count"].as_u64().unwrap() > 0);
            }
            for credential in fixture.beta_credentials() {
                let result = search(app, credential, path, filter).await;
                assert_eq!(result["hits"], json!([]), "{result}");
            }
        }
    }

    for (credential, own_corpus) in [
        (&fixture.alpha_jwt, true),
        (&fixture.beta_jwt, false),
        (&fixture.beta_key, false),
    ] {
        let events = sse_events(
            send(
                app,
                Method::POST,
                "/api/chat/rag/stream",
                Some(credential),
                // Exercise retrieval and capture a fresh upstream prompt for each credential.
                Some(json!({"prompt": format!("Tell me about {DOC_QUERY}"), "use_cache": false})),
                StatusCode::OK,
            )
            .await,
        )
        .await;
        let citations = &event_payload(&events, "citations")["citations"];
        assert_eq!(&event_payload(&events, "done")["citations"], citations);
        if own_corpus {
            assert_eq!(citations[0]["document_id"], doc_id);
        } else {
            assert_eq!(citations, &json!([]));
            assert!(!serde_json::to_string(&events).unwrap().contains(ALPHA_DOC));
        }
        let prompts = fixture.model.rag_prompts.lock().unwrap();
        assert_eq!(prompts.last().unwrap().contains(ALPHA_DOC), own_corpus);
    }
}

#[tokio::test]
async fn mcp_requires_credentials_in_development() {
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://test:test@127.0.0.1:1/test")
        .unwrap();
    let app = build_app(audit_state(
        pool,
        audit_config(),
        Arc::new(AuditModel::default()),
    ));
    send(
        &app,
        Method::POST,
        "/mcp",
        None,
        Some(mcp_payload("ping", json!({}))),
        StatusCode::UNAUTHORIZED,
    )
    .await;
    send(
        &app,
        Method::GET,
        "/mcp",
        None,
        None,
        StatusCode::UNAUTHORIZED,
    )
    .await;
}

#[sqlx::test(migrations = "../../migrations")]
async fn mcp_scopes_resources_and_search(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let doc_id = "alpha-mcp-corpus";
    let uri = format!("kb://documents/{doc_id}");
    ingest(app, &fixture.alpha_jwt, doc_id, ALPHA_DOC).await;

    for credential in fixture.beta_credentials() {
        let list = mcp_call(app, credential, "resources/list", json!({})).await;
        assert_eq!(list["result"]["resources"], json!([]));
        let result = mcp_call(app, credential, "resources/read", json!({"uri": uri})).await;
        assert_eq!(result["error"]["code"], -32602);
        assert!(result["result"].is_null());
        assert!(!result.to_string().contains(ALPHA_DOC));
        let hits = mcp_search(app, credential).await;
        assert_eq!(hits["total_hits"], 0);
        assert_eq!(hits["hits"], json!([]));
    }

    let list = mcp_call(app, &fixture.alpha_jwt, "resources/list", json!({})).await;
    assert_eq!(list["result"]["resources"][0]["uri"], uri);
    let own = mcp_call(
        app,
        &fixture.alpha_jwt,
        "resources/read",
        json!({"uri": uri}),
    )
    .await;
    let content = &own["result"]["contents"][0];
    assert_eq!(content["uri"], uri);
    assert!(content["text"].as_str().unwrap().contains(ALPHA_DOC));
    assert_document_hit(
        &mcp_search(app, &fixture.alpha_jwt).await,
        doc_id,
        ALPHA_DOC,
    );
}

#[sqlx::test(migrations = "../../migrations")]
async fn hitl_decisions_only_run_the_guarded_fixture_for_its_owner(pool: PgPool) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .register(Arc::new(CountingTool {
            spec: ToolSpec {
                name: GUARDED_TOOL.to_string(),
                description: "Increment a test-local counter".to_string(),
                parameters_schema: json!({"type": "object"}),
                risk_level: ToolRiskLevel::RequiresApproval,
            },
            calls: Arc::clone(&calls),
        }))
        .unwrap();
    let fixture = AuditFixture::new(&pool, Some(tools)).await;
    let app = &fixture.app;
    let owner = &fixture.alpha_jwt;
    for (decision, final_status, executed) in [("reject", "failed", 0), ("approve", "completed", 1)]
    {
        let paused = post_json(
            app,
            "/api/agent/runs",
            owner,
            json!({"goal": "Run the guarded fixture"}),
            StatusCode::OK,
        )
        .await;
        assert_eq!(paused["run"]["status"], "awaiting_approval");
        let run_id = paused["run"]["id"].as_str().unwrap();
        let approval_id = paused["pending_approval"]["id"].as_str().unwrap();
        let run_path = format!("/api/agent/runs/{run_id}");
        for credential in fixture.beta_credentials() {
            send(
                app,
                Method::GET,
                &run_path,
                Some(credential),
                None,
                StatusCode::NOT_FOUND,
            )
            .await;
            for action in ["approve", "reject"] {
                for payload in [json!({"approval_id": approval_id}), json!({})] {
                    send(
                        app,
                        Method::POST,
                        &format!("{run_path}/{action}"),
                        Some(credential),
                        Some(payload),
                        StatusCode::NOT_FOUND,
                    )
                    .await;
                }
            }
        }
        let after = get_json(app, &run_path, owner).await;
        assert_eq!(after["run"]["status"], "awaiting_approval");
        assert_eq!(after["pending_approval"]["id"], approval_id);
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let resolved = post_json(
            app,
            &format!("{run_path}/{decision}"),
            owner,
            json!({"approval_id": approval_id}),
            StatusCode::OK,
        )
        .await;
        assert_eq!(resolved["run"]["status"], final_status);
        assert!(resolved["pending_approval"].is_null());
        assert_eq!(calls.load(Ordering::SeqCst), executed);
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn agent_memory_is_tenant_scoped_even_with_identical_keys(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let path = "/api/agent/chat/stream";
    let key = Uuid::new_v4();
    let save = send(
        app,
        Method::POST,
        path,
        Some(&fixture.alpha_jwt),
        Some(json!({"prompt": MEMORY_FACT, "memory": {"key": key, "remember": true}})),
        StatusCode::OK,
    )
    .await;
    sse_events(save).await;

    let archived: Vec<(Uuid, String)> =
        sqlx::query_as("SELECT tenant_id, content FROM user_memories")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(
        archived,
        vec![(fixture.alpha.tenant_id, MEMORY_FACT.to_string())]
    );

    for (credential, has_memory) in [
        (&fixture.alpha_jwt, true),
        (&fixture.beta_jwt, false),
        (&fixture.beta_key, false),
    ] {
        let events = sse_events(
            send(
                app,
                Method::POST,
                path,
                Some(credential),
                Some(json!({"prompt": "What codename do I prefer?", "memory": {"key": key}})),
                StatusCode::OK,
            )
            .await,
        )
        .await;
        assert_eq!(
            event_payload(&events, "delta"),
            if has_memory { MEMORY_FACT } else { REPLY }
        );
        let prompts = fixture.model.agent_prompts.lock().unwrap();
        assert_eq!(prompts.last().unwrap().contains(MEMORY_FACT), has_memory);
    }
}

#[sqlx::test(migrations = "../../migrations")]
async fn api_keys_and_members_are_tenant_scoped_and_revocation_is_immediate(pool: PgPool) {
    let fixture = AuditFixture::new(&pool, None).await;
    let app = &fixture.app;
    let owner = &fixture.alpha_jwt;
    let key = create_api_key(app, owner).await;
    let key_id = key["key"]["id"].as_str().unwrap();
    let credential = Credential::api_key(&key);
    let revoke_path = format!("/api/auth/api-keys/{key_id}");
    let members_path = "/api/auth/members";
    let member = TenantRepository::add_user_to_tenant(
        &pool,
        fixture.alpha.tenant_id,
        "member@audit-alpha.test",
        "unused-test-password-hash",
        "member",
    )
    .await
    .unwrap();

    let own_members = get_json(app, members_path, owner).await;
    assert!(
        own_members
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["id"] == json!(member.id))
    );
    for beta in fixture.beta_credentials() {
        let members = get_json(app, members_path, beta).await;
        let members = members.as_array().unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0]["id"], json!(fixture.beta.id));
        let keys = get_json(app, "/api/auth/api-keys", beta).await;
        assert!(
            keys.as_array()
                .unwrap()
                .iter()
                .all(|row| row["id"] != key_id)
        );
        send(
            app,
            Method::DELETE,
            &revoke_path,
            Some(beta),
            None,
            StatusCode::NOT_FOUND,
        )
        .await;
    }

    let endpoints = [
        (Method::GET, "/api/conversations", None),
        (Method::GET, "/api/auth/me", None),
        (Method::POST, "/mcp", Some(mcp_payload("ping", json!({})))),
    ];
    for (method, path, payload) in &endpoints {
        send(
            app,
            method.clone(),
            path,
            Some(&credential),
            payload.clone(),
            StatusCode::OK,
        )
        .await;
    }
    send(
        app,
        Method::DELETE,
        &revoke_path,
        Some(owner),
        None,
        StatusCode::NO_CONTENT,
    )
    .await;
    for (method, path, payload) in endpoints {
        send(
            app,
            method,
            path,
            Some(&credential),
            payload,
            StatusCode::UNAUTHORIZED,
        )
        .await;
    }
}

async fn signup_counts(pool: &PgPool) -> (i64, i64, i64) {
    sqlx::query_as("SELECT (SELECT COUNT(*) FROM tenants), (SELECT COUNT(*) FROM users), (SELECT COUNT(*) FROM token_ledger)")
        .fetch_one(pool).await.unwrap()
}

#[sqlx::test(migrations = "../../migrations")]
async fn production_rejects_bad_jwt_config_before_registration_or_login(pool: PgPool) {
    let owner = create_owner(&pool, "audit-production").await;
    let fallback = Credential::for_user(
        &AppConfig {
            jwt_secret: Some(DEV_JWT_SECRET.to_string()),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            ..audit_config()
        },
        &owner,
    );
    let before = signup_counts(&pool).await;
    let production_config = AppConfig {
        app_env: "production".to_string(),
        billing: crate::state::BillingConfig::default(),
        telemetry: crate::telemetry::TelemetryConfig::default(),
        ..audit_config()
    };
    assert!(production_config.is_production());

    for secret in [None, Some("too-short-secret")] {
        let config = AppConfig {
            app_env: production_config.app_env.clone(),
            jwt_secret: secret.map(str::to_string),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            ..audit_config()
        };
        assert!(matches!(
            config.effective_jwt_secret(),
            Err(AppError::ServiceUnavailable(_))
        ));
        let app = build_app(audit_state(
            pool.clone(),
            config,
            Arc::new(AuditModel::default()),
        ));
        for (method, path, payload) in [
            (Method::GET, "/api/conversations", None),
            (
                Method::POST,
                "/api/documents/ingest",
                Some(json!({"document_id": "audit", "filename": "audit.md", "content": ALPHA_DOC})),
            ),
            (
                Method::POST,
                "/api/search/hybrid",
                Some(json!({"query": DOC_QUERY})),
            ),
            (
                Method::POST,
                "/api/agent/runs",
                Some(json!({"goal": "Run the fixture"})),
            ),
            (Method::GET, "/api/auth/me", None),
            (Method::GET, "/api/auth/api-keys", None),
        ] {
            send(&app, method, path, None, payload, StatusCode::UNAUTHORIZED).await;
        }
        send(
            &app,
            Method::POST,
            "/mcp",
            None,
            Some(mcp_payload("ping", json!({}))),
            StatusCode::SERVICE_UNAVAILABLE,
        )
        .await;
        send(
            &app,
            Method::POST,
            "/api/auth/register",
            None,
            Some(json!({
                "email": "new@audit.test", "password": "valid-test-password", "slug": "audit-new"
            })),
            StatusCode::SERVICE_UNAVAILABLE,
        )
        .await;
        assert_eq!(signup_counts(&pool).await, before);
        send(
            &app,
            Method::POST,
            "/api/auth/login",
            None,
            Some(json!({
                "email": owner.email, "password": "valid-test-password"
            })),
            StatusCode::SERVICE_UNAVAILABLE,
        )
        .await;
        assert_eq!(signup_counts(&pool).await, before);
        send(
            &app,
            Method::GET,
            "/api/auth/me",
            Some(&fallback),
            None,
            StatusCode::SERVICE_UNAVAILABLE,
        )
        .await;
    }

    let valid = Credential::for_user(&production_config, &owner);
    let app = build_app(audit_state(
        pool,
        production_config,
        Arc::new(AuditModel::default()),
    ));
    send(
        &app,
        Method::GET,
        "/api/auth/me",
        Some(&fallback),
        None,
        StatusCode::UNAUTHORIZED,
    )
    .await;
    assert_eq!(
        get_json(&app, "/api/auth/me", &valid).await["tenant"]["id"],
        json!(owner.tenant_id)
    );
}
