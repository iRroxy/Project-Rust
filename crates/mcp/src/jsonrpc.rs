use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Required JSON-RPC protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Standard JSON-RPC 2.0 & MCP lifecycle error codes.
pub const PARSE_ERROR: i32 = -32700;
pub const INVALID_REQUEST: i32 = -32600;
pub const METHOD_NOT_FOUND: i32 = -32601;
pub const INVALID_PARAMS: i32 = -32602;
pub const INTERNAL_ERROR: i32 = -32603;
pub const SERVER_NOT_INITIALIZED: i32 = -32002;

/// JSON-RPC 2.0 request/response correlation identifier (integer or string).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Number(i64),
    String(String),
}

/// JSON-RPC 2.0 request or notification object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<RequestId>,
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

impl JsonRpcRequest {
    /// Construct a request expecting a correlated response with `id`.
    pub fn request(id: RequestId, method: impl Into<String>, params: Option<Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id: Some(id),
            method: method.into(),
            params,
        }
    }

    /// Construct a fire-and-forget notification (`id == None`).
    pub fn notification(method: impl Into<String>, params: Option<Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id: None,
            method: method.into(),
            params,
        }
    }

    /// Returns `true` when this message omits `id` and must not receive a JSON-RPC response.
    pub fn is_notification(&self) -> bool {
        self.id.is_none()
    }

    /// Validate JSON-RPC 2.0 version and non-empty method name.
    pub fn validate_envelope(&self) -> Result<(), JsonRpcError> {
        if self.jsonrpc != JSONRPC_VERSION {
            return Err(JsonRpcError::invalid_request(format!(
                "unsupported jsonrpc version '{}', expected '{JSONRPC_VERSION}'",
                self.jsonrpc
            )));
        }
        if self.method.trim().is_empty() {
            return Err(JsonRpcError::invalid_request(
                "jsonrpc method must be a non-empty string",
            ));
        }
        Ok(())
    }
}

/// Structured JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcError {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    pub fn parse_error(message: impl Into<String>) -> Self {
        Self::new(PARSE_ERROR, message)
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(INVALID_REQUEST, message)
    }

    pub fn method_not_found(method: impl AsRef<str>) -> Self {
        Self::new(
            METHOD_NOT_FOUND,
            format!("method not found: '{}'", method.as_ref()),
        )
    }

    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(INVALID_PARAMS, message)
    }

    pub fn internal_error(message: impl Into<String>) -> Self {
        Self::new(INTERNAL_ERROR, message)
    }

    pub fn not_initialized() -> Self {
        Self::new(
            SERVER_NOT_INITIALIZED,
            "server has not been initialized; call 'initialize' first",
        )
    }
}

/// JSON-RPC 2.0 response envelope containing either `result` or `error`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Option<RequestId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn success(id: Option<RequestId>, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn error(id: Option<RequestId>, error: JsonRpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serializes_and_deserializes_requests_notifications_and_ids() {
        let num_req = JsonRpcRequest::request(RequestId::Number(1), "ping", None);
        let num_json = serde_json::to_value(&num_req).unwrap();
        assert_eq!(
            num_json,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" })
        );
        assert!(!num_req.is_notification());

        let str_req = JsonRpcRequest::request(
            RequestId::String("req-abc".to_string()),
            "tools/list",
            Some(json!({})),
        );
        let decoded: JsonRpcRequest =
            serde_json::from_value(serde_json::to_value(&str_req).unwrap()).unwrap();
        assert_eq!(decoded, str_req);

        let note = JsonRpcRequest::notification("notifications/initialized", None);
        let note_json = serde_json::to_value(&note).unwrap();
        assert!(note.is_notification());
        assert!(note_json.get("id").is_none());
    }

    #[test]
    fn validates_envelope_and_serializes_standard_error_codes() {
        let bad_ver = JsonRpcRequest {
            jsonrpc: "1.0".to_string(),
            id: Some(RequestId::Number(1)),
            method: "ping".to_string(),
            params: None,
        };
        assert_eq!(
            bad_ver.validate_envelope().unwrap_err().code,
            INVALID_REQUEST
        );

        let blank_method = JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id: Some(RequestId::Number(2)),
            method: "  ".to_string(),
            params: None,
        };
        assert_eq!(
            blank_method.validate_envelope().unwrap_err().code,
            INVALID_REQUEST
        );

        assert_eq!(JsonRpcError::parse_error("bad json").code, -32700);
        assert_eq!(JsonRpcError::invalid_request("bad req").code, -32600);
        assert_eq!(JsonRpcError::method_not_found("foo").code, -32601);
        assert_eq!(JsonRpcError::invalid_params("missing").code, -32602);
        assert_eq!(JsonRpcError::internal_error("boom").code, -32603);
        assert_eq!(JsonRpcError::not_initialized().code, -32002);

        let resp = JsonRpcResponse::error(
            None,
            JsonRpcError::parse_error("unexpected EOF").with_data(json!({ "line": 1 })),
        );
        let val = serde_json::to_value(&resp).unwrap();
        assert_eq!(val["jsonrpc"], "2.0");
        assert!(val["id"].is_null());
        assert!(val.get("result").is_none());
        assert_eq!(val["error"]["code"], -32700);
        assert_eq!(val["error"]["data"]["line"], 1);
    }
}
