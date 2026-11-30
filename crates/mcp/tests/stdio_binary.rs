use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn ai_mcp_stdio_binary_handles_handshake_ping_list_and_call_cleanly() {
    let bin = env!("CARGO_BIN_EXE_ai-mcp-stdio");
    let mut child = Command::new(bin)
        .env("RUST_LOG", "debug")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ai-mcp-stdio binary");

    {
        let mut stdin = child.stdin.take().expect("piped stdin");
        let lines = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": { "name": "cargo-test", "version": "0.1" }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "ping"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/list"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "parse_code_ast",
                    "arguments": {
                        "source": "pub fn mcp_ready() -> bool { true }",
                        "language": "rust"
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "chunk_document",
                    "arguments": {
                        "filename": "guide.md",
                        "content": "# MCP Guide\n\nStdio transport writes JSON-RPC to stdout."
                    }
                }
            }),
        ];
        for line in lines {
            writeln!(stdin, "{}", serde_json::to_string(&line).unwrap()).unwrap();
        }
        stdin.flush().unwrap();
    } // drop stdin to signal EOF

    let output = child.wait_with_output().expect("wait for ai-mcp-stdio");
    assert!(
        output.status.success(),
        "ai-mcp-stdio exited with {:?}, stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_str = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    let parsed_lines: Vec<Value> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str::<Value>(l).expect("every stdout line must be valid JSON-RPC")
        })
        .collect();

    assert_eq!(parsed_lines.len(), 5);
    assert_eq!(parsed_lines[0]["id"], 1);
    assert_eq!(
        parsed_lines[0]["result"]["serverInfo"]["name"],
        "ai-mcp-stdio"
    );
    assert_eq!(parsed_lines[1]["id"], 2);
    assert_eq!(parsed_lines[1]["result"], json!({}));
    assert_eq!(parsed_lines[2]["id"], 3);
    let tool_names: Vec<&str> = parsed_lines[2]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(tool_names, vec!["parse_code_ast", "chunk_document"]);

    assert_eq!(parsed_lines[3]["id"], 4);
    let ast_text = parsed_lines[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(ast_text.contains("mcp_ready"));

    assert_eq!(parsed_lines[4]["id"], 5);
    let chunk_text = parsed_lines[4]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(chunk_text.contains("MCP Guide"));
}
