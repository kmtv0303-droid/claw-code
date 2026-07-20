//! Streamable-HTTP transport for MCP servers.
//!
//! Implements the client half of the MCP "Streamable HTTP" transport: each
//! JSON-RPC message is POSTed to the server's single endpoint URL, and the
//! reply is read either as a single `application/json` body or as a
//! `text/event-stream` (SSE) body carrying the matching JSON-RPC response.
//!
//! [`McpHttpConnection`] mirrors the typed request surface of
//! [`crate::mcp_stdio::McpStdioProcess`] (`initialize` / `list_tools` /
//! `call_tool` / `list_resources` / `read_resource`), returning the same
//! `io::Result<JsonRpcResponse<T>>` shapes so the shared `McpServerManager`
//! glue drives both transports without special-casing.

use std::collections::BTreeMap;
use std::io;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::mcp_client::McpRemoteTransport;
use crate::mcp_stdio::{
    JsonRpcId, JsonRpcRequest, JsonRpcResponse, McpInitializeParams, McpInitializeResult,
    McpListResourcesParams, McpListResourcesResult, McpListToolsParams, McpListToolsResult,
    McpReadResourceParams, McpReadResourceResult, McpToolCallParams, McpToolCallResult,
};

const SESSION_HEADER: &str = "Mcp-Session-Id";

/// Build a `reqwest::Client` for MCP HTTP traffic.
///
/// Honours the standard `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` environment
/// variables (mirroring `api::http_client`) and, when present, adds the
/// environment CA bundle (`SSL_CERT_FILE`, falling back to the agent proxy
/// bundle at `/root/.ccr/ca-bundle.crt`) as an extra trust root so HTTPS MCP
/// endpoints reached through an intercepting proxy validate. Missing proxy or
/// CA configuration is non-fatal — the client falls back to defaults.
pub fn build_mcp_http_client() -> io::Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .no_proxy()
        .user_agent(concat!("claw-runtime-mcp/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30));

    let no_proxy = env_first(&["NO_PROXY", "no_proxy"])
        .and_then(|value| reqwest::NoProxy::from_string(&value));

    if let Some(url) = env_first(&["HTTPS_PROXY", "https_proxy"]) {
        let mut proxy = reqwest::Proxy::https(&url).map_err(io::Error::other)?;
        if let Some(filter) = no_proxy.clone() {
            proxy = proxy.no_proxy(Some(filter));
        }
        builder = builder.proxy(proxy);
    }
    if let Some(url) = env_first(&["HTTP_PROXY", "http_proxy"]) {
        let mut proxy = reqwest::Proxy::http(&url).map_err(io::Error::other)?;
        if let Some(filter) = no_proxy.clone() {
            proxy = proxy.no_proxy(Some(filter));
        }
        builder = builder.proxy(proxy);
    }

    if let Some(bundle) = load_ca_bundle() {
        for cert in bundle {
            builder = builder.add_root_certificate(cert);
        }
    }

    builder.build().map_err(io::Error::other)
}

fn env_first(keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| std::env::var(key).ok().filter(|value| !value.is_empty()))
}

/// Load extra root certificates from the environment CA bundle, if any.
fn load_ca_bundle() -> Option<Vec<reqwest::Certificate>> {
    let path = env_first(&["SSL_CERT_FILE"]).or_else(|| {
        let default = "/root/.ccr/ca-bundle.crt";
        std::path::Path::new(default)
            .exists()
            .then(|| default.to_string())
    })?;
    let pem = std::fs::read(&path).ok()?;
    reqwest::Certificate::from_pem_bundle(&pem).ok()
}

/// An initialized streamable-HTTP connection to a single MCP server.
#[derive(Debug)]
pub struct McpHttpConnection {
    client: reqwest::Client,
    url: String,
    headers: BTreeMap<String, String>,
    /// Session id echoed back on subsequent requests, captured from the first
    /// response that carries an `Mcp-Session-Id` header (typically `initialize`).
    session_id: Option<String>,
}

impl McpHttpConnection {
    /// Construct a connection from a remote transport descriptor. No network
    /// I/O happens here; the `initialize` handshake is driven separately by the
    /// manager, exactly as the stdio transport spawns then initializes.
    pub fn connect(transport: &McpRemoteTransport) -> io::Result<Self> {
        Ok(Self {
            client: build_mcp_http_client()?,
            url: transport.url.clone(),
            headers: transport.headers.clone(),
            session_id: None,
        })
    }

    #[cfg(test)]
    #[must_use]
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Low-level JSON-RPC request primitive. POSTs the message and returns the
    /// decoded `JsonRpcResponse`, validating the protocol version and id to
    /// match [`crate::mcp_stdio::McpStdioProcess::request`] behaviour.
    pub async fn request<TParams: Serialize, TResult: DeserializeOwned>(
        &mut self,
        id: JsonRpcId,
        method: impl Into<String>,
        params: Option<TParams>,
    ) -> io::Result<JsonRpcResponse<TResult>> {
        let method = method.into();
        let body = JsonRpcRequest::new(id.clone(), method.clone(), params);

        let mut builder = self
            .client
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .json(&body);
        for (name, value) in &self.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if let Some(session) = &self.session_id {
            builder = builder.header(SESSION_HEADER, session.as_str());
        }

        let response = builder.send().await.map_err(io::Error::other)?;

        if let Some(session) = response
            .headers()
            .get(SESSION_HEADER)
            .and_then(|value| value.to_str().ok())
        {
            if self.session_id.is_none() {
                self.session_id = Some(session.to_string());
            }
        }

        let status = response.status();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = response.text().await.map_err(io::Error::other)?;

        if !status.is_success() {
            return Err(io::Error::other(format!(
                "MCP HTTP request for {method} failed with status {status}"
            )));
        }

        let decoded: JsonRpcResponse<TResult> = if content_type.contains("text/event-stream") {
            parse_sse_jsonrpc(&text, &id, &method)?
        } else {
            serde_json::from_str(&text)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?
        };

        if decoded.jsonrpc != "2.0" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "MCP HTTP response for {method} used unsupported jsonrpc version `{}`",
                    decoded.jsonrpc
                ),
            ));
        }
        if decoded.id != id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "MCP HTTP response for {method} used mismatched id: expected {id:?}, got {:?}",
                    decoded.id
                ),
            ));
        }

        Ok(decoded)
    }

    pub async fn initialize(
        &mut self,
        id: JsonRpcId,
        params: McpInitializeParams,
    ) -> io::Result<JsonRpcResponse<McpInitializeResult>> {
        self.request(id, "initialize", Some(params)).await
    }

    pub async fn list_tools(
        &mut self,
        id: JsonRpcId,
        params: Option<McpListToolsParams>,
    ) -> io::Result<JsonRpcResponse<McpListToolsResult>> {
        self.request(id, "tools/list", params).await
    }

    pub async fn call_tool(
        &mut self,
        id: JsonRpcId,
        params: McpToolCallParams,
    ) -> io::Result<JsonRpcResponse<McpToolCallResult>> {
        self.request(id, "tools/call", Some(params)).await
    }

    pub async fn list_resources(
        &mut self,
        id: JsonRpcId,
        params: Option<McpListResourcesParams>,
    ) -> io::Result<JsonRpcResponse<McpListResourcesResult>> {
        self.request(id, "resources/list", params).await
    }

    pub async fn read_resource(
        &mut self,
        id: JsonRpcId,
        params: McpReadResourceParams,
    ) -> io::Result<JsonRpcResponse<McpReadResourceResult>> {
        self.request(id, "resources/read", Some(params)).await
    }

    /// HTTP connections are stateless request/response; there is no child
    /// process that can exit between calls.
    #[allow(clippy::unused_self)]
    pub fn has_exited(&mut self) -> io::Result<bool> {
        Ok(false)
    }

    /// Best-effort session teardown. Sends an HTTP `DELETE` with the session id
    /// when the server issued one; failures are ignored (the connection is
    /// being dropped regardless).
    pub async fn shutdown(&mut self) -> io::Result<()> {
        if let Some(session) = self.session_id.take() {
            let _ = self
                .client
                .delete(&self.url)
                .header(SESSION_HEADER, session)
                .send()
                .await;
        }
        Ok(())
    }
}

/// Parse an SSE body and return the first `data:` event whose JSON payload is a
/// JSON-RPC response with the expected id. Multiple `data:` lines within one
/// event are joined with newlines per the SSE spec.
fn parse_sse_jsonrpc<TResult: DeserializeOwned>(
    body: &str,
    expected_id: &JsonRpcId,
    method: &str,
) -> io::Result<JsonRpcResponse<TResult>> {
    let mut data = String::new();
    let mut matched: Option<JsonRpcResponse<TResult>> = None;

    // Try to decode the accumulated `data` buffer as the awaited JSON-RPC
    // response, clearing the buffer for the next event.
    fn take_match<T: DeserializeOwned>(
        data: &mut String,
        expected_id: &JsonRpcId,
    ) -> Option<JsonRpcResponse<T>> {
        if data.is_empty() {
            return None;
        }
        let payload = std::mem::take(data);
        serde_json::from_str::<JsonRpcResponse<T>>(&payload)
            .ok()
            .filter(|response| &response.id == expected_id)
    }

    for line in body.lines() {
        if line.is_empty() {
            if let Some(response) = take_match(&mut data, expected_id) {
                matched = Some(response);
                break;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
        }
        // Other SSE fields (event:, id:, retry:, comments) are ignored.
    }
    if matched.is_none() {
        matched = take_match(&mut data, expected_id);
    }

    matched.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("MCP HTTP event-stream response for {method} contained no matching JSON-RPC message"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::parse_sse_jsonrpc;
    use crate::mcp_stdio::{JsonRpcId, McpInitializeResult};

    #[test]
    fn parses_single_data_event_matching_id() {
        let body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"mock\",\"version\":\"1\"}}}\n\n";
        let response =
            parse_sse_jsonrpc::<McpInitializeResult>(body, &JsonRpcId::Number(1), "initialize")
                .expect("event-stream should yield a matching response");
        assert_eq!(response.id, JsonRpcId::Number(1));
        assert_eq!(
            response.result.expect("result").server_info.name,
            "mock".to_string()
        );
    }

    #[test]
    fn joins_multiline_data_and_skips_non_matching_ids() {
        // First event has a mismatched id and must be skipped; the second event
        // splits its JSON payload across two `data:` lines, joined with a
        // newline per the SSE spec.
        let body = "data: {\"jsonrpc\":\"2.0\",\"id\":99,\"result\":{\"protocolVersion\":\"x\",\"capabilities\":{},\"serverInfo\":{\"name\":\"other\",\"version\":\"1\"}}}\n\ndata: {\"jsonrpc\":\"2.0\",\"id\":7,\ndata: \"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"mock\",\"version\":\"1\"}}}\n\n";
        let response =
            parse_sse_jsonrpc::<McpInitializeResult>(body, &JsonRpcId::Number(7), "initialize")
                .expect("multiline data event should parse");
        assert_eq!(response.id, JsonRpcId::Number(7));
        assert_eq!(
            response.result.expect("result").server_info.name,
            "mock".to_string()
        );
    }

    #[test]
    fn errors_when_no_matching_message() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"protocolVersion\":\"x\",\"capabilities\":{},\"serverInfo\":{\"name\":\"m\",\"version\":\"1\"}}}\n\n";
        let error =
            parse_sse_jsonrpc::<McpInitializeResult>(body, &JsonRpcId::Number(1), "initialize")
                .expect_err("mismatched id should error");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }
}

#[cfg(test)]
mod http_server_tests {
    //! End-to-end tests against a hermetic mock MCP server. The mock runs on a
    //! blocking `std::net` thread (the runtime crate's tokio build has no `net`
    //! feature) while the client drives the async request path.

    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use serde_json::{json, Value};

    use super::McpHttpConnection;
    use crate::config::{
        ConfigSource, McpRemoteServerConfig, McpServerConfig, ScopedMcpServerConfig,
    };
    use crate::mcp::mcp_tool_name;
    use crate::mcp_client::McpRemoteTransport;
    use crate::mcp_lifecycle_hardened::McpLifecyclePhase;
    use crate::mcp_stdio::{JsonRpcId, McpServerManager};

    /// Records the `(method, session_id_header)` seen for each request.
    type SeenRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

    struct MockServer {
        url: String,
        seen: SeenRequests,
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        /// Start a mock MCP server. `sse` selects the reply content type.
        fn start(sse: bool) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let url = format!("http://{}/mcp", listener.local_addr().expect("addr"));
            listener
                .set_nonblocking(true)
                .expect("mock listener nonblocking");
            let seen: SeenRequests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));

            let seen_thread = Arc::clone(&seen);
            let stop_thread = Arc::clone(&stop);
            let handle = thread::spawn(move || loop {
                if stop_thread.load(Ordering::Relaxed) {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).ok();
                        handle_connection(&mut stream, sse, &seen_thread);
                    }
                    Err(ref error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            });

            Self {
                url,
                seen,
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn handle_connection(stream: &mut TcpStream, sse: bool, seen: &SeenRequests) {
        let mut buffer = Vec::new();
        let mut chunk = [0_u8; 1024];
        // Read headers.
        let header_end = loop {
            let read = match stream.read(&mut chunk) {
                Ok(0) => return,
                Ok(read) => read,
                Err(_) => return,
            };
            buffer.extend_from_slice(&chunk[..read]);
            if let Some(pos) = find_subsequence(&buffer, b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buffer[..header_end]).to_string();
        let content_length = header_value(&headers, "content-length")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let session = header_value(&headers, "mcp-session-id");
        while buffer.len() < header_end + content_length {
            let read = match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => read,
                Err(_) => break,
            };
            buffer.extend_from_slice(&chunk[..read]);
        }
        let body = &buffer[header_end..(header_end + content_length).min(buffer.len())];
        let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let method = parsed
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let id = parsed.get("id").cloned().unwrap_or(Value::Null);

        seen.lock()
            .expect("seen lock")
            .push((method.clone(), session));

        let payload = mock_response(&method, &id).to_string();
        let is_initialize = method == "initialize";
        let (content_type, body_text) = if sse {
            ("text/event-stream", format!("data: {payload}\n\n"))
        } else {
            ("application/json", payload)
        };

        let mut response = String::new();
        response.push_str("HTTP/1.1 200 OK\r\n");
        response.push_str("Connection: close\r\n");
        response.push_str(&format!("Content-Type: {content_type}\r\n"));
        if is_initialize {
            response.push_str("Mcp-Session-Id: test-session\r\n");
        }
        response.push_str(&format!("Content-Length: {}\r\n\r\n", body_text.len()));
        response.push_str(&body_text);
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }

    fn mock_response(method: &str, id: &Value) -> Value {
        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "serverInfo": {"name": "mock-http", "version": "1.0.0"}
            }),
            "tools/list" => json!({
                "tools": [{
                    "name": "echo",
                    "description": "echo back input",
                    "inputSchema": {"type": "object"}
                }]
            }),
            "tools/call" => json!({
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": {"echoed": "ok"}
            }),
            "resources/list" => json!({
                "resources": [{"uri": "mock://res", "name": "res"}]
            }),
            "resources/read" => json!({
                "contents": [{"uri": "mock://res", "text": "hello"}]
            }),
            _ => {
                return json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {"code": -32601, "message": "method not found"}
                })
            }
        };
        json!({"jsonrpc": "2.0", "id": id, "result": result})
    }

    fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    fn header_value(headers: &str, name: &str) -> Option<String> {
        headers.lines().find_map(|line| {
            line.split_once(':').and_then(|(key, value)| {
                key.trim()
                    .eq_ignore_ascii_case(name)
                    .then(|| value.trim().to_string())
            })
        })
    }

    fn http_transport(url: &str) -> McpRemoteTransport {
        McpRemoteTransport {
            url: url.to_string(),
            headers: BTreeMap::new(),
            headers_helper: None,
            auth: crate::mcp_client::McpClientAuth::None,
        }
    }

    fn http_server_config(url: &str, required: bool) -> ScopedMcpServerConfig {
        ScopedMcpServerConfig {
            required,
            scope: ConfigSource::Local,
            config: McpServerConfig::Http(McpRemoteServerConfig {
                url: url.to_string(),
                headers: BTreeMap::new(),
                headers_helper: None,
                oauth: None,
            }),
        }
    }

    #[tokio::test]
    async fn http_connection_captures_and_echoes_session_id() {
        let server = MockServer::start(false);
        let mut connection = McpHttpConnection::connect(&http_transport(&server.url))
            .expect("build http connection");

        let init = connection
            .initialize(
                JsonRpcId::Number(1),
                crate::mcp_stdio::McpInitializeParams {
                    protocol_version: "2025-03-26".to_string(),
                    capabilities: serde_json::Value::Object(serde_json::Map::new()),
                    client_info: crate::mcp_stdio::McpInitializeClientInfo {
                        name: "test".to_string(),
                        version: "1".to_string(),
                    },
                },
            )
            .await
            .expect("initialize");
        assert_eq!(init.id, JsonRpcId::Number(1));
        assert_eq!(connection.session_id(), Some("test-session"));

        connection
            .list_tools(JsonRpcId::Number(2), None)
            .await
            .expect("list tools");

        let seen = server.seen.lock().expect("seen lock");
        assert_eq!(seen[0].0, "initialize");
        assert_eq!(seen[0].1, None, "initialize carries no session id yet");
        assert_eq!(seen[1].0, "tools/list");
        assert_eq!(
            seen[1].1.as_deref(),
            Some("test-session"),
            "subsequent requests echo the captured session id"
        );
    }

    #[tokio::test]
    async fn manager_connects_http_server_over_json_and_calls_tool() {
        let server = MockServer::start(false);
        let servers =
            BTreeMap::from([("mock".to_string(), http_server_config(&server.url, false))]);
        let mut manager = McpServerManager::from_servers(&servers);

        let report = manager.discover_tools_best_effort().await;
        assert!(
            report.failed_servers.is_empty(),
            "http server should connect: {:?}",
            report.failed_servers
        );
        assert!(report.unsupported_servers.is_empty());
        let tool_name = mcp_tool_name("mock", "echo");
        assert!(report
            .tools
            .iter()
            .any(|tool| tool.qualified_name == tool_name));

        let response = manager
            .call_tool(&tool_name, Some(json!({"text": "hi"})))
            .await
            .expect("tool call");
        assert_eq!(
            response
                .result
                .and_then(|result| result.structured_content)
                .and_then(|value| value.get("echoed").cloned()),
            Some(json!("ok"))
        );

        manager.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn manager_connects_http_server_over_event_stream() {
        let server = MockServer::start(true);
        let servers =
            BTreeMap::from([("mock".to_string(), http_server_config(&server.url, false))]);
        let mut manager = McpServerManager::from_servers(&servers);

        let report = manager.discover_tools_best_effort().await;
        assert!(
            report.failed_servers.is_empty(),
            "event-stream server should connect: {:?}",
            report.failed_servers
        );
        assert!(report
            .tools
            .iter()
            .any(|tool| tool.qualified_name == mcp_tool_name("mock", "echo")));

        manager.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn manager_surfaces_unreachable_http_server_as_structured_failure() {
        // Bind then drop to obtain a guaranteed-free port that refuses connects.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        let url = format!("http://{addr}/mcp");

        let servers = BTreeMap::from([("dead".to_string(), http_server_config(&url, true))]);
        let mut manager = McpServerManager::from_servers(&servers);

        let report = manager.discover_tools_best_effort().await;
        assert!(report.tools.is_empty());
        assert_eq!(report.failed_servers.len(), 1);
        let failure = &report.failed_servers[0];
        assert_eq!(failure.server_name, "dead");
        assert_eq!(failure.phase, McpLifecyclePhase::InitializeHandshake);
        assert!(failure.required);
    }
}
