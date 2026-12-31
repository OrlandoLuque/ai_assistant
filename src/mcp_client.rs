//! Remote MCP Client module
//!
//! Provides a client for connecting to remote MCP servers via Streamable HTTP,
//! including tool discovery, resource reading, connection pooling, and a
//! multi-server tool registry.
//!
//! Speaks JSON-RPC 2.0 through the crate's [`HttpClient`]. A server that cannot be reached is an error. For tests and demos without a server there is
//! a simulated mode, which only [`RemoteMcpClient::connect_simulated`] turns on.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::error::McpClientError;
use crate::http_client::{
    no_answer, HttpClient, HttpMethod, HttpRequest, HttpResponse, NoAnswer, UreqClient,
};
use crate::mcp_protocol::{MCP_VERSION, MCP_VERSION_PREVIOUS};

// =============================================================================
// Configuration types
// =============================================================================

/// Authentication configuration for connecting to a remote MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum McpClientAuth {
    /// No authentication required.
    None,
    /// Bearer token authentication (e.g. API key).
    BearerToken(String),
    /// OAuth 2.0 client credentials flow. Without `token`, each
    /// [`connect`](RemoteMcpClient::connect) asks `token_url` for one.
    OAuth {
        client_id: String,
        client_secret: String,
        token_url: String,
        token: Option<String>,
    },
}

impl Default for McpClientAuth {
    fn default() -> Self {
        McpClientAuth::None
    }
}

/// Identity information sent during the MCP initialize handshake.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientInfo {
    pub name: String,
    pub version: String,
}

impl Default for ClientInfo {
    fn default() -> Self {
        Self {
            name: "ai_assistant".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// Configuration for a remote MCP client connection.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct McpClientConfig {
    /// The base URL of the remote MCP server (e.g. "http://localhost:3000/mcp").
    pub url: String,
    /// Authentication method.
    pub auth: McpClientAuth,
    /// Request timeout in milliseconds.
    pub timeout_ms: u64,
    /// How many times a request is repeated when nobody answered it, or when the
    /// answer was 429, 502, 503 or 504. A tool call is never repeated: it may have
    /// been carried out, and only its answer lost.
    pub max_retries: usize,
    /// MCP protocol version to negotiate.
    pub protocol_version: String,
    /// Client identity sent during initialization.
    pub client_info: ClientInfo,
}

with_setters!(McpClientConfig {
    with_url -> url: String,
    with_auth -> auth: McpClientAuth,
    with_timeout_ms -> timeout_ms: u64,
    with_max_retries -> max_retries: usize,
    with_protocol_version -> protocol_version: String,
    with_client_info -> client_info: ClientInfo,
});

impl Default for McpClientConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            auth: McpClientAuth::None,
            timeout_ms: 30000,
            max_retries: 3,
            protocol_version: MCP_VERSION.to_string(),
            client_info: ClientInfo::default(),
        }
    }
}

// =============================================================================
// Server capability and tool/resource types
// =============================================================================

/// Capabilities reported by the remote MCP server during initialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerCapabilities {
    pub tools: bool,
    pub resources: bool,
    pub prompts: bool,
    pub logging: bool,
}

impl Default for ServerCapabilities {
    fn default() -> Self {
        Self {
            tools: true,
            resources: true,
            prompts: false,
            logging: false,
        }
    }
}

/// A tool exposed by a remote MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteTool {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    pub annotations: Option<RemoteToolAnnotations>,
}

#[cfg(feature = "autonomous")]
impl RemoteTool {
    /// The tool as the agents of this crate see it.
    pub(crate) fn definition(&self) -> crate::unified_tools::ToolDef {
        let schema = &self.input_schema;
        let required: Vec<&str> = schema["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|name| name.as_str())
            .collect();
        let mut definition =
            crate::unified_tools::ToolDef::new(&self.name, &self.description).with_category("mcp");
        for (name, property) in schema["properties"].as_object().into_iter().flatten() {
            let mut param = param_of(name, property);
            param.required = required.contains(&name.as_str());
            definition = definition.with_param(param);
        }
        definition
    }
}

/// What a [`ParamSchema`](crate::unified_tools::ParamSchema) has no place for goes
/// in its description, for the model to read.
#[cfg(feature = "autonomous")]
fn param_of(name: &str, schema: &serde_json::Value) -> crate::unified_tools::ParamSchema {
    use crate::unified_tools::{ParamSchema, ParamType};
    let types: Vec<&str> = match &schema["type"] {
        serde_json::Value::Array(all) => all.iter().filter_map(|t| t.as_str()).collect(),
        one => one.as_str().into_iter().collect(),
    };
    let known = types.iter().find_map(|t| match *t {
        "string" => Some(ParamType::String),
        "number" => Some(ParamType::Number),
        "integer" => Some(ParamType::Integer),
        "boolean" => Some(ParamType::Boolean),
        "array" => Some(ParamType::Array),
        "object" => Some(ParamType::Object),
        _ => None,
    });
    let param_type = known.unwrap_or(ParamType::String);
    let mut description = schema["description"].as_str().unwrap_or("").to_string();
    if known.is_none() || param_type == ParamType::Object {
        description = format!("{description} JSON Schema: {schema}")
            .trim()
            .to_string();
    }
    let mut param = ParamSchema::string(name, description);
    param.param_type = param_type;
    param.default = schema.get("default").cloned();
    param.minimum = schema["minimum"].as_f64();
    param.maximum = schema["maximum"].as_f64();
    param.enum_values = schema["enum"].as_array().and_then(|all| {
        let texts = all.iter().map(|v| v.as_str().map(String::from));
        texts.collect()
    });
    let items = schema.get("items").filter(|items| items.is_object());
    param.items = items.map(|items| Box::new(param_of("item", items)));
    param
}

impl ToolCallResult {
    /// The text of the result, or an error with it if the tool says it failed.
    pub(crate) fn into_text(self) -> Result<String, String> {
        let parts: Vec<String> = self
            .content
            .into_iter()
            .map(|part| match part {
                ToolResultContent::Text { text } => text,
                ToolResultContent::Image { mime_type, .. } => {
                    format!("[an image, {mime_type}, not shown]")
                }
                ToolResultContent::Resource { uri, text, .. } => {
                    text.unwrap_or_else(|| format!("[resource {uri}]"))
                }
            })
            .collect();
        let text = parts.join("\n");
        if self.is_error {
            Err(text)
        } else {
            Ok(text)
        }
    }
}

/// Behavioural annotations for a remote tool (MCP 2025-03-26 spec).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteToolAnnotations {
    pub read_only: bool,
    pub destructive: bool,
    pub idempotent: bool,
    pub open_world: bool,
}

/// A resource exposed by a remote MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteResource {
    pub uri: String,
    pub name: String,
    pub description: Option<String>,
    pub mime_type: Option<String>,
}

/// Content returned when reading a remote resource.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceContent {
    pub uri: String,
    pub mime_type: Option<String>,
    pub text: Option<String>,
    /// Base64-encoded binary content.
    pub blob: Option<String>,
}

/// Result of calling a remote tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallResult {
    pub content: Vec<ToolResultContent>,
    pub is_error: bool,
}

/// A single content block inside a tool call result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolResultContent {
    Text {
        text: String,
    },
    Image {
        data: String,
        mime_type: String,
    },
    Resource {
        uri: String,
        mime_type: Option<String>,
        text: Option<String>,
    },
}

// =============================================================================
// RemoteMcpClient
// =============================================================================

/// Primary client for connecting to a single remote MCP server via Streamable HTTP.
///
/// Usage:
/// ```ignore
/// let mut client = RemoteMcpClient::new(McpClientConfig {
///     url: "http://localhost:3000/mcp".into(),
///     ..Default::default()
/// });
/// client.connect()?;
/// let tools = client.list_tools()?;
/// ```
pub struct RemoteMcpClient {
    config: McpClientConfig,
    session_id: Option<String>,
    server_capabilities: Option<ServerCapabilities>,
    tools_cache: Vec<RemoteTool>,
    resources_cache: Vec<RemoteResource>,
    connected: bool,
    /// Whether the client is operating in simulated mode (no real server).
    simulated: bool,
    /// Monotonically increasing request ID counter for JSON-RPC requests.
    next_id: AtomicU64,
    transport: Arc<dyn HttpClient>,
    /// The token `token_url` gave in the last connection.
    granted: Option<String>,
}

/// The answer to the request `id` among the events of a stream, where the server may
/// put messages of its own before it.
fn answer_in_events(body: &[u8], id: &serde_json::Value) -> Result<serde_json::Value, String> {
    let text = String::from_utf8_lossy(body).replace("\r\n", "\n");
    text.split("\n\n")
        .filter_map(|event| {
            let lines = event.lines().filter_map(|line| line.strip_prefix("data:"));
            let data: Vec<_> = lines.map(|l| l.strip_prefix(' ').unwrap_or(l)).collect();
            serde_json::from_str::<serde_json::Value>(&data.join("\n")).ok()
        })
        .find(|message| message.get("id") == Some(id))
        .ok_or_else(|| "a stream of events without the answer".to_string())
}

/// Without the configuration, which has the token in it.
impl std::fmt::Debug for RemoteMcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteMcpClient")
            .field("url", &self.config.url)
            .field("connected", &self.connected)
            .field("simulated", &self.simulated)
            .field("tools", &self.tools_cache.len())
            .field("resources", &self.resources_cache.len())
            .finish_non_exhaustive()
    }
}

impl RemoteMcpClient {
    /// Create a new client with the given configuration. The client starts
    /// in a disconnected state; call [`connect`](Self::connect) before issuing
    /// any requests.
    pub fn new(config: McpClientConfig) -> Self {
        Self {
            config,
            session_id: None,
            server_capabilities: None,
            tools_cache: Vec::new(),
            resources_cache: Vec::new(),
            connected: false,
            simulated: false,
            next_id: AtomicU64::new(1),
            transport: Arc::new(UreqClient),
            granted: None,
        }
    }

    /// The same client over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.transport = client;
        self
    }

    /// Returns `true` if the client is operating in simulated mode, which only
    /// [`connect_simulated`](Self::connect_simulated) starts.
    pub fn is_simulated(&self) -> bool {
        self.simulated
    }

    /// Perform the MCP initialize handshake with the remote server.
    ///
    /// A server that cannot be reached, or that refuses the handshake, is an
    /// error and leaves the client disconnected. Until V586 it left it
    /// "connected" to a simulation that echoed every tool call back as a
    /// success, with a line in the log as the only sign.
    ///
    /// Returns [`McpClientError::ConnectionFailed`] when the configured URL
    /// is empty.
    pub fn connect(&mut self) -> Result<(), McpClientError> {
        log::info!("MCP client connecting: url={}", self.config.url);
        if self.config.url.is_empty() {
            return Err(McpClientError::ConnectionFailed {
                url: "(empty)".to_string(),
                reason: "URL is empty".to_string(),
            });
        }

        self.try_real_connect()
    }

    /// Attempt a real MCP initialize handshake over HTTP.
    fn try_real_connect(&mut self) -> Result<(), McpClientError> {
        self.granted = self.ask_for_token()?;
        let params = serde_json::json!({
            "protocolVersion": self.config.protocol_version,
            "capabilities": {},
            "clientInfo": {
                "name": self.config.client_info.name,
                "version": self.config.client_info.version
            }
        });
        let (result, response) = self.exchange("initialize", params, None)?;
        let theirs = result.get("protocolVersion").and_then(|v| v.as_str());
        let ours = [
            self.config.protocol_version.as_str(),
            MCP_VERSION,
            MCP_VERSION_PREVIOUS,
        ];
        if let Some(theirs) = theirs.filter(|version| !ours.contains(version)) {
            return Err(McpClientError::ProtocolMismatch {
                expected: ours.join(", "),
                got: theirs.to_string(),
            });
        }
        let session_id = response.header("Mcp-Session-Id").map(str::to_string);
        let capabilities = if result.is_null() {
            ServerCapabilities::default()
        } else {
            self.parse_server_capabilities(&result)
        };

        self.session_id = session_id;
        self.server_capabilities = Some(capabilities);
        self.connected = true;
        self.simulated = false;
        // The protocol wants it before any other request. A server that does not
        // take it still answers the rest, so it is not an error here.
        let ready = serde_json::json!({
            "jsonrpc": "2.0", "method": "notifications/initialized"
        });
        let said = self.request(&ready, self.session_id.as_deref());
        match said.and_then(|request| self.send(&request)) {
            Ok(answer) if answer.is_success() => {}
            Ok(answer) => log::warn!("{}", self.status_error(&answer)),
            Err(error) => log::warn!("MCP `notifications/initialized` not sent: {error}"),
        }
        log::info!(
            "MCP client connected: url={}, session_id={:?}",
            self.config.url,
            self.session_id
        );

        Ok(())
    }

    /// Connect to nothing: no request is sent, tool calls echo their arguments
    /// back and lists are empty. For tests and demos without a server.
    pub fn connect_simulated(&mut self) -> Result<(), McpClientError> {
        // Generate a deterministic but unique-looking session id based on the
        // URL so that tests are reproducible.
        let session_hash = self
            .config
            .url
            .bytes()
            .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
        self.session_id = Some(format!("mcp-sess-{:016x}", session_hash));

        self.server_capabilities = Some(ServerCapabilities::default());
        self.connected = true;
        self.simulated = true;
        log::info!(
            "MCP client connected (simulated): url={}, session_id={:?}",
            self.config.url,
            self.session_id
        );

        Ok(())
    }

    /// Parse server capabilities from the `result` field of the initialize response.
    fn parse_server_capabilities(&self, result: &serde_json::Value) -> ServerCapabilities {
        let caps = result.get("capabilities");
        ServerCapabilities {
            tools: caps
                .and_then(|c| c.get("tools"))
                .map(|_| true)
                .unwrap_or(false),
            resources: caps
                .and_then(|c| c.get("resources"))
                .map(|_| true)
                .unwrap_or(false),
            prompts: caps
                .and_then(|c| c.get("prompts"))
                .map(|_| true)
                .unwrap_or(false),
            logging: caps
                .and_then(|c| c.get("logging"))
                .map(|_| true)
                .unwrap_or(false),
        }
    }

    /// Disconnect from the remote MCP server and clear session state.
    pub fn disconnect(&mut self) {
        log::info!("MCP client disconnecting: url={}", self.config.url);
        self.session_id = None;
        self.granted = None;
        self.server_capabilities = None;
        self.tools_cache.clear();
        self.resources_cache.clear();
        self.connected = false;
        self.simulated = false;
    }

    /// Returns `true` if the client has an active connection.
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    /// Returns the current session id, or `None` if not connected.
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Returns the server capabilities received during initialization, or
    /// `None` if not connected.
    pub fn server_capabilities(&self) -> Option<&ServerCapabilities> {
        self.server_capabilities.as_ref()
    }

    // ------------------------------------------------------------------
    // Tool operations
    // ------------------------------------------------------------------

    /// Fetch (and cache) the list of tools available on the remote server.
    ///
    /// Subsequent calls return the cached list. Use
    /// [`refresh_tools`](Self::refresh_tools) to force a re-fetch.
    pub fn list_tools(&mut self) -> Result<&[RemoteTool], McpClientError> {
        self.ensure_connected()?;

        if self.tools_cache.is_empty() {
            self.fetch_tools()?;
        }

        Ok(&self.tools_cache)
    }

    /// Force a re-fetch of the tools list from the remote server.
    pub fn refresh_tools(&mut self) -> Result<(), McpClientError> {
        self.ensure_connected()?;
        self.tools_cache.clear();
        self.fetch_tools()?;
        Ok(())
    }

    /// Check if a string looks like a URL pointing to a private/internal network.
    /// Returns an error message if it is a private URL, `None` if it's safe.
    fn check_ssrf(value: &str) -> Option<String> {
        // Only check strings that look like URLs
        if !(value.starts_with("http://") || value.starts_with("https://")) {
            return None;
        }
        // Shared normalizer: catches userinfo@host, encoded-IP
        // (decimal/hex/octal) and bracketed / IPv4-mapped IPv6 forms that the
        // string checks below miss.
        if crate::ssrf::is_ssrf_blocked_url(value) {
            return Some(format!(
                "SSRF: blocked request to private/internal host ({})",
                value
            ));
        }
        // Extract host portion
        let after_scheme = if let Some(rest) = value.strip_prefix("http://") {
            rest
        } else {
            value.strip_prefix("https://")?
        };
        let host = after_scheme
            .split('/')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("");

        let host_lower = host.to_lowercase();

        // Block localhost variants
        if host_lower == "localhost"
            || host_lower == "0.0.0.0"
            || host_lower == "[::1]"
            || host_lower == "::1"
        {
            return Some(format!("SSRF: blocked request to localhost ({})", host));
        }

        // Block private IPv4 ranges
        let octets: Vec<u8> = host.split('.').filter_map(|s| s.parse().ok()).collect();
        if octets.len() == 4 {
            let (a, b) = (octets[0], octets[1]);
            if a == 127                          // 127.0.0.0/8
                || a == 10                       // 10.0.0.0/8
                || (a == 172 && (16..=31).contains(&b)) // 172.16.0.0/12
                || (a == 192 && b == 168)        // 192.168.0.0/16
                || (a == 169 && b == 254)        // 169.254.0.0/16 link-local
                || a == 0
            // 0.0.0.0/8
            {
                return Some(format!("SSRF: blocked request to private IP ({})", host));
            }
        }

        // Block bare hostnames (no dots — likely internal DNS)
        if !host.contains('.') && !host.is_empty() {
            return Some(format!("SSRF: blocked request to bare hostname ({})", host));
        }

        None
    }

    /// Scan all string values in tool arguments — recursively, including
    /// nested objects and arrays — for SSRF-risky URLs. A URL carried inside
    /// a nested structure such as `{"request": {"url": "http://10.0.0.1"}}`
    /// or `{"urls": ["http://169.254.169.254/"]}` must not bypass the guard
    /// (the previous version only inspected top-level string values).
    fn validate_tool_arguments(
        arguments: &HashMap<String, serde_json::Value>,
    ) -> Result<(), McpClientError> {
        for (key, value) in arguments {
            Self::scan_value_for_ssrf(key, value)?;
        }
        Ok(())
    }

    /// Recursively walk a JSON value and run [`Self::check_ssrf`] on every
    /// string leaf. `path` is a dotted/indexed breadcrumb used only for the
    /// error message.
    fn scan_value_for_ssrf(path: &str, value: &serde_json::Value) -> Result<(), McpClientError> {
        match value {
            serde_json::Value::String(s) => {
                if let Some(msg) = Self::check_ssrf(s) {
                    return Err(McpClientError::ServerError {
                        url: String::new(),
                        code: -1,
                        message: format!("Argument '{}': {}", path, msg),
                    });
                }
            }
            serde_json::Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    Self::scan_value_for_ssrf(&format!("{}[{}]", path, i), item)?;
                }
            }
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    Self::scan_value_for_ssrf(&format!("{}.{}", path, k), v)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Call a tool on the remote server by name.
    pub fn call_tool(
        &self,
        name: &str,
        arguments: &HashMap<String, serde_json::Value>,
    ) -> Result<ToolCallResult, McpClientError> {
        self.ensure_connected()?;

        // Security: check for SSRF in tool arguments
        Self::validate_tool_arguments(arguments)?;

        if self.simulated {
            return self.call_tool_simulated(name, arguments);
        }

        let params = serde_json::json!({
            "name": name,
            "arguments": arguments,
        });

        let result = self.json_rpc_request("tools/call", params)?;

        // Parse result.content array.
        let content = self.parse_tool_result_content(&result);
        let is_error = result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        Ok(ToolCallResult { content, is_error })
    }

    /// Simulated tool call that echoes back the tool name and arguments.
    fn call_tool_simulated(
        &self,
        name: &str,
        arguments: &HashMap<String, serde_json::Value>,
    ) -> Result<ToolCallResult, McpClientError> {
        let echo = serde_json::json!({
            "tool": name,
            "arguments": arguments,
        });

        Ok(ToolCallResult {
            content: vec![ToolResultContent::Text {
                text: echo.to_string(),
            }],
            is_error: false,
        })
    }

    /// Parse the `content` array from a tools/call result into
    /// `Vec<ToolResultContent>`.
    fn parse_tool_result_content(&self, result: &serde_json::Value) -> Vec<ToolResultContent> {
        let mut content = Vec::new();

        if let Some(arr) = result.get("content").and_then(|c| c.as_array()) {
            for item in arr {
                let item_type = item.get("type").and_then(|t| t.as_str()).unwrap_or("text");

                match item_type {
                    "image" => {
                        if let (Some(data), Some(mime)) = (
                            item.get("data").and_then(|d| d.as_str()),
                            item.get("mimeType").and_then(|m| m.as_str()),
                        ) {
                            content.push(ToolResultContent::Image {
                                data: data.to_string(),
                                mime_type: mime.to_string(),
                            });
                        }
                    }
                    "resource" => {
                        if let Some(resource) = item.get("resource") {
                            content.push(ToolResultContent::Resource {
                                uri: resource
                                    .get("uri")
                                    .and_then(|u| u.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                mime_type: resource
                                    .get("mimeType")
                                    .and_then(|m| m.as_str())
                                    .map(|s| s.to_string()),
                                text: resource
                                    .get("text")
                                    .and_then(|t| t.as_str())
                                    .map(|s| s.to_string()),
                            });
                        }
                    }
                    _ => {
                        // Default to text.
                        let text = item
                            .get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("")
                            .to_string();
                        content.push(ToolResultContent::Text { text });
                    }
                }
            }
        }

        content
    }

    // ------------------------------------------------------------------
    // Resource operations
    // ------------------------------------------------------------------

    /// Fetch (and cache) the list of resources exposed by the remote server.
    pub fn list_resources(&mut self) -> Result<&[RemoteResource], McpClientError> {
        self.ensure_connected()?;

        if self.resources_cache.is_empty() {
            self.fetch_resources()?;
        }

        Ok(&self.resources_cache)
    }

    /// Read a single resource by URI from the remote server.
    pub fn read_resource(&self, uri: &str) -> Result<ResourceContent, McpClientError> {
        self.ensure_connected()?;

        if self.simulated {
            return self.read_resource_simulated(uri);
        }

        let params = serde_json::json!({
            "uri": uri,
        });

        let result = self.json_rpc_request("resources/read", params)?;

        // Parse result.contents[0].
        if let Some(contents) = result.get("contents").and_then(|c| c.as_array()) {
            if let Some(first) = contents.first() {
                return Ok(ResourceContent {
                    uri: first
                        .get("uri")
                        .and_then(|u| u.as_str())
                        .unwrap_or(uri)
                        .to_string(),
                    mime_type: first
                        .get("mimeType")
                        .and_then(|m| m.as_str())
                        .map(|s| s.to_string()),
                    text: first
                        .get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string()),
                    blob: first
                        .get("blob")
                        .and_then(|b| b.as_str())
                        .map(|s| s.to_string()),
                });
            }
        }

        // Server returned no contents; return an empty placeholder.
        Ok(ResourceContent {
            uri: uri.to_string(),
            mime_type: None,
            text: None,
            blob: None,
        })
    }

    /// Simulated resource read returning an empty content block.
    fn read_resource_simulated(&self, uri: &str) -> Result<ResourceContent, McpClientError> {
        Ok(ResourceContent {
            uri: uri.to_string(),
            mime_type: Some("text/plain".to_string()),
            text: Some(String::new()),
            blob: None,
        })
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Assert that the client is connected; return an appropriate error
    /// otherwise.
    fn ensure_connected(&self) -> Result<(), McpClientError> {
        if !self.connected {
            if let Some(ref sid) = self.session_id {
                return Err(McpClientError::SessionExpired {
                    session_id: sid.clone(),
                });
            }
            return Err(McpClientError::ConnectionFailed {
                url: self.config.url.clone(),
                reason: "not connected".to_string(),
            });
        }
        Ok(())
    }

    /// Get the next unique request ID for JSON-RPC requests.
    fn next_request_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Build and send a JSON-RPC 2.0 request to the server.
    ///
    /// Returns the `result` field from the response on success, or maps
    /// errors to the appropriate [`McpClientError`] variant.
    fn json_rpc_request(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, McpClientError> {
        let (result, _) = self.exchange(method, params, self.session_id.as_deref())?;
        Ok(result)
    }

    /// One JSON-RPC call: the `result` that came (null if none did), and the
    /// whole answer, for its headers.
    fn exchange(
        &self,
        method: &str,
        params: serde_json::Value,
        session: Option<&str>,
    ) -> Result<(serde_json::Value, HttpResponse), McpClientError> {
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": self.next_request_id(),
            "method": method,
            "params": params
        });
        let request = self.request(&body, session)?;
        let repeats = if method == "tools/call" {
            0
        } else {
            self.config.max_retries
        };
        let mut tried = 0;
        let response = loop {
            let answer = self.send(&request);
            let worth_it = match &answer {
                Ok(response) => matches!(response.status, 429 | 502 | 503 | 504),
                Err(error) => matches!(error, McpClientError::ConnectionFailed { .. }),
            };
            if !worth_it || tried >= repeats {
                break answer?;
            }
            // 100 ms, 200, 400... up to 5 s.
            std::thread::sleep(Duration::from_millis((100 << tried.min(6)).min(5000)));
            tried += 1;
        };
        if !response.is_success() {
            return Err(self.status_error(&response));
        }

        let kind = response.header("Content-Type").unwrap_or_default();
        let answer = if kind.starts_with("text/event-stream") {
            answer_in_events(&response.body, &body["id"])
        } else {
            serde_json::from_slice(&response.body).map_err(|e| format!("parse error: {e}"))
        };
        let mut answer = answer.map_err(|got| McpClientError::ProtocolMismatch {
            expected: "valid JSON-RPC response".to_string(),
            got,
        })?;
        if let Some(error) = answer.get("error") {
            let message = error.get("message").and_then(|m| m.as_str());
            return Err(McpClientError::ServerError {
                url: self.config.url.clone(),
                code: error.get("code").and_then(|c| c.as_i64()).unwrap_or(-1),
                message: message.unwrap_or("unknown error").to_string(),
            });
        }
        let result = answer.get_mut("result").map(serde_json::Value::take);
        Ok((result.unwrap_or_default(), response))
    }

    /// A message for the server, with the credential and the session.
    fn request(
        &self,
        body: &serde_json::Value,
        session: Option<&str>,
    ) -> Result<HttpRequest, McpClientError> {
        let mut request = HttpRequest::post_json(&self.config.url, body)
            .map_err(|e| self.not_reached(format!("failed to serialize request: {e}")))?
            .header("Accept", "application/json, text/event-stream");
        let token = match &self.config.auth {
            McpClientAuth::None => None,
            McpClientAuth::BearerToken(token) => Some(token),
            McpClientAuth::OAuth { token, .. } => token.as_ref().or(self.granted.as_ref()),
        };
        if let Some(token) = token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        if let Some(session) = session {
            request = request.header("Mcp-Session-Id", session);
        }
        Ok(request)
    }

    /// Sends a request once, with the time limits of the configuration.
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse, McpClientError> {
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let request = request
            .clone()
            .timeout(timeout)
            // Its own, and shorter: with the total one alone, nobody listening
            // and a slow server are the same error (measured in V422).
            .connect_timeout(timeout.min(Duration::from_millis(500)));
        self.transport
            .send(&request)
            .map_err(|error| match no_answer(&error) {
                NoAnswer::NotReached(reason) => self.not_reached(reason),
                NoAnswer::TimedOut => McpClientError::Timeout {
                    url: request.url.clone(),
                    timeout_ms: self.config.timeout_ms,
                },
            })
    }

    /// A token from `token_url`, when the credentials came without one (RFC 6749,
    /// section 4.4).
    fn ask_for_token(&self) -> Result<Option<String>, McpClientError> {
        let McpClientAuth::OAuth {
            client_id,
            client_secret,
            token_url,
            token: None,
        } = &self.config.auth
        else {
            return Ok(None);
        };
        let form = format!(
            "grant_type=client_credentials&client_id={}&client_secret={}",
            urlencoding::encode(client_id),
            urlencoding::encode(client_secret)
        );
        let request = HttpRequest::new(HttpMethod::Post, token_url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(form.into_bytes());
        let refused = |reason: String| McpClientError::AuthFailed {
            url: token_url.clone(),
            reason,
        };
        let answer = self.send(&request).map_err(|e| refused(e.to_string()))?;
        if !answer.is_success() {
            return Err(refused(format!("no token: HTTP {}", answer.status)));
        }
        serde_json::from_slice::<serde_json::Value>(&answer.body)
            .ok()
            .and_then(|answer| Some(answer.get("access_token")?.as_str()?.to_string()))
            .map(Some)
            .ok_or_else(|| refused("the answer has no `access_token`".to_string()))
    }

    fn not_reached(&self, reason: String) -> McpClientError {
        McpClientError::ConnectionFailed {
            url: self.config.url.clone(),
            reason,
        }
    }

    /// The error of a status that is not a 2xx, with the body, which is where
    /// the server says why.
    fn status_error(&self, response: &HttpResponse) -> McpClientError {
        let url = self.config.url.clone();
        let message = String::from_utf8_lossy(&response.body).into_owned();
        match response.status {
            code @ (401 | 403) => McpClientError::AuthFailed {
                url,
                reason: format!("HTTP {code}: {message}"),
            },
            code if code >= 500 => McpClientError::ServerError {
                url,
                code: i64::from(code),
                message,
            },
            code => self.not_reached(format!("HTTP {code}: {message}")),
        }
    }

    /// Fetch tools from the remote server via JSON-RPC tools/list.
    fn fetch_tools(&mut self) -> Result<(), McpClientError> {
        if self.simulated {
            // Simulated mode returns no tools.
            return Ok(());
        }

        let result = self.json_rpc_request("tools/list", serde_json::json!({}))?;

        if let Some(tools_arr) = result.get("tools").and_then(|t| t.as_array()) {
            for tool_val in tools_arr {
                let name = tool_val
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string();
                let description = tool_val
                    .get("description")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let input_schema = tool_val
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or(serde_json::json!({}));
                let annotations = tool_val.get("annotations").map(|ann| {
                    // Without a hint, the worst of the two: it is what the
                    // protocol says each one is when it is not there.
                    let hint = |name: &str, absent: bool| {
                        ann.get(name).and_then(|v| v.as_bool()).unwrap_or(absent)
                    };
                    let read_only = hint("readOnlyHint", false);
                    RemoteToolAnnotations {
                        read_only,
                        destructive: !read_only && hint("destructiveHint", true),
                        idempotent: hint("idempotentHint", false),
                        open_world: hint("openWorldHint", true),
                    }
                });

                self.tools_cache.push(RemoteTool {
                    name,
                    description,
                    input_schema,
                    annotations,
                });
            }
        }

        Ok(())
    }

    /// Fetch resources from the remote server via JSON-RPC resources/list.
    fn fetch_resources(&mut self) -> Result<(), McpClientError> {
        if self.simulated {
            // Simulated mode returns no resources.
            return Ok(());
        }

        let result = self.json_rpc_request("resources/list", serde_json::json!({}))?;

        if let Some(resources_arr) = result.get("resources").and_then(|r| r.as_array()) {
            for res_val in resources_arr {
                let uri = res_val
                    .get("uri")
                    .and_then(|u| u.as_str())
                    .unwrap_or("")
                    .to_string();
                let name = res_val
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string();
                let description = res_val
                    .get("description")
                    .and_then(|d| d.as_str())
                    .map(|s| s.to_string());
                let mime_type = res_val
                    .get("mimeType")
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string());

                self.resources_cache.push(RemoteResource {
                    uri,
                    name,
                    description,
                    mime_type,
                });
            }
        }

        Ok(())
    }
}

// =============================================================================
// RemoteToolRegistry
// =============================================================================

/// Aggregates tools from multiple remote MCP server connections.
///
/// Allows discovering and invoking tools across a fleet of servers by name,
/// transparently routing each call to the server that owns the tool.
pub struct RemoteToolRegistry {
    clients: Vec<(String, RemoteMcpClient)>,
    tool_index: HashMap<String, String>,
}

impl RemoteToolRegistry {
    /// Create an empty registry with no servers.
    pub fn new() -> Self {
        Self {
            clients: Vec::new(),
            tool_index: HashMap::new(),
        }
    }

    /// Register a server with the given human-readable name.
    pub fn add_server(&mut self, name: String, client: RemoteMcpClient) {
        self.clients.push((name, client));
    }

    /// Remove a server by name.  Returns `true` if a server was found and
    /// removed.
    pub fn remove_server(&mut self, name: &str) -> bool {
        let before = self.clients.len();
        self.clients.retain(|(n, _)| n != name);
        // Clean up tool index entries that pointed to the removed server.
        self.tool_index.retain(|_, srv| srv != name);
        self.clients.len() < before
    }

    /// Connect all registered servers, list their tools, and build the
    /// aggregated tool index.  Returns the total number of tools discovered.
    pub fn discover_all(&mut self) -> Result<usize, McpClientError> {
        self.tool_index.clear();

        for (name, client) in &mut self.clients {
            if !client.is_connected() {
                client.connect()?;
            }
            let tools = client.list_tools()?;
            for tool in tools {
                self.tool_index.insert(tool.name.clone(), name.clone());
            }
        }

        Ok(self.tool_index.len())
    }

    /// Look up a tool by name across all registered servers.  Returns the
    /// server name and tool reference, or `None` if not found.
    pub fn find_tool(&self, name: &str) -> Option<(&str, &RemoteTool)> {
        let server_name = self.tool_index.get(name)?;
        for (sname, client) in &self.clients {
            if sname == server_name {
                for tool in &client.tools_cache {
                    if tool.name == name {
                        return Some((sname.as_str(), tool));
                    }
                }
            }
        }
        None
    }

    /// Call a tool on the server that has it. If two have one with the same name, it
    /// is that of the last one in [`discover_all`](Self::discover_all).
    pub fn call_tool(
        &self,
        name: &str,
        arguments: &HashMap<String, serde_json::Value>,
    ) -> Result<ToolCallResult, McpClientError> {
        let server = self.tool_index.get(name);
        let (_, client) = self
            .clients
            .iter()
            .find(|(client, _)| Some(client) == server)
            .ok_or_else(|| McpClientError::ToolNotFound {
                server: self.server_names().join(", "),
                tool_name: name.to_string(),
            })?;
        client.call_tool(name, arguments)
    }

    /// Return all tools across all registered servers.
    pub fn all_tools(&self) -> Vec<(&str, &RemoteTool)> {
        let mut result = Vec::new();
        for (name, client) in &self.clients {
            for tool in &client.tools_cache {
                result.push((name.as_str(), tool));
            }
        }
        result
    }

    /// Return the names of all registered servers.
    pub fn server_names(&self) -> Vec<&str> {
        self.clients.iter().map(|(n, _)| n.as_str()).collect()
    }
}

// =============================================================================
// McpClientPool
// =============================================================================

/// Pool of reusable connections to MCP servers.
///
/// Connections are created lazily on first access and reused for subsequent
/// requests.  The pool enforces a maximum number of concurrent connections.
pub struct McpClientPool {
    configs: HashMap<String, McpClientConfig>,
    clients: HashMap<String, RemoteMcpClient>,
    max_connections: usize,
}

impl McpClientPool {
    /// Create a new pool with the given maximum number of simultaneous
    /// connections.
    pub fn new(max_connections: usize) -> Self {
        Self {
            configs: HashMap::new(),
            clients: HashMap::new(),
            max_connections,
        }
    }

    /// Register a server configuration.  The connection will be established
    /// lazily on the first call to [`get_or_connect`](Self::get_or_connect).
    pub fn register(&mut self, name: String, config: McpClientConfig) {
        self.configs.insert(name, config);
    }

    /// Return a reference to an existing (or newly-created) connected client
    /// for the given server name.
    ///
    /// If the server name has not been registered via
    /// [`register`](Self::register), returns
    /// [`McpClientError::ConnectionFailed`].  If the pool has reached
    /// `max_connections`, returns [`McpClientError::ConnectionFailed`] as well.
    pub fn get_or_connect(&mut self, name: &str) -> Result<&RemoteMcpClient, McpClientError> {
        // Already connected?
        if self.clients.contains_key(name) {
            return Ok(&self.clients[name]);
        }

        // Check capacity.
        if self.clients.len() >= self.max_connections {
            return Err(McpClientError::ConnectionFailed {
                url: name.to_string(),
                reason: format!(
                    "pool capacity reached ({}/{})",
                    self.clients.len(),
                    self.max_connections
                ),
            });
        }

        // Look up the config.
        let config = self
            .configs
            .get(name)
            .ok_or_else(|| McpClientError::ConnectionFailed {
                url: name.to_string(),
                reason: "unknown server name".to_string(),
            })?;

        let mut client = RemoteMcpClient::new(config.clone());
        client.connect()?;

        self.clients.insert(name.to_string(), client);
        Ok(&self.clients[name])
    }

    /// Disconnect all pooled clients.
    pub fn disconnect_all(&mut self) {
        for (_, client) in &mut self.clients {
            client.disconnect();
        }
        self.clients.clear();
    }

    /// Return the number of currently connected clients.
    pub fn connected_count(&self) -> usize {
        self.clients.len()
    }

    /// Return the names of all registered server configurations.
    pub fn registered_names(&self) -> Vec<&str> {
        self.configs.keys().map(|s| s.as_str()).collect()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::CannedHttpClient as Canned;

    /// The remote-client example of `docs/GUIDE.md` section 114, as code that
    /// runs. Until it was rewritten the example called
    /// `RemoteToolRegistry::from_client`, `registry.call_tool`,
    /// `pool.add_server` and `pool.call_tool`, none of which exist, and built
    /// the pool from an unrelated `PoolConfig`.
    #[test]
    fn the_guides_remote_mcp_client_example_runs() {
        let server = crate::http_client::MockHttpServer::start();
        let initialized = serde_json::json!({
            "jsonrpc": "2.0", "id": 1,
            "result": { "capabilities": { "tools": {} } }
        });
        let tools_list = serde_json::json!({
            "jsonrpc": "2.0", "id": 2,
            "result": { "tools": [{
                "name": "web_search",
                "description": "Search the web",
                "inputSchema": { "type": "object" }
            }] }
        });
        let called = serde_json::json!({
            "jsonrpc": "2.0", "id": 3,
            "result": { "content": [{ "type": "text", "text": "3 results" }], "isError": false }
        });
        server.enqueue_json(200, initialized.clone()); // client.connect
        server.enqueue_text(202, ""); // its `notifications/initialized`
        server.enqueue_json(200, tools_list); // client.list_tools
        server.enqueue_json(200, called.clone()); // client.call_tool
        server.enqueue_json(200, called.clone()); // registry.call_tool
        server.enqueue_json(200, initialized); // pool.get_or_connect
        server.enqueue_text(202, "");
        server.enqueue_json(200, called); // pooled call_tool

        let config = McpClientConfig::default()
            .with_url(server.url())
            .with_auth(McpClientAuth::BearerToken("sk-abc123".to_string()))
            .with_timeout_ms(30_000);
        let mut client = RemoteMcpClient::new(config);
        client.connect().expect("the mock answers initialize");
        assert!(
            !client.is_simulated(),
            "a server that answered must not leave the client in simulated mode"
        );

        let tools = client.list_tools().expect("tools/list");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "web_search");

        let mut args = HashMap::new();
        args.insert("query".to_string(), serde_json::json!("Rust MCP"));
        let result = client.call_tool("web_search", &args).expect("tools/call");
        assert!(!result.is_error);
        assert!(matches!(
            &result.content[0],
            ToolResultContent::Text { text } if text == "3 results"
        ));
        let (_method, _path, body) = server.last_request().expect("recorded");
        assert!(body.contains("\"tools/call\""), "{}", body);
        assert!(body.contains("Rust MCP"), "{}", body);
        let head = server.last_request_head().expect("recorded");
        assert!(
            head.to_ascii_lowercase()
                .contains("authorization: bearer sk-abc123"),
            "{}",
            head
        );

        let mut registry = RemoteToolRegistry::new();
        registry.add_server("search".to_string(), client);
        let total = registry
            .discover_all()
            .expect("already connected and listed");
        assert_eq!(total, 1);
        let (owner, tool) = registry.find_tool("web_search").expect("indexed");
        assert_eq!(owner, "search");
        assert_eq!(tool.description, "Search the web");
        assert!(registry.find_tool("no_such_tool").is_none());
        // One that is not connected and does not have it comes first
        let other = RemoteMcpClient::new(McpClientConfig::default());
        registry.clients.insert(0, ("other".to_string(), other));
        let asked = HashMap::from([("query".to_string(), serde_json::json!("again"))]);
        assert!(!registry.call_tool("web_search", &asked).unwrap().is_error);
        assert!(server.last_request().unwrap().2.contains("again"));
        assert!(registry.call_tool("no_such_tool", &asked).is_err());

        let mut pool = McpClientPool::new(4);
        pool.register(
            "search".to_string(),
            McpClientConfig::default().with_url(server.url()),
        );
        let pooled = pool
            .get_or_connect("search")
            .expect("connects on first use");
        assert!(!pooled.is_simulated());
        let hits = pooled
            .call_tool("web_search", &args)
            .expect("tools/call through the pool");
        assert_eq!(hits.content.len(), 1);
        assert_eq!(pool.connected_count(), 1);
        assert_eq!(
            server.request_count(),
            8,
            "discover_all must reuse the connection and the cached tool list"
        );
    }

    // -- McpClientConfig default values --

    #[test]
    fn test_config_default_values() {
        let cfg = McpClientConfig::default();
        assert!(cfg.url.is_empty());
        assert_eq!(cfg.timeout_ms, 30000);
        assert_eq!(cfg.max_retries, 3);
        assert_eq!(cfg.protocol_version, MCP_VERSION);
        assert_eq!(cfg.client_info.name, "ai_assistant");
        assert!(!cfg.client_info.version.is_empty());
        match cfg.auth {
            McpClientAuth::None => {} // expected
            _ => panic!("default auth should be None"),
        }
    }

    // -- McpClientAuth variants --

    #[test]
    fn test_auth_none_variant() {
        let auth = McpClientAuth::None;
        // Should serialize cleanly.
        let json = serde_json::to_string(&auth).unwrap();
        assert!(json.contains("None"));
    }

    #[test]
    fn test_auth_bearer_variant() {
        let auth = McpClientAuth::BearerToken("tok-abc123".to_string());
        let json = serde_json::to_string(&auth).unwrap();
        assert!(json.contains("tok-abc123"));
    }

    #[test]
    fn test_auth_oauth_variant() {
        let auth = McpClientAuth::OAuth {
            client_id: "cid".into(),
            client_secret: "csec".into(),
            token_url: "https://auth.example.com/token".into(),
            token: Some("access-tok".into()),
        };
        let json = serde_json::to_string(&auth).unwrap();
        assert!(json.contains("cid"));
        assert!(json.contains("csec"));
        assert!(json.contains("access-tok"));
    }

    // -- RemoteMcpClient::new --

    #[test]
    fn test_new_client_is_disconnected() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        assert!(!client.is_connected());
        assert!(client.session_id().is_none());
        assert!(client.server_capabilities().is_none());
        assert!(!client.is_simulated());
    }

    // -- connect / disconnect --

    #[test]
    fn test_connect_empty_url_returns_error() {
        let mut client = RemoteMcpClient::new(McpClientConfig::default());
        let result = client.connect();
        assert!(result.is_err());
        match result.unwrap_err() {
            McpClientError::ConnectionFailed { url, reason } => {
                assert!(url.contains("empty"), "url={}", url);
                assert!(reason.contains("empty"), "reason={}", reason);
            }
            other => panic!("expected ConnectionFailed, got {:?}", other),
        }
    }

    #[test]
    fn a_server_nobody_answers_for_is_an_error_and_not_a_simulation() {
        // A port that was free a moment ago: nothing listens there.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .expect("a free port")
            .port();
        let mut client = RemoteMcpClient::new(
            McpClientConfig::default()
                .with_url(format!("http://127.0.0.1:{port}/mcp"))
                .with_timeout_ms(2_000),
        );
        client.connect().expect_err("nobody is there");
        assert!(!client.is_connected());
        assert!(!client.is_simulated());
        // And nothing can be "called" on it afterwards.
        assert!(client.call_tool("rm", &HashMap::new()).is_err());
    }

    #[test]
    fn test_connect_success() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_connected());
        assert!(client.session_id().is_some());
        assert!(client.server_capabilities().is_some());
    }

    #[test]
    fn test_disconnect_clears_session() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_connected());

        client.disconnect();
        assert!(!client.is_connected());
        assert!(client.session_id().is_none());
        assert!(client.server_capabilities().is_none());
        assert!(!client.is_simulated());
    }

    // -- operations on disconnected client --

    #[test]
    fn test_list_tools_disconnected() {
        let mut client = RemoteMcpClient::new(McpClientConfig::default());
        assert!(client.list_tools().is_err());
    }

    #[test]
    fn test_call_tool_disconnected() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let args = HashMap::new();
        assert!(client.call_tool("anything", &args).is_err());
    }

    #[test]
    fn test_list_resources_disconnected() {
        let mut client = RemoteMcpClient::new(McpClientConfig::default());
        assert!(client.list_resources().is_err());
    }

    #[test]
    fn test_read_resource_disconnected() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        assert!(client.read_resource("file://x").is_err());
    }

    #[test]
    fn test_refresh_tools_disconnected() {
        let mut client = RemoteMcpClient::new(McpClientConfig::default());
        assert!(client.refresh_tools().is_err());
    }

    // -- operations on connected client --

    #[test]
    fn test_list_tools_connected() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        let tools = client.list_tools().unwrap();
        // Simulated server returns no tools, but the call must succeed.
        assert!(tools.is_empty());
    }

    #[test]
    fn test_call_tool_connected() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();

        let mut args = HashMap::new();
        args.insert("query".to_string(), serde_json::json!("hello"));
        let result = client.call_tool("search", &args).unwrap();
        assert!(!result.is_error);
        assert_eq!(result.content.len(), 1);
    }

    #[test]
    fn test_read_resource_connected() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        let content = client.read_resource("file:///readme.md").unwrap();
        assert_eq!(content.uri, "file:///readme.md");
        assert!(content.mime_type.is_some());
    }

    #[test]
    fn test_refresh_tools_connected() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:3000/mcp".into(),
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        // Should not error even though no real server is present.
        client.refresh_tools().unwrap();
    }

    // -- RemoteToolRegistry --

    #[test]
    fn test_registry_new_is_empty() {
        let registry = RemoteToolRegistry::new();
        assert!(registry.all_tools().is_empty());
        assert!(registry.server_names().is_empty());
    }

    #[test]
    fn test_registry_add_remove_server() {
        let mut registry = RemoteToolRegistry::new();
        let client = RemoteMcpClient::new(McpClientConfig {
            url: "http://srv1:3000/mcp".into(),
            ..Default::default()
        });
        registry.add_server("srv1".to_string(), client);
        assert_eq!(registry.server_names().len(), 1);

        assert!(registry.remove_server("srv1"));
        assert!(registry.server_names().is_empty());
        // Removing again returns false.
        assert!(!registry.remove_server("srv1"));
    }

    #[test]
    fn test_registry_find_tool_empty() {
        let registry = RemoteToolRegistry::new();
        assert!(registry.find_tool("nonexistent").is_none());
    }

    #[test]
    fn test_registry_all_tools_empty() {
        let registry = RemoteToolRegistry::new();
        assert!(registry.all_tools().is_empty());
    }

    #[test]
    fn test_registry_server_names() {
        let mut registry = RemoteToolRegistry::new();
        let c1 = RemoteMcpClient::new(McpClientConfig {
            url: "http://a:3000/mcp".into(),
            ..Default::default()
        });
        let c2 = RemoteMcpClient::new(McpClientConfig {
            url: "http://b:3000/mcp".into(),
            ..Default::default()
        });
        registry.add_server("alpha".to_string(), c1);
        registry.add_server("beta".to_string(), c2);
        let names = registry.server_names();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"alpha"));
        assert!(names.contains(&"beta"));
    }

    /// A server that accepts `connections` clients and has no tools.
    fn a_server_for(connections: usize) -> crate::http_client::MockHttpServer {
        let server = crate::http_client::MockHttpServer::start();
        for _ in 0..connections {
            server.enqueue_json(
                200,
                serde_json::json!({
                    "jsonrpc": "2.0", "id": 1,
                    "result": { "capabilities": { "tools": {} } }
                }),
            );
            server.enqueue_text(202, "");
        }
        server
    }

    #[test]
    fn test_registry_discover_all() {
        let server = a_server_for(1);
        server.enqueue_json(
            200,
            serde_json::json!({ "jsonrpc": "2.0", "id": 2, "result": { "tools": [] } }),
        );
        let mut registry = RemoteToolRegistry::new();
        let c1 = RemoteMcpClient::new(McpClientConfig {
            url: server.url(),
            ..Default::default()
        });
        registry.add_server("alpha".to_string(), c1);
        // discover_all connects the servers and lists tools.
        let count = registry.discover_all().unwrap();
        assert_eq!(count, 0);
    }

    // -- McpClientPool --

    #[test]
    fn test_pool_new() {
        let pool = McpClientPool::new(5);
        assert_eq!(pool.connected_count(), 0);
        assert!(pool.registered_names().is_empty());
    }

    #[test]
    fn test_pool_register() {
        let mut pool = McpClientPool::new(5);
        pool.register(
            "srv1".to_string(),
            McpClientConfig {
                url: "http://srv1:3000/mcp".into(),
                ..Default::default()
            },
        );
        assert_eq!(pool.registered_names().len(), 1);
        assert_eq!(pool.connected_count(), 0);
    }

    #[test]
    fn test_pool_get_or_connect_unknown() {
        let mut pool = McpClientPool::new(5);
        let result = pool.get_or_connect("unknown");
        assert!(result.is_err());
        match result.unwrap_err() {
            McpClientError::ConnectionFailed { reason, .. } => {
                assert!(reason.contains("unknown server"), "reason={}", reason);
            }
            other => panic!("expected ConnectionFailed, got {:?}", other),
        }
    }

    #[test]
    fn test_pool_get_or_connect_success() {
        let server = a_server_for(1);
        let mut pool = McpClientPool::new(5);
        pool.register(
            "srv1".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );
        let client = pool.get_or_connect("srv1").unwrap();
        assert!(client.is_connected());
        assert_eq!(pool.connected_count(), 1);
    }

    #[test]
    fn test_pool_disconnect_all() {
        let server = a_server_for(1);
        let mut pool = McpClientPool::new(5);
        pool.register(
            "srv1".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );
        pool.get_or_connect("srv1").unwrap();
        assert_eq!(pool.connected_count(), 1);

        pool.disconnect_all();
        assert_eq!(pool.connected_count(), 0);
    }

    #[test]
    fn test_pool_connected_count() {
        let server = a_server_for(2);
        let mut pool = McpClientPool::new(10);
        assert_eq!(pool.connected_count(), 0);

        pool.register(
            "a".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );
        pool.register(
            "b".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );

        pool.get_or_connect("a").unwrap();
        assert_eq!(pool.connected_count(), 1);

        pool.get_or_connect("b").unwrap();
        assert_eq!(pool.connected_count(), 2);
    }

    #[test]
    fn test_pool_capacity_limit() {
        let server = a_server_for(1);
        let mut pool = McpClientPool::new(1);
        pool.register(
            "a".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );
        pool.register(
            "b".to_string(),
            McpClientConfig {
                url: server.url(),
                ..Default::default()
            },
        );

        pool.get_or_connect("a").unwrap();
        let result = pool.get_or_connect("b");
        assert!(result.is_err());
        match result.unwrap_err() {
            McpClientError::ConnectionFailed { reason, .. } => {
                assert!(reason.contains("capacity"), "reason={}", reason);
            }
            other => panic!("expected ConnectionFailed, got {:?}", other),
        }
    }

    // -- Data type construction tests --

    #[test]
    fn test_tool_call_result_construction() {
        let result = ToolCallResult {
            content: vec![
                ToolResultContent::Text {
                    text: "hello".into(),
                },
                ToolResultContent::Image {
                    data: "base64data".into(),
                    mime_type: "image/png".into(),
                },
            ],
            is_error: false,
        };
        assert_eq!(result.content.len(), 2);
        assert!(!result.is_error);

        // Serialization round-trip.
        let json = serde_json::to_string(&result).unwrap();
        let deserialized: ToolCallResult = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.content.len(), 2);
        assert!(!deserialized.is_error);
    }

    #[test]
    fn test_tool_result_content_variants() {
        let text = ToolResultContent::Text { text: "hi".into() };
        let image = ToolResultContent::Image {
            data: "abc".into(),
            mime_type: "image/jpeg".into(),
        };
        let resource = ToolResultContent::Resource {
            uri: "file:///a.txt".into(),
            mime_type: Some("text/plain".into()),
            text: Some("content".into()),
        };

        // Ensure all three serialize.
        for variant in &[&text, &image, &resource] {
            let json = serde_json::to_string(variant).unwrap();
            assert!(!json.is_empty());
        }
    }

    #[test]
    fn test_remote_tool_with_annotations() {
        let tool = RemoteTool {
            name: "file_search".into(),
            description: "Search files on the server".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" }
                }
            }),
            annotations: Some(RemoteToolAnnotations {
                read_only: true,
                destructive: false,
                idempotent: true,
                open_world: false,
            }),
        };
        assert_eq!(tool.name, "file_search");
        let ann = tool.annotations.as_ref().unwrap();
        assert!(ann.read_only);
        assert!(!ann.destructive);
        assert!(ann.idempotent);
        assert!(!ann.open_world);

        // Serialization round-trip.
        let json = serde_json::to_string(&tool).unwrap();
        let deserialized: RemoteTool = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.name, "file_search");
    }

    #[test]
    fn test_remote_resource_construction() {
        let resource = RemoteResource {
            uri: "file:///docs/readme.md".into(),
            name: "README".into(),
            description: Some("Project readme".into()),
            mime_type: Some("text/markdown".into()),
        };
        assert_eq!(resource.uri, "file:///docs/readme.md");
        assert_eq!(resource.name, "README");
        assert!(resource.description.is_some());
        assert!(resource.mime_type.is_some());

        // Serialization round-trip.
        let json = serde_json::to_string(&resource).unwrap();
        let deserialized: RemoteResource = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.uri, "file:///docs/readme.md");
    }

    #[test]
    fn test_server_capabilities_default() {
        let caps = ServerCapabilities::default();
        assert!(caps.tools);
        assert!(caps.resources);
        assert!(!caps.prompts);
        assert!(!caps.logging);

        // Serialization round-trip.
        let json = serde_json::to_string(&caps).unwrap();
        let deserialized: ServerCapabilities = serde_json::from_str(&json).unwrap();
        assert!(deserialized.tools);
        assert!(deserialized.resources);
    }

    // =====================================================================
    // New tests for real HTTP / simulated fallback / JSON-RPC
    // =====================================================================

    #[test]
    fn test_connect_simulated_fallback() {
        // Connect to a URL where no server is running; should fall back to
        // simulated mode without error.
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_connected());
        assert!(client.is_simulated());
        assert!(client.session_id().is_some());
        // Simulated session IDs start with "mcp-sess-".
        assert!(client.session_id().unwrap().starts_with("mcp-sess-"));
    }

    #[test]
    fn test_call_tool_simulated_mode() {
        // Verify that simulated mode echoes back the tool name and arguments.
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());

        let mut args = HashMap::new();
        args.insert("query".to_string(), serde_json::json!("test_value"));
        let result = client.call_tool("my_tool", &args).unwrap();
        assert!(!result.is_error);
        assert_eq!(result.content.len(), 1);

        match &result.content[0] {
            ToolResultContent::Text { text } => {
                let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
                assert_eq!(parsed["tool"], "my_tool");
                assert_eq!(parsed["arguments"]["query"], "test_value");
            }
            other => panic!("expected Text, got {:?}", other),
        }
    }

    #[test]
    fn test_read_resource_simulated_mode() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());

        let content = client.read_resource("file:///test.txt").unwrap();
        assert_eq!(content.uri, "file:///test.txt");
        assert_eq!(content.mime_type.as_deref(), Some("text/plain"));
        assert_eq!(content.text.as_deref(), Some(""));
        assert!(content.blob.is_none());
    }

    #[test]
    fn test_fetch_tools_simulated_mode() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());

        let tools = client.list_tools().unwrap();
        assert!(tools.is_empty());
    }

    #[test]
    fn test_fetch_resources_simulated_mode() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());

        let resources = client.list_resources().unwrap();
        assert!(resources.is_empty());
    }

    #[test]
    fn test_request_id_incrementing() {
        let client = RemoteMcpClient::new(McpClientConfig::default());

        let id1 = client.next_request_id();
        let id2 = client.next_request_id();
        let id3 = client.next_request_id();

        assert_eq!(id1, 1);
        assert_eq!(id2, 2);
        assert_eq!(id3, 3);
        // IDs are strictly monotonically increasing.
        assert!(id1 < id2);
        assert!(id2 < id3);
    }

    #[test]
    fn test_json_rpc_request_format() {
        // Verify the JSON-RPC request envelope structure by examining
        // what would be serialized.
        let client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:9999/mcp".into(),
            protocol_version: "2025-03-26".into(),
            ..Default::default()
        });

        let id = client.next_request_id();
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "test_tool",
                "arguments": { "key": "value" }
            }
        });

        // Verify envelope structure.
        assert_eq!(body["jsonrpc"], "2.0");
        assert_eq!(body["id"], 1);
        assert_eq!(body["method"], "tools/call");
        assert_eq!(body["params"]["name"], "test_tool");
        assert_eq!(body["params"]["arguments"]["key"], "value");
    }

    fn a_client_with(auth: McpClientAuth, answer: (u16, &str)) -> (RemoteMcpClient, Arc<Canned>) {
        let server = Arc::new(Canned::new(answer.0, answer.1));
        let config = McpClientConfig {
            url: "http://mcp.test/mcp".into(),
            auth,
            ..Default::default()
        };
        let client = RemoteMcpClient::new(config).with_http_client(server.clone());
        (client, server)
    }

    const EMPTY_ANSWER: (u16, &str) = (200, r#"{"jsonrpc":"2.0","id":1,"result":{}}"#);

    #[test]
    fn the_token_goes_in_the_request_and_not_in_the_debug_text() {
        let oauth = |token: Option<&str>| McpClientAuth::OAuth {
            client_id: "cid".into(),
            client_secret: "csec".into(),
            token_url: "https://auth.example.com/token".into(),
            token: token.map(str::to_string),
        };
        for (auth, sent) in [
            (McpClientAuth::BearerToken("t0k".into()), Some("Bearer t0k")),
            (oauth(Some("0auth")), Some("Bearer 0auth")),
            (McpClientAuth::None, None),
        ] {
            let (mut client, server) = a_client_with(auth, EMPTY_ANSWER);
            client.connect().unwrap();
            let request = server.seen();
            let mut headers = request.headers.iter();
            let header = headers.find(|(name, _)| name == "Authorization");
            assert_eq!(header.map(|(_, value)| value.as_str()), sent);
            let shown = format!("{client:?}");
            assert!(
                !shown.contains("t0k") && !shown.contains("0auth"),
                "{shown}"
            );
            assert!(!shown.contains("csec"), "{shown}");
        }
    }

    fn a_client_of(auth: McpClientAuth, answers: &[(u16, &str)]) -> (RemoteMcpClient, Arc<Canned>) {
        let answers = answers
            .iter()
            .map(|(s, body)| (*s, body.as_bytes().to_vec()));
        let server = Arc::new(Canned::sequence(answers.collect()));
        let config = McpClientConfig::default()
            .with_url("http://mcp.test/mcp".into())
            .with_auth(auth);
        let client = RemoteMcpClient::new(config).with_http_client(server.clone());
        (client, server)
    }

    #[test]
    fn credentials_without_a_token_ask_for_it() {
        let auth = || McpClientAuth::OAuth {
            client_id: "me&you".into(),
            client_secret: "s".into(),
            token_url: "https://auth.test/token".into(),
            token: None,
        };
        let given = r#"{"access_token":"g1ven","token_type":"bearer"}"#;
        let (mut client, server) = a_client_of(auth(), &[(200, given), EMPTY_ANSWER]);
        client.connect().unwrap();
        let sent = server.seen();
        assert_eq!(sent.url, "http://mcp.test/mcp");
        assert!(sent
            .headers
            .iter()
            .any(|(_, value)| value == "Bearer g1ven"));
        // Without a token there is no connection, instead of one without credentials.
        for refused in [(401, "{}"), (200, "{}")] {
            let (mut client, server) = a_client_of(auth(), &[refused]);
            let error = client.connect().unwrap_err();
            assert!(
                matches!(error, McpClientError::AuthFailed { .. }),
                "{error}"
            );
            let form = String::from_utf8(server.seen().body.unwrap()).unwrap();
            assert!(form.contains("client_id=me%26you"), "{form}");
        }
    }

    #[test]
    fn what_can_be_repeated_is_and_a_tool_call_is_not() {
        let busy = (503, "busy");
        let (mut client, server) = a_client_of(McpClientAuth::None, &[busy, EMPTY_ANSWER]);
        client.connect().unwrap();
        // The refused one, the good one and the notification.
        assert_eq!(server.calls(), 3);
        let (mut client, server) =
            a_client_of(McpClientAuth::None, &[EMPTY_ANSWER, (202, ""), busy]);
        client.connect().unwrap();
        assert!(client.call_tool("pay", &HashMap::new()).is_err());
        assert_eq!(server.calls(), 3);
    }

    #[test]
    fn the_version_the_server_speaks_is_one_of_ours() {
        let with = |version: &str| {
            let answer =
                format!(r#"{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":"{version}"}}}}"#);
            a_client_of(McpClientAuth::None, &[(200, &answer)])
                .0
                .connect()
        };
        assert!(with(MCP_VERSION_PREVIOUS).is_ok());
        let error = with("1999-01-01").unwrap_err();
        assert!(
            matches!(error, McpClientError::ProtocolMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn the_answer_is_found_among_the_events() {
        let events = b"event: message\r\ndata: {\"method\":\"notifications/progress\"}\r\n\r\n\
            data: {\"id\": 7,\r\ndata: \"result\": {}}\r\n\r\n";
        let seven = serde_json::json!(7);
        assert_eq!(answer_in_events(events, &seven).unwrap()["id"], 7);
        assert!(answer_in_events(events, &serde_json::json!(8)).is_err());
    }

    #[test]
    fn a_tool_that_does_not_say_what_it_does_may_destroy() {
        let tools = r#"{"jsonrpc":"2.0","id":2,"result":{"tools":[
            {"name":"read","annotations":{"readOnlyHint":true}},
            {"name":"quiet","annotations":{}},
            {"name":"add","annotations":{"destructiveHint":false,"openWorldHint":false}}]}}"#;
        let (mut client, _) = a_client_of(
            McpClientAuth::None,
            &[EMPTY_ANSWER, (202, ""), (200, tools)],
        );
        client.connect().unwrap();
        let tools = client.list_tools().unwrap();
        let said: Vec<_> = tools
            .iter()
            .map(|tool| tool.annotations.as_ref().unwrap())
            .map(|a| (a.read_only, a.destructive, a.open_world))
            .collect();
        assert_eq!(
            said,
            [
                (true, false, true),
                (false, true, true),
                (false, false, false)
            ]
        );
    }

    #[test]
    fn what_the_server_refuses_keeps_its_reason() {
        for (status, code) in [
            (401, "MCP_CLIENT_AUTH_FAILED"),
            (403, "MCP_CLIENT_AUTH_FAILED"),
            (404, "MCP_CLIENT_CONNECTION_FAILED"),
            (500, "MCP_CLIENT_SERVER_ERROR"),
        ] {
            let (mut client, _) = a_client_with(McpClientAuth::None, (status, "because of this"));
            let error = client.connect().unwrap_err();
            assert_eq!(
                crate::error_taxonomy::ErrorCode::code(&error),
                code,
                "{status}"
            );
            assert!(error.to_string().contains("because of this"), "{error}");
            assert!(!client.is_connected());
        }
        let refused = r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"no such"}}"#;
        let (mut client, _) = a_client_with(McpClientAuth::None, (200, refused));
        let error = client.connect().unwrap_err();
        let McpClientError::ServerError { code, message, .. } = error else {
            panic!("{error}");
        };
        assert_eq!((code, message.as_str()), (-32601, "no such"));
        let (mut client, _) = a_client_with(McpClientAuth::None, (200, "<html>"));
        let error = client.connect().unwrap_err();
        assert!(
            matches!(error, McpClientError::ProtocolMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_server_that_takes_the_connection_and_says_nothing_is_a_timeout() {
        let server = crate::http_client::StallingServer::start();
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: server.url(),
            timeout_ms: 300,
            ..Default::default()
        });
        let error = client.connect().unwrap_err();
        assert!(
            matches!(
                error,
                McpClientError::Timeout {
                    timeout_ms: 300,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn test_error_mapping_connection_refused() {
        // Attempt a real connect to a port that is almost certainly not
        // listening. The try_real_connect should fail with ConnectionFailed.
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19998/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });

        let result = client.try_real_connect();
        assert!(result.is_err());
        match result.unwrap_err() {
            McpClientError::ConnectionFailed { url, reason } => {
                assert!(url.contains("127.0.0.1:19998"), "url={}", url);
                assert!(!reason.is_empty(), "reason should not be empty");
            }
            other => panic!("expected ConnectionFailed, got {:?}", other),
        }
    }

    #[test]
    fn test_error_mapping_timeout() {
        // Use a non-routable IP to force a timeout with a very short timeout.
        // 192.0.2.1 is in the TEST-NET-1 range (RFC 5737) and should not be
        // routable, causing a timeout or connection failure.
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://192.0.2.1:9999/mcp".into(),
            timeout_ms: 500,
            ..Default::default()
        });

        let result = client.try_real_connect();
        assert!(result.is_err());
        // Could be Timeout or ConnectionFailed depending on the OS; both are
        // acceptable for a non-routable address.
        match result.unwrap_err() {
            McpClientError::Timeout { .. } | McpClientError::ConnectionFailed { .. } => {
                // Either is acceptable.
            }
            other => panic!("expected Timeout or ConnectionFailed, got {:?}", other),
        }
    }

    #[test]
    fn the_session_the_server_gives_goes_back_in_what_follows() {
        let server = crate::http_client::MockHttpServer::start();
        let session = vec![("mcp-session-id".to_string(), "s-42".to_string())];
        server.enqueue_with_headers(200, session, EMPTY_ANSWER.1);
        server.enqueue_text(202, "");
        server.enqueue_text(200, EMPTY_ANSWER.1);
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: server.url(),
            ..Default::default()
        });
        client.connect().unwrap();
        assert_eq!(client.session_id(), Some("s-42"));
        let head = |server: &crate::http_client::MockHttpServer| {
            server.last_request_head().unwrap().to_ascii_lowercase()
        };
        assert!(head(&server).contains("mcp-session-id: s-42"));
        client.refresh_tools().unwrap();
        assert!(head(&server).contains("mcp-session-id: s-42"));
    }

    #[test]
    fn test_parse_tool_result_content_text() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "content": [
                { "type": "text", "text": "Hello world" }
            ]
        });
        let content = client.parse_tool_result_content(&result);
        assert_eq!(content.len(), 1);
        match &content[0] {
            ToolResultContent::Text { text } => assert_eq!(text, "Hello world"),
            other => panic!("expected Text, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_tool_result_content_image() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "content": [
                { "type": "image", "data": "iVBOR...", "mimeType": "image/png" }
            ]
        });
        let content = client.parse_tool_result_content(&result);
        assert_eq!(content.len(), 1);
        match &content[0] {
            ToolResultContent::Image { data, mime_type } => {
                assert_eq!(data, "iVBOR...");
                assert_eq!(mime_type, "image/png");
            }
            other => panic!("expected Image, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_tool_result_content_resource() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "content": [
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///data.json",
                        "mimeType": "application/json",
                        "text": "{\"key\":\"val\"}"
                    }
                }
            ]
        });
        let content = client.parse_tool_result_content(&result);
        assert_eq!(content.len(), 1);
        match &content[0] {
            ToolResultContent::Resource {
                uri,
                mime_type,
                text,
            } => {
                assert_eq!(uri, "file:///data.json");
                assert_eq!(mime_type.as_deref(), Some("application/json"));
                assert_eq!(text.as_deref(), Some("{\"key\":\"val\"}"));
            }
            other => panic!("expected Resource, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_tool_result_content_mixed() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "content": [
                { "type": "text", "text": "line 1" },
                { "type": "image", "data": "abc", "mimeType": "image/gif" },
                { "type": "text", "text": "line 2" }
            ]
        });
        let content = client.parse_tool_result_content(&result);
        assert_eq!(content.len(), 3);
    }

    #[test]
    fn test_parse_tool_result_content_empty() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({});
        let content = client.parse_tool_result_content(&result);
        assert!(content.is_empty());
    }

    #[test]
    fn test_parse_server_capabilities_full() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {},
                "logging": {}
            }
        });
        let caps = client.parse_server_capabilities(&result);
        assert!(caps.tools);
        assert!(caps.resources);
        assert!(caps.prompts);
        assert!(caps.logging);
    }

    #[test]
    fn test_parse_server_capabilities_partial() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({
            "capabilities": {
                "tools": {}
            }
        });
        let caps = client.parse_server_capabilities(&result);
        assert!(caps.tools);
        assert!(!caps.resources);
        assert!(!caps.prompts);
        assert!(!caps.logging);
    }

    #[test]
    fn test_parse_server_capabilities_empty() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        let result = serde_json::json!({});
        let caps = client.parse_server_capabilities(&result);
        assert!(!caps.tools);
        assert!(!caps.resources);
        assert!(!caps.prompts);
        assert!(!caps.logging);
    }

    #[test]
    fn test_simulated_flag_after_disconnect() {
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://127.0.0.1:19999/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());

        client.disconnect();
        assert!(!client.is_simulated());
    }

    #[test]
    fn test_next_id_starts_at_one() {
        let client = RemoteMcpClient::new(McpClientConfig::default());
        assert_eq!(client.next_request_id(), 1);
    }

    #[test]
    fn test_connect_sets_simulated_on_fallback() {
        // Using a hostname that will definitely fail to connect.
        let mut client = RemoteMcpClient::new(McpClientConfig {
            url: "http://localhost:19997/mcp".into(),
            timeout_ms: 1000,
            ..Default::default()
        });
        assert!(!client.is_simulated());
        client.connect_simulated().unwrap();
        assert!(client.is_simulated());
        assert!(client.is_connected());
    }

    #[test]
    fn test_validate_tool_arguments_scans_nested_and_encoded() {
        use serde_json::json;

        // Top-level public URL: allowed.
        let ok = HashMap::from([("url".to_string(), json!("https://api.example.com/v1"))]);
        assert!(RemoteMcpClient::validate_tool_arguments(&ok).is_ok());

        // URL nested inside an object must be caught (previously bypassed the
        // top-level-only scan).
        let nested_obj = HashMap::from([(
            "request".to_string(),
            json!({ "url": "http://169.254.169.254/latest/meta-data/" }),
        )]);
        assert!(RemoteMcpClient::validate_tool_arguments(&nested_obj).is_err());

        // URL nested inside an array must be caught.
        let nested_arr = HashMap::from([(
            "urls".to_string(),
            json!(["https://ok.example.com", "http://10.0.0.1/"]),
        )]);
        assert!(RemoteMcpClient::validate_tool_arguments(&nested_arr).is_err());

        // Encoded-decimal loopback (caught via the shared normalizer).
        let encoded = HashMap::from([("u".to_string(), json!("http://2130706433/"))]);
        assert!(RemoteMcpClient::validate_tool_arguments(&encoded).is_err());
    }
}
