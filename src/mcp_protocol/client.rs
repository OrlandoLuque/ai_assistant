//! MCP Client for connecting to MCP servers.

use std::collections::HashMap;
use std::sync::Arc;

use super::types::*;
use crate::http_client::{HttpClient, HttpRequest, UreqClient};

/// MCP Client for connecting to MCP servers
pub struct McpClient {
    server_url: String,
    initialized: bool,
    server_capabilities: Option<McpServerCapabilities>,
    request_id: u64,
    client: Arc<dyn HttpClient>,
}

impl McpClient {
    pub fn new(server_url: &str) -> Self {
        Self {
            server_url: server_url.to_string(),
            initialized: false,
            server_capabilities: None,
            request_id: 0,
            client: Arc::new(UreqClient),
        }
    }

    /// The same client over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    fn next_id(&mut self) -> u64 {
        self.request_id += 1;
        self.request_id
    }

    /// Initialize connection with server
    pub fn initialize(&mut self) -> Result<McpServerCapabilities, McpError> {
        let request = McpRequest::new("initialize")
            .with_id(self.next_id())
            .with_params(serde_json::json!({
                "protocolVersion": MCP_VERSION,
                "clientInfo": {
                    "name": "ai_assistant",
                    "version": "0.1.0"
                },
                "capabilities": {}
            }));

        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            let capabilities: McpServerCapabilities = result
                .get("capabilities")
                .cloned()
                .and_then(|c| serde_json::from_value(c).ok())
                .unwrap_or_default();

            self.server_capabilities = Some(capabilities.clone());
            self.initialized = true;

            // Send initialized notification (fire-and-forget per MCP spec)
            let mut notif = McpRequest::new("notifications/initialized");
            notif.id = None;
            let _ = self.send_notification(notif);

            Ok(capabilities)
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// List available tools
    pub fn list_tools(&mut self) -> Result<Vec<McpTool>, McpError> {
        let request = McpRequest::new("tools/list").with_id(self.next_id());
        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            listed(&result, "tools")
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// Call a tool
    pub fn call_tool(
        &mut self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<serde_json::Value, McpError> {
        let request = McpRequest::new("tools/call")
            .with_id(self.next_id())
            .with_params(serde_json::json!({
                "name": name,
                "arguments": arguments
            }));

        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            Ok(result)
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// List available resources
    pub fn list_resources(&mut self) -> Result<Vec<McpResource>, McpError> {
        let request = McpRequest::new("resources/list").with_id(self.next_id());
        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            listed(&result, "resources")
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// Read a resource
    pub fn read_resource(&mut self, uri: &str) -> Result<Vec<McpResourceContent>, McpError> {
        let request = McpRequest::new("resources/read")
            .with_id(self.next_id())
            .with_params(serde_json::json!({ "uri": uri }));

        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            listed(&result, "contents")
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// List available prompts
    pub fn list_prompts(&mut self) -> Result<Vec<McpPrompt>, McpError> {
        let request = McpRequest::new("prompts/list").with_id(self.next_id());
        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            listed(&result, "prompts")
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// Get a prompt
    pub fn get_prompt(
        &mut self,
        name: &str,
        arguments: HashMap<String, String>,
    ) -> Result<Vec<McpPromptMessage>, McpError> {
        let request = McpRequest::new("prompts/get")
            .with_id(self.next_id())
            .with_params(serde_json::json!({
                "name": name,
                "arguments": arguments
            }));

        let response = self.send_request(request)?;

        if let Some(result) = response.result {
            listed(&result, "messages")
        } else {
            Err(response
                .error
                .unwrap_or(McpError::internal_error("No result")))
        }
    }

    /// Send a notification to the server (fire-and-forget, no response expected)
    fn send_notification(&self, request: McpRequest) -> Result<(), McpError> {
        self.post(&request).map(|_| ())
    }

    /// Send a request to the server (HTTP implementation)
    fn send_request(&self, request: McpRequest) -> Result<McpResponse, McpError> {
        let body = self.post(&request)?;
        serde_json::from_slice(&body).map_err(|e| McpError::parse_error(&e.to_string()))
    }

    fn post(&self, request: &McpRequest) -> Result<Vec<u8>, McpError> {
        let send = || {
            let body = serde_json::to_value(request)?;
            let response = self
                .client
                .send(&HttpRequest::post_json(&self.server_url, &body)?)?;
            response.error_for_status()?;
            Ok(response.body)
        };
        send().map_err(|e: anyhow::Error| McpError::internal_error(&format!("{e:#}")))
    }
}

/// The list called `name` of a result. One that is not there or is not what it
/// should be is an error, and not a server with nothing to offer.
fn listed<T: serde::de::DeserializeOwned>(
    result: &serde_json::Value,
    name: &str,
) -> Result<Vec<T>, McpError> {
    let list = result.get(name).cloned().unwrap_or_default();
    serde_json::from_value(list).map_err(|e| McpError::parse_error(&format!("{name}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::CannedHttpClient;

    fn against(status: u16, body: &str) -> McpClient {
        let served = Arc::new(CannedHttpClient::new(status, body));
        McpClient::new("http://mcp.test").with_http_client(served)
    }

    #[test]
    fn a_list_that_cannot_be_read_is_not_an_empty_list() {
        let none = r#"{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}"#;
        assert!(against(200, none).list_tools().unwrap().is_empty());
        for wrong in [
            r#"{"jsonrpc":"2.0","id":1,"result":{}}"#,
            r#"{"jsonrpc":"2.0","id":1,"result":{"tools":[{"nombre":"x"}]}}"#,
        ] {
            assert!(against(200, wrong).list_tools().is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_refusal_says_why() {
        let error = against(401, "token expired").list_tools().unwrap_err();
        assert!(error.message.contains("token expired"), "{}", error.message);
        let request = McpRequest::new("notifications/initialized");
        assert!(against(500, "").send_notification(request.clone()).is_err());
        assert!(against(202, "").send_notification(request).is_ok());
    }
}
