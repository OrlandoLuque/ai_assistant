//! OpenAPI and JSON Schema export functionality
//!
//! This module provides utilities for exporting API definitions
//! in OpenAPI 3.0 and JSON Schema formats.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// OpenAPI 3.0 specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiSpec {
    pub openapi: String,
    pub info: OpenApiInfo,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub servers: Vec<OpenApiServer>,
    pub paths: HashMap<String, OpenApiPathItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub components: Option<OpenApiComponents>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tags: Vec<OpenApiTag>,
}

impl Default for OpenApiSpec {
    fn default() -> Self {
        Self {
            openapi: "3.0.3".to_string(),
            info: OpenApiInfo::default(),
            servers: Vec::new(),
            paths: HashMap::new(),
            components: None,
            tags: Vec::new(),
        }
    }
}

/// API info
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiInfo {
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact: Option<OpenApiContact>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<OpenApiLicense>,
}

impl Default for OpenApiInfo {
    fn default() -> Self {
        Self {
            title: "AI Assistant API".to_string(),
            description: Some("Local LLM provider API".to_string()),
            version: "1.0.0".to_string(),
            contact: None,
            license: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiContact {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiLicense {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiServer {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiTag {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OpenApiPathItem {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub get: Option<OpenApiOperation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post: Option<OpenApiOperation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub put: Option<OpenApiOperation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delete: Option<OpenApiOperation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch: Option<OpenApiOperation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiOperation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "operationId")]
    pub operation_id: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub parameters: Vec<OpenApiParameter>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "requestBody")]
    pub request_body: Option<OpenApiRequestBody>,
    pub responses: HashMap<String, OpenApiResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiParameter {
    pub name: String,
    #[serde(rename = "in")]
    pub location: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub required: bool,
    pub schema: JsonSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiRequestBody {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub content: HashMap<String, OpenApiMediaType>,
    #[serde(default)]
    pub required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiMediaType {
    pub schema: JsonSchema,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub example: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiResponse {
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<HashMap<String, OpenApiMediaType>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OpenApiComponents {
    #[serde(skip_serializing_if = "HashMap::is_empty", default)]
    pub schemas: HashMap<String, JsonSchema>,
    #[serde(
        skip_serializing_if = "HashMap::is_empty",
        default,
        rename = "securitySchemes"
    )]
    pub security_schemes: HashMap<String, OpenApiSecurityScheme>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenApiSecurityScheme {
    #[serde(rename = "type")]
    pub scheme_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "in")]
    pub location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheme: Option<String>,
}

/// JSON Schema definition
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JsonSchema {
    #[serde(skip_serializing_if = "Option::is_none", rename = "$ref")]
    pub reference: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "type")]
    pub schema_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "default")]
    pub default_value: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub example: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "enum")]
    pub enum_values: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub properties: Option<HashMap<String, JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub items: Option<Box<JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub maximum: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "minLength")]
    pub min_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "maxLength")]
    pub max_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        rename = "additionalProperties"
    )]
    pub additional_properties: Option<Box<JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "oneOf")]
    pub one_of: Option<Vec<JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "anyOf")]
    pub any_of: Option<Vec<JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "allOf")]
    pub all_of: Option<Vec<JsonSchema>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nullable: Option<bool>,
}

impl JsonSchema {
    /// Create a string schema
    pub fn string() -> Self {
        Self {
            schema_type: Some("string".to_string()),
            ..Default::default()
        }
    }

    /// Create an integer schema
    pub fn integer() -> Self {
        Self {
            schema_type: Some("integer".to_string()),
            ..Default::default()
        }
    }

    /// Create a number schema
    pub fn number() -> Self {
        Self {
            schema_type: Some("number".to_string()),
            ..Default::default()
        }
    }

    /// Create a boolean schema
    pub fn boolean() -> Self {
        Self {
            schema_type: Some("boolean".to_string()),
            ..Default::default()
        }
    }

    /// Create an array schema
    pub fn array(items: JsonSchema) -> Self {
        Self {
            schema_type: Some("array".to_string()),
            items: Some(Box::new(items)),
            ..Default::default()
        }
    }

    /// Create an object schema
    pub fn object() -> Self {
        Self {
            schema_type: Some("object".to_string()),
            properties: Some(HashMap::new()),
            ..Default::default()
        }
    }

    /// Create a reference
    pub fn reference(path: impl Into<String>) -> Self {
        Self {
            reference: Some(path.into()),
            ..Default::default()
        }
    }

    /// Add description
    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }

    /// Add property to object
    pub fn with_property(mut self, name: impl Into<String>, schema: JsonSchema) -> Self {
        if self.properties.is_none() {
            self.properties = Some(HashMap::new());
        }
        self.properties
            .as_mut()
            .expect("properties must be initialized")
            .insert(name.into(), schema);
        self
    }

    /// Mark property as required
    pub fn with_required(mut self, names: Vec<&str>) -> Self {
        self.required = Some(names.into_iter().map(|s| s.to_string()).collect());
        self
    }

    /// Add format
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// Add enum values
    pub fn with_enum(mut self, values: Vec<serde_json::Value>) -> Self {
        self.enum_values = Some(values);
        self
    }
}

/// Builder for OpenAPI specs
pub struct OpenApiBuilder {
    spec: OpenApiSpec,
}

impl Default for OpenApiBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenApiBuilder {
    pub fn new() -> Self {
        Self {
            spec: OpenApiSpec::default(),
        }
    }

    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.spec.info.title = title.into();
        self
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.spec.info.description = Some(desc.into());
        self
    }

    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.spec.info.version = version.into();
        self
    }

    pub fn server(mut self, url: impl Into<String>, description: Option<&str>) -> Self {
        self.spec.servers.push(OpenApiServer {
            url: url.into(),
            description: description.map(|s| s.to_string()),
        });
        self
    }

    pub fn tag(mut self, name: impl Into<String>, description: Option<&str>) -> Self {
        self.spec.tags.push(OpenApiTag {
            name: name.into(),
            description: description.map(|s| s.to_string()),
        });
        self
    }

    pub fn path(mut self, path: impl Into<String>, item: OpenApiPathItem) -> Self {
        self.spec.paths.insert(path.into(), item);
        self
    }

    pub fn schema(mut self, name: impl Into<String>, schema: JsonSchema) -> Self {
        if self.spec.components.is_none() {
            self.spec.components = Some(OpenApiComponents::default());
        }
        self.spec
            .components
            .as_mut()
            .expect("components must be initialized")
            .schemas
            .insert(name.into(), schema);
        self
    }

    pub fn build(self) -> OpenApiSpec {
        self.spec
    }
}

/// Operation builder
pub struct OperationBuilder {
    operation: OpenApiOperation,
}

impl Default for OperationBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl OperationBuilder {
    pub fn new() -> Self {
        Self {
            operation: OpenApiOperation {
                summary: None,
                description: None,
                operation_id: None,
                tags: Vec::new(),
                parameters: Vec::new(),
                request_body: None,
                responses: HashMap::new(),
            },
        }
    }

    pub fn summary(mut self, summary: impl Into<String>) -> Self {
        self.operation.summary = Some(summary.into());
        self
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.operation.description = Some(desc.into());
        self
    }

    pub fn operation_id(mut self, id: impl Into<String>) -> Self {
        self.operation.operation_id = Some(id.into());
        self
    }

    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.operation.tags.push(tag.into());
        self
    }

    pub fn query_param(
        mut self,
        name: impl Into<String>,
        schema: JsonSchema,
        required: bool,
    ) -> Self {
        self.operation.parameters.push(OpenApiParameter {
            name: name.into(),
            location: "query".to_string(),
            description: schema.description.clone(),
            required,
            schema,
        });
        self
    }

    pub fn path_param(mut self, name: impl Into<String>, schema: JsonSchema) -> Self {
        self.operation.parameters.push(OpenApiParameter {
            name: name.into(),
            location: "path".to_string(),
            description: schema.description.clone(),
            required: true,
            schema,
        });
        self
    }

    pub fn request_body(mut self, schema: JsonSchema, required: bool) -> Self {
        let mut content = HashMap::new();
        content.insert(
            "application/json".to_string(),
            OpenApiMediaType {
                schema,
                example: None,
            },
        );
        self.operation.request_body = Some(OpenApiRequestBody {
            description: None,
            content,
            required,
        });
        self
    }

    pub fn response(
        mut self,
        status: &str,
        description: impl Into<String>,
        schema: Option<JsonSchema>,
    ) -> Self {
        let content = schema.map(|s| {
            let mut map = HashMap::new();
            map.insert(
                "application/json".to_string(),
                OpenApiMediaType {
                    schema: s,
                    example: None,
                },
            );
            map
        });
        self.operation.responses.insert(
            status.to_string(),
            OpenApiResponse {
                description: description.into(),
                content,
            },
        );
        self
    }

    pub fn build(self) -> OpenApiOperation {
        self.operation
    }
}

/// Generate OpenAPI spec for AI Assistant
pub fn generate_ai_assistant_spec() -> OpenApiSpec {
    OpenApiBuilder::new()
        .title("AI Assistant API")
        .description("Local LLM provider API for chat completions, embeddings, and more")
        .version("1.0.0")
        .server("http://localhost:11434", Some("Ollama"))
        .server("http://localhost:1234", Some("LM Studio"))
        .tag("chat", Some("Chat completion endpoints"))
        .tag("models", Some("Model management"))
        .tag("embeddings", Some("Text embeddings"))
        // Chat completion endpoint
        .path(
            "/api/chat",
            OpenApiPathItem {
                post: Some(
                    OperationBuilder::new()
                        .summary("Generate chat completion")
                        .description("Send messages and receive AI responses")
                        .operation_id("createChatCompletion")
                        .tag("chat")
                        .request_body(
                            JsonSchema::object()
                                .with_property(
                                    "model",
                                    JsonSchema::string().with_description("Model name"),
                                )
                                .with_property(
                                    "messages",
                                    JsonSchema::array(
                                        JsonSchema::object()
                                            .with_property("role", JsonSchema::string())
                                            .with_property("content", JsonSchema::string()),
                                    ),
                                )
                                .with_property("stream", JsonSchema::boolean())
                                .with_property("temperature", JsonSchema::number())
                                .with_required(vec!["model", "messages"]),
                            true,
                        )
                        .response(
                            "200",
                            "Successful response",
                            Some(
                                JsonSchema::object()
                                    .with_property("model", JsonSchema::string())
                                    .with_property(
                                        "message",
                                        JsonSchema::object()
                                            .with_property("role", JsonSchema::string())
                                            .with_property("content", JsonSchema::string()),
                                    )
                                    .with_property("done", JsonSchema::boolean()),
                            ),
                        )
                        .response("400", "Bad request", None)
                        .response("500", "Server error", None)
                        .build(),
                ),
                ..Default::default()
            },
        )
        // List models endpoint
        .path(
            "/api/tags",
            OpenApiPathItem {
                get: Some(
                    OperationBuilder::new()
                        .summary("List available models")
                        .operation_id("listModels")
                        .tag("models")
                        .response(
                            "200",
                            "List of models",
                            Some(
                                JsonSchema::object().with_property(
                                    "models",
                                    JsonSchema::array(
                                        JsonSchema::object()
                                            .with_property("name", JsonSchema::string())
                                            .with_property("size", JsonSchema::integer())
                                            .with_property(
                                                "modified_at",
                                                JsonSchema::string().with_format("date-time"),
                                            ),
                                    ),
                                ),
                            ),
                        )
                        .build(),
                ),
                ..Default::default()
            },
        )
        // Embeddings endpoint
        .path(
            "/api/embeddings",
            OpenApiPathItem {
                post: Some(
                    OperationBuilder::new()
                        .summary("Generate embeddings")
                        .operation_id("createEmbeddings")
                        .tag("embeddings")
                        .request_body(
                            JsonSchema::object()
                                .with_property("model", JsonSchema::string())
                                .with_property("prompt", JsonSchema::string())
                                .with_required(vec!["model", "prompt"]),
                            true,
                        )
                        .response(
                            "200",
                            "Embedding vector",
                            Some(JsonSchema::object().with_property(
                                "embedding",
                                JsonSchema::array(JsonSchema::number()),
                            )),
                        )
                        .build(),
                ),
                ..Default::default()
            },
        )
        // Common schemas
        .schema(
            "Message",
            JsonSchema::object()
                .with_property(
                    "role",
                    JsonSchema::string().with_enum(vec![
                        serde_json::json!("system"),
                        serde_json::json!("user"),
                        serde_json::json!("assistant"),
                    ]),
                )
                .with_property("content", JsonSchema::string())
                .with_required(vec!["role", "content"]),
        )
        .schema(
            "Model",
            JsonSchema::object()
                .with_property("name", JsonSchema::string())
                .with_property("size", JsonSchema::integer())
                .with_property("modified_at", JsonSchema::string().with_format("date-time")),
        )
        .schema(
            "Error",
            JsonSchema::object()
                .with_property("error", JsonSchema::string())
                .with_property("message", JsonSchema::string())
                .with_required(vec!["error"]),
        )
        .build()
}

/// Generate OpenAPI 3.0.0 spec for the embedded HTTP server endpoints.
///
/// Returns a `serde_json::Value` describing every route served by `AiServer`,
/// including both the root paths and the `/api/v1/` prefixed paths.
pub fn generate_server_api_spec() -> serde_json::Value {
    let health_response_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "example": "ok" },
            "version": { "type": "string" },
            "model": { "type": "string" },
            "provider": { "type": "string" },
            "uptime_secs": { "type": "integer", "format": "int64" },
            "active_sessions": { "type": "integer" },
            "conversation_messages": { "type": "integer" },
            "engines": {
                "type": "array",
                "description": "Who answers, and how busy each one is",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "in_use": { "type": "integer" },
                        "max_at_once": { "type": "integer" },
                        "up": { "type": "boolean" },
                        "served": { "type": "integer" },
                        "failed": { "type": "integer" }
                    }
                }
            },
            "waiting": { "type": "integer", "description": "Requests without a place yet" }
        },
        "required": ["status", "uptime_secs"]
    });

    let chat_request_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "message": { "type": "string", "description": "The user message to send" },
            "system_prompt": { "type": "string", "description": "Optional system prompt override" },
            "knowledge_context": { "type": "string", "description": "Optional RAG knowledge context" }
        },
        "required": ["message"]
    });

    let chat_response_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "content": { "type": "string", "description": "The assistant response text" },
            "model": { "type": "string", "description": "Model used for generation" }
        },
        "required": ["content", "model"]
    });

    let error_response_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "error": { "type": "string", "description": "Error message" }
        },
        "required": ["error"]
    });

    let models_item_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "provider": { "type": "string" },
            "size": { "type": "integer" }
        }
    });

    // Helper: build a path item for GET endpoints with a JSON response
    let health_path = serde_json::json!({
        "get": {
            "summary": "Health check",
            "description": "Returns server health status including uptime and request counts.",
            "operationId": "getHealth",
            "tags": ["server"],
            "responses": {
                "200": {
                    "description": "Server is healthy",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/HealthResponse" }
                        }
                    }
                }
            }
        }
    });

    let models_path = serde_json::json!({
        "get": {
            "summary": "List available models",
            "description": "Returns the list of models available from the configured provider.",
            "operationId": "listModels",
            "tags": ["models"],
            "responses": {
                "200": {
                    "description": "List of models",
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "models": {
                                        "type": "array",
                                        "items": models_item_schema
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });

    let chat_path = serde_json::json!({
        "post": {
            "summary": "Send chat message",
            "description": "Send a message and receive a synchronous response from the LLM.",
            "operationId": "postChat",
            "tags": ["chat"],
            "security": [{ "BearerAuth": [] }],
            "requestBody": {
                "required": true,
                "content": {
                    "application/json": {
                        "schema": { "$ref": "#/components/schemas/ChatRequest" }
                    }
                }
            },
            "responses": {
                "200": {
                    "description": "Chat response",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/ChatResponse" }
                        }
                    }
                },
                "400": {
                    "description": "Invalid request body",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                        }
                    }
                },
                "422": {
                    "description": "Message too long",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                        }
                    }
                },
                "500": {
                    "description": "Server / provider error",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                        }
                    }
                }
            }
        }
    });

    let chat_stream_path = serde_json::json!({
        "post": {
            "summary": "Send chat message (streaming)",
            "description": "Send a message and receive a Server-Sent Events stream of tokens.",
            "operationId": "postChatStream",
            "tags": ["chat"],
            "security": [{ "BearerAuth": [] }],
            "requestBody": {
                "required": true,
                "content": {
                    "application/json": {
                        "schema": { "$ref": "#/components/schemas/ChatRequest" }
                    }
                }
            },
            "responses": {
                "200": {
                    "description": "SSE token stream",
                    "content": {
                        "text/event-stream": {
                            "schema": { "type": "string" }
                        }
                    }
                }
            }
        }
    });

    let config_path = serde_json::json!({
        "get": {
            "summary": "Get server configuration",
            "description": "Returns the current (redacted) server configuration.",
            "operationId": "getConfig",
            "tags": ["config"],
            "responses": {
                "200": {
                    "description": "Current server config (api_key redacted)",
                    "content": {
                        "application/json": {
                            "schema": { "type": "object" }
                        }
                    }
                }
            }
        },
        "post": {
            "summary": "Update server configuration",
            "description": "Partially update server configuration (model, temperature, etc.).",
            "operationId": "postConfig",
            "tags": ["config"],
            "security": [{ "BearerAuth": [] }],
            "requestBody": {
                "required": true,
                "content": {
                    "application/json": {
                        "schema": { "type": "object", "description": "Partial config fields to update" }
                    }
                }
            },
            "responses": {
                "200": {
                    "description": "Configuration updated",
                    "content": {
                        "application/json": {
                            "schema": { "type": "object" }
                        }
                    }
                },
                "400": {
                    "description": "Invalid JSON body",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                        }
                    }
                }
            }
        }
    });

    let metrics_path = serde_json::json!({
        "get": {
            "summary": "Prometheus metrics",
            "description": "Returns server metrics in Prometheus text exposition format.",
            "operationId": "getMetrics",
            "tags": ["server"],
            "responses": {
                "200": {
                    "description": "Prometheus metrics",
                    "content": {
                        "text/plain": {
                            "schema": { "type": "string" }
                        }
                    }
                }
            }
        }
    });

    let ws_path = serde_json::json!({
        "get": {
            "summary": "WebSocket endpoint",
            "description": "Upgrade to a WebSocket connection for bidirectional chat streaming.",
            "operationId": "getWebSocket",
            "tags": ["streaming"],
            "responses": {
                "101": {
                    "description": "Switching Protocols — WebSocket upgrade successful"
                }
            }
        }
    });

    let openapi_path = serde_json::json!({
        "get": {
            "summary": "OpenAPI specification",
            "description": "Returns this OpenAPI 3.0.0 specification as JSON.",
            "operationId": "getOpenApiSpec",
            "tags": ["server"],
            "responses": {
                "200": {
                    "description": "OpenAPI 3.0.0 JSON specification",
                    "content": {
                        "application/json": {
                            "schema": { "type": "object" }
                        }
                    }
                }
            }
        }
    });

    // OpenAI-compatible endpoints
    let openai_chat_completions_path = serde_json::json!({
        "post": {
            "summary": "Create chat completion (OpenAI-compatible)",
            "description": "OpenAI-compatible chat completions endpoint. Supports streaming via `stream: true`. Drop-in replacement for the OpenAI API.",
            "operationId": "createChatCompletion",
            "tags": ["openai"],
            "security": [{ "BearerAuth": [] }],
            "requestBody": {
                "required": true,
                "content": {
                    "application/json": {
                        "schema": { "$ref": "#/components/schemas/OpenAIChatRequest" }
                    }
                }
            },
            "responses": {
                "200": {
                    "description": "Chat completion response (or SSE stream if stream=true)",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/OpenAIChatResponse" }
                        },
                        "text/event-stream": {
                            "schema": { "type": "string", "description": "SSE stream of chat.completion.chunk objects" }
                        }
                    }
                },
                "400": {
                    "description": "Invalid request",
                    "content": {
                        "application/json": {
                            "schema": { "$ref": "#/components/schemas/OpenAIErrorResponse" }
                        }
                    }
                }
            }
        }
    });

    let openai_models_path = serde_json::json!({
        "get": {
            "summary": "List models (OpenAI-compatible)",
            "description": "Returns models in OpenAI-compatible format with object='list'.",
            "operationId": "listModelsOpenAI",
            "tags": ["openai"],
            "responses": {
                "200": {
                    "description": "Model list",
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "object": { "type": "string", "enum": ["list"] },
                                    "data": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "id": { "type": "string" },
                                                "object": { "type": "string", "enum": ["model"] },
                                                "created": { "type": "integer" },
                                                "owned_by": { "type": "string" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });

    // ── Endpoints the server has always served and the spec never declared ──────
    //
    // Found by diffing the routes in `server.rs` against the paths below: ten of them
    // were missing. It is the mirror image of the documented-CLI drift fixed in V291 —
    // there the docs promised more than existed, here the spec promised less. The
    // consequence is different but not harmless: anyone generating a client from this
    // spec silently gets an API with holes in it, and has no way to know.

    let sessions_path = serde_json::json!({
        "get": {
            "summary": "List conversation sessions",
            "operationId": "listSessions",
            "tags": ["sessions"],
            "responses": {
                "200": {
                    "description": "The sessions currently held in memory",
                    "content": { "application/json": { "schema": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "messages": { "type": "integer", "description": "Number of messages in the session" }
                            }
                        }
                    } } }
                }
            }
        }
    });

    let session_by_id_path = serde_json::json!({
        "get": {
            "summary": "Get one session",
            "operationId": "getSession",
            "tags": ["sessions"],
            "parameters": [ { "name": "id", "in": "path", "required": true, "schema": { "type": "string" } } ],
            "responses": {
                "200": { "description": "The session" },
                "404": { "description": "No session with that id" }
            }
        },
        "delete": {
            "summary": "Delete a session",
            "operationId": "deleteSession",
            "tags": ["sessions"],
            "parameters": [ { "name": "id", "in": "path", "required": true, "schema": { "type": "string" } } ],
            "responses": {
                "200": { "description": "Deleted" },
                "404": { "description": "No session with that id" }
            }
        }
    });

    let hardware_path = serde_json::json!({
        "get": {
            "summary": "Detected hardware",
            "description": "CPU, RAM and GPU as detected on the host, cached after the first probe.",
            "operationId": "getHardware",
            "tags": ["server"],
            "responses": {
                "200": {
                    "description": "Hardware report",
                    "content": { "application/json": { "schema": { "type": "object" } } }
                }
            }
        }
    });

    let benchmarks_path = serde_json::json!({
        "get": {
            "summary": "List available benchmarks",
            "operationId": "listBenchmarks",
            "tags": ["server"],
            "responses": {
                "200": {
                    "description": "The benchmark catalogue",
                    "content": { "application/json": { "schema": {
                        "type": "object",
                        "properties": {
                            "total": { "type": "integer" },
                            "benchmarks": { "type": "array", "items": { "type": "object" } }
                        }
                    } } }
                }
            }
        }
    });

    let recommend_model_path = serde_json::json!({
        "post": {
            "summary": "Recommend a model for this machine",
            "description": "Only present when the crate is built with the `model-recommender` feature; otherwise the route answers 404. Stated here because a spec that hides a build-dependent endpoint is as misleading as one that invents it.",
            "operationId": "recommendModel",
            "tags": ["models"],
            "requestBody": {
                "required": false,
                "content": { "application/json": { "schema": {
                    "type": "object",
                    "properties": {
                        "request": { "type": "object", "description": "RecommendationRequest — constraints such as task and VRAM budget" },
                        "registry": { "type": "object", "description": "Optional models.dev registry, sent whole. A path is refused" }
                    }
                } } }
            },
            "responses": {
                "200": { "description": "Ranked recommendations" },
                "404": { "description": "Built without the `model-recommender` feature" }
            }
        }
    });

    // The Ollama generation endpoints. Both answer a SINGLE NDJSON line with
    // `done: true` — valid for `stream: false` and a valid one-element stream for the
    // default `stream: true`, but not incremental. Said in the spec because a client that
    // renders tokens as they arrive would otherwise discover it in production.
    let ollama_chat_path = serde_json::json!({
        "post": {
            "summary": "Chat completion (Ollama dialect)",
            "description": "Ollama's /api/chat. The answer is one NDJSON line with `done: true`: correct for stream:false, and a valid single-element stream for the default stream:true — but the whole answer arrives at once, it is not delivered incrementally.",
            "operationId": "chatOllama",
            "tags": ["chat"],
            "requestBody": {
                "required": true,
                "content": { "application/json": { "schema": {
                    "type": "object",
                    "required": ["messages"],
                    "properties": {
                        "model": { "type": "string", "description": "Accepted and ignored: the server answers with its configured model, reported in the response." },
                        "messages": { "type": "array", "items": {
                            "type": "object",
                            "properties": {
                                "role": { "type": "string", "enum": ["system", "user", "assistant"] },
                                "content": { "type": "string" }
                            }
                        } },
                        "stream": { "type": "boolean" }
                    }
                } } }
            },
            "responses": {
                "200": { "description": "The completion", "content": { "application/json": { "schema": {
                    "type": "object",
                    "properties": {
                        "model": { "type": "string" },
                        "created_at": { "type": "string" },
                        "message": { "type": "object", "properties": {
                            "role": { "type": "string" },
                            "content": { "type": "string" }
                        } },
                        "done": { "type": "boolean" },
                        "done_reason": { "type": "string" }
                    }
                } } } },
                "400": { "description": "Unparseable body, or no user turn in `messages`" },
                "422": { "description": "Message longer than the configured maximum" },
                "504": { "description": "Generation timed out" }
            }
        }
    });

    let ollama_generate_path = serde_json::json!({
        "post": {
            "summary": "Single-prompt completion (Ollama dialect)",
            "description": "Ollama's /api/generate. Same single-line NDJSON answer and the same non-incremental caveat as /api/chat.",
            "operationId": "generateOllama",
            "tags": ["chat"],
            "requestBody": {
                "required": true,
                "content": { "application/json": { "schema": {
                    "type": "object",
                    "required": ["prompt"],
                    "properties": {
                        "model": { "type": "string", "description": "Accepted and ignored; see /api/chat." },
                        "prompt": { "type": "string" },
                        "system": { "type": "string" },
                        "stream": { "type": "boolean" }
                    }
                } } }
            },
            "responses": {
                "200": { "description": "The completion", "content": { "application/json": { "schema": {
                    "type": "object",
                    "properties": {
                        "model": { "type": "string" },
                        "created_at": { "type": "string" },
                        "response": { "type": "string" },
                        "done": { "type": "boolean" },
                        "done_reason": { "type": "string" }
                    }
                } } } },
                "400": { "description": "Unparseable body or missing `prompt`" },
                "422": { "description": "Prompt longer than the configured maximum" },
                "504": { "description": "Generation timed out" }
            }
        }
    });

    let ollama_tags_path = serde_json::json!({
        "get": {
            "summary": "List models (Ollama dialect)",
            "description": "The model list in Ollama's wire format, so tooling that hardcodes Ollama's API can point at this server unchanged. Deliberately not offered under an /api/v1/ prefix: such tooling looks for this exact path. `size` is omitted rather than guessed when the underlying value is not a parseable byte count.",
            "operationId": "listModelsOllama",
            "tags": ["models"],
            "responses": {
                "200": {
                    "description": "Models in Ollama's format",
                    "content": { "application/json": { "schema": {
                        "type": "object",
                        "properties": {
                            "models": { "type": "array", "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "model": { "type": "string", "description": "Repeats `name`; Ollama clients read either" },
                                    "modified_at": { "type": "string" },
                                    "size": { "type": "integer", "format": "int64", "description": "Bytes. Absent when not known." }
                                }
                            } }
                        }
                    } } }
                }
            }
        }
    });

    let a2a_path = serde_json::json!({
        "post": {
            "summary": "Talk to the agent (A2A)",
            "description": "A JSON-RPC 2.0 request of the Agent-to-Agent protocol: `tasks/send`, `tasks/get`, `tasks/cancel` or `tasks/pushNotification/set`. Served only when the server was given an agent (`ServerConfig::a2a`, feature `a2a`); 404 otherwise. What the agent refuses is a JSON-RPC `error` with status 200.",
            "operationId": "a2aRequest",
            "tags": ["agent"],
            "requestBody": {
                "required": true,
                "content": { "application/json": { "schema": {
                    "type": "object",
                    "required": ["jsonrpc", "method", "id"],
                    "properties": {
                        "jsonrpc": { "type": "string", "enum": ["2.0"] },
                        "method": { "type": "string" },
                        "params": { "type": "object" },
                        "id": {}
                    }
                } } }
            },
            "responses": {
                "200": { "description": "A JSON-RPC answer, with `result` or with `error`", "content": { "application/json": { "schema": {
                    "type": "object",
                    "properties": {
                        "jsonrpc": { "type": "string" },
                        "result": {},
                        "error": { "type": "object" },
                        "id": {}
                    }
                } } } },
                "404": { "description": "This server has no agent" }
            }
        }
    });

    let agent_card_path = serde_json::json!({
        "get": {
            "summary": "The agent's card (A2A)",
            "description": "Who the agent is, what it can do and where to send it tasks. Served only when the server was given an agent; 404 otherwise.",
            "operationId": "agentCard",
            "tags": ["agent"],
            "responses": {
                "200": { "description": "The card", "content": { "application/json": { "schema": { "type": "object" } } } },
                "404": { "description": "This server has no agent" }
            }
        }
    });

    serde_json::json!({
        "openapi": "3.0.0",
        "info": {
            "title": "AI Assistant API",
            "description": "Embedded HTTP server API for the ai_assistant Rust crate. Provides chat completions, model listing, configuration management, metrics, and WebSocket streaming. Includes OpenAI-compatible endpoints at /v1/chat/completions and /v1/models.",
            "version": "1.0.0",
            "license": {
                "name": "PolyForm Noncommercial 1.0.0",
                "url": "https://polyformproject.org/licenses/noncommercial/1.0.0/"
            }
        },
        "servers": [
            {
                "url": "http://localhost:8090",
                "description": "Default local server"
            }
        ],
        "tags": [
            { "name": "chat", "description": "Chat completion endpoints" },
            { "name": "openai", "description": "OpenAI-compatible API endpoints" },
            { "name": "models", "description": "Model management" },
            { "name": "config", "description": "Server configuration" },
            { "name": "server", "description": "Health, metrics and metadata" },
            { "name": "sessions", "description": "Conversation session management" },
            { "name": "streaming", "description": "WebSocket and SSE streaming" },
            { "name": "agent", "description": "Agent-to-Agent protocol, when there is an agent" }
        ],
        "paths": {
            "/health": health_path,
            "/models": models_path,
            "/chat": chat_path,
            "/chat/stream": chat_stream_path,
            "/config": config_path,
            "/metrics": metrics_path,
            "/ws": ws_path,
            "/openapi.json": openapi_path,
            "/sessions": sessions_path,
            "/sessions/{id}": session_by_id_path,
            "/hardware": hardware_path,
            "/benchmarks": benchmarks_path,
            "/recommend-model": recommend_model_path,
            "/v1/chat/completions": openai_chat_completions_path,
            "/v1/models": openai_models_path,
            "/api/tags": ollama_tags_path,
            "/api/chat": ollama_chat_path,
            "/api/generate": ollama_generate_path,
            "/a2a": a2a_path,
            "/.well-known/agent.json": agent_card_path,
            "/api/v1/health": health_path,
            "/api/v1/chat": chat_path,
            "/api/v1/chat/stream": chat_stream_path,
            "/api/v1/config": config_path,
            // The `/api/v1/` prefix is served for every route, so the spec has to say so
            // too — a client that only reads the spec would think the prefixed forms of
            // these five do not exist.
            "/api/v1/models": models_path,
            "/api/v1/chat/completions": openai_chat_completions_path,
            "/api/v1/ws": ws_path,
            "/api/v1/sessions": sessions_path,
            "/api/v1/hardware": hardware_path,
            "/api/v1/benchmarks": benchmarks_path,
            "/api/v1/recommend-model": recommend_model_path,
            "/api/v1/metrics": metrics_path,
            "/api/v1/openapi.json": openapi_path
        },
        "components": {
            "schemas": {
                "ChatRequest": chat_request_schema,
                "ChatResponse": chat_response_schema,
                "ErrorResponse": error_response_schema,
                "HealthResponse": health_response_schema,
                "OpenAIChatRequest": serde_json::json!({
                    "type": "object",
                    "properties": {
                        "model": { "type": "string", "description": "Model to use (optional, defaults to server config)" },
                        "messages": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "role": { "type": "string", "enum": ["system", "user", "assistant"] },
                                    "content": { "type": "string" }
                                },
                                "required": ["role", "content"]
                            }
                        },
                        "temperature": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                        "max_tokens": { "type": "integer" },
                        "top_p": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "top_k": { "type": "integer", "minimum": 0 },
                        "repeat_penalty": { "type": "number" },
                        "seed": { "type": "integer", "minimum": 0 },
                        "stop": {
                            "oneOf": [
                                { "type": "string" },
                                { "type": "array", "items": { "type": "string" } }
                            ]
                        },
                        "stream": { "type": "boolean", "default": false }
                    },
                    "required": ["messages"]
                }),
                "OpenAIChatResponse": serde_json::json!({
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "example": "chatcmpl-0000000067c8a9f0" },
                        "object": { "type": "string", "enum": ["chat.completion"] },
                        "created": { "type": "integer" },
                        "model": { "type": "string" },
                        "choices": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": { "type": "integer" },
                                    "message": {
                                        "type": "object",
                                        "properties": {
                                            "role": { "type": "string" },
                                            "content": { "type": "string" }
                                        }
                                    },
                                    "finish_reason": { "type": "string" }
                                }
                            }
                        },
                        "usage": {
                            "type": "object",
                            "properties": {
                                "prompt_tokens": { "type": "integer" },
                                "completion_tokens": { "type": "integer" },
                                "total_tokens": { "type": "integer" }
                            }
                        }
                    }
                }),
                "OpenAIErrorResponse": serde_json::json!({
                    "type": "object",
                    "properties": {
                        "error": {
                            "type": "object",
                            "properties": {
                                "message": { "type": "string" },
                                "type": { "type": "string" },
                                "code": { "type": "string" }
                            }
                        }
                    }
                })
            },
            "securitySchemes": {
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "Bearer token authentication (API key)"
                }
            }
        }
    })
}

/// Export spec to JSON
pub fn export_to_json(spec: &OpenApiSpec) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(spec)
}

/// Export spec to YAML
pub fn export_to_yaml(spec: &OpenApiSpec) -> Result<String, serde_json::Error> {
    let json = serde_json::to_value(spec)?;
    Ok(json_to_yaml(&json, 0).trim_start().to_string() + "\n")
}

/// The text between quotes as in JSON, which YAML reads the same.
fn quoted(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

fn yaml_key(key: &str) -> String {
    // Without quotes `200` is a number, `no` is false and `$ref` or `/chat` depend
    // on who reads it
    let plain = key.starts_with(|c: char| c.is_ascii_alphabetic())
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !["true", "false", "null", "yes", "no", "on", "off", "y", "n"]
            .contains(&key.to_ascii_lowercase().as_str());
    if plain {
        key.to_string()
    } else {
        quoted(key)
    }
}

fn json_to_yaml(value: &serde_json::Value, indent: usize) -> String {
    let prefix = "  ".repeat(indent);
    match value {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => quoted(s),
        serde_json::Value::Array(arr) => {
            if arr.is_empty() {
                "[]".to_string()
            } else {
                let items: Vec<String> = arr
                    .iter()
                    .map(|v| format!("{}- {}", prefix, json_to_yaml(v, indent + 1).trim_start()))
                    .collect();
                format!("\n{}", items.join("\n"))
            }
        }
        serde_json::Value::Object(obj) => {
            if obj.is_empty() {
                "{}".to_string()
            } else {
                let items: Vec<String> = obj
                    .iter()
                    .map(|(k, v)| {
                        let val_str = json_to_yaml(v, indent + 1);
                        let k = yaml_key(k);
                        if val_str.starts_with('\n') {
                            format!("{}{}:{}", prefix, k, val_str)
                        } else {
                            format!("{}{}: {}", prefix, k, val_str)
                        }
                    })
                    .collect();
                format!("\n{}", items.join("\n"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_schema_string() {
        let schema = JsonSchema::string().with_description("A test string");
        assert_eq!(schema.schema_type, Some("string".to_string()));
        assert_eq!(schema.description, Some("A test string".to_string()));
    }

    #[test]
    fn test_json_schema_object() {
        let schema = JsonSchema::object()
            .with_property("name", JsonSchema::string())
            .with_property("age", JsonSchema::integer())
            .with_required(vec!["name"]);

        assert_eq!(schema.schema_type, Some("object".to_string()));
        assert!(schema.properties.is_some());
        assert_eq!(schema.properties.as_ref().unwrap().len(), 2);
        assert_eq!(schema.required, Some(vec!["name".to_string()]));
    }

    #[test]
    fn test_json_schema_array() {
        let schema = JsonSchema::array(JsonSchema::string());
        assert_eq!(schema.schema_type, Some("array".to_string()));
        assert!(schema.items.is_some());
    }

    #[test]
    fn test_openapi_builder() {
        let spec = OpenApiBuilder::new()
            .title("Test API")
            .version("1.0.0")
            .server("http://localhost:8080", Some("Local"))
            .tag("test", Some("Test endpoints"))
            .build();

        assert_eq!(spec.info.title, "Test API");
        assert_eq!(spec.info.version, "1.0.0");
        assert_eq!(spec.servers.len(), 1);
        assert_eq!(spec.tags.len(), 1);
    }

    #[test]
    fn test_operation_builder() {
        let op = OperationBuilder::new()
            .summary("Test operation")
            .operation_id("testOp")
            .tag("test")
            .query_param("limit", JsonSchema::integer(), false)
            .response("200", "Success", Some(JsonSchema::object()))
            .build();

        assert_eq!(op.summary, Some("Test operation".to_string()));
        assert_eq!(op.operation_id, Some("testOp".to_string()));
        assert_eq!(op.tags.len(), 1);
        assert_eq!(op.parameters.len(), 1);
        assert!(op.responses.contains_key("200"));
    }

    #[test]
    fn test_generate_spec() {
        let spec = generate_ai_assistant_spec();

        assert!(!spec.paths.is_empty());
        assert!(spec.paths.contains_key("/api/chat"));
        assert!(spec.paths.contains_key("/api/tags"));
        assert!(spec.components.is_some());
    }

    #[test]
    fn test_export_json() {
        let spec = generate_ai_assistant_spec();
        let json = export_to_json(&spec);

        assert!(json.is_ok());
        let json_str = json.unwrap();
        assert!(json_str.contains("openapi"));
        assert!(json_str.contains("paths"));
    }

    #[test]
    fn test_json_schema_enum() {
        let schema = JsonSchema::string().with_enum(vec![
            serde_json::json!("option1"),
            serde_json::json!("option2"),
        ]);

        assert!(schema.enum_values.is_some());
        assert_eq!(schema.enum_values.as_ref().unwrap().len(), 2);
    }

    // ========================================================================
    // Server API spec tests (v10 Phase 6)
    // ========================================================================

    #[test]
    fn test_server_api_spec_valid_json() {
        let spec = generate_server_api_spec();
        // Serialize to string and back to confirm it round-trips as valid JSON
        let json_str = serde_json::to_string_pretty(&spec).unwrap();
        let reparsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert!(reparsed.is_object());
    }

    #[test]
    fn test_server_api_spec_has_required_fields() {
        let spec = generate_server_api_spec();
        assert_eq!(spec["openapi"], "3.0.0");
        assert!(spec["info"].is_object());
        assert_eq!(spec["info"]["title"], "AI Assistant API");
        assert_eq!(spec["info"]["version"], "1.0.0");
        assert!(spec["paths"].is_object());
    }

    #[test]
    fn test_server_api_spec_has_all_endpoints() {
        let spec = generate_server_api_spec();
        let paths = spec["paths"].as_object().unwrap();
        // Root paths
        assert!(paths.contains_key("/health"), "missing /health");
        assert!(paths.contains_key("/chat"), "missing /chat");
        assert!(paths.contains_key("/chat/stream"), "missing /chat/stream");
        assert!(paths.contains_key("/config"), "missing /config");
        assert!(paths.contains_key("/models"), "missing /models");
        assert!(paths.contains_key("/metrics"), "missing /metrics");
        assert!(paths.contains_key("/ws"), "missing /ws");
        assert!(paths.contains_key("/openapi.json"), "missing /openapi.json");
        // Versioned paths
        assert!(
            paths.contains_key("/api/v1/health"),
            "missing /api/v1/health"
        );
        assert!(paths.contains_key("/api/v1/chat"), "missing /api/v1/chat");
        assert!(
            paths.contains_key("/api/v1/openapi.json"),
            "missing /api/v1/openapi.json"
        );
    }

    #[test]
    fn test_server_api_spec_has_security() {
        let spec = generate_server_api_spec();
        let schemes = &spec["components"]["securitySchemes"];
        assert!(schemes.is_object());
        assert!(schemes["BearerAuth"].is_object());
        assert_eq!(schemes["BearerAuth"]["type"], "http");
        assert_eq!(schemes["BearerAuth"]["scheme"], "bearer");
    }

    #[test]
    fn test_server_api_spec_has_schemas() {
        let spec = generate_server_api_spec();
        let schemas = &spec["components"]["schemas"];
        assert!(schemas.is_object());
        assert!(
            schemas["ChatRequest"].is_object(),
            "missing ChatRequest schema"
        );
        assert!(
            schemas["ChatResponse"].is_object(),
            "missing ChatResponse schema"
        );
        assert!(
            schemas["ErrorResponse"].is_object(),
            "missing ErrorResponse schema"
        );
    }

    #[test]
    fn test_server_api_spec_has_servers() {
        let spec = generate_server_api_spec();
        let servers = spec["servers"].as_array().unwrap();
        assert!(!servers.is_empty());
        assert_eq!(servers[0]["url"], "http://localhost:8090");
    }

    #[test]
    fn test_server_api_spec_chat_request_schema() {
        let spec = generate_server_api_spec();
        let chat_req = &spec["components"]["schemas"]["ChatRequest"];
        assert_eq!(chat_req["type"], "object");
        let props = chat_req["properties"].as_object().unwrap();
        assert!(
            props.contains_key("message"),
            "ChatRequest must have 'message' field"
        );
        let required = chat_req["required"].as_array().unwrap();
        assert!(required.contains(&serde_json::json!("message")));
    }

    #[test]
    fn test_server_api_spec_health_response() {
        let spec = generate_server_api_spec();
        let health = &spec["components"]["schemas"]["HealthResponse"];
        assert_eq!(health["type"], "object");
        let props = health["properties"].as_object().unwrap();
        assert!(
            props.contains_key("status"),
            "HealthResponse must have 'status' field"
        );
        assert!(
            props.contains_key("uptime_secs"),
            "HealthResponse must have 'uptime_secs' field"
        );
    }

    #[test]
    fn the_yaml_keeps_the_texts_that_have_signs_of_their_own() {
        let value = serde_json::json!({
            "a": "uno: dos\ntres \\ \"cuatro\"",
            "200": { "$ref": "#/x" },
            "list": [{ "b": 1, "c": "no" }, "#"],
        });
        let yaml = json_to_yaml(&value, 0);
        let lines: Vec<&str> = yaml.trim_start().lines().collect();
        assert!(
            lines.contains(&r#"a: "uno: dos\ntres \\ \"cuatro\"""#),
            "{yaml}"
        );
        assert!(yaml.contains("\"200\":\n  \"$ref\": \"#/x\""), "{yaml}");
        assert!(
            yaml.contains("list:\n  - b: 1\n    c: \"no\"\n  - \"#\""),
            "{yaml}"
        );
        let whole = export_to_yaml(&generate_ai_assistant_spec()).unwrap();
        assert!(whole.contains("openapi: \"3.0.3\""));
    }
}
