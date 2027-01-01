//! # axum-based HTTP Server (v30)
//!
//! Production-ready async HTTP server using the axum framework.
//! Replaces the `std::net::TcpListener` server with:
//! - HTTP/1.1 and HTTP/2 support
//! - Native WebSocket and SSE streaming
//! - Tower middleware stack (auth, CORS, compression, rate limiting, etc.)
//! - Graceful shutdown via tokio signals
//! - Optional TLS via axum-server + rustls (`server-axum-tls`)
//! - Optional cluster mode via `server-cluster` feature
//!
//! ## Feature flags
//! - `server-axum` — enables this module
//! - `server-axum-tls` — adds HTTPS/TLS support
//! - `server-cluster` — adds distributed cluster capabilities
//! - `server-openapi` — adds Swagger UI at `/swagger-ui`
//!
//! ## Usage
//! ```rust,no_run
//! use ai_assistant::server_axum::AxumServer;
//! use ai_assistant::server::ServerConfig;
//!
//! let config = ServerConfig::default();
//! let server = AxumServer::new(config);
//! // server.run().await; // async entrypoint
//! ```

use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
#[cfg(feature = "distributed-network")]
use axum::extract::Query;
use axum::extract::{Path, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive as SseKeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::{body::Body, Router};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tower_http::compression::CompressionLayer;
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;

use crate::assistant::turn::Exchange;
use crate::assistant::AiAssistant;
use crate::server::{authenticate_request, AuthResult, CorsConfig, ServerConfig};

// ============================================================================
// AppState — Granular Concurrency (Phase 2)
// ============================================================================

/// Shared application state for all axum handlers.
///
/// Uses granular concurrency instead of a single `Arc<Mutex<AiAssistant>>`:
/// - `assistant`: tokio Mutex (held briefly for LLM calls)
/// - `server_config`: tokio RwLock (read-heavy, rarely written)
/// - `sessions`: DashMap (lock-free per-session access)
/// - `metrics`: AtomicU64 counters (lock-free)
/// - `rate_limiter`: DashMap-based per-IP rate limiting
#[derive(Clone)]
pub struct AppState {
    /// The AI assistant instance (tokio Mutex for async-safe access).
    pub assistant: Arc<tokio::sync::Mutex<AiAssistant>>,
    /// Server configuration (RwLock for read-heavy access).
    pub server_config: Arc<tokio::sync::RwLock<ServerConfig>>,
    /// Per-session metadata (lock-free via DashMap).
    pub sessions: Arc<DashMap<String, SessionData>>,
    /// Atomic metrics counters.
    pub metrics: Arc<AxumServerMetrics>,
    /// Per-IP sliding-window rate limiter (None = disabled).
    pub rate_limiter: Option<Arc<AxumRateLimiter>>,
    /// Guardrail pipeline (cloned from ServerConfig for independent access).
    pub guardrail_pipeline: Option<Arc<Mutex<crate::guardrail_pipeline::GuardrailPipeline>>>,
    /// Cost budget manager (cloned from ServerConfig).
    pub budget_manager: Option<Arc<Mutex<crate::cost::BudgetManager>>>,
    /// Model registry for virtual models and publish control.
    pub model_registry: Arc<crate::virtual_model::ModelRegistry>,
    /// The configuration that the tools of `/mcp` see. `POST /config` changes both.
    #[cfg(feature = "tools")]
    pub(crate) tools_config: Arc<Mutex<crate::AiConfig>>,
    /// Optional cluster manager (behind `server-cluster` feature).
    #[cfg(feature = "server-cluster")]
    pub cluster: Option<Arc<crate::cluster::ClusterManager>>,
    /// Unified MCP server with all available tool categories (behind `tools` feature).
    #[cfg(feature = "tools")]
    pub mcp_server: Option<Arc<std::sync::RwLock<crate::mcp_protocol::McpServer>>>,
    /// Optional distributed log collector (behind `distributed-network` feature).
    #[cfg(feature = "distributed-network")]
    pub log_collector: Option<Arc<tokio::sync::Mutex<crate::distributed_log::LogCollector>>>,
    /// Quality gate runner (behind `eval` feature).
    #[cfg(feature = "eval")]
    pub quality_gate_runner: Option<Arc<crate::quality_gates::QualityGateRunner>>,
}

/// Per-session metadata stored in the DashMap.
#[derive(Debug, Clone, Serialize)]
pub struct SessionData {
    /// Session identifier.
    pub id: String,
    /// Timestamp of the last request in this session.
    pub last_active: u64,
    /// Number of messages in this session.
    pub message_count: usize,
    /// Optional affinity node (for cluster mode).
    pub affinity_node: Option<String>,
}

// ============================================================================
// AxumServerMetrics — Lock-Free Atomic Counters (Phase 2)
// ============================================================================

/// Atomic counters for server-level metrics (Prometheus-compatible).
pub struct AxumServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_2xx: AtomicU64,
    pub requests_4xx: AtomicU64,
    pub requests_5xx: AtomicU64,
    pub request_duration_us_total: AtomicU64,
    request_id_counter: AtomicU64,
    pub started_at: Instant,
    /// Per-endpoint request counts.
    pub endpoint_counts: DashMap<String, u64>,
}

impl AxumServerMetrics {
    /// Create a new metrics instance.
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_2xx: AtomicU64::new(0),
            requests_4xx: AtomicU64::new(0),
            requests_5xx: AtomicU64::new(0),
            request_duration_us_total: AtomicU64::new(0),
            request_id_counter: AtomicU64::new(0),
            started_at: Instant::now(),
            endpoint_counts: DashMap::new(),
        }
    }

    /// Generate a unique request ID (hex timestamp + counter).
    pub fn generate_request_id(&self) -> String {
        let counter = self.request_id_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = self.started_at.elapsed().as_nanos() as u64;
        format!("{:08x}-{:04x}", nanos, counter & 0xFFFF)
    }

    /// Extract `X-Trace-Id` from request headers, or generate a new one.
    ///
    /// If the request carries `X-Trace-Id`, reuse it for distributed correlation.
    /// Otherwise, generate a new trace ID based on timestamp + counter hash.
    /// The returned trace ID should be included in the response via `X-Trace-Id`
    /// and propagated to any downstream distributed calls.
    pub fn extract_or_generate_trace_id(&self, headers: &axum::http::HeaderMap) -> String {
        if let Some(val) = headers.get("x-trace-id") {
            if let Ok(s) = val.to_str() {
                if !s.is_empty() {
                    return s.to_string();
                }
            }
        }
        let counter = self.request_id_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = self.started_at.elapsed().as_nanos() as u64;
        let hash = nanos.wrapping_mul(0x517cc1b727220a95);
        format!("{:016x}{:04x}", hash, counter & 0xFFFF)
    }

    /// Record a completed request with its status code and duration.
    pub fn record_request(&self, status: u16, duration: Duration) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.request_duration_us_total
            .fetch_add(duration.as_micros() as u64, Ordering::Relaxed);
        match status {
            200..=299 => {
                self.requests_2xx.fetch_add(1, Ordering::Relaxed);
            }
            400..=499 => {
                self.requests_4xx.fetch_add(1, Ordering::Relaxed);
            }
            500..=599 => {
                self.requests_5xx.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Render metrics in Prometheus text format.
    pub fn render_prometheus(&self) -> String {
        let total = self.requests_total.load(Ordering::Relaxed);
        let ok = self.requests_2xx.load(Ordering::Relaxed);
        let client_err = self.requests_4xx.load(Ordering::Relaxed);
        let server_err = self.requests_5xx.load(Ordering::Relaxed);
        let dur_us = self.request_duration_us_total.load(Ordering::Relaxed);
        let uptime = self.started_at.elapsed().as_secs();
        let avg_ms = if total > 0 {
            (dur_us as f64 / total as f64) / 1000.0
        } else {
            0.0
        };

        format!(
            "# HELP ai_axum_requests_total Total HTTP requests.\n\
             # TYPE ai_axum_requests_total counter\n\
             ai_axum_requests_total {}\n\
             # HELP ai_axum_requests_2xx Successful requests.\n\
             # TYPE ai_axum_requests_2xx counter\n\
             ai_axum_requests_2xx {}\n\
             # HELP ai_axum_requests_4xx Client error requests.\n\
             # TYPE ai_axum_requests_4xx counter\n\
             ai_axum_requests_4xx {}\n\
             # HELP ai_axum_requests_5xx Server error requests.\n\
             # TYPE ai_axum_requests_5xx counter\n\
             ai_axum_requests_5xx {}\n\
             # HELP ai_axum_request_duration_avg_ms Average request duration.\n\
             # TYPE ai_axum_request_duration_avg_ms gauge\n\
             ai_axum_request_duration_avg_ms {:.3}\n\
             # HELP ai_axum_uptime_seconds Server uptime.\n\
             # TYPE ai_axum_uptime_seconds gauge\n\
             ai_axum_uptime_seconds {}\n",
            total, ok, client_err, server_err, avg_ms, uptime,
        )
    }
}

impl Default for AxumServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// AxumRateLimiter — DashMap Per-IP Sliding Window (Phase 2)
// ============================================================================

/// Entry in the sliding-window rate limiter.
struct SlidingWindowEntry {
    /// Timestamps of requests within the current window.
    timestamps: Vec<Instant>,
}

/// Per-IP sliding-window rate limiter using DashMap.
pub struct AxumRateLimiter {
    /// Max requests per window.
    pub max_requests: u32,
    /// Window duration.
    pub window: Duration,
    /// Per-IP request timestamps.
    entries: DashMap<IpAddr, SlidingWindowEntry>,
}

impl AxumRateLimiter {
    /// Create a new rate limiter.
    pub fn new(max_requests: u32, window_secs: u64) -> Self {
        Self {
            max_requests,
            window: Duration::from_secs(window_secs),
            entries: DashMap::new(),
        }
    }

    /// Check if a request from `ip` is allowed. Returns true if allowed.
    pub fn check(&self, ip: IpAddr) -> bool {
        let now = Instant::now();
        let cutoff = now - self.window;

        let mut entry = self
            .entries
            .entry(ip)
            .or_insert_with(|| SlidingWindowEntry {
                timestamps: Vec::new(),
            });

        // Remove expired timestamps
        entry.timestamps.retain(|t| *t > cutoff);

        if entry.timestamps.len() < self.max_requests as usize {
            entry.timestamps.push(now);
            true
        } else {
            false
        }
    }

    /// Get the number of seconds until the next request slot opens for `ip`.
    pub fn retry_after(&self, ip: IpAddr) -> u64 {
        if let Some(entry) = self.entries.get(&ip) {
            if let Some(oldest) = entry.timestamps.first() {
                let elapsed = oldest.elapsed();
                if elapsed < self.window {
                    return (self.window - elapsed).as_secs() + 1;
                }
            }
        }
        1
    }

    /// Cleanup expired entries across all IPs (call periodically).
    pub fn cleanup(&self) {
        let cutoff = Instant::now() - self.window;
        self.entries.retain(|_, entry| {
            entry.timestamps.retain(|t| *t > cutoff);
            !entry.timestamps.is_empty()
        });
    }
}

// ============================================================================
// AppError — axum Error Response (Phase 2)
// ============================================================================

/// Application error type that implements `IntoResponse`.
#[derive(Debug)]
#[non_exhaustive]
pub enum AppError {
    /// Bad request (400).
    BadRequest(String),
    /// Unauthorized (401).
    Unauthorized(String),
    /// Not found (404).
    NotFound(String),
    /// Unprocessable entity (422).
    UnprocessableEntity(String),
    /// Too many requests (429).
    TooManyRequests { message: String, retry_after: u64 },
    /// Internal server error (500).
    Internal(String),
    /// Service unavailable (503).
    ServiceUnavailable(String),
    /// The model said nothing for too long (504).
    GatewayTimeout(String),
}

/// JSON error body.
#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

/// OpenAI-format error body.
#[derive(Serialize)]
struct OpenAIErrorBody {
    error: OpenAIErrorDetail,
}

#[derive(Serialize)]
struct OpenAIErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
    code: String,
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        match self {
            AppError::BadRequest(msg) => {
                (StatusCode::BAD_REQUEST, Json(ErrorBody { error: msg })).into_response()
            }
            AppError::Unauthorized(msg) => {
                (StatusCode::UNAUTHORIZED, Json(ErrorBody { error: msg })).into_response()
            }
            AppError::NotFound(msg) => {
                (StatusCode::NOT_FOUND, Json(ErrorBody { error: msg })).into_response()
            }
            AppError::UnprocessableEntity(msg) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorBody { error: msg }),
            )
                .into_response(),
            AppError::TooManyRequests {
                message,
                retry_after,
            } => {
                let mut resp = (
                    StatusCode::TOO_MANY_REQUESTS,
                    Json(ErrorBody { error: message }),
                )
                    .into_response();
                resp.headers_mut().insert(
                    "Retry-After",
                    retry_after
                        .to_string()
                        .parse()
                        .unwrap_or_else(|_| "60".parse().unwrap()),
                );
                resp
            }
            AppError::Internal(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody { error: msg }),
            )
                .into_response(),
            AppError::GatewayTimeout(msg) => {
                (StatusCode::GATEWAY_TIMEOUT, Json(ErrorBody { error: msg })).into_response()
            }
            AppError::ServiceUnavailable(msg) => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorBody { error: msg }),
            )
                .into_response(),
        }
    }
}

/// The answer to a request that the model did not answer, because of `error`.
fn failed_generation(error: String) -> AppError {
    if crate::server::is_over_budget(&error) {
        return AppError::TooManyRequests {
            message: error,
            retry_after: 3600,
        };
    }
    match crate::server::status_code_of_failure(&error) {
        404 => AppError::NotFound(error),
        503 => AppError::ServiceUnavailable(error),
        504 => AppError::GatewayTimeout(error),
        _ => AppError::Internal(format!("Generation error: {error}")),
    }
}

/// Send what the model says as it says it. If nobody listens any more, the model is
/// told to stop.
fn forward(
    mut exchange: Exchange<'_, tokio::sync::Mutex<AiAssistant>>,
    tx: &tokio::sync::mpsc::Sender<StreamEvent>,
) {
    use crate::messages::AiResponse;
    loop {
        let event = match exchange.next_unless(&|| tx.is_closed()) {
            Ok(AiResponse::Chunk(token)) => StreamEvent::Token(token),
            Ok(AiResponse::Complete(text) | AiResponse::Cancelled(text)) => StreamEvent::Done(text),
            Ok(AiResponse::Error(e)) => StreamEvent::Error(e),
            Ok(_) => continue,
            Err(why) => StreamEvent::Error(why.to_string()),
        };
        let last = !matches!(event, StreamEvent::Token(_));
        if tx.blocking_send(event).is_err() || last {
            return;
        }
    }
}

/// Build an OpenAI-format error response.
fn openai_error_response(
    status: StatusCode,
    message: &str,
    error_type: &str,
    code: &str,
) -> Response {
    (
        status,
        Json(OpenAIErrorBody {
            error: OpenAIErrorDetail {
                message: message.to_string(),
                error_type: error_type.to_string(),
                code: code.to_string(),
            },
        }),
    )
        .into_response()
}

// ============================================================================
// Session Affinity — SessionId Extractor (Phase 6)
// ============================================================================

/// Session ID extracted from request headers, cookies, or auto-generated.
///
/// Extraction order:
/// 1. `X-Session-Id` header
/// 2. `session_id` cookie
/// 3. Auto-generated UUID
#[derive(Debug, Clone)]
pub struct SessionId(pub String);

impl<S> axum::extract::FromRequestParts<S> for SessionId
where
    S: Send + Sync,
{
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> Result<Self, Self::Rejection> {
        // 1. Check X-Session-Id header
        if let Some(val) = parts.headers.get("x-session-id") {
            if let Ok(s) = val.to_str() {
                if !s.is_empty() {
                    return Ok(SessionId(s.to_string()));
                }
            }
        }

        // 2. Check cookie
        if let Some(cookie_header) = parts.headers.get(header::COOKIE) {
            if let Ok(cookies) = cookie_header.to_str() {
                for cookie in cookies.split(';') {
                    let cookie = cookie.trim();
                    if let Some(val) = cookie.strip_prefix("session_id=") {
                        if !val.is_empty() {
                            return Ok(SessionId(val.to_string()));
                        }
                    }
                }
            }
        }

        // 3. Auto-generate cryptographically random session ID
        let id = format!("sess-{}", uuid::Uuid::new_v4());
        Ok(SessionId(id))
    }
}

/// Session affinity manager for cluster mode.
///
/// Maps session IDs to preferred node indices using a DashMap.
/// Falls back to consistent hash ring when the assigned node is down.
pub struct SessionAffinityManager {
    /// Map: session_id → node_index.
    affinity: DashMap<String, usize>,
    /// TTL for session affinity entries.
    ttl: Duration,
    /// Last access time per session.
    last_access: DashMap<String, Instant>,
}

impl SessionAffinityManager {
    /// Create a new session affinity manager.
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            affinity: DashMap::new(),
            ttl: Duration::from_secs(ttl_secs),
            last_access: DashMap::new(),
        }
    }

    /// Get the node index for a session, or None if not assigned/expired.
    pub fn get_node(&self, session_id: &str) -> Option<usize> {
        // Check TTL — read and drop guard before any mutation
        let expired = self
            .last_access
            .get(session_id)
            .map(|last| last.elapsed() > self.ttl)
            .unwrap_or(false);

        if expired {
            self.affinity.remove(session_id);
            self.last_access.remove(session_id);
            return None;
        }
        self.affinity.get(session_id).map(|v| *v)
    }

    /// Assign a session to a node.
    pub fn set_node(&self, session_id: &str, node_index: usize) {
        self.affinity.insert(session_id.to_string(), node_index);
        self.last_access
            .insert(session_id.to_string(), Instant::now());
    }

    /// Refresh the last-access time for a session.
    pub fn touch(&self, session_id: &str) {
        self.last_access
            .insert(session_id.to_string(), Instant::now());
    }

    /// Remove expired affinity entries.
    pub fn cleanup_expired(&self) {
        let now = Instant::now();
        self.last_access
            .retain(|_, last| now.duration_since(*last) < self.ttl);
        // Remove affinity entries without last_access
        self.affinity
            .retain(|k, _| self.last_access.contains_key(k));
    }
}

// ============================================================================
// Middleware — Auth Layer (Phase 3)
// ============================================================================

/// Authentication middleware using the existing `authenticate_request` logic.
async fn auth_middleware(
    State(state): State<AppState>,
    req: axum::http::Request<Body>,
    next: Next,
) -> Response {
    let config = state.server_config.read().await;
    let auth_config = &config.auth;

    if !auth_config.enabled {
        drop(config);
        return next.run(req).await;
    }

    let path = req.uri().path().to_string();

    // Convert axum headers to the format expected by authenticate_request
    let headers: Vec<(String, String)> = req
        .headers()
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_lowercase(),
                v.to_str().unwrap_or("").to_string(),
            )
        })
        .collect();

    let result = authenticate_request(&headers, &path, auth_config);
    drop(config);

    match result {
        AuthResult::Authenticated | AuthResult::Exempt => next.run(req).await,
        AuthResult::Rejected(reason) => {
            log::debug!("Auth rejected: {}", reason);
            state.metrics.record_request(401, Duration::ZERO);
            AppError::Unauthorized("Unauthorized".to_string()).into_response()
        }
    }
}

/// Rate limiting middleware.
async fn rate_limit_middleware(
    State(state): State<AppState>,
    req: axum::http::Request<Body>,
    next: Next,
) -> Response {
    if let Some(ref limiter) = state.rate_limiter {
        let trust_proxy = state.server_config.read().await.trust_proxy;
        let ip = extract_client_ip(&req, trust_proxy);

        if !limiter.check(ip) {
            let retry_after = limiter.retry_after(ip);
            state.metrics.record_request(429, Duration::ZERO);
            return AppError::TooManyRequests {
                message: "Too Many Requests".to_string(),
                retry_after,
            }
            .into_response();
        }
    }
    next.run(req).await
}

/// Metrics recording middleware.
/// V149 F1: per-process opaque node identity for `x-mesh-served-by`.
/// Generated once at first call, stable for the lifetime of the
/// process. Single-node servers don't have a configurable backend
/// address — the value is purely a node label for mesh debugging.
fn mesh_node_id() -> &'static str {
    use std::sync::OnceLock;
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let mix = (now ^ pid.rotate_left(17)) as u64;
        format!("node-{:012x}", mix & 0x0000_FFFF_FFFF_FFFF)
    })
}

/// V149 F1: append `x-mesh-served-by` on every response if not already
/// set by a downstream handler. Preserves any value set by federation
/// hops so multi-hop trails remain intact.
async fn mesh_served_by_middleware(req: axum::http::Request<Body>, next: Next) -> Response {
    let mut resp = next.run(req).await;
    if !resp.headers().contains_key("x-mesh-served-by") {
        if let Ok(v) = axum::http::HeaderValue::from_str(mesh_node_id()) {
            resp.headers_mut().insert("x-mesh-served-by", v);
        }
    }
    resp
}

/// The trace a request belongs to: the one its `x-trace-id` header names, if it is
/// a plain identifier, or a new one.
#[cfg(feature = "distributed-network")]
fn trace_of(headers: &axum::http::HeaderMap) -> String {
    let named = headers.get("x-trace-id").and_then(|v| v.to_str().ok());
    let plain = |id: &&str| {
        (1..=128).contains(&id.len())
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    named
        .filter(plain)
        .map_or_else(crate::distributed_log::generate_trace_id, str::to_string)
}

/// Counts each request and, with `distributed-network`, leaves it in the log of
/// its trace: the method, the route, the status and the time, never the content.
async fn metrics_middleware(
    State(state): State<AppState>,
    req: axum::http::Request<Body>,
    next: Next,
) -> Response {
    let start = Instant::now();
    // The route and not the path: a path is whatever the client writes, and each
    // new one would be another counter for ever.
    let route = req
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .map_or("(no route)", |route| route.as_str())
        .to_string();
    let path = req.uri().path().to_string();
    let method = req.method().to_string();
    #[cfg(feature = "distributed-network")]
    let trace = trace_of(req.headers());

    #[cfg_attr(not(feature = "distributed-network"), allow(unused_mut))]
    let mut response = next.run(req).await;

    let status = response.status().as_u16();
    let duration = start.elapsed();
    state.metrics.record_request(status, duration);

    // Track per-endpoint counts
    let key = format!("{} {}", method, route);
    state
        .metrics
        .endpoint_counts
        .entry(key)
        .and_modify(|c| *c += 1)
        .or_insert(1);

    let elapsed_ms = duration.as_secs_f64() * 1000.0;
    log::info!("{} {} → {} ({:.1}ms)", method, path, status, elapsed_ms);

    #[cfg(feature = "distributed-network")]
    if let Some(collector) = &state.log_collector {
        // Reading a trace is not part of it.
        if !route.starts_with("/v1/logs/") {
            use crate::distributed_log::{DistributedLogEntry, LogLevel};
            let level = match status {
                500.. => LogLevel::Error,
                400.. => LogLevel::Warn,
                _ => LogLevel::Info,
            };
            let mut guard = collector.lock().await;
            let entry = DistributedLogEntry::new(
                &trace,
                guard.node_id(),
                level,
                "http.request",
                &format!("{method} {route}: {status}"),
            )
            .with_duration(duration.as_millis() as u64);
            guard.add_entry(&trace, entry);
            drop(guard);
            if let Ok(value) = axum::http::HeaderValue::from_str(&trace) {
                response.headers_mut().insert("x-trace-id", value);
            }
        }
    }

    response
}

/// The address a request is counted under.
///
/// The headers count only behind a proxy the operator trusts
/// (`ServerConfig::trust_proxy`). Until V578 they always counted, so any client
/// got a fresh limit by writing another `X-Forwarded-For`; and with no header
/// every client was the loopback address, because the server did not ask axum
/// for the address of the connection.
fn extract_client_ip(req: &axum::http::Request<Body>, trust_proxy: bool) -> IpAddr {
    if trust_proxy {
        let header = |name: &str| {
            // The last entry is the one the trusted proxy wrote; those before
            // it are what the client sent.
            req.headers()
                .get_all(name)
                .iter()
                .next_back()
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.rsplit(',').next())
                .and_then(|last| last.trim().parse::<IpAddr>().ok())
        };
        if let Some(ip) = header("x-forwarded-for").or_else(|| header("x-real-ip")) {
            return ip;
        }
    }
    req.extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        // Loopback only when the router runs without a socket, as in a test.
        .map_or(IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), |info| {
            info.0.ip()
        })
}

// ============================================================================
// Request/Response Types (Phase 4)
// ============================================================================

/// Chat request body (mirrors server.rs ChatRequest).
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "server-openapi", derive(utoipa::ToSchema))]
pub struct ChatRequest {
    pub message: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub knowledge_context: String,
    /// Optional model name — can refer to a physical or virtual model.
    #[serde(default)]
    pub model: Option<String>,
}

// ============================================================================
// StreamEvent — Bridge between blocking LLM thread and async handlers (v31)
// ============================================================================

/// Events sent from the blocking LLM thread to async streaming handlers.
///
/// Used by SSE, OpenAI streaming, and WebSocket handlers to forward
/// real tokens as they arrive from the provider, instead of waiting
/// for the complete response.
enum StreamEvent {
    /// A streaming token from the LLM provider.
    Token(String),
    /// Generation is complete, and this is the whole answer.
    Done(String),
    /// An error occurred during generation.
    Error(String),
}

/// Chat response body.
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub content: String,
    pub model: String,
}

/// Health check response.
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub model: String,
    pub provider: String,
    pub uptime_secs: u64,
    pub active_sessions: usize,
    pub conversation_messages: usize,
    /// Who answers, and how busy each one is.
    pub engines: Vec<crate::EngineStatus>,
    /// Requests waiting for a place in one of them.
    pub waiting: usize,
}

/// OpenAI-compatible chat completion request.
#[derive(Debug, Deserialize)]
pub struct OpenAIChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAIChatMessage>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    #[serde(flatten)]
    pub sampling: crate::server::AskedSampling,
}

/// A single message in the OpenAI chat format.
#[derive(Debug, Deserialize)]
pub struct OpenAIChatMessage {
    pub role: String,
    pub content: String,
}

// ============================================================================
// Router Builder (Phase 3/4)
// ============================================================================

/// Build the complete axum router with all middleware and endpoints.
///
/// Takes a snapshot of the `ServerConfig` for middleware setup.
/// Call this from an async context after reading the config.
pub fn build_router(state: AppState, config: &ServerConfig) -> Router {
    // Build CORS layer from CorsConfig
    let cors_layer = build_cors_layer(&config.cors);

    // Build the API routes (shared between / and /api/v1)
    let api_routes = Router::new()
        .route("/health", get(health_handler))
        .route("/models", get(models_handler))
        .route("/chat", post(chat_handler))
        .route("/chat/stream", post(chat_stream_handler))
        .route("/config", get(get_config_handler).post(set_config_handler))
        .route("/metrics", get(metrics_handler))
        .route("/sessions", get(list_sessions_handler))
        .route(
            "/sessions/{id}",
            get(get_session_handler).delete(delete_session_handler),
        )
        .route("/openapi.json", get(openapi_handler))
        .route("/ws", get(ws_handler))
        .route("/chat/completions", post(openai_completions_handler));

    // OpenAI v1 routes
    let v1_routes = Router::new()
        .route("/v1/chat/completions", post(openai_completions_handler))
        .route("/v1/models", get(openai_models_handler));

    // Admin routes (virtual models + publish control)
    let admin_routes = Router::new()
        .route(
            "/admin/virtual-models",
            get(admin_list_virtual_models).post(admin_create_virtual_model),
        )
        .route(
            "/admin/virtual-models/{name}",
            get(admin_get_virtual_model)
                .put(admin_update_virtual_model)
                .delete(admin_delete_virtual_model),
        )
        .route("/admin/models", get(admin_list_models))
        .route("/admin/models/{name}/publish", post(admin_publish_model))
        .route(
            "/admin/models/{name}/unpublish",
            post(admin_unpublish_model),
        );

    // Compose the full router
    #[allow(unused_mut)]
    let mut app = Router::new()
        .merge(api_routes.clone())
        .merge(v1_routes)
        .merge(admin_routes)
        .nest("/api/v1", api_routes);

    // The agent of `ServerConfig::a2a`
    #[cfg(feature = "a2a")]
    if let Some(agent) = &config.a2a {
        let (agent, published) = (Arc::clone(agent), Arc::clone(agent));
        app = app
            .route(
                "/a2a",
                post(move |headers: axum::http::HeaderMap, body: String| {
                    a2a_handler(Arc::clone(&agent), headers, body)
                }),
            )
            .route(
                "/.well-known/agent.json",
                get(move || std::future::ready(Json(published.published_card()))),
            );
    }

    // MCP endpoint, with every tool the build has
    #[cfg(feature = "tools")]
    {
        app = app.route("/mcp", post(mcp_handler));
    }

    // Verification endpoints (behind eval feature)
    #[cfg(feature = "eval")]
    {
        app = app
            .route("/api/v1/verify/quality-check", post(quality_check_handler))
            .route("/api/v1/verify/config", get(verify_config_handler))
            .route("/api/v1/verify/faithfulness", post(faithfulness_handler));
    }

    // Research endpoints (behind research feature)
    #[cfg(feature = "research")]
    {
        app = app
            .route("/api/v1/research/search", post(research_search_handler))
            .route(
                "/api/v1/research/bibtex/import",
                post(bibtex_import_handler),
            )
            .route(
                "/api/v1/research/bibtex/export",
                post(bibtex_export_handler),
            );
    }

    // Distributed log endpoints (behind distributed-network feature)
    #[cfg(feature = "distributed-network")]
    {
        app = app
            .route("/v1/logs/traces", get(list_traces_handler))
            .route("/v1/logs/traces/{trace_id}", get(get_trace_handler));
    }

    // The routes of a node of a cluster, only where there is one
    #[cfg(feature = "server-cluster")]
    if state.cluster.is_some() {
        app = app
            .route("/health/ready", get(ready_handler))
            .route("/health/live", get(live_handler))
            .route("/debug/cluster", get(cluster_handler));
    }

    // Swagger UI (behind server-openapi feature)
    #[cfg(feature = "server-openapi")]
    {
        use utoipa::OpenApi;
        use utoipa_swagger_ui::SwaggerUi;

        #[derive(OpenApi)]
        #[openapi(
            info(
                title = "AI Assistant API",
                version = "1.0.0",
                description = "OpenAI-compatible AI Assistant HTTP API with enrichment pipeline"
            ),
            paths(
                health_handler,
                models_handler,
                chat_handler,
                metrics_handler,
                list_sessions_handler,
                openapi_handler,
            )
        )]
        struct ApiDoc;

        app = app.merge(SwaggerUi::new("/swagger-ui").url("/swagger-api.json", ApiDoc::openapi()));
    }

    let app = app
        .fallback(fallback_handler)
        // The innermost: who may not ask is not read
        .layer(middleware::from_fn_with_state(
            BodyTimes {
                each_part: Duration::from_secs(config.read_timeout_secs),
                all: Duration::from_millis(config.body_read_timeout_ms),
            },
            body_in_time_middleware,
        ))
        .layer(middleware::from_fn(mesh_served_by_middleware))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            metrics_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            rate_limit_middleware,
        ))
        .layer(cors_layer)
        .layer(CompressionLayer::new())
        .layer(RequestBodyLimitLayer::new(config.max_body_size))
        .with_state(state);

    app
}

/// Read the whole body before anything else, in the time it is given.
async fn body_in_time_middleware(
    State(times): State<BodyTimes>,
    request: axum::extract::Request,
    next: Next,
) -> Response {
    use futures::StreamExt;
    let (parts, body) = request.into_parts();
    // How big it may be is said by the layer outside this one.
    let mut body = body.into_data_stream();
    let read = async {
        let mut whole = Vec::new();
        loop {
            match tokio::time::timeout(times.each_part, body.next()).await {
                Ok(Some(Ok(part))) => whole.extend_from_slice(&part),
                Ok(Some(Err(e))) => {
                    log::debug!("the body of a request could not be read: {e}");
                    return Err(StatusCode::PAYLOAD_TOO_LARGE);
                }
                Ok(None) => return Ok(whole),
                Err(_) => return Err(StatusCode::REQUEST_TIMEOUT),
            }
        }
    };
    let late = Err(StatusCode::REQUEST_TIMEOUT);
    match tokio::time::timeout(times.all, read).await.unwrap_or(late) {
        Ok(body) => {
            let request = axum::extract::Request::from_parts(parts, Body::from(body));
            next.run(request).await
        }
        Err(status) => status.into_response(),
    }
}

/// How long the body of a request may take.
#[derive(Clone, Copy)]
struct BodyTimes {
    each_part: Duration,
    all: Duration,
}

/// Build a `CorsLayer` from the `CorsConfig`.
fn build_cors_layer(config: &CorsConfig) -> CorsLayer {
    let mut cors = CorsLayer::new();

    // Origins
    if config.allowed_origins.contains(&"*".to_string()) {
        cors = cors.allow_origin(tower_http::cors::Any);
    } else {
        let origins: Vec<_> = config
            .allowed_origins
            .iter()
            .filter_map(|o| o.parse().ok())
            .collect();
        cors = cors.allow_origin(origins);
    }

    // Methods
    let methods: Vec<Method> = config
        .allowed_methods
        .iter()
        .filter_map(|m| m.parse().ok())
        .collect();
    cors = cors.allow_methods(methods);

    // Headers
    let headers: Vec<_> = config
        .allowed_headers
        .iter()
        .filter_map(|h| h.parse().ok())
        .collect();
    cors = cors.allow_headers(headers);

    // Max age
    cors = cors.max_age(Duration::from_secs(config.max_age_secs));

    // Credentials
    if config.allow_credentials {
        cors = cors.allow_credentials(true);
    }

    cors
}

/// Fallback handler for unmatched routes.
async fn fallback_handler() -> Response {
    AppError::NotFound("Not Found".to_string()).into_response()
}

// ============================================================================
// Handlers — Phase 4
// ============================================================================

/// GET /health — Health check.
#[cfg_attr(feature = "server-openapi", utoipa::path(get, path = "/health", responses((status = 200, description = "Health check response"))))]
async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let ass = state.assistant.lock().await;
    let resp = HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        model: ass.config.selected_model.clone(),
        provider: ass.config.provider.display_name().to_string(),
        uptime_secs: state.metrics.started_at.elapsed().as_secs(),
        active_sessions: ass.session_store.sessions.len(),
        conversation_messages: ass.conversation.len(),
        engines: ass.engines().map(|e| e.pool().status()).unwrap_or_default(),
        waiting: ass.engines().map_or(0, |e| e.pool().waiting()),
    };
    drop(ass);
    Json(resp)
}

/// GET /models — List available models (internal format).
#[cfg_attr(feature = "server-openapi", utoipa::path(get, path = "/models", responses((status = 200, description = "List of available models"))))]
async fn models_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ass = state.assistant.lock().await;
    let models: Vec<serde_json::Value> = ass
        .available_models
        .iter()
        .map(|m| {
            serde_json::json!({
                "name": m.name,
                "provider": format!("{:?}", m.provider),
                "size": m.size,
            })
        })
        .collect();
    drop(ass);
    Json(serde_json::json!(models))
}

/// POST /chat — Send a message (non-streaming).
#[cfg_attr(feature = "server-openapi", utoipa::path(post, path = "/chat", responses((status = 200, description = "Chat response"))))]
async fn chat_handler(
    State(state): State<AppState>,
    Json(chat_req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, AppError> {
    // Validate message length
    let max_len = {
        let config = state.server_config.read().await;
        config.max_message_length
    };
    if chat_req.message.len() > max_len {
        return Err(AppError::UnprocessableEntity(format!(
            "Message too long: {} characters (max {})",
            chat_req.message.len(),
            max_len,
        )));
    }

    let config = state.server_config.read().await.clone();
    if let Some(why) = crate::server::refused_request(
        &config,
        &chat_req.message,
        [chat_req.knowledge_context.as_str()],
    ) {
        return Err(AppError::BadRequest(why));
    }

    // Run the blocking LLM call in spawn_blocking
    let assistant = state.assistant.clone();
    let message = chat_req.message;
    let system_prompt = chat_req.system_prompt;
    let knowledge_context = chat_req.knowledge_context;

    // It closes when this is dropped, and that is when the client leaves
    let (gone, _here) = tokio::sync::oneshot::channel::<()>();
    let result = tokio::task::spawn_blocking(move || {
        let mut exchange = Exchange::in_the_conversation(&*assistant);
        let model = exchange.with(|ass| {
            ass.send_message_cancellable_with_notes(
                message,
                &knowledge_context,
                &system_prompt,
                "",
            );
            ass.config.selected_model.clone()
        });
        let content = exchange.whole_unless(&|| gone.is_closed())?;
        Ok(ChatResponse { content, model })
    })
    .await
    .map_err(|e| AppError::Internal(format!("Task join error: {}", e)))?;

    let mut answer = result.map_err(failed_generation)?;
    answer.content = crate::server::guarded_answer(&config, answer.content);
    Ok(Json(answer))
}

/// POST /chat/stream — SSE streaming with real token-by-token output.
///
/// Forwards `AiResponse::Chunk` events from the LLM provider as individual
/// SSE events, giving clients real-time token streaming instead of waiting
/// for the complete response.
///
/// ## SSE event format
/// - Token: `data: {"token":"Hello"}`
/// - Error: `data: {"error":"message"}`
/// - Done:  `data: [DONE]`
async fn chat_stream_handler(
    State(state): State<AppState>,
    Json(chat_req): Json<ChatRequest>,
) -> Result<
    Sse<impl futures_core::Stream<Item = Result<SseEvent, std::convert::Infallible>>>,
    AppError,
> {
    // Validate message length
    let max_len = {
        let config = state.server_config.read().await;
        config.max_message_length
    };
    if chat_req.message.len() > max_len {
        return Err(AppError::UnprocessableEntity(format!(
            "Message too long: {} characters (max {})",
            chat_req.message.len(),
            max_len,
        )));
    }

    let config = state.server_config.read().await.clone();
    if let Some(why) = crate::server::refused_request(
        &config,
        &chat_req.message,
        [chat_req.knowledge_context.as_str()],
    ) {
        return Err(AppError::BadRequest(why));
    }

    // Create channel to bridge blocking LLM thread → async SSE stream
    let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);

    // Spawn blocking LLM call — forwards Chunk events through channel
    let assistant = state.assistant.clone();
    let message = chat_req.message;
    let system_prompt = chat_req.system_prompt;
    let knowledge_context = chat_req.knowledge_context;

    tokio::task::spawn_blocking(move || {
        let mut exchange = Exchange::in_the_conversation(&*assistant);
        // system_prompt rides the session_notes slot, mirroring the
        // non-streaming handler.
        exchange.with(|ass| {
            ass.send_message_cancellable_with_notes(message, &knowledge_context, &system_prompt, "")
        });
        forward(exchange, &tx);
    });

    // V321: the streamed answer goes through the same output guards the
    // non-streaming path applies, token by token. Until now asking for a stream
    // skipped every check the same request went through without one.
    let mut answer = {
        let config = state.server_config.read().await;
        crate::server::AnswerStream::new(&config.enrichment)
    };

    // Async SSE stream — yields events as real tokens arrive
    let stream = async_stream::stream! {
        while let Some(event) = rx.recv().await {
            let (tokens, ended) = match event {
                StreamEvent::Token(token) => (answer.token(token), false),
                StreamEvent::Done(text) => (answer.finish(&text), true),
                StreamEvent::Error(e) => {
                    let err_json = serde_json::json!({"error": e});
                    yield Ok(SseEvent::default().data(err_json.to_string()));
                    break;
                }
            };
            let Some(tokens) = tokens else {
                let err_json = serde_json::json!({
                    "error": "response withheld by content policy"
                });
                yield Ok(SseEvent::default().data(err_json.to_string()));
                break;
            };
            for token in tokens {
                let token_json = serde_json::json!({"token": token});
                yield Ok(SseEvent::default().data(token_json.to_string()));
            }
            if ended {
                yield Ok(SseEvent::default().data("[DONE]"));
                break;
            }
        }
    };

    Ok(Sse::new(stream).keep_alive(SseKeepAlive::default()))
}

/// GET /config — Get current configuration.
async fn get_config_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ass = state.assistant.lock().await;
    let safe_config = serde_json::json!({
        "provider": format!("{:?}", ass.config.provider),
        "selected_model": ass.config.selected_model,
        "base_url": ass.config.get_base_url(),
        "temperature": ass.config.temperature,
        "max_history_messages": ass.config.max_history_messages,
        "has_api_key": !ass.config.api_key.is_empty(),
    });
    drop(ass);
    Json(safe_config)
}

/// POST /config — Update configuration.
async fn set_config_handler(
    State(state): State<AppState>,
    Json(updates): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let mut ass = state.assistant.lock().await;

    if let Some(model) = updates.get("model").and_then(|m| m.as_str()) {
        ass.config.selected_model = model.to_string();
    }
    if let Some(temp) = updates.get("temperature").and_then(|t| t.as_f64()) {
        ass.config.temperature = temp as f32;
    }

    #[cfg(feature = "tools")]
    {
        let mut seen = state.tools_config.lock().unwrap_or_else(|e| e.into_inner());
        *seen = ass.config.clone();
    }
    drop(ass);
    Ok(Json(serde_json::json!({"status": "updated"})))
}

/// GET /metrics — Prometheus-style metrics.
#[cfg_attr(feature = "server-openapi", utoipa::path(get, path = "/metrics", responses((status = 200, description = "Prometheus metrics"))))]
async fn metrics_handler(State(state): State<AppState>) -> Response {
    let body = state.metrics.render_prometheus();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        body,
    )
        .into_response()
}

/// GET /sessions — List active sessions.
#[cfg_attr(feature = "server-openapi", utoipa::path(get, path = "/sessions", responses((status = 200, description = "List of active sessions"))))]
async fn list_sessions_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ass = state.assistant.lock().await;
    let sessions: Vec<serde_json::Value> = ass
        .session_store
        .sessions
        .iter()
        .map(|s| {
            serde_json::json!({
                "id": s.id,
                "messages": s.messages.len(),
            })
        })
        .collect();
    drop(ass);
    Json(serde_json::json!(sessions))
}

/// GET /sessions/{id} — Get a specific session.
async fn get_session_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let ass = state.assistant.lock().await;
    match ass.session_store.sessions.iter().find(|s| s.id == id) {
        Some(session) => {
            let msgs: Vec<serde_json::Value> = session
                .messages
                .iter()
                .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
                .collect();
            drop(ass);
            Ok(Json(serde_json::json!(msgs)))
        }
        None => {
            drop(ass);
            Err(AppError::NotFound(format!("Session not found: {}", id)))
        }
    }
}

/// DELETE /sessions/{id} — Delete a session.
async fn delete_session_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let mut ass = state.assistant.lock().await;
    let before = ass.session_store.sessions.len();
    ass.delete_session(&id);
    let deleted = ass.session_store.sessions.len() < before;
    drop(ass);

    if deleted {
        // Also remove from session affinity DashMap
        state.sessions.remove(&id);
        Ok(Json(serde_json::json!({"deleted": true})))
    } else {
        Err(AppError::NotFound(format!("Session not found: {}", id)))
    }
}

/// POST /v1/chat/completions — OpenAI-compatible chat completions (stream + non-stream).
async fn openai_completions_handler(
    State(state): State<AppState>,
    Json(oai_req): Json<OpenAIChatRequest>,
) -> Response {
    // Validate messages
    if oai_req.messages.is_empty() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "messages array must not be empty",
            "invalid_request_error",
            "invalid_messages",
        );
    }

    // Extract system prompt and user message
    let system_prompt: String = oai_req
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let user_message = oai_req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();

    if user_message.is_empty() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "No user message found",
            "invalid_request_error",
            "missing_user_message",
        );
    }

    // Read config
    let config = state.server_config.read().await.clone();

    // Validate message length
    if user_message.len() > config.max_message_length {
        return openai_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            &format!(
                "Message too long ({} chars, max {})",
                user_message.len(),
                config.max_message_length
            ),
            "invalid_request_error",
            "message_too_long",
        );
    }

    // A virtual model has its own settings, and its guards are those.
    let resolution = state
        .model_registry
        .resolve(oai_req.model.as_deref().unwrap_or_default());
    let mut config = config;
    if let crate::virtual_model::ModelResolution::Virtual(ref vmodel) = resolution {
        config.enrichment = vmodel.enrichment.clone();
        config.guardrail_pipeline = state.model_registry.guards_of(vmodel, || {
            let mut own = config.clone();
            own.guardrail_pipeline = None;
            init_guardrail_pipeline(own).guardrail_pipeline
        });
    }

    // -- Input guardrails --
    let history = crate::server::history_before_the_question(
        oai_req
            .messages
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str())),
    );
    let earlier = history.iter().map(|m| m.content.as_str());
    if let Some(why) = crate::server::refused_request(&config, &user_message, earlier) {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            &why,
            "content_policy_violation",
            "guardrail_blocked",
        );
    }

    // -- Cost budget pre-check --
    if let Some(ref bm) = state.budget_manager {
        let bm_guard = bm.lock().unwrap_or_else(|e| e.into_inner());
        if bm_guard.check(0.0).is_exceeded() {
            return openai_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "Budget exceeded",
                "rate_limit_error",
                "budget_exceeded",
            );
        }
    }

    // -- What this request asks for --
    let is_stream = oai_req.stream;
    let enrichment = config.enrichment.clone();
    let mut system_prompt = system_prompt;
    let mut terms = Terms {
        history,
        ..Terms::default()
    };
    match resolution {
        crate::virtual_model::ModelResolution::Virtual(vmodel) => {
            if let Some(first) = &vmodel.system_prompt {
                system_prompt = format!("{first}\n{system_prompt}").trim_end().to_string();
            }
            if let Some(profile) = &vmodel.profile {
                system_prompt = crate::profiles::ProfileApplicator::apply_system_modifier(
                    profile,
                    &system_prompt,
                );
                terms.temperature = Some(profile.temperature);
                terms.max_tokens = profile.max_tokens;
                terms.sampling = crate::server::AskedSampling {
                    top_p: Some(profile.top_p),
                    top_k: profile.top_k,
                    repeat_penalty: Some(profile.repetition_penalty),
                    seed: None,
                    stop: profile.stop_sequences.clone(),
                };
                // Every profile has these two, and not every service in the
                // cloud takes them: there they would be an error nobody asked for
                let provider = vmodel.base_provider.as_ref();
                if provider.is_some_and(crate::AiProvider::is_cloud) {
                    terms.sampling.top_k = None;
                    terms.sampling.repeat_penalty = None;
                }
            }
            terms.model = Some(vmodel.base_model);
            terms.provider = vmodel.base_provider;
        }
        crate::virtual_model::ModelResolution::Physical { name, provider } => {
            terms.model = Some(name);
            terms.provider = provider;
        }
        crate::virtual_model::ModelResolution::PassThrough { name } => {
            terms.model = Some(name).filter(|name| !name.is_empty());
        }
    }
    if let Some(temperature) = oai_req.temperature {
        terms.temperature = Some(temperature as f32);
    }
    if let Some(limit) = oai_req.max_tokens {
        terms.max_tokens = u32::try_from(limit).ok();
    }
    let asked = oai_req.sampling;
    let ours = std::mem::take(&mut terms.sampling);
    terms.sampling = crate::server::AskedSampling {
        top_p: asked.top_p.or(ours.top_p),
        top_k: asked.top_k.or(ours.top_k),
        repeat_penalty: asked.repeat_penalty.or(ours.repeat_penalty),
        seed: asked.seed.or(ours.seed),
        stop: if asked.stop.is_empty() {
            ours.stop
        } else {
            asked.stop
        },
    };

    // -- RAG enrichment + Generate response --
    let assistant = state.assistant.clone();

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if is_stream {
        // ── Real streaming path: forward AiResponse::Chunk tokens in real-time ──
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);

        let stream_user_msg = user_message.clone();
        let stream_sys_prompt = system_prompt.clone();
        let model = match &terms.model {
            Some(model) => model.clone(),
            None => assistant.lock().await.config.selected_model.clone(),
        };

        // Spawn blocking enrichment + LLM call — sends chunks through channel
        tokio::task::spawn_blocking(move || {
            let history = std::mem::take(&mut terms.history);
            let mut exchange = Exchange::apart(&*assistant, history);
            exchange.with(|ass| {
                terms.put(ass);
                let knowledge_context = enriched(ass, &enrichment, &stream_user_msg);
                // stream_sys_prompt rides the session_notes slot, mirroring
                // the non-streaming branch below.
                ass.send_message_cancellable_with_notes(
                    stream_user_msg,
                    &knowledge_context,
                    &stream_sys_prompt,
                    "",
                )
            });
            forward(exchange, &tx);
        });

        let id = format!("chatcmpl-{:016x}", created);

        // V321: built before the stream so the config lock is not held across
        // the whole response.
        let mut answer = crate::server::AnswerStream::new(&config.enrichment);

        // Async SSE stream — real tokens from the LLM provider
        let stream = async_stream::stream! {
            // Role announcement chunk
            let first_chunk = crate::openai_adapter::StreamChunk {
                id: Some(id.clone()),
                object: Some("chat.completion.chunk".to_string()),
                created: Some(created),
                model: Some(model.clone()),
                choices: vec![crate::openai_adapter::StreamChoice {
                    index: Some(0),
                    delta: crate::openai_adapter::StreamDelta {
                        role: Some("assistant".to_string()),
                        content: None,
                    },
                    finish_reason: None,
                }],
            };
            yield Ok::<_, std::convert::Infallible>(
                SseEvent::default().data(serde_json::to_string(&first_chunk).unwrap_or_default())
            );

            // Emits one content chunk. Declared here so the token path and the
            // release-what-was-held paths cannot drift apart.
            macro_rules! content_chunk {
                ($text:expr) => {
                    crate::openai_adapter::StreamChunk {
                        id: Some(id.clone()),
                        object: Some("chat.completion.chunk".to_string()),
                        created: Some(created),
                        model: Some(model.clone()),
                        choices: vec![crate::openai_adapter::StreamChoice {
                            index: Some(0),
                            delta: crate::openai_adapter::StreamDelta {
                                role: None,
                                content: Some($text),
                            },
                            finish_reason: None,
                        }],
                    }
                };
            }
            macro_rules! final_chunk {
                ($reason:expr) => {
                    crate::openai_adapter::StreamChunk {
                        id: Some(id.clone()),
                        object: Some("chat.completion.chunk".to_string()),
                        created: Some(created),
                        model: Some(model.clone()),
                        choices: vec![crate::openai_adapter::StreamChoice {
                            index: Some(0),
                            delta: crate::openai_adapter::StreamDelta {
                                role: None,
                                content: None,
                            },
                            finish_reason: Some($reason.to_string()),
                        }],
                    }
                };
            }

            // Real token chunks from LLM provider, through the output guards
            // (V321).
            while let Some(event) = rx.recv().await {
                let (tokens, ended) = match event {
                    StreamEvent::Token(token) => (answer.token(token), false),
                    StreamEvent::Done(text) => (answer.finish(&text), true),
                    StreamEvent::Error(e) => {
                        let err_chunk = serde_json::json!({"error": {"message": e, "type": "server_error"}});
                        yield Ok(SseEvent::default().data(err_chunk.to_string()));
                        break;
                    }
                };
                let Some(tokens) = tokens else {
                    // `content_filter` is what an OpenAI-compatible client
                    // already understands.
                    yield Ok(SseEvent::default().data(
                        serde_json::to_string(&final_chunk!("content_filter")).unwrap_or_default()
                    ));
                    yield Ok(SseEvent::default().data("[DONE]"));
                    break;
                };
                for token in tokens {
                    yield Ok(SseEvent::default().data(
                        serde_json::to_string(&content_chunk!(token)).unwrap_or_default()
                    ));
                }
                if ended {
                    yield Ok(SseEvent::default().data(
                        serde_json::to_string(&final_chunk!("stop")).unwrap_or_default()
                    ));
                    yield Ok(SseEvent::default().data("[DONE]"));
                    break;
                }
            }
        };

        return Sse::new(stream)
            .keep_alive(SseKeepAlive::default())
            .into_response();
    }

    // ── Non-streaming path ──
    let (gone, _here) = tokio::sync::oneshot::channel::<()>();
    let result = tokio::task::spawn_blocking(move || {
        let history = std::mem::take(&mut terms.history);
        let mut exchange = Exchange::apart(&*assistant, history);
        let (model, knowledge_context) = exchange.with(|ass| {
            terms.put(ass);
            let knowledge_context = enriched(ass, &enrichment, &user_message);
            ass.send_message_cancellable_with_notes(
                user_message.clone(),
                &knowledge_context,
                &system_prompt,
                "",
            );
            (ass.config.selected_model.clone(), knowledge_context)
        });
        let response_text = exchange.whole_unless(&|| gone.is_closed());

        response_text.map(|text| (text, model, user_message, system_prompt, knowledge_context))
    })
    .await;

    let (response_text, model, user_msg, sys_prompt, knowledge_ctx) = match result {
        Ok(Ok(tuple)) => tuple,
        Ok(Err(e)) if crate::server::is_over_budget(&e) => {
            return openai_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                &e,
                "rate_limit_error",
                "budget_exceeded",
            );
        }
        Ok(Err(e)) => {
            let (status, kind, code) = match crate::server::status_code_of_failure(&e) {
                404 => (
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "model_not_found",
                ),
                503 => (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "overloaded",
                ),
                504 => (StatusCode::GATEWAY_TIMEOUT, "server_error", "timeout"),
                _ => {
                    return openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        &format!("Generation error: {}", e),
                        "server_error",
                        "generation_failed",
                    );
                }
            };
            return openai_error_response(status, &e, kind, code);
        }
        Err(e) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Task join error: {}", e),
                "server_error",
                "internal_error",
            );
        }
    };

    // -- Output guardrails (non-streaming; the SSE path guards per chunk) --
    let (final_text, content_filtered) = crate::server::apply_output_guardrails(
        &config.enrichment,
        config.guardrail_pipeline.as_ref(),
        response_text,
    );

    // Token estimation
    let prompt_tokens = crate::context::estimate_tokens(&user_msg)
        + crate::context::estimate_tokens(&sys_prompt)
        + crate::context::estimate_tokens(&knowledge_ctx);
    let completion_tokens = crate::context::estimate_tokens(&final_text);

    let id = format!("chatcmpl-{:016x}", created);

    // Return non-streaming response
    let response = crate::openai_adapter::OpenAIResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![crate::openai_adapter::OpenAIChoice {
            index: 0,
            message: crate::openai_adapter::OpenAIResponseMessage {
                role: "assistant".to_string(),
                content: Some(final_text),
                function_call: None,
            },
            finish_reason: Some(
                if content_filtered {
                    "content_filter"
                } else {
                    "stop"
                }
                .to_string(),
            ),
        }],
        usage: Some(crate::openai_adapter::OpenAIUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }),
    };

    Json(response).into_response()
}

/// What one request asks of the model, over the settings of the server. Until
/// V692 the name of the model was only copied into the answer, whatever model
/// had written it, and a virtual model did not use its own.
#[derive(Default)]
struct Terms {
    history: Vec<crate::ChatMessage>,
    provider: Option<crate::config::AiProvider>,
    model: Option<String>,
    temperature: Option<f32>,
    sampling: crate::server::AskedSampling,
    max_tokens: Option<u32>,
}

impl Terms {
    /// Everything but the history, which is what [`Exchange::apart`] takes.
    fn put(self, ass: &mut AiAssistant) {
        if let Some(provider) = self.provider {
            ass.only_engines_of(&provider);
            ass.config.provider = provider;
        }
        let config = &mut ass.config;
        config.selected_model = self.model.unwrap_or_else(|| config.selected_model.clone());
        config.temperature = self.temperature.unwrap_or(config.temperature);
        self.sampling.put(config);
        config.max_reply_tokens = self.max_tokens.or(config.max_reply_tokens);
    }
}

/// Put the settings of `enrichment` in the assistant, and give what it knows
/// about `message` if there is RAG.
fn enriched(
    ass: &mut AiAssistant,
    enrichment: &crate::server::EnrichmentConfig,
    message: &str,
) -> String {
    apply_enrichment_config(ass, enrichment);
    #[cfg(feature = "rag")]
    if enrichment.enable_rag {
        apply_rag_config(ass, &enrichment.rag);
        return ass.build_rag_context(message).0;
    }
    let _ = message;
    String::new()
}

/// Apply enrichment sub-configs (compaction, thinking) to the assistant.
fn apply_enrichment_config(ass: &mut AiAssistant, enrichment: &crate::server::EnrichmentConfig) {
    if enrichment.compaction.enabled {
        let cconf = &enrichment.compaction;
        ass.set_compaction_config(crate::conversation_compaction::CompactionConfig {
            max_messages: cconf.max_messages,
            target_messages: cconf.target_messages,
            preserve_recent: cconf.preserve_recent,
            preserve_first: cconf.preserve_first,
            min_importance: cconf.min_importance,
            llm_enhanced: false,
        });
    }
    if enrichment.thinking.enabled {
        let tconf = &enrichment.thinking;
        ass.adaptive_thinking.enabled = true;
        ass.adaptive_thinking.min_depth = tconf.min_depth;
        ass.adaptive_thinking.max_depth = tconf.max_depth;
        ass.adaptive_thinking.inject_cot_instructions = tconf.inject_cot_instructions;
        ass.adaptive_thinking.parse_thinking_tags = tconf.parse_thinking_tags;
        ass.adaptive_thinking.strip_thinking_from_response = tconf.strip_thinking_from_response;
        ass.adaptive_thinking.adjust_temperature = tconf.adjust_temperature;
    }
}

/// Apply RAG enrichment config fields to the assistant.
#[cfg(feature = "rag")]
fn apply_rag_config(ass: &mut AiAssistant, rconf: &crate::server::RagEnrichmentConfig) {
    ass.rag_config_mut().knowledge_rag_enabled = rconf.knowledge_rag;
    ass.rag_config_mut().conversation_rag_enabled = rconf.conversation_rag;
    ass.rag_config_mut().max_knowledge_tokens = rconf.max_knowledge_tokens;
    ass.rag_config_mut().max_conversation_tokens = rconf.max_conversation_tokens;
    ass.rag_config_mut().top_k_chunks = rconf.top_k_chunks;
    ass.rag_config_mut().min_relevance_score = rconf.min_relevance_score;
    ass.rag_config_mut().dynamic_context_enabled = rconf.dynamic_context;
    ass.rag_config_mut().auto_store_messages = rconf.auto_store_messages;
}

/// GET /v1/models — OpenAI-compatible model listing.
///
/// Returns published models from the ModelRegistry. If the registry has
/// published models, only those are shown. Otherwise falls back to the
/// raw available_models list (backward compatible).
async fn openai_models_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ass = state.assistant.lock().await;
    let client_models = state
        .model_registry
        .list_client_visible(&ass.available_models);

    let data: Vec<serde_json::Value> = if client_models.is_empty() {
        // Fallback: no models published → show raw available models (backward compat)
        let models: Vec<serde_json::Value> = ass
            .available_models
            .iter()
            .map(|m| {
                serde_json::json!({
                    "id": m.name,
                    "object": "model",
                    "created": 0,
                    "owned_by": format!("{:?}", m.provider).to_lowercase(),
                })
            })
            .collect();
        if models.is_empty() {
            vec![serde_json::json!({
                "id": ass.config.selected_model,
                "object": "model",
                "created": 0,
                "owned_by": format!("{:?}", ass.config.provider).to_lowercase(),
            })]
        } else {
            models
        }
    } else {
        // Registry has published models → use them
        client_models
            .iter()
            .map(|m| serde_json::to_value(m).unwrap_or_default())
            .collect()
    };

    drop(ass);
    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
}

/// GET /openapi.json — OpenAPI specification.
#[cfg_attr(feature = "server-openapi", utoipa::path(get, path = "/openapi.json", responses((status = 200, description = "OpenAPI 3.0 specification"))))]
async fn openapi_handler() -> Json<serde_json::Value> {
    Json(crate::openapi_export::generate_server_api_spec())
}

/// GET /ws — WebSocket upgrade handler.
async fn ws_handler(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

/// Handle a WebSocket session after upgrade with real token streaming.
///
/// ## Message format
/// - Client → Server: `{"message":"Hello","system_prompt":"...","knowledge_context":"..."}`
/// - Server → Client (token): `{"type":"chunk","data":"token"}`
/// - Server → Client (done):  `{"type":"done","model":"llama3"}`
/// - Server → Client (error): `{"type":"error","message":"why"}`
///
/// The same frames as the other server, so that a client of one is a client of
/// both.
async fn handle_ws_session(mut socket: WebSocket, state: AppState) {
    while let Some(msg) = socket.recv().await {
        let msg = match msg {
            Ok(m) => m,
            Err(_) => break,
        };

        match msg {
            WsMessage::Text(text) => {
                // Parse as ChatRequest
                let chat_req: ChatRequest = match serde_json::from_str(&text) {
                    Ok(r) => r,
                    Err(e) => {
                        let err_json = serde_json::json!({"type": "error", "message": format!("Invalid JSON: {}", e)});
                        let _ = socket
                            .send(WsMessage::Text(err_json.to_string().into()))
                            .await;
                        continue;
                    }
                };

                let config = state.server_config.read().await.clone();
                if let Some(why) = crate::server::refused_request(
                    &config,
                    &chat_req.message,
                    [chat_req.knowledge_context.as_str()],
                ) {
                    let err_json = serde_json::json!({"type": "error", "message": why});
                    let _ = socket
                        .send(WsMessage::Text(err_json.to_string().into()))
                        .await;
                    continue;
                }
                let mut answer = crate::server::AnswerStream::new(&config.enrichment);

                // Create channel for streaming
                let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);

                let assistant = state.assistant.clone();
                let message = chat_req.message;
                let system_prompt = chat_req.system_prompt;
                let knowledge_context = chat_req.knowledge_context;

                // Spawn blocking LLM call — sends chunks through channel
                tokio::task::spawn_blocking(move || {
                    let mut exchange = Exchange::in_the_conversation(&*assistant);
                    exchange.with(|ass| {
                        ass.send_message_cancellable_with_notes(
                            message,
                            &knowledge_context,
                            &system_prompt,
                            "",
                        )
                    });
                    forward(exchange, &tx);
                });

                // Forward token events as individual WS messages, through the
                // output guards.
                let mut had_error = false;
                while let Some(event) = rx.recv().await {
                    let (tokens, ended) = match event {
                        StreamEvent::Token(token) => (answer.token(token), false),
                        StreamEvent::Done(text) => (answer.finish(&text), true),
                        StreamEvent::Error(e) => {
                            let msg = serde_json::json!({"type": "error", "message": e});
                            let sent = socket.send(WsMessage::Text(msg.to_string().into()));
                            had_error = sent.await.is_err();
                            break;
                        }
                    };
                    let stopped = tokens.is_none();
                    let mut frames: Vec<_> = tokens
                        .unwrap_or_default()
                        .into_iter()
                        .map(|token| serde_json::json!({"type": "chunk", "data": token}))
                        .collect();
                    if stopped {
                        let why = "response withheld by content policy";
                        frames.push(serde_json::json!({"type": "error", "message": why}));
                    } else if ended {
                        let model = state.assistant.lock().await.config.selected_model.clone();
                        frames.push(serde_json::json!({"type": "done", "model": model}));
                    }
                    for frame in frames {
                        let sent = socket.send(WsMessage::Text(frame.to_string().into()));
                        had_error |= sent.await.is_err();
                    }
                    if had_error || stopped || ended {
                        break;
                    }
                }
                if had_error {
                    break;
                }
            }
            WsMessage::Ping(data) => {
                if socket.send(WsMessage::Pong(data)).await.is_err() {
                    break;
                }
            }
            WsMessage::Close(_) => break,
            _ => {}
        }
    }
}

// ============================================================================
// Admin Endpoints — Virtual Models + Publish Control (v31 Phase 6)
// ============================================================================

/// Request body for creating a virtual model.
#[derive(Debug, Deserialize)]
struct CreateVirtualModelRequest {
    name: String,
    description: String,
    base_model: String,
    #[serde(default)]
    base_provider: Option<crate::config::AiProvider>,
    #[serde(default)]
    enrichment: Option<crate::server::EnrichmentConfig>,
    #[serde(default)]
    profile: Option<crate::profiles::ModelProfile>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    published: Option<bool>,
    #[serde(default)]
    tags: Option<Vec<String>>,
}

/// Request body for publishing a physical model.
#[derive(Debug, Deserialize)]
struct PublishModelRequest {
    #[serde(default)]
    provider: Option<crate::config::AiProvider>,
    #[serde(default)]
    display_name: Option<String>,
}

/// POST /admin/virtual-models — Create a virtual model.
async fn admin_create_virtual_model(
    State(state): State<AppState>,
    Json(req): Json<CreateVirtualModelRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let config = state.server_config.read().await;
    let default_enrichment = config.enrichment.clone();
    drop(config);

    let vmodel = crate::virtual_model::VirtualModel {
        name: req.name,
        description: req.description,
        base_model: req.base_model,
        base_provider: req.base_provider,
        enrichment: req.enrichment.unwrap_or(default_enrichment),
        profile: req.profile,
        system_prompt: req.system_prompt,
        published: req.published.unwrap_or(false),
        created_at: created,
        tags: req.tags.unwrap_or_default(),
    };

    let name = vmodel.name.clone();
    state
        .model_registry
        .register_virtual(vmodel)
        .map_err(|e| AppError::BadRequest(e))?;

    Ok(Json(serde_json::json!({"created": name})))
}

/// GET /admin/virtual-models — List all virtual models (including unpublished).
async fn admin_list_virtual_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = state.model_registry.list_virtual();
    Json(serde_json::json!({"virtual_models": models}))
}

/// GET /admin/virtual-models/{name} — Get a specific virtual model.
async fn admin_get_virtual_model(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let model = state
        .model_registry
        .get_virtual(&name)
        .ok_or_else(|| AppError::NotFound(format!("Virtual model '{}' not found", name)))?;
    Ok(Json(serde_json::to_value(&model).unwrap_or_default()))
}

/// PUT /admin/virtual-models/{name} — Update a virtual model.
async fn admin_update_virtual_model(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<CreateVirtualModelRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    // Get the existing model to preserve defaults
    let existing = state
        .model_registry
        .get_virtual(&name)
        .ok_or_else(|| AppError::NotFound(format!("Virtual model '{}' not found", name)))?;

    let updated = crate::virtual_model::VirtualModel {
        name: name.clone(),
        description: req.description,
        base_model: req.base_model,
        base_provider: req.base_provider.or(existing.base_provider),
        enrichment: req.enrichment.unwrap_or(existing.enrichment),
        profile: req.profile.or(existing.profile),
        system_prompt: req.system_prompt.or(existing.system_prompt),
        published: req.published.unwrap_or(existing.published),
        created_at: existing.created_at,
        tags: req.tags.unwrap_or(existing.tags),
    };

    if state.model_registry.update_virtual(updated) {
        Ok(Json(serde_json::json!({"updated": name})))
    } else {
        Err(AppError::NotFound(format!(
            "Virtual model '{}' not found",
            name
        )))
    }
}

/// DELETE /admin/virtual-models/{name} — Delete a virtual model.
async fn admin_delete_virtual_model(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    if state.model_registry.unregister_virtual(&name) {
        Ok(Json(serde_json::json!({"deleted": name})))
    } else {
        Err(AppError::NotFound(format!(
            "Virtual model '{}' not found",
            name
        )))
    }
}

/// GET /admin/models — List all models with their publish status.
async fn admin_list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    let ass = state.assistant.lock().await;
    let physical: Vec<serde_json::Value> = ass
        .available_models
        .iter()
        .map(|m| {
            let published = state.model_registry.is_published(&m.name);
            let info = state.model_registry.get_published(&m.name);
            serde_json::json!({
                "name": m.name,
                "provider": format!("{:?}", m.provider),
                "published": published,
                "display_name": info.and_then(|i| i.display_name),
                "type": "physical",
            })
        })
        .collect();
    drop(ass);

    let virtual_models: Vec<serde_json::Value> = state
        .model_registry
        .list_virtual()
        .iter()
        .map(|v| {
            serde_json::json!({
                "name": v.name,
                "base_model": v.base_model,
                "published": v.published,
                "description": v.description,
                "type": "virtual",
            })
        })
        .collect();

    Json(serde_json::json!({
        "physical": physical,
        "virtual": virtual_models,
    }))
}

/// POST /admin/models/{name}/publish — Publish a physical model.
async fn admin_publish_model(
    State(state): State<AppState>,
    Path(name): Path<String>,
    body: Option<Json<PublishModelRequest>>,
) -> Json<serde_json::Value> {
    let req = body.map(|b| b.0);
    let provider = req
        .as_ref()
        .and_then(|r| r.provider.clone())
        .unwrap_or(crate::config::AiProvider::Ollama);
    let display_name = req.as_ref().and_then(|r| r.display_name.clone());

    state
        .model_registry
        .set_published_with_display_name(&name, provider, true, display_name);

    Json(serde_json::json!({"published": name}))
}

/// POST /admin/models/{name}/unpublish — Unpublish a physical model.
async fn admin_unpublish_model(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Json<serde_json::Value> {
    state
        .model_registry
        .set_published(&name, crate::config::AiProvider::Ollama, false);
    Json(serde_json::json!({"unpublished": name}))
}

/// `POST /a2a`: a JSON-RPC request for the agent. The agent may take as long
/// as it likes to answer, so it does it off the threads of the runtime.
#[cfg(feature = "a2a")]
async fn a2a_handler(
    agent: Arc<crate::a2a_protocol::A2AServer>,
    headers: axum::http::HeaderMap,
    body: String,
) -> Response {
    let headers: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();
    let answer = tokio::task::spawn_blocking(move || {
        agent.handle_request_from(&body, crate::a2a_protocol::agent_token(&headers))
    });
    match answer.await {
        Ok(answer) => ([(header::CONTENT_TYPE, "application/json")], answer).into_response(),
        Err(e) => AppError::Internal(e.to_string()).into_response(),
    }
}

// ============================================================================
// MCP Handler (tools)
// ============================================================================

/// `POST /mcp`: a message of the protocol. A tool may take minutes (a search in
/// five places), so it runs off the threads of the runtime.
#[cfg(feature = "tools")]
async fn mcp_handler(State(state): State<AppState>, body: String) -> Response {
    let Some(server) = state.mcp_server.clone() else {
        return AppError::ServiceUnavailable("MCP server not enabled".into()).into_response();
    };
    let answer = tokio::task::spawn_blocking(move || {
        let server = server.read().unwrap_or_else(|e| e.into_inner());
        server.handle_message(&body)
    });
    match answer.await {
        Ok(answer) => ([(header::CONTENT_TYPE, "application/json")], answer).into_response(),
        Err(e) => AppError::Internal(e.to_string()).into_response(),
    }
}

// ============================================================================
// Distributed Log Handlers (distributed-network)
// ============================================================================

/// Query parameters for GET /v1/logs/traces/{trace_id}.
#[cfg(feature = "distributed-network")]
#[derive(Debug, Deserialize)]
struct TraceQuery {
    /// Export format: "json" (default), "text", "csv".
    #[serde(default = "default_format")]
    format: String,
    /// Minimum log level filter: "trace", "debug", "info", "warn", "error".
    #[serde(default)]
    min_level: Option<String>,
}

#[cfg(feature = "distributed-network")]
fn default_format() -> String {
    "json".to_string()
}

/// The cluster of this server; the routes that ask for it exist only with one.
#[cfg(feature = "server-cluster")]
fn cluster_of(state: &AppState) -> Result<&crate::cluster::ClusterManager, AppError> {
    let none = || AppError::ServiceUnavailable("this server is not in a cluster".into());
    state.cluster.as_deref().ok_or_else(none)
}

/// GET /health/ready — 200 if the node takes requests, and 503 if not, with why.
#[cfg(feature = "server-cluster")]
async fn ready_handler(State(state): State<AppState>) -> Result<Response, AppError> {
    let info = cluster_of(&state)?.health().readiness_info();
    let status = if info.ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    Ok((status, Json(info)).into_response())
}

/// GET /health/live — 200 while the process answers.
#[cfg(feature = "server-cluster")]
async fn live_handler(State(state): State<AppState>) -> Result<Response, AppError> {
    Ok(Json(cluster_of(&state)?.health().liveness_info()).into_response())
}

/// GET /debug/cluster — What this node knows of its cluster.
#[cfg(feature = "server-cluster")]
async fn cluster_handler(State(state): State<AppState>) -> Result<Response, AppError> {
    Ok(Json(cluster_of(&state)?.debug_info().await).into_response())
}

/// GET /v1/logs/traces — The traces this node has now, the most recent first.
#[cfg(feature = "distributed-network")]
async fn list_traces_handler(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let collector = state
        .log_collector
        .as_ref()
        .ok_or_else(|| AppError::ServiceUnavailable("Log collector not enabled".into()))?;

    let guard = collector.lock().await;
    Ok(Json(serde_json::json!({
        "active_traces": guard.active_trace_count(),
        "total_entries": guard.total_entry_count(),
        "traces": guard.summaries(),
    })))
}

/// The whole log of a trace, and how many peers of the cluster did not give their
/// part.
#[cfg(feature = "distributed-network")]
async fn whole_trace(
    state: &AppState,
    collector: &tokio::sync::Mutex<crate::distributed_log::LogCollector>,
    trace_id: &str,
) -> Result<(crate::distributed_log::LogCollector, usize), AppError> {
    let guard = collector.lock().await;
    let node = guard.node_id().to_string();
    let ours: Vec<_> = guard
        .get_trace_logs(trace_id)
        .into_iter()
        .cloned()
        .collect();
    // The peers are asked without holding the lock: two nodes that asked each other
    // at once would wait for each other.
    drop(guard);
    let mut whole = crate::distributed_log::LogCollector::new(&node, Default::default());
    whole.merge_remote_logs(trace_id, ours);
    #[cfg(feature = "server-cluster")]
    if let Some(cluster) = state.cluster.clone() {
        let trace_id = trace_id.to_string();
        return tokio::task::spawn_blocking(move || {
            let silent = whole.ask_peers(cluster.network_node(), &trace_id);
            (whole, silent.len())
        })
        .await
        .map_err(|e| AppError::Internal(e.to_string()));
    }
    #[cfg(not(feature = "server-cluster"))]
    let _ = state;
    Ok((whole, 0))
}

/// GET /v1/logs/traces/{trace_id} — The log of a trace. In a cluster, that of every
/// node; `x-trace-silent-peers` says how many did not give theirs.
#[cfg(feature = "distributed-network")]
async fn get_trace_handler(
    State(state): State<AppState>,
    Path(trace_id): Path<String>,
    Query(params): Query<TraceQuery>,
) -> Result<Response, AppError> {
    let collector = state
        .log_collector
        .as_ref()
        .ok_or_else(|| AppError::ServiceUnavailable("Log collector not enabled".into()))?;

    let format: crate::distributed_log::ExportFormat =
        params.format.parse().map_err(AppError::BadRequest)?;
    let min_level = match params.min_level.as_deref() {
        Some(name) => Some(
            crate::distributed_log::parse_log_level(name).ok_or_else(|| {
                AppError::BadRequest(format!(
                    "unknown level '{name}': trace, debug, info, warn or error"
                ))
            })?,
        ),
        None => None,
    };

    let (whole, silent) = whole_trace(&state, collector, &trace_id).await?;
    if whole.total_entry_count() == 0 && silent == 0 {
        return Err(AppError::NotFound(format!("no trace '{trace_id}'")));
    }
    let body = whole.export_trace_filtered(&trace_id, format, min_level);

    let content_type = match format {
        crate::distributed_log::ExportFormat::Json => "application/json",
        crate::distributed_log::ExportFormat::Text => "text/plain",
        crate::distributed_log::ExportFormat::Csv => "text/csv",
    };

    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header("x-trace-silent-peers", silent)
        .body(body.into())
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()))
}

// ============================================================================
// Verification & Research Endpoints (V88)
// ============================================================================

/// POST /api/v1/verify/quality-check — Run quality gates on text.
#[cfg(feature = "eval")]
async fn quality_check_handler(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let text = body
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    let assistant = state.assistant.lock().await;
    let of_the_server = state.quality_gate_runner.as_deref();
    if let Some(runner) = of_the_server.or(assistant.quality_gate_runner.as_ref()) {
        let scores = crate::quality_gates::QualityScores {
            faithfulness: body.get("faithfulness").and_then(|v| v.as_f64()),
            confidence: body.get("confidence").and_then(|v| v.as_f64()),
            grounding_ratio: body.get("grounding_ratio").and_then(|v| v.as_f64()),
            consistency_score: body.get("consistency_score").and_then(|v| v.as_f64()),
            citation_coverage: body.get("citation_coverage").and_then(|v| v.as_f64()),
        };
        let result = runner.run(&scores);
        Ok(Json(serde_json::json!({
            "passed": result.passed,
            "summary": result.summary(),
            "failing_gates": result.failing_gates.len(),
            "warnings": result.warnings.len(),
            "text_length": text.len(),
        })))
    } else {
        Err(AppError::ServiceUnavailable(
            "Quality gates not configured".into(),
        ))
    }
}

/// GET /api/v1/verify/config — Get current verification config.
#[cfg(feature = "eval")]
async fn verify_config_handler(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, AppError> {
    let assistant = state.assistant.lock().await;
    // These two flags do NOT mean the same kind of thing, and the names suggest
    // they do. `quality_gates_enabled` is backed by a path that runs: the
    // handler above calls `runner.run(&scores)`. `anti_hallucination_enabled`
    // only means a config object is stored on the facade — nothing reads it, so
    // nothing post-processes any output because of it. Keeping the key names
    // (they are published API) and saying so here; see the field's own rustdoc
    // in `assistant/mod.rs` for the measurement and for whose decision the fix
    // is.
    let has_ah = assistant.anti_hallucination_config.is_some();
    let has_qg = state.quality_gate_runner.is_some() || assistant.quality_gate_runner.is_some();
    Ok(Json(serde_json::json!({
        "anti_hallucination_enabled": has_ah,
        "quality_gates_enabled": has_qg,
    })))
}

/// POST /api/v1/verify/faithfulness — Evaluate faithfulness of text.
#[cfg(feature = "eval")]
async fn faithfulness_handler(Json(body): Json<serde_json::Value>) -> Json<serde_json::Value> {
    let text = body
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let context = body
        .get("context")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    // Word-overlap based faithfulness scoring
    let text_words: std::collections::HashSet<&str> = text.split_whitespace().collect();
    let ctx_words: std::collections::HashSet<&str> = context.split_whitespace().collect();
    let overlap = text_words.intersection(&ctx_words).count();
    let score = if text_words.is_empty() {
        1.0
    } else {
        overlap as f64 / text_words.len() as f64
    };

    Json(serde_json::json!({
        "faithfulness_score": score,
        "text_words": text_words.len(),
        "context_words": ctx_words.len(),
        "overlap_words": overlap,
    }))
}

/// POST /api/v1/research/search — Search academic papers. It takes what the
/// `search_papers` tool takes, and answers what it answers.
#[cfg(feature = "research")]
async fn research_search_handler(
    Json(body): Json<std::collections::HashMap<String, serde_json::Value>>,
) -> Result<Json<serde_json::Value>, AppError> {
    let search = move || crate::mcp_research_tools::dispatch_tool("search_papers", &body);
    tokio::task::spawn_blocking(search)
        .await
        .map_err(|e| AppError::Internal(e.to_string()))?
        .map(Json)
        .map_err(AppError::UnprocessableEntity)
}

/// POST /api/v1/research/bibtex/import — Import BibTeX file.
#[cfg(feature = "research")]
async fn bibtex_import_handler(
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let bibtex = body
        .get("bibtex")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    match crate::bibtex::BibParser::parse(bibtex) {
        Ok(entries) => Ok(Json(serde_json::json!({
            "status": "ok",
            "entries_parsed": entries.len(),
        }))),
        Err(e) => Err(AppError::UnprocessableEntity(e.to_string())),
    }
}

/// POST /api/v1/research/bibtex/export — Export citations as BibTeX.
#[cfg(feature = "research")]
async fn bibtex_export_handler(
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, AppError> {
    let entries: Option<Vec<crate::bibtex::BibEntry>> = body
        .get("entries")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    let entry_type = crate::bibtex::BibEntryType::from_str_loose(
                        v.get("entry_type")
                            .and_then(|s| s.as_str())
                            .unwrap_or("misc"),
                    );
                    let cite_key = v.get("cite_key").and_then(|s| s.as_str())?;
                    let mut entry = crate::bibtex::BibEntry::new(entry_type, cite_key);
                    if let Some(fields) = v.get("fields").and_then(|f| f.as_object()) {
                        for (k, val) in fields {
                            if let Some(s) = val.as_str() {
                                entry.set_field(k, s);
                            }
                        }
                    }
                    Some(entry)
                })
                .collect()
        })
        .unwrap_or_default();
    let entries = entries.ok_or_else(|| {
        AppError::UnprocessableEntity("each of the 'entries' needs a 'cite_key'".into())
    })?;

    let output = crate::bibtex::BibGenerator::generate(&entries);
    Ok(Json(serde_json::json!({
        "bibtex": output,
        "entries_count": entries.len(),
    })))
}

// ============================================================================
// AxumServer — Entrypoint + Graceful Shutdown (Phase 5)
// ============================================================================

/// Production-ready axum HTTP server.
///
/// Wraps `AppState` and manages the server lifecycle including
/// TLS, graceful shutdown, and background tasks.
pub struct AxumServer {
    config: ServerConfig,
    state: AppState,
}

impl AxumServer {
    /// Create a new AxumServer with default AiAssistant.
    pub fn new(config: ServerConfig) -> Self {
        Self::with_assistant(config, AiAssistant::new())
    }

    /// Create a new AxumServer with a pre-configured AiAssistant.
    pub fn with_assistant(config: ServerConfig, assistant: AiAssistant) -> Self {
        let config = init_enrichment(config);
        let assistant = crate::server::with_the_budget(&config, assistant);
        let assistant = crate::server::with_the_engines(&config, assistant);
        let state = build_app_state(config.clone(), assistant);
        Self { config, state }
    }

    /// Serve as a node of a cluster: the log of a request is asked to the peers
    /// too, and this node gives them its part.
    #[cfg(feature = "server-cluster")]
    pub fn with_cluster(mut self, cluster: Arc<crate::cluster::ClusterManager>) -> Self {
        let collector = Arc::new(tokio::sync::Mutex::new(
            crate::distributed_log::LogCollector::new(cluster.node_id(), Default::default()),
        ));
        // It is called in a thread where waiting is allowed. Weak, because the
        // cluster would otherwise keep the server's log alive after it.
        let ours = Arc::downgrade(&collector);
        cluster
            .network_node()
            .set_answers(move |_, question| ours.upgrade()?.blocking_lock().answer(question));
        self.state.log_collector = Some(collector);
        self.state.cluster = Some(cluster);
        self
    }

    /// Get a reference to the server configuration.
    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    /// Get a clone of the AppState (for testing or external use).
    pub fn state(&self) -> AppState {
        self.state.clone()
    }

    /// Run the server, binding to the configured address.
    ///
    /// This method blocks until a shutdown signal (SIGINT/SIGTERM or Ctrl+C) is received.
    /// On Windows, only Ctrl+C is supported.
    ///
    /// With [`ServerConfig::tls`] set it serves HTTPS, and without the
    /// `server-axum-tls` feature that is an error. Until V578 the setting was
    /// ignored and the server spoke plain HTTP.
    pub async fn run(self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Some(why) = crate::server::rag_unavailable(&self.config) {
            return Err(why.into());
        }
        let base = self.state.assistant.lock().await.config.clone();
        if let Some(why) = crate::server::engines_unusable(&self.config, &base) {
            return Err(why.into());
        }
        if let Some(tls) = self.config.tls.clone() {
            #[cfg(feature = "server-axum-tls")]
            return self.run_tls(&tls.cert_path, &tls.key_path).await;
            #[cfg(not(feature = "server-axum-tls"))]
            return Err(format!(
                "`ServerConfig::tls` is set ('{}') and this build has no TLS: compile with the \
                 `server-axum-tls` feature, or remove `tls` to serve plain HTTP on purpose",
                tls.cert_path
            )
            .into());
        }
        let addr = self.config.bind_address();
        let app = build_router(self.state.clone(), &self.config);

        // Spawn background rate limiter cleanup task
        if let Some(ref limiter) = self.state.rate_limiter {
            let limiter = limiter.clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(60));
                loop {
                    interval.tick().await;
                    limiter.cleanup();
                }
            });
        }

        log::info!("AI Assistant axum server listening on http://{}", addr);

        let listener = tokio::net::TcpListener::bind(&addr).await?;
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown_signal())
        .await?;

        log::info!("Server shut down gracefully");
        Ok(())
    }

    /// Run the server with TLS (requires `server-axum-tls` feature).
    #[cfg(feature = "server-axum-tls")]
    pub async fn run_tls(
        self,
        cert_path: &str,
        key_path: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if let Some(why) = crate::server::rag_unavailable(&self.config) {
            return Err(why.into());
        }
        let base = self.state.assistant.lock().await.config.clone();
        if let Some(why) = crate::server::engines_unusable(&self.config, &base) {
            return Err(why.into());
        }
        let addr = self.config.bind_address();
        let app = build_router(self.state.clone(), &self.config);

        // Spawn background rate limiter cleanup task
        if let Some(ref limiter) = self.state.rate_limiter {
            let limiter = limiter.clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(60));
                loop {
                    interval.tick().await;
                    limiter.cleanup();
                }
            });
        }

        let files = crate::server::TlsConfig::new(cert_path, key_path);
        let mut tls_config = Arc::unwrap_or_clone(crate::server::load_tls_config(&files)?);
        tls_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let tls_config = axum_server::tls_rustls::RustlsConfig::from_config(Arc::new(tls_config));

        // As without TLS, `localhost` is a host too.
        let listener = std::net::TcpListener::bind(&addr)?;
        listener.set_nonblocking(true)?;
        log::info!("AI Assistant axum server listening on https://{}", addr);

        axum_server::from_tcp_rustls(listener, tls_config)?
            .serve(app.into_make_service_with_connect_info::<std::net::SocketAddr>())
            .await?;

        Ok(())
    }
}

/// Build AppState from config and assistant.
fn build_app_state(config: ServerConfig, assistant: AiAssistant) -> AppState {
    let rate_limiter = config
        .rate_limiter
        .as_ref()
        .map(|rl| Arc::new(AxumRateLimiter::new(rl.requests_per_minute, 60)));

    #[cfg(feature = "tools")]
    let tools_config = Arc::new(Mutex::new(assistant.config.clone()));

    #[cfg(feature = "eval")]
    let quality_gate_runner = Some(config.enrichment.quality_gates.clone())
        .filter(|gates| !gates.is_empty())
        .map(|gates| Arc::new(crate::quality_gates::QualityGateRunner::new(gates)));

    AppState {
        assistant: Arc::new(tokio::sync::Mutex::new(assistant)),
        guardrail_pipeline: config.guardrail_pipeline.clone(),
        budget_manager: config.budget_manager.clone(),
        server_config: Arc::new(tokio::sync::RwLock::new(config)),
        sessions: Arc::new(DashMap::new()),
        metrics: Arc::new(AxumServerMetrics::new()),
        rate_limiter,
        model_registry: Arc::new(crate::virtual_model::ModelRegistry::new()),
        #[cfg(feature = "server-cluster")]
        cluster: None,
        #[cfg(feature = "tools")]
        mcp_server: Some(build_unified_mcp_server(
            tools_config.clone(),
            #[cfg(feature = "eval")]
            quality_gate_runner.clone(),
        )),
        #[cfg(feature = "tools")]
        tools_config,
        #[cfg(feature = "distributed-network")]
        log_collector: Some(Arc::new(tokio::sync::Mutex::new(
            crate::distributed_log::LogCollector::new(mesh_node_id(), Default::default()),
        ))),
        #[cfg(feature = "eval")]
        quality_gate_runner,
    }
}

/// Build a unified MCP server with ALL available tool categories.
///
/// Registers tools based on compiled feature flags:
/// - Docker/container tools (feature: containers)
/// - Voice/speaker tools (feature: audio)
/// - Agent management tools (feature: multi-agent)
/// - Task management tools (feature: tools)
/// - Event subscription tools (feature: tools)
/// - Routing configuration tools (feature: tools)
/// - Configuration file tools (feature: tools)
/// - Eval suite tools (feature: eval-suite)
#[cfg(feature = "tools")]
fn build_unified_mcp_server(
    config: Arc<Mutex<crate::AiConfig>>,
    #[cfg(feature = "eval")] gates: Option<Arc<crate::quality_gates::QualityGateRunner>>,
) -> Arc<std::sync::RwLock<crate::mcp_protocol::McpServer>> {
    let mut mcp = crate::mcp_protocol::McpServer::new("ai_assistant", env!("CARGO_PKG_VERSION"));

    // ── Docker/Container tools ──────────────────────────────────────
    #[cfg(all(feature = "containers", feature = "tools"))]
    {
        use crate::container_executor::{ContainerConfig, ContainerExecutor};
        if ContainerExecutor::is_docker_available() {
            if let Ok(executor) = ContainerExecutor::new(ContainerConfig::default()) {
                let exec_arc = std::sync::Arc::new(std::sync::RwLock::new(executor));
                crate::mcp_docker_tools::register_mcp_docker_tools(&mut mcp, exec_arc);
                log::info!("MCP: Docker tools");
            }
        }
    }

    // ── Voice/Speaker tools ─────────────────────────────────────────
    #[cfg(feature = "audio")]
    {
        use crate::audio_filter::{MfccSpeakerVerifier, SpeakerGate};
        let verifier = Box::new(MfccSpeakerVerifier::new());
        let gate = std::sync::Arc::new(std::sync::Mutex::new(SpeakerGate::new(verifier, 0.65)));
        crate::mcp_voice_tools::register_voice_tools(&mut mcp, gate);
        log::info!("MCP: Voice speaker tools");

        // Voice cloning tools (ElevenLabs/XTTS)
        if let Ok(provider) = crate::speech::ElevenLabsCloneProvider::from_env() {
            let clone_arc: std::sync::Arc<std::sync::Mutex<dyn crate::speech::VoiceCloneProvider>> =
                std::sync::Arc::new(std::sync::Mutex::new(provider));
            crate::mcp_voice_tools::register_voice_clone_tools(&mut mcp, clone_arc);
            log::info!("MCP: Voice cloning tools (ElevenLabs)");
        }
    }

    // ── Home automation tools ────────────────────────────────────────
    #[cfg(all(feature = "tools", feature = "home-automation"))]
    {
        // Only with a house to talk to: see HomeConfig::from_env
        match crate::home_automation::HomeConfig::from_env().map(|config| config.open()) {
            Some(Ok(backend)) => {
                crate::mcp_home_tools::register_home_tools(&mut mcp, backend.into());
                log::info!("MCP: Home automation tools");
            }
            Some(Err(e)) => log::warn!("MCP: no home automation tools: {e}"),
            None => log::info!("MCP: no home automation tools: AI_HOME_URL is not set"),
        }
    }

    // Note: Agent management tools (mcp_agent_tools) require an AgentPool
    // which needs an AiAssistant + ToolRegistry to construct. These are
    // registered when an AiAssistant is available (e.g., in the standalone binary).

    // ── Task management tools ───────────────────────────────────────
    // NOTE: `audio_model_registry::model_directory()` is only compiled
    // behind the `audio` feature, so this block also requires `audio`.
    // Pre-existing V67 bug surfaced by V78 feature-gate validation.
    #[cfg(all(feature = "rag", feature = "audio"))]
    {
        let db_path = crate::audio_model_registry::model_directory();
        let task_db = std::path::Path::new(&db_path).join("tasks.db");
        if let Ok(store) = crate::mcp_task_tools::UserTaskStore::open(&task_db) {
            let store_arc = std::sync::Arc::new(std::sync::Mutex::new(store));
            crate::mcp_task_tools::register_task_tools(&mut mcp, store_arc);
            log::info!("MCP: Task management tools");
        }
    }

    // ── Event subscription tools ────────────────────────────────────
    {
        let manager = std::sync::Arc::new(std::sync::Mutex::new(
            crate::event_source::EventSourceManager::new(),
        ));
        crate::mcp_event_tools::register_event_tools(&mut mcp, manager);
        log::info!("MCP: Event subscription tools");
    }

    // ── Routing configuration tools ─────────────────────────────────
    {
        let bandit_config = crate::advanced_routing::BanditConfig::default();
        let pipeline_config = crate::advanced_routing::PipelineConfig::default();
        let pipeline = std::sync::Arc::new(std::sync::Mutex::new(
            crate::advanced_routing::RoutingPipeline::new(bandit_config, pipeline_config),
        ));
        crate::advanced_routing::register_routing_tools(&mut mcp, pipeline);
        log::info!("MCP: Routing configuration tools");
    }

    // ── Configuration tools ─────────────────────────────────────────
    {
        // To read: what changes the configuration of a server is `POST /config`
        crate::config_file::register_config_tools(&mut mcp, config.clone(), false);
        log::info!("MCP: Configuration tools");
    }

    // ── Eval suite tools ────────────────────────────────────────────
    #[cfg(feature = "eval-suite")]
    {
        // `register_eval_tools` takes a generator closure `Fn(&str) ->
        // Result<String, String>` that produces a model response for an
        // eval prompt: here, the model of the server.
        let generator: std::sync::Arc<dyn Fn(&str) -> Result<String, String> + Send + Sync> =
            std::sync::Arc::new(move |prompt: &str| {
                let config = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let messages = [crate::ChatMessage::user(prompt)];
                crate::providers::generate_response(&config, &messages, "")
                    .map_err(|e| e.to_string())
            });
        crate::eval_suite::register_eval_tools(&mut mcp, generator);
        log::info!("MCP: Eval suite tools");
    }

    // ── Research tools ──────────────────────────────────────────────
    #[cfg(feature = "research")]
    {
        crate::mcp_protocol::research_tools::register_research_tools(&mut mcp);
        log::info!("MCP: Research tools");
    }

    // ── Verification tools ─────────────────────────────────────────
    #[cfg(feature = "eval")]
    {
        use crate::mcp_protocol::McpTool;

        mcp.register_tool(
            McpTool {
                name: "check_faithfulness".into(),
                description: "Evaluate faithfulness of a response against context".into(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Response text to evaluate"},
                        "context": {"type": "string", "description": "Context to check against"}
                    },
                    "required": ["text", "context"]
                }),
                annotations: None,
            },
            |args| {
                let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let ctx = args.get("context").and_then(|v| v.as_str()).unwrap_or("");
                let t_words: std::collections::HashSet<&str> = text.split_whitespace().collect();
                let c_words: std::collections::HashSet<&str> = ctx.split_whitespace().collect();
                let overlap = t_words.intersection(&c_words).count();
                let score = if t_words.is_empty() {
                    1.0
                } else {
                    overlap as f64 / t_words.len() as f64
                };
                Ok(serde_json::json!({"faithfulness_score": score, "overlap": overlap}))
            },
        );

        mcp.register_tool(
            McpTool {
                name: "verify_claims".into(),
                description: "Compare each claim of a text with the reference texts you give, \
                              word by word: which are supported, contradicted or not found. \
                              No model takes part"
                    .into(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text containing claims to verify"},
                        "context": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Reference texts to check them against"
                        }
                    },
                    "required": ["text", "context"]
                }),
                annotations: None,
            },
            |args| {
                let text = args.get("text").and_then(|v| v.as_str());
                let context: Option<Vec<&str>> = args
                    .get("context")
                    .and_then(|v| v.as_array())
                    .and_then(|list| list.iter().map(|v| v.as_str()).collect());
                match (text, context) {
                    (Some(text), Some(context)) if !context.is_empty() => {
                        verify_claims(text, &context)
                    }
                    _ => Err("verify_claims needs 'text' and a list of texts in 'context'".into()),
                }
            },
        );

        mcp.register_tool(
            McpTool {
                name: "run_quality_gates".into(),
                description: "Run quality gates on text with provided scores".into(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "faithfulness": {"type": "number"},
                        "confidence": {"type": "number"},
                        "grounding_ratio": {"type": "number"},
                        "consistency_score": {"type": "number"},
                        "citation_coverage": {"type": "number"}
                    }
                }),
                annotations: None,
            },
            move |args| {
                let usual = crate::quality_gates::QualityGateRunner::production_defaults;
                let usual = gates.is_none().then(usual);
                let Some(runner) = gates.as_deref().or(usual.as_ref()) else {
                    return Err("there are no quality gates".into());
                };
                let scores = crate::quality_gates::QualityScores {
                    faithfulness: args.get("faithfulness").and_then(|v| v.as_f64()),
                    confidence: args.get("confidence").and_then(|v| v.as_f64()),
                    grounding_ratio: args.get("grounding_ratio").and_then(|v| v.as_f64()),
                    consistency_score: args.get("consistency_score").and_then(|v| v.as_f64()),
                    citation_coverage: args.get("citation_coverage").and_then(|v| v.as_f64()),
                };
                let result = runner.run(&scores);
                Ok(serde_json::json!({
                    "passed": result.passed,
                    "summary": result.summary(),
                }))
            },
        );

        log::info!("MCP: Verification tools");
    }

    log::info!("MCP unified server: {} tools", mcp.tool_count());
    Arc::new(std::sync::RwLock::new(mcp))
}

/// The `verify_claims` tool: every claim, compared with every text.
#[cfg(all(feature = "tools", feature = "eval"))]
fn verify_claims(text: &str, context: &[&str]) -> Result<serde_json::Value, String> {
    use crate::chain_of_verification::{
        ChainOfVerification, ClaimVerificationStatus as Status, CoVeConfig, VerificationContext,
        VerificationSource,
    };
    let config = CoVeConfig::default()
        .with_verification_source(VerificationSource::Both)
        .with_max_claims_to_verify(usize::MAX);
    let context: Vec<VerificationContext> = context
        .iter()
        .enumerate()
        .map(|(n, content)| VerificationContext {
            source_id: n.to_string(),
            source_type: "context".to_string(),
            content: content.to_string(),
            reliability: 1.0,
        })
        .collect();
    let checked = ChainOfVerification::new(config).verify(text, &context);
    if checked.verified_claims.is_empty() {
        return Err("no claim to check in the text (it only knows them in English)".into());
    }
    let claims: Vec<serde_json::Value> = checked
        .verified_claims
        .iter()
        .map(|claim| {
            let status = match claim.status {
                Status::Supported => "supported",
                Status::Contradicted => "contradicted",
                Status::PartiallySupported => "partially_supported",
                _ => "not_found",
            };
            serde_json::json!({ "claim": claim.claim, "status": status })
        })
        .collect();
    Ok(serde_json::json!({ "method": "words", "claims": claims }))
}

/// Initialize enrichment subsystems (guardrails, budget manager).
fn init_enrichment(config: ServerConfig) -> ServerConfig {
    let config = init_guardrail_pipeline(config.with_its_limiter());
    init_budget_manager(config)
}

/// Build a `GuardrailPipeline` if enrichment.enable_guardrails is set.
fn init_guardrail_pipeline(mut config: ServerConfig) -> ServerConfig {
    if config.enrichment.enable_guardrails && config.guardrail_pipeline.is_none() {
        use crate::guardrail_pipeline::{
            AttackGuard, ContentLengthGuard, GuardrailPipeline, OutputPiiConfig, OutputPiiGuard,
            OutputToxicityConfig, OutputToxicityGuard, PatternGuard, PiiAction, PiiGuard,
            RateLimitGuard, ToxicityGuard,
        };

        let gconf = &config.enrichment.guardrails;
        let mut pipeline =
            GuardrailPipeline::new().with_threshold(config.enrichment.guardrail_threshold as f64);

        if gconf.attack_guard {
            pipeline.add_guard(Box::new(AttackGuard::new()));
        }
        if gconf.pii_guard {
            pipeline.add_guard(Box::new(PiiGuard::new()));
        }
        if gconf.toxicity_guard {
            pipeline.add_guard(Box::new(ToxicityGuard::new()));
        }
        if gconf.content_length_guard {
            pipeline.add_guard(Box::new(ContentLengthGuard::new(config.max_message_length)));
        }
        if gconf.rate_limit_guard {
            pipeline.add_guard(Box::new(RateLimitGuard::new(
                gconf.rate_limit_max_requests,
                gconf.rate_limit_window_secs,
            )));
        }
        if !gconf.blocked_patterns.is_empty() {
            pipeline.add_guard(Box::new(PatternGuard::new(gconf.blocked_patterns.clone())));
        }
        if gconf.output_pii_guard {
            let action = if gconf.output_pii_action == "block" {
                PiiAction::Block
            } else {
                PiiAction::Redact(gconf.output_pii_redact_char)
            };
            pipeline.add_guard(Box::new(OutputPiiGuard::new(OutputPiiConfig {
                action,
                check_emails: gconf.output_pii_check_emails,
                check_phones: gconf.output_pii_check_phones,
                check_ssns: gconf.output_pii_check_ssns,
                check_credit_cards: gconf.output_pii_check_credit_cards,
                check_ip_addresses: gconf.output_pii_check_ip_addresses,
            })));
        }
        if gconf.output_toxicity_guard {
            pipeline.add_guard(Box::new(OutputToxicityGuard::new(OutputToxicityConfig {
                severity_threshold: gconf.output_toxicity_threshold,
            })));
        }

        config.guardrail_pipeline = Some(Arc::new(Mutex::new(pipeline)));
    }
    config
}

/// Build a `BudgetManager` if enrichment.cost.enabled is set.
fn init_budget_manager(mut config: ServerConfig) -> ServerConfig {
    if config.enrichment.cost.enabled && config.budget_manager.is_none() {
        let mut bm = crate::cost::BudgetManager::new();
        if let Some(dl) = config.enrichment.cost.daily_limit {
            bm = bm.with_daily_limit(dl);
        }
        if let Some(ml) = config.enrichment.cost.monthly_limit {
            bm = bm.with_monthly_limit(ml);
        }
        if let Some(rl) = config.enrichment.cost.per_request_limit {
            bm = bm.with_request_limit(rl);
        }
        config.budget_manager = Some(Arc::new(Mutex::new(bm)));
    }
    config
}

/// Shutdown signal handler (Ctrl+C / SIGTERM).
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("Failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => log::info!("Received Ctrl+C, shutting down..."),
        _ = terminate => log::info!("Received SIGTERM, shutting down..."),
    }
}

// ============================================================================
// Tests (Phases 2-6)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::EnrichmentConfig;

    // ── Phase 2: AppState Tests ──────────────────────────────────────────

    #[test]
    fn test_app_state_construction() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        assert_eq!(state.metrics.requests_total.load(Ordering::Relaxed), 0);
        assert!(state.sessions.is_empty());
        assert!(state.rate_limiter.is_none());
    }

    #[tokio::test]
    async fn chat_goes_through_the_guards_and_the_budget() {
        let ask = |config: ServerConfig, answer: &str, message: &str, times: usize| {
            let mut ai = AiAssistant::new();
            ai.config.provider = crate::AiProvider::OpenAI;
            ai.config.selected_model = "gpt-4".to_string();
            ai.set_llm_provider(Arc::new(crate::MockLlmProvider::new(answer)));
            let state = AxumServer::with_assistant(config, ai).state();
            let body = serde_json::json!({ "message": message });
            async move {
                let mut last = None;
                for _ in 0..times {
                    let request = serde_json::from_value(body.clone()).unwrap();
                    last = Some(chat_handler(State(state.clone()), Json(request)).await);
                }
                last.unwrap().map(|Json(answer)| answer.content)
            }
        };
        let mut guarded = ServerConfig::default();
        guarded.enrichment.enable_guardrails = true;
        guarded.enrichment.guardrails.blocked_patterns = vec!["hunter2".to_string()];
        let refused = ask(guarded.clone(), "fine", "say hunter2", 1).await;
        assert!(matches!(refused, Err(AppError::BadRequest(_))));
        let state = AxumServer::with_assistant(guarded.clone(), AiAssistant::new()).state();
        let body = serde_json::json!({ "message": "say hunter2" });
        let request = Json(serde_json::from_value(body).unwrap());
        let refused = chat_stream_handler(State(state), request).await;
        assert!(matches!(refused, Err(AppError::BadRequest(_))));
        let withheld = ask(guarded.clone(), "it is hunter2", "say it", 1).await;
        assert!(!withheld.ok().unwrap().contains("hunter2"));
        assert_eq!(
            ask(guarded, "fine", "say it", 1).await.ok().unwrap(),
            "fine"
        );

        let mut limited = ServerConfig::default();
        limited.enrichment.cost.enabled = true;
        limited.enrichment.cost.daily_limit = Some(0.05);
        let long = "word ".repeat(2000);
        assert!(ask(limited.clone(), &long, "x", 1).await.is_ok());
        let second = ask(limited, &long, "x", 2).await;
        assert!(matches!(second, Err(AppError::TooManyRequests { .. })));
    }

    #[test]
    fn a_request_leaves_the_assistant_as_it_was() {
        let mut ai = AiAssistant::new();
        ai.conversation.push(crate::ChatMessage::user("mine"));
        ai.config.selected_model = "house".to_string();
        ai.config.top_p = Some(0.3);
        let terms = Terms {
            model: Some("asked".to_string()),
            provider: Some(crate::AiProvider::LMStudio),
            temperature: Some(1.5),
            max_tokens: Some(7),
            sampling: serde_json::from_str(r#"{"top_k": 5, "stop": ["END"]}"#).unwrap(),
            ..Terms::default()
        };
        let theirs = vec![crate::ChatMessage::user("theirs")];
        let shared = std::sync::Mutex::new(ai);
        let (said, config) = Exchange::apart(&shared, theirs).with(|ass| {
            terms.put(ass);
            ass.adaptive_thinking.enabled = true;
            (ass.conversation[0].content.clone(), ass.config.clone())
        });
        assert_eq!(said, "theirs");
        assert_eq!(config.selected_model, "asked");
        assert_eq!(config.provider, crate::AiProvider::LMStudio);
        assert_eq!(
            (config.temperature, config.max_reply_tokens),
            (1.5, Some(7))
        );
        // What the request does not say is what the server has.
        assert_eq!(config.top_p, Some(0.3));
        assert_eq!(
            (config.top_k, config.stop_sequences),
            (Some(5), vec!["END".to_string()])
        );
        let ai = shared.into_inner().unwrap();
        assert_eq!(ai.conversation[0].content, "mine");
        assert_eq!(ai.config.selected_model, "house");
        assert!(!ai.adaptive_thinking.enabled);
    }

    /// Says what it was asked a second and a half later.
    struct Late;

    impl crate::llm_provider::LlmProvider for Late {
        fn generate(&self, asked: &[crate::ChatMessage], _: &str) -> anyhow::Result<String> {
            std::thread::sleep(Duration::from_millis(1500));
            Ok(asked.iter().map(|m| m.content.as_str()).collect())
        }

        fn generate_streaming(
            &self,
            asked: &[crate::ChatMessage],
            system: &str,
            tx: &std::sync::mpsc::Sender<crate::messages::AiResponse>,
        ) -> anyhow::Result<()> {
            let text = self.generate(asked, system)?;
            Ok(tx.send(crate::messages::AiResponse::Complete(text))?)
        }

        fn generate_streaming_cancellable(
            &self,
            asked: &[crate::ChatMessage],
            system: &str,
            tx: &std::sync::mpsc::Sender<crate::messages::AiResponse>,
            _: &crate::conversation_control::CancellationToken,
        ) -> anyhow::Result<()> {
            self.generate_streaming(asked, system, tx)
        }
    }

    #[tokio::test]
    async fn the_time_to_read_is_for_the_request_and_not_for_the_answer() {
        use tower::ServiceExt;
        let config = ServerConfig::default()
            .with_read_timeout_secs(1)
            .with_engines(vec![
                crate::EngineConfig::new("one").with_max_at_once(Some(2))
            ]);
        let mut ai = AiAssistant::new();
        ai.set_llm_provider(Arc::new(Late));
        let server = AxumServer::with_assistant(config, ai);
        let app = build_router(server.state(), server.config());
        let ask = |body: Body| {
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(body);
            app.clone().oneshot(request.unwrap())
        };
        let said = |words: &str| {
            let body = serde_json::json!({"messages": [{"role": "user", "content": words}]});
            ask(Body::from(body.to_string()))
        };
        let since = std::time::Instant::now();
        let never = ask(Body::from_stream(futures::stream::pending::<
            Result<Vec<u8>, std::io::Error>,
        >()));
        let (one, two, never) = tokio::join!(said("first"), said("second"), never);
        assert!(since.elapsed() < Duration::from_millis(2900), "not at once");
        assert_eq!(never.unwrap().status(), StatusCode::REQUEST_TIMEOUT);
        for (answer, words) in [(one, "first"), (two, "second")] {
            let answer = answer.unwrap();
            assert_eq!(answer.status(), StatusCode::OK);
            let body = axum::body::to_bytes(answer.into_body(), 1 << 20).await;
            let body: serde_json::Value = serde_json::from_slice(&body.unwrap()).unwrap();
            assert_eq!(body["choices"][0]["message"]["content"], words);
        }
    }

    #[cfg(feature = "server-cluster")]
    #[test]
    fn a_node_of_a_cluster_says_if_it_is_ready() {
        use tower::ServiceExt;
        let dir = tempfile::tempdir().unwrap();
        let identity = dir.path().join("identity");
        crate::CertificateManager::load_or_create_with_ca(&identity, &identity).unwrap();
        let cluster = crate::cluster::ClusterManager::new(crate::cluster::ClusterConfig {
            node_id: "one".to_string(),
            quic_addr: "127.0.0.1:0".parse().unwrap(),
            data_dir: dir.path().to_path_buf(),
            ..Default::default()
        });
        let cluster = Arc::new(cluster.unwrap());
        let server = AxumServer::new(ServerConfig::default()).with_cluster(cluster.clone());
        let app = build_router(server.state(), server.config());
        let alone = AxumServer::new(ServerConfig::default());
        let alone = build_router(alone.state(), alone.config());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let ask = |app: &Router, path: &str| {
            let request = axum::http::Request::get(path).body(Body::empty());
            let answer = rt.block_on(app.clone().oneshot(request.unwrap())).unwrap();
            let status = answer.status().as_u16();
            let body = rt.block_on(axum::body::to_bytes(answer.into_body(), 1 << 20));
            let body = serde_json::from_slice(&body.unwrap()).unwrap_or(serde_json::Value::Null);
            (status, body)
        };

        assert_eq!(ask(&app, "/health/live").0, 200);
        assert_eq!(ask(&app, "/debug/cluster").1["node_id"], "one");
        cluster.health().start_drain();
        let (status, info) = ask(&app, "/health/ready");
        assert_eq!((status, info["draining"].as_bool()), (503, Some(true)));
        // A server that is not in a cluster does not have them.
        assert_eq!(ask(&alone, "/health/ready").0, 404);
    }

    #[cfg(feature = "distributed-network")]
    #[tokio::test]
    async fn a_request_leaves_its_trace_and_no_path_of_a_client_is_a_counter() {
        use tower::ServiceExt;
        let config = ServerConfig::default();
        let state = build_app_state(config.clone(), AiAssistant::new());
        let app = build_router(state.clone(), &config);
        let ask = |path: &str, trace: &str| {
            let request = axum::http::Request::get(path).header("x-trace-id", trace);
            app.clone().oneshot(request.body(Body::empty()).unwrap())
        };
        let id = |answer: &Response| {
            let id = answer.headers().get("x-trace-id").unwrap();
            id.to_str().unwrap().to_string()
        };

        assert_eq!(id(&ask("/health", "mine-1").await.unwrap()), "mine-1");
        assert_eq!(id(&ask("/nowhere/7", "mine-1").await.unwrap()), "mine-1");
        // What is not an identifier is not repeated.
        assert_ne!(id(&ask("/health", "a b").await.unwrap()), "a b");
        assert!(state.metrics.endpoint_counts.contains_key("GET (no route)"));
        assert!(!state
            .metrics
            .endpoint_counts
            .iter()
            .any(|c| c.key().contains("nowhere")));

        let answer = ask("/v1/logs/traces/mine-1", "other").await.unwrap();
        assert_eq!(answer.status(), 200);
        let body = axum::body::to_bytes(answer.into_body(), 1 << 20)
            .await
            .unwrap();
        let entries: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(entries.as_array().unwrap().len(), 2);
        assert_eq!(entries[0]["message"], "GET /health: 200");
        let none = ask("/v1/logs/traces/nobody", "other").await.unwrap();
        assert_eq!(none.status(), 404);
        let wrong = ask("/v1/logs/traces/mine-1?format=xml", "other")
            .await
            .unwrap();
        assert_eq!(wrong.status(), 400);
    }

    #[tokio::test]
    async fn a_virtual_model_has_its_own_guards() {
        let mut ai = AiAssistant::new();
        ai.set_llm_provider(Arc::new(crate::MockLlmProvider::new("fine")));
        let state = AxumServer::with_assistant(ServerConfig::default(), ai).state();
        let mut enrichment = crate::server::EnrichmentConfig::default();
        enrichment.enable_guardrails = true;
        enrichment.guardrails.blocked_patterns = vec!["hunter2".to_string()];
        let model = crate::virtual_model::VirtualModel {
            name: "careful".to_string(),
            description: String::new(),
            base_model: "base".to_string(),
            base_provider: None,
            enrichment,
            profile: None,
            system_prompt: None,
            published: true,
            created_at: 0,
            tags: Vec::new(),
        };
        state.model_registry.register_virtual(model).unwrap();
        let counted = state.model_registry.get_virtual("careful").unwrap();
        let kept = || {
            state
                .model_registry
                .guards_of(&counted, || panic!("made again"))
        };
        for (name, expected) in [("careful", 400), ("other", 200)] {
            let request = serde_json::from_value(serde_json::json!({
                "model": name,
                "messages": [{"role": "user", "content": "say hunter2"}],
            }))
            .unwrap();
            let answer = openai_completions_handler(State(state.clone()), Json(request)).await;
            assert_eq!(answer.into_response().status(), expected, "{name}");
        }
        // The same guards for the next request, so that what they count counts.
        assert!(Arc::ptr_eq(&kept().unwrap(), &kept().unwrap()));
        let mut changed = counted.clone();
        changed.enrichment.enable_guardrails = false;
        assert!(state.model_registry.guards_of(&changed, || None).is_none());
    }

    #[test]
    fn the_limit_of_the_file_is_this_server_s_too() {
        let config = init_enrichment(ServerConfig::default().with_requests_per_minute(Some(7)));
        let state = build_app_state(config, AiAssistant::new());
        assert!(state.rate_limiter.is_some());
    }

    #[test]
    fn test_app_state_with_rate_limiter() {
        let mut config = ServerConfig::default();
        config.rate_limiter = Some(Arc::new(crate::server::ServerRateLimiter::new(100)));
        let state = build_app_state(config, AiAssistant::new());
        assert!(state.rate_limiter.is_some());
    }

    #[test]
    fn test_session_data_creation() {
        let session = SessionData {
            id: "test-session".to_string(),
            last_active: 1000,
            message_count: 5,
            affinity_node: None,
        };
        assert_eq!(session.id, "test-session");
        assert_eq!(session.message_count, 5);
        assert!(session.affinity_node.is_none());
    }

    #[test]
    fn test_session_data_with_affinity() {
        let session = SessionData {
            id: "s1".to_string(),
            last_active: 2000,
            message_count: 3,
            affinity_node: Some("node-1".to_string()),
        };
        assert_eq!(session.affinity_node, Some("node-1".to_string()));
    }

    #[test]
    fn test_dashmap_session_crud() {
        let sessions: DashMap<String, SessionData> = DashMap::new();

        // Create
        sessions.insert(
            "s1".to_string(),
            SessionData {
                id: "s1".to_string(),
                last_active: 0,
                message_count: 0,
                affinity_node: None,
            },
        );
        assert_eq!(sessions.len(), 1);

        // Read
        assert!(sessions.get("s1").is_some());
        assert!(sessions.get("s2").is_none());

        // Update
        sessions
            .entry("s1".to_string())
            .and_modify(|s| s.message_count = 10);
        assert_eq!(sessions.get("s1").unwrap().message_count, 10);

        // Delete
        sessions.remove("s1");
        assert!(sessions.is_empty());
    }

    // ── Phase 2: Metrics Tests ───────────────────────────────────────────

    #[test]
    fn test_metrics_new() {
        let metrics = AxumServerMetrics::new();
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_2xx.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_4xx.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.requests_5xx.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_metrics_record_2xx() {
        let metrics = AxumServerMetrics::new();
        metrics.record_request(200, Duration::from_millis(50));
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.requests_2xx.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.requests_4xx.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_metrics_record_4xx() {
        let metrics = AxumServerMetrics::new();
        metrics.record_request(404, Duration::from_millis(5));
        metrics.record_request(400, Duration::from_millis(3));
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 2);
        assert_eq!(metrics.requests_4xx.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn test_metrics_record_5xx() {
        let metrics = AxumServerMetrics::new();
        metrics.record_request(500, Duration::from_millis(100));
        assert_eq!(metrics.requests_5xx.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_metrics_request_id_uniqueness() {
        let metrics = AxumServerMetrics::new();
        let id1 = metrics.generate_request_id();
        let id2 = metrics.generate_request_id();
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_metrics_request_id_format() {
        let metrics = AxumServerMetrics::new();
        let id = metrics.generate_request_id();
        assert!(id.contains('-'));
        let parts: Vec<&str> = id.split('-').collect();
        assert_eq!(parts.len(), 2);
    }

    #[test]
    fn test_metrics_prometheus_format() {
        let metrics = AxumServerMetrics::new();
        metrics.record_request(200, Duration::from_millis(10));
        let output = metrics.render_prometheus();
        assert!(output.contains("ai_axum_requests_total 1"));
        assert!(output.contains("ai_axum_requests_2xx 1"));
        assert!(output.contains("ai_axum_uptime_seconds"));
    }

    #[test]
    fn test_metrics_prometheus_avg_duration() {
        let metrics = AxumServerMetrics::new();
        metrics.record_request(200, Duration::from_millis(100));
        metrics.record_request(200, Duration::from_millis(200));
        let output = metrics.render_prometheus();
        assert!(output.contains("ai_axum_request_duration_avg_ms"));
    }

    #[test]
    fn test_metrics_endpoint_counts() {
        let metrics = AxumServerMetrics::new();
        metrics.endpoint_counts.insert("GET /health".to_string(), 5);
        metrics
            .endpoint_counts
            .entry("GET /health".to_string())
            .and_modify(|c| *c += 1);
        assert_eq!(*metrics.endpoint_counts.get("GET /health").unwrap(), 6);
    }

    // ── Phase 2: Rate Limiter Tests ──────────────────────────────────────

    #[test]
    fn test_rate_limiter_allows_under_limit() {
        let limiter = AxumRateLimiter::new(5, 60);
        let ip: IpAddr = "127.0.0.1".parse().unwrap();
        for _ in 0..5 {
            assert!(limiter.check(ip));
        }
    }

    #[test]
    fn test_rate_limiter_blocks_over_limit() {
        let limiter = AxumRateLimiter::new(3, 60);
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        assert!(limiter.check(ip));
        assert!(limiter.check(ip));
        assert!(limiter.check(ip));
        assert!(!limiter.check(ip)); // 4th request blocked
    }

    #[test]
    fn test_rate_limiter_different_ips_independent() {
        let limiter = AxumRateLimiter::new(2, 60);
        let ip1: IpAddr = "10.0.0.1".parse().unwrap();
        let ip2: IpAddr = "10.0.0.2".parse().unwrap();
        assert!(limiter.check(ip1));
        assert!(limiter.check(ip1));
        assert!(!limiter.check(ip1)); // ip1 blocked
        assert!(limiter.check(ip2)); // ip2 still allowed
    }

    #[test]
    fn test_rate_limiter_retry_after() {
        let limiter = AxumRateLimiter::new(1, 60);
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        limiter.check(ip);
        limiter.check(ip); // blocked
        let retry = limiter.retry_after(ip);
        assert!(retry > 0);
        assert!(retry <= 61);
    }

    #[test]
    fn test_rate_limiter_cleanup() {
        let limiter = AxumRateLimiter::new(100, 1); // 1-second window
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        limiter.check(ip);
        assert!(!limiter.entries.is_empty());
        std::thread::sleep(Duration::from_millis(1100));
        limiter.cleanup();
        assert!(limiter.entries.is_empty());
    }

    // ── Phase 2: AppError Tests ──────────────────────────────────────────

    #[test]
    fn test_app_error_variants() {
        // Just ensure they can be constructed (IntoResponse tested via axum)
        let _ = AppError::BadRequest("bad".to_string());
        let _ = AppError::Unauthorized("unauth".to_string());
        let _ = AppError::NotFound("not found".to_string());
        let _ = AppError::UnprocessableEntity("invalid".to_string());
        let _ = AppError::TooManyRequests {
            message: "slow down".to_string(),
            retry_after: 60,
        };
        let _ = AppError::Internal("oops".to_string());
        let _ = AppError::ServiceUnavailable("down".to_string());
    }

    // ── Phase 3: Middleware Tests ─────────────────────────────────────────

    #[test]
    fn test_build_cors_layer_wildcard() {
        let config = CorsConfig::default();
        let _layer = build_cors_layer(&config); // should not panic
    }

    #[test]
    fn test_build_cors_layer_specific_origins() {
        let config = CorsConfig {
            allowed_origins: vec!["https://example.com".to_string()],
            allowed_methods: vec!["GET".to_string(), "POST".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            max_age_secs: 3600,
            allow_credentials: true,
        };
        let _layer = build_cors_layer(&config); // should not panic
    }

    // ── Phase 4: Request/Response Type Tests ─────────────────────────────

    #[test]
    fn test_chat_request_deserialization() {
        let json = r#"{"message": "Hello"}"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.message, "Hello");
        assert_eq!(req.system_prompt, "");
        assert_eq!(req.knowledge_context, "");
    }

    #[test]
    fn test_chat_request_with_all_fields() {
        let json =
            r#"{"message": "Hi", "system_prompt": "You are helpful", "knowledge_context": "docs"}"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.message, "Hi");
        assert_eq!(req.system_prompt, "You are helpful");
        assert_eq!(req.knowledge_context, "docs");
    }

    #[test]
    fn test_chat_response_serialization() {
        let resp = ChatResponse {
            content: "Hello!".to_string(),
            model: "test-model".to_string(),
        };
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("Hello!"));
        assert!(json.contains("test-model"));
    }

    #[test]
    fn test_health_response_serialization() {
        let resp = HealthResponse {
            status: "ok".to_string(),
            version: "0.1.0".to_string(),
            model: "test".to_string(),
            provider: "ollama".to_string(),
            uptime_secs: 60,
            active_sessions: 2,
            conversation_messages: 10,
            engines: Vec::new(),
            waiting: 0,
        };
        let json = serde_json::to_string(&resp).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["uptime_secs"], 60);
    }

    #[test]
    fn test_openai_chat_request_deserialization() {
        let json = r#"{
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"}
            ],
            "temperature": 0.7,
            "stream": false
        }"#;
        let req: OpenAIChatRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, Some("gpt-4".to_string()));
        assert_eq!(req.messages.len(), 2);
        assert!(!req.stream);
    }

    #[test]
    fn test_openai_chat_request_defaults() {
        let json = r#"{"messages": [{"role": "user", "content": "Hi"}]}"#;
        let req: OpenAIChatRequest = serde_json::from_str(json).unwrap();
        assert!(req.model.is_none());
        assert!(req.temperature.is_none());
        assert!(!req.stream);
    }

    #[test]
    fn test_openai_chat_request_stream_true() {
        let json = r#"{"messages": [{"role": "user", "content": "Hi"}], "stream": true}"#;
        let req: OpenAIChatRequest = serde_json::from_str(json).unwrap();
        assert!(req.stream);
    }

    #[test]
    fn test_error_body_serialization() {
        let body = ErrorBody {
            error: "test error".to_string(),
        };
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("test error"));
    }

    #[test]
    fn test_openai_error_body_serialization() {
        let body = OpenAIErrorBody {
            error: OpenAIErrorDetail {
                message: "msg".to_string(),
                error_type: "invalid_request_error".to_string(),
                code: "bad".to_string(),
            },
        };
        let json = serde_json::to_string(&body).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["error"]["message"], "msg");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
    }

    // ── Phase 5: Server Construction Tests ───────────────────────────────

    #[test]
    fn test_axum_server_new() {
        let config = ServerConfig::default();
        let server = AxumServer::new(config);
        assert_eq!(server.config().host, "127.0.0.1");
        assert_eq!(server.config().port, 8090);
    }

    #[test]
    fn test_axum_server_with_assistant() {
        let config = ServerConfig::default();
        let assistant = AiAssistant::new();
        let server = AxumServer::with_assistant(config, assistant);
        assert_eq!(server.config().port, 8090);
    }

    #[test]
    fn test_axum_server_custom_port() {
        let config = ServerConfig {
            port: 3000,
            ..Default::default()
        };
        let server = AxumServer::new(config);
        assert_eq!(server.config().port, 3000);
    }

    #[test]
    fn test_axum_server_state_accessible() {
        let config = ServerConfig::default();
        let server = AxumServer::new(config);
        let state = server.state();
        assert!(state.sessions.is_empty());
    }

    #[test]
    fn test_axum_server_enrichment_init_guardrails() {
        let config = ServerConfig {
            enrichment: EnrichmentConfig {
                enable_guardrails: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let server = AxumServer::new(config);
        assert!(server.state().guardrail_pipeline.is_some());
    }

    #[test]
    fn test_axum_server_enrichment_init_budget() {
        let config = ServerConfig {
            enrichment: EnrichmentConfig {
                cost: crate::server::CostEnrichmentConfig {
                    enabled: true,
                    daily_limit: Some(10.0),
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let server = AxumServer::new(config);
        assert!(server.state().budget_manager.is_some());
    }

    // ── Phase 6: Session Affinity Tests ──────────────────────────────────

    #[test]
    fn test_session_affinity_set_and_get() {
        let mgr = SessionAffinityManager::new(3600);
        mgr.set_node("s1", 2);
        assert_eq!(mgr.get_node("s1"), Some(2));
    }

    #[test]
    fn test_session_affinity_unknown_session() {
        let mgr = SessionAffinityManager::new(3600);
        assert_eq!(mgr.get_node("unknown"), None);
    }

    #[test]
    fn test_session_affinity_multiple_sessions() {
        let mgr = SessionAffinityManager::new(3600);
        mgr.set_node("s1", 0);
        mgr.set_node("s2", 1);
        mgr.set_node("s3", 2);
        assert_eq!(mgr.get_node("s1"), Some(0));
        assert_eq!(mgr.get_node("s2"), Some(1));
        assert_eq!(mgr.get_node("s3"), Some(2));
    }

    #[test]
    fn test_session_affinity_reassign() {
        let mgr = SessionAffinityManager::new(3600);
        mgr.set_node("s1", 0);
        assert_eq!(mgr.get_node("s1"), Some(0));
        mgr.set_node("s1", 3);
        assert_eq!(mgr.get_node("s1"), Some(3));
    }

    #[test]
    fn test_session_affinity_touch() {
        let mgr = SessionAffinityManager::new(3600);
        mgr.set_node("s1", 0);
        mgr.touch("s1");
        assert_eq!(mgr.get_node("s1"), Some(0));
    }

    #[test]
    fn test_session_affinity_expiry() {
        let mgr = SessionAffinityManager::new(1); // 1-second TTL
        mgr.set_node("s1", 0);
        assert_eq!(mgr.get_node("s1"), Some(0));
        std::thread::sleep(Duration::from_millis(1100));
        assert_eq!(mgr.get_node("s1"), None); // expired
    }

    #[test]
    fn test_session_affinity_cleanup() {
        let mgr = SessionAffinityManager::new(1); // 1-second TTL
        mgr.set_node("s1", 0);
        mgr.set_node("s2", 1);
        std::thread::sleep(Duration::from_millis(1100));
        mgr.cleanup_expired();
        assert!(mgr.affinity.is_empty());
        assert!(mgr.last_access.is_empty());
    }

    // ── Phase 3: Router Tests ────────────────────────────────────────────

    #[tokio::test]
    async fn test_build_router_does_not_panic() {
        let config = ServerConfig::default();
        let state = build_app_state(config.clone(), AiAssistant::new());
        let _router = build_router(state, &config);
    }

    // ── Phase 4: Handler Integration Tests (using axum test utilities) ───

    #[tokio::test]
    async fn test_health_handler_returns_ok() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = health_handler(State(state)).await;
        assert_eq!(resp.status, "ok");
        assert!(!resp.version.is_empty());
    }

    #[tokio::test]
    async fn test_models_handler_returns_array() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = models_handler(State(state)).await;
        assert!(resp.is_array());
    }

    #[tokio::test]
    async fn test_get_config_handler() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = get_config_handler(State(state)).await;
        assert!(resp["provider"].is_string());
        assert!(resp["temperature"].is_number());
        // API key should not be exposed
        assert!(resp.get("api_key").is_none());
    }

    #[tokio::test]
    async fn test_set_config_handler_update_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let updates = serde_json::json!({"model": "test-model", "temperature": 0.5});
        let result = set_config_handler(State(state.clone()), Json(updates)).await;
        assert!(result.is_ok());

        let ass = state.assistant.lock().await;
        assert_eq!(ass.config.selected_model, "test-model");
        assert!((ass.config.temperature - 0.5).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn test_metrics_handler_prometheus_format() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        state.metrics.record_request(200, Duration::from_millis(10));

        let resp = metrics_handler(State(state)).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_list_sessions_handler_empty() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = list_sessions_handler(State(state)).await;
        assert!(resp.is_array());
    }

    #[tokio::test]
    async fn test_get_session_not_found() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let result = get_session_handler(State(state), Path("nonexistent".to_string())).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_delete_session_not_found() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let result = delete_session_handler(State(state), Path("nonexistent".to_string())).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_openai_models_handler() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = openai_models_handler(State(state)).await;
        assert_eq!(resp["object"], "list");
        assert!(resp["data"].is_array());
    }

    #[tokio::test]
    async fn test_openapi_handler_returns_spec() {
        let Json(resp) = openapi_handler().await;
        assert!(resp.get("openapi").is_some() || resp.get("paths").is_some());
    }

    // ── Phase 4: Chat Handler Error Tests ────────────────────────────────

    #[tokio::test]
    async fn test_chat_handler_message_too_long() {
        let config = ServerConfig {
            max_message_length: 10,
            ..Default::default()
        };
        let state = build_app_state(config, AiAssistant::new());
        let req = ChatRequest {
            message: "a".repeat(100),
            system_prompt: String::new(),
            knowledge_context: String::new(),
            model: None,
        };
        let result = chat_handler(State(state), Json(req)).await;
        assert!(result.is_err());
    }

    // ── Phase 5: Init Functions Tests ────────────────────────────────────

    #[test]
    fn test_init_enrichment_no_guardrails() {
        let config = ServerConfig::default();
        let config = init_enrichment(config);
        assert!(config.guardrail_pipeline.is_none());
        assert!(config.budget_manager.is_none());
    }

    #[test]
    fn test_init_enrichment_with_guardrails() {
        let config = ServerConfig {
            enrichment: EnrichmentConfig {
                enable_guardrails: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let config = init_enrichment(config);
        assert!(config.guardrail_pipeline.is_some());
    }

    #[test]
    fn test_init_enrichment_with_budget() {
        let config = ServerConfig {
            enrichment: EnrichmentConfig {
                cost: crate::server::CostEnrichmentConfig {
                    enabled: true,
                    daily_limit: Some(50.0),
                    monthly_limit: Some(500.0),
                    per_request_limit: Some(1.0),
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let config = init_enrichment(config);
        assert!(config.budget_manager.is_some());
    }

    #[test]
    fn test_init_guardrail_pipeline_idempotent() {
        let config = ServerConfig {
            enrichment: EnrichmentConfig {
                enable_guardrails: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let config = init_guardrail_pipeline(config);
        assert!(config.guardrail_pipeline.is_some());
        // Second call should not replace existing pipeline
        let config = init_guardrail_pipeline(config);
        assert!(config.guardrail_pipeline.is_some());
    }

    // ── Phase 6: SessionId Tests ─────────────────────────────────────────

    #[test]
    fn test_session_id_struct() {
        let sid = SessionId("test-123".to_string());
        assert_eq!(sid.0, "test-123");
    }

    // ── Misc Tests ───────────────────────────────────────────────────────

    #[test]
    fn test_extract_client_ip_fallback() {
        let req = axum::http::Request::builder()
            .uri("/test")
            .body(Body::empty())
            .unwrap();
        let ip = extract_client_ip(&req, true);
        assert_eq!(ip, IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    }

    #[test]
    fn a_connection_is_counted_under_its_own_address() {
        let mut req = axum::http::Request::builder()
            .uri("/test")
            .header("x-forwarded-for", "9.9.9.9")
            .body(Body::empty())
            .unwrap();
        let peer: std::net::SocketAddr = "10.0.0.7:5000".parse().unwrap();
        req.extensions_mut()
            .insert(axum::extract::ConnectInfo(peer));
        assert_eq!(extract_client_ip(&req, false), peer.ip());
    }

    #[tokio::test]
    async fn a_server_asked_for_tls_it_cannot_serve_refuses_to_run() {
        let config = ServerConfig::default()
            .with_port(0)
            .with_tls(Some(crate::server::TlsConfig::new("no_c.pem", "no_k.pem")));
        // Without the feature it says so; with it, the certificate is missing.
        // What it must not do is listen.
        let run = AxumServer::new(config).run();
        let result = tokio::time::timeout(Duration::from_secs(10), run).await;
        assert!(result.expect("it is listening in plain HTTP").is_err());
    }

    /// It panicked before listening (until V657): rustls had two providers of
    /// cryptography compiled in and nobody told it which one.
    #[cfg(feature = "server-axum-tls")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn it_serves_https() {
        use crate::server::tls_testing::{get_over_tls, Certificate};
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = free.local_addr().unwrap();
        drop(free);
        let certificate = Certificate::new();
        let config = ServerConfig::default()
            .with_port(address.port())
            .with_tls(Some(certificate.config()));
        let server = tokio::spawn(AxumServer::new(config).run());
        let answer = tokio::task::spawn_blocking(move || {
            for _ in 0..100 {
                if std::net::TcpStream::connect(address).is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            let stranger = get_over_tls(address, None);
            (get_over_tls(address, Some(&certificate)), stranger)
        });
        let (answer, stranger) = answer.await.unwrap();
        assert!(!server.is_finished(), "{:?}", server.await);
        server.abort();
        assert!(answer.unwrap().starts_with("HTTP/1.1 200"));
        assert!(stranger.is_err());
    }

    #[test]
    fn test_extract_client_ip_xff() {
        let req = axum::http::Request::builder()
            .uri("/test")
            .header("x-forwarded-for", "10.0.0.1, 192.168.1.100")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            extract_client_ip(&req, true),
            "192.168.1.100".parse::<IpAddr>().unwrap()
        );
        // Without a trusted proxy the header is the client's word.
        assert_eq!(
            extract_client_ip(&req, false),
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
        );
    }

    #[test]
    fn test_extract_client_ip_xri() {
        let req = axum::http::Request::builder()
            .uri("/test")
            .header("x-real-ip", "10.0.0.50")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            extract_client_ip(&req, true),
            "10.0.0.50".parse::<IpAddr>().unwrap()
        );
    }

    #[test]
    fn test_server_config_bind_address() {
        let config = ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 3000,
            ..Default::default()
        };
        assert_eq!(config.bind_address(), "0.0.0.0:3000");
    }

    #[test]
    fn test_metrics_default_impl() {
        let metrics = AxumServerMetrics::default();
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_rate_limiter_zero_window() {
        let limiter = AxumRateLimiter::new(10, 0);
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        // With zero window, all timestamps are "expired"
        assert!(limiter.check(ip));
    }

    #[test]
    fn test_openai_error_body_format() {
        let body = OpenAIErrorBody {
            error: OpenAIErrorDetail {
                message: "test".to_string(),
                error_type: "invalid_request_error".to_string(),
                code: "test_code".to_string(),
            },
        };
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(json["error"]["message"], "test");
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "test_code");
    }

    // ── Multi-threaded safety tests ──────────────────────────────────────

    #[test]
    fn test_metrics_concurrent_writes() {
        let metrics = Arc::new(AxumServerMetrics::new());
        let handles: Vec<_> = (0..10)
            .map(|_| {
                let m = metrics.clone();
                std::thread::spawn(move || {
                    for _ in 0..100 {
                        m.record_request(200, Duration::from_millis(1));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 1000);
    }

    #[test]
    fn test_rate_limiter_concurrent_access() {
        let limiter = Arc::new(AxumRateLimiter::new(1000, 60));
        let handles: Vec<_> = (0..10)
            .map(|i| {
                let l = limiter.clone();
                std::thread::spawn(move || {
                    let ip: IpAddr = format!("10.0.0.{}", i).parse().unwrap();
                    for _ in 0..50 {
                        l.check(ip);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_session_affinity_concurrent_access() {
        let mgr = Arc::new(SessionAffinityManager::new(3600));
        let handles: Vec<_> = (0..10)
            .map(|i| {
                let m = mgr.clone();
                std::thread::spawn(move || {
                    let id = format!("session-{}", i);
                    m.set_node(&id, i);
                    assert_eq!(m.get_node(&id), Some(i));
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    // ── v31: StreamEvent Tests ──────────────────────────────────────────

    #[test]
    fn test_stream_event_token() {
        let event = StreamEvent::Token("Hello".to_string());
        match event {
            StreamEvent::Token(t) => assert_eq!(t, "Hello"),
            _ => panic!("Expected Token"),
        }
    }

    #[test]
    fn test_stream_event_done() {
        let event = StreamEvent::Done(String::new());
        assert!(matches!(event, StreamEvent::Done(_)));
    }

    #[test]
    fn test_stream_event_error() {
        let event = StreamEvent::Error("fail".to_string());
        match event {
            StreamEvent::Error(e) => assert_eq!(e, "fail"),
            _ => panic!("Expected Error"),
        }
    }

    // ── v31: Real Streaming Channel Tests ───────────────────────────────

    #[tokio::test]
    async fn test_stream_channel_sends_tokens() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(16);
        tokio::task::spawn_blocking(move || {
            tx.blocking_send(StreamEvent::Token("Hello".to_string()))
                .unwrap();
            tx.blocking_send(StreamEvent::Token(" world".to_string()))
                .unwrap();
            tx.blocking_send(StreamEvent::Done(String::new())).unwrap();
        });

        let mut tokens = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Token(t) => tokens.push(t),
                StreamEvent::Done(_) => break,
                StreamEvent::Error(_) => panic!("Unexpected error"),
            }
        }
        assert_eq!(tokens, vec!["Hello", " world"]);
    }

    #[tokio::test]
    async fn test_stream_channel_sends_error() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(16);
        tokio::task::spawn_blocking(move || {
            tx.blocking_send(StreamEvent::Token("partial".to_string()))
                .unwrap();
            tx.blocking_send(StreamEvent::Error("connection lost".to_string()))
                .unwrap();
        });

        let mut got_error = false;
        let mut got_token = false;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Token(_) => got_token = true,
                StreamEvent::Error(e) => {
                    assert_eq!(e, "connection lost");
                    got_error = true;
                    break;
                }
                StreamEvent::Done(_) => break,
            }
        }
        assert!(got_token);
        assert!(got_error);
    }

    #[tokio::test]
    async fn test_stream_channel_receiver_dropped() {
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamEvent>(16);
        drop(rx); // Simulate client disconnect

        let result = tokio::task::spawn_blocking(move || {
            tx.blocking_send(StreamEvent::Token("test".to_string()))
        })
        .await
        .unwrap();

        assert!(result.is_err()); // Channel closed
    }

    #[tokio::test]
    async fn test_stream_channel_multiple_tokens_ordering() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StreamEvent>(16);
        let expected: Vec<String> = (0..10).map(|i| format!("token_{}", i)).collect();
        let expected_clone = expected.clone();

        tokio::task::spawn_blocking(move || {
            for token in expected_clone {
                tx.blocking_send(StreamEvent::Token(token)).unwrap();
            }
            tx.blocking_send(StreamEvent::Done(String::new())).unwrap();
        });

        let mut received = Vec::new();
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Token(t) => received.push(t),
                StreamEvent::Done(_) => break,
                _ => {}
            }
        }
        assert_eq!(received, expected);
    }

    // ── v31: ChatRequest model field Tests ──────────────────────────────

    #[test]
    fn test_chat_request_with_model() {
        let json = r#"{"message": "Hello", "model": "my-rag-assistant"}"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.message, "Hello");
        assert_eq!(req.model, Some("my-rag-assistant".to_string()));
    }

    #[test]
    fn test_chat_request_without_model() {
        let json = r#"{"message": "Hello"}"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert!(req.model.is_none());
    }

    // ── v31: Enrichment helper Tests ────────────────────────────────────

    #[test]
    fn test_apply_enrichment_config_compaction() {
        let mut ass = AiAssistant::new();
        let enrichment = EnrichmentConfig {
            compaction: crate::server::CompactionEnrichmentConfig {
                enabled: true,
                max_messages: 50,
                target_messages: 30,
                preserve_recent: 5,
                preserve_first: 2,
                min_importance: 0.5,
            },
            ..Default::default()
        };
        apply_enrichment_config(&mut ass, &enrichment);
        // Verify compaction was applied (compaction config is internal)
        // Just verify no panic
    }

    #[test]
    fn test_apply_enrichment_config_thinking() {
        let mut ass = AiAssistant::new();
        let enrichment = EnrichmentConfig {
            thinking: crate::server::ThinkingEnrichmentConfig {
                enabled: true,
                inject_cot_instructions: true,
                parse_thinking_tags: true,
                strip_thinking_from_response: true,
                adjust_temperature: false,
                ..Default::default()
            },
            ..Default::default()
        };
        apply_enrichment_config(&mut ass, &enrichment);
        assert!(ass.adaptive_thinking.enabled);
        assert!(ass.adaptive_thinking.inject_cot_instructions);
    }

    #[test]
    fn test_apply_rag_config() {
        let mut ass = AiAssistant::new();
        let rconf = crate::server::RagEnrichmentConfig {
            knowledge_rag: true,
            conversation_rag: false,
            max_knowledge_tokens: 2000,
            max_conversation_tokens: 1000,
            top_k_chunks: 5,
            min_relevance_score: 0.8,
            dynamic_context: true,
            auto_store_messages: false,
        };
        apply_rag_config(&mut ass, &rconf);
        assert!(ass.rag_config().knowledge_rag_enabled);
        assert!(!ass.rag_config().conversation_rag_enabled);
        assert_eq!(ass.rag_config().max_knowledge_tokens, 2000);
        assert_eq!(ass.rag_config().top_k_chunks, 5);
    }

    // ── v31: WebSocket streaming format Tests ───────────────────────────

    #[test]
    fn test_ws_error_message_format() {
        let msg = serde_json::json!({"type": "error", "error": "timeout"});
        assert_eq!(msg["type"], "error");
        assert_eq!(msg["error"], "timeout");
    }

    // ── v31: OpenAI streaming chunk format Tests ────────────────────────

    #[test]
    fn test_openai_stream_chunk_role_announcement() {
        let chunk = crate::openai_adapter::StreamChunk {
            id: Some("chatcmpl-test".to_string()),
            object: Some("chat.completion.chunk".to_string()),
            created: Some(1000),
            model: Some("test-model".to_string()),
            choices: vec![crate::openai_adapter::StreamChoice {
                index: Some(0),
                delta: crate::openai_adapter::StreamDelta {
                    role: Some("assistant".to_string()),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        let json = serde_json::to_value(&chunk).unwrap();
        assert_eq!(json["choices"][0]["delta"]["role"], "assistant");
        assert!(json["choices"][0]["delta"]["content"].is_null());
    }

    #[test]
    fn test_openai_stream_chunk_content_token() {
        let chunk = crate::openai_adapter::StreamChunk {
            id: Some("chatcmpl-test".to_string()),
            object: Some("chat.completion.chunk".to_string()),
            created: Some(1000),
            model: Some("test-model".to_string()),
            choices: vec![crate::openai_adapter::StreamChoice {
                index: Some(0),
                delta: crate::openai_adapter::StreamDelta {
                    role: None,
                    content: Some("Hello".to_string()),
                },
                finish_reason: None,
            }],
        };
        let json = serde_json::to_value(&chunk).unwrap();
        assert_eq!(json["choices"][0]["delta"]["content"], "Hello");
        assert!(json["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn test_openai_stream_chunk_stop() {
        let chunk = crate::openai_adapter::StreamChunk {
            id: Some("chatcmpl-test".to_string()),
            object: Some("chat.completion.chunk".to_string()),
            created: Some(1000),
            model: Some("test-model".to_string()),
            choices: vec![crate::openai_adapter::StreamChoice {
                index: Some(0),
                delta: crate::openai_adapter::StreamDelta {
                    role: None,
                    content: None,
                },
                finish_reason: Some("stop".to_string()),
            }],
        };
        let json = serde_json::to_value(&chunk).unwrap();
        assert_eq!(json["choices"][0]["finish_reason"], "stop");
    }

    // ── v31 Phase 5: Virtual Model Resolution Tests ─────────────────────

    #[test]
    fn test_app_state_has_model_registry() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        // Registry should be empty by default
        assert!(state.model_registry.list_virtual().is_empty());
    }

    #[test]
    fn test_model_registry_virtual_registration() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let vmodel = crate::virtual_model::VirtualModel {
            name: "my-rag".to_string(),
            description: "RAG assistant".to_string(),
            base_model: "llama3:8b".to_string(),
            base_provider: None,
            enrichment: EnrichmentConfig::default(),
            profile: None,
            system_prompt: Some("You are helpful.".to_string()),
            published: true,
            created_at: 0,
            tags: vec![],
        };
        state.model_registry.register_virtual(vmodel).unwrap();
        assert_eq!(state.model_registry.list_virtual().len(), 1);
    }

    #[test]
    fn test_model_resolution_virtual_enrichment() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());

        let mut enrichment = EnrichmentConfig::default();
        enrichment.enable_rag = true;
        enrichment.rag.knowledge_rag = true;
        enrichment.rag.top_k_chunks = 10;

        let vmodel = crate::virtual_model::VirtualModel {
            name: "rag-model".to_string(),
            description: "RAG model".to_string(),
            base_model: "gpt-4o".to_string(),
            base_provider: None,
            enrichment,
            profile: None,
            system_prompt: None,
            published: true,
            created_at: 0,
            tags: vec![],
        };
        state.model_registry.register_virtual(vmodel).unwrap();

        let resolution = state.model_registry.resolve("rag-model");
        match resolution {
            crate::virtual_model::ModelResolution::Virtual(v) => {
                assert_eq!(v.base_model, "gpt-4o");
                assert!(v.enrichment.enable_rag);
                assert_eq!(v.enrichment.rag.top_k_chunks, 10);
            }
            _ => panic!("Expected Virtual"),
        }
    }

    #[test]
    fn test_model_resolution_system_prompt_prepend() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());

        let vmodel = crate::virtual_model::VirtualModel {
            name: "custom".to_string(),
            description: "Custom".to_string(),
            base_model: "llama3:8b".to_string(),
            base_provider: None,
            enrichment: EnrichmentConfig::default(),
            profile: None,
            system_prompt: Some("Always respond in Spanish.".to_string()),
            published: true,
            created_at: 0,
            tags: vec![],
        };
        state.model_registry.register_virtual(vmodel).unwrap();

        let resolution = state.model_registry.resolve("custom");
        if let crate::virtual_model::ModelResolution::Virtual(v) = resolution {
            // Simulate what the handler does
            let user_sys = "Be concise.";
            let sys = format!("{}\n{}", v.system_prompt.unwrap(), user_sys);
            assert!(sys.contains("Always respond in Spanish."));
            assert!(sys.contains("Be concise."));
        } else {
            panic!("Expected Virtual");
        }
    }

    #[test]
    fn test_model_resolution_passthrough_empty() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let resolution = state.model_registry.resolve("");
        assert!(matches!(
            resolution,
            crate::virtual_model::ModelResolution::PassThrough { .. }
        ));
    }

    #[cfg(all(feature = "tools", feature = "research"))]
    #[tokio::test]
    async fn the_mcp_of_the_server_does_the_research_work_and_not_a_promise_of_it() {
        let ask = |tool: &str, args: serde_json::Value| {
            let body = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool, "arguments": args}});
            let state = build_app_state(ServerConfig::default(), AiAssistant::new());
            async move {
                let answer = mcp_handler(State(state), body.to_string()).await;
                let bytes = axum::body::to_bytes(answer.into_body(), 1 << 20).await;
                String::from_utf8(bytes.unwrap().to_vec()).unwrap()
            }
        };
        let said = ask(
            "import_bibtex",
            serde_json::json!({"bibtex": "@article{key2024, title = {Test}}"}),
        );
        assert!(said.await.contains("key2024"));
        let said = ask("search_papers", serde_json::json!({"providers": ["x"]})).await;
        assert!(said.contains("query"), "{said}");

        // By REST it is the same tool: what it does not accept, it says.
        let body = [("providers".to_string(), serde_json::json!(["x"]))].into();
        let refused = research_search_handler(Json(body)).await;
        assert!(matches!(refused, Err(AppError::UnprocessableEntity(_))));
        let body = serde_json::json!({"entries": [{"entry_type": "article"}]});
        assert!(bibtex_export_handler(Json(body)).await.is_err());
    }

    #[cfg(feature = "tools")]
    #[tokio::test]
    async fn the_mcp_of_the_server_shows_its_configuration_and_does_not_change_it() {
        let mut assistant = AiAssistant::new();
        assistant.config.selected_model = "one".to_string();
        let state = build_app_state(ServerConfig::default(), assistant);
        let ask = |tool: &str, args: serde_json::Value| {
            let body = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool, "arguments": args}});
            let state = state.clone();
            async move {
                let answer = mcp_handler(State(state), body.to_string()).await;
                let bytes = axum::body::to_bytes(answer.into_body(), 1 << 20).await;
                String::from_utf8(bytes.unwrap().to_vec()).unwrap()
            }
        };
        let get = || ask("config.get", serde_json::json!({}));
        assert!(get().await.contains("one"));
        let set = serde_json::json!({"field": "model", "value": "two"});
        assert!(ask("config.set", set).await.contains("disabled"));
        let update = Json(serde_json::json!({"model": "three"}));
        let _ = set_config_handler(State(state.clone()), update)
            .await
            .unwrap();
        assert!(get().await.contains("three"));
    }

    #[cfg(all(feature = "tools", feature = "eval"))]
    #[test]
    fn verify_claims_says_what_each_text_supports() {
        let reference = "The tower is made of iron and was finished in 1889.";
        let text = "The tower is made of iron and was finished in 1889. \
                    The bridge is a wooden building with seven red doors.";
        let answer = verify_claims(text, &["Nothing about it.", reference]).unwrap();
        let status: Vec<&str> = answer["claims"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["status"].as_str())
            .collect();
        assert_eq!(status, ["supported", "not_found"]);
        // More claims than the pipeline looks at when a model does the work.
        let many = "The tower is made of iron and was finished in 1889. ".repeat(12);
        let answer = verify_claims(&many, &[reference]).unwrap();
        assert_eq!(answer["claims"].as_array().unwrap().len(), 12);
        assert!(verify_claims("Hm.", &[reference]).is_err());
    }

    #[tokio::test]
    async fn test_openai_models_handler_fallback() {
        // No published models → should fall back to available_models
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) = openai_models_handler(State(state)).await;
        assert_eq!(resp["object"], "list");
        assert!(resp["data"].is_array());
    }

    #[tokio::test]
    async fn test_openai_models_handler_with_published() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());

        // Register a published virtual model
        let vmodel = crate::virtual_model::VirtualModel {
            name: "my-model".to_string(),
            description: "Test".to_string(),
            base_model: "llama3:8b".to_string(),
            base_provider: None,
            enrichment: EnrichmentConfig::default(),
            profile: None,
            system_prompt: None,
            published: true,
            created_at: 1000,
            tags: vec!["test".to_string()],
        };
        state.model_registry.register_virtual(vmodel).unwrap();

        let Json(resp) = openai_models_handler(State(state)).await;
        let data = resp["data"].as_array().unwrap();
        assert!(!data.is_empty());
        // Should contain our virtual model
        let has_virtual = data.iter().any(|m| m["id"] == "my-model");
        assert!(has_virtual);
    }

    #[test]
    fn test_model_publish_controls_visibility() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());

        // Publish one physical model
        state
            .model_registry
            .set_published("llama3:8b", crate::config::AiProvider::Ollama, true);

        let models = vec![
            crate::models::ModelInfo {
                name: "llama3:8b".to_string(),
                provider: crate::config::AiProvider::Ollama,
                size: None,
                modified_at: None,
                capabilities: None,
            },
            crate::models::ModelInfo {
                name: "mistral:7b".to_string(),
                provider: crate::config::AiProvider::Ollama,
                size: None,
                modified_at: None,
                capabilities: None,
            },
        ];

        let visible = state.model_registry.list_client_visible(&models);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, "llama3:8b");
    }

    // ── v31 Phase 6: Admin Endpoint Tests ───────────────────────────────

    #[tokio::test]
    async fn test_admin_create_virtual_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let req = CreateVirtualModelRequest {
            name: "test-model".to_string(),
            description: "A test model".to_string(),
            base_model: "llama3:8b".to_string(),
            base_provider: None,
            enrichment: None,
            profile: None,
            system_prompt: Some("Be helpful.".to_string()),
            published: Some(true),
            tags: Some(vec!["test".to_string()]),
        };
        let result = admin_create_virtual_model(State(state.clone()), Json(req)).await;
        assert!(result.is_ok());
        let Json(resp) = result.unwrap();
        assert_eq!(resp["created"], "test-model");

        // Verify it exists
        assert!(state.model_registry.get_virtual("test-model").is_some());
    }

    #[tokio::test]
    async fn test_admin_create_duplicate_virtual_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let req = CreateVirtualModelRequest {
            name: "dup".to_string(),
            description: "First".to_string(),
            base_model: "llama3:8b".to_string(),
            base_provider: None,
            enrichment: None,
            profile: None,
            system_prompt: None,
            published: None,
            tags: None,
        };
        let _ = admin_create_virtual_model(State(state.clone()), Json(req))
            .await
            .unwrap();

        let req2 = CreateVirtualModelRequest {
            name: "dup".to_string(),
            description: "Second".to_string(),
            base_model: "gpt-4o".to_string(),
            base_provider: None,
            enrichment: None,
            profile: None,
            system_prompt: None,
            published: None,
            tags: None,
        };
        let result = admin_create_virtual_model(State(state), Json(req2)).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_admin_list_virtual_models() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        state
            .model_registry
            .register_virtual(crate::virtual_model::VirtualModel {
                name: "m1".to_string(),
                description: "M1".to_string(),
                base_model: "llama3:8b".to_string(),
                base_provider: None,
                enrichment: EnrichmentConfig::default(),
                profile: None,
                system_prompt: None,
                published: true,
                created_at: 0,
                tags: vec![],
            })
            .unwrap();

        let Json(resp) = admin_list_virtual_models(State(state)).await;
        let models = resp["virtual_models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
    }

    #[tokio::test]
    async fn test_admin_get_virtual_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        state
            .model_registry
            .register_virtual(crate::virtual_model::VirtualModel {
                name: "my-model".to_string(),
                description: "Test".to_string(),
                base_model: "llama3:8b".to_string(),
                base_provider: None,
                enrichment: EnrichmentConfig::default(),
                profile: None,
                system_prompt: None,
                published: true,
                created_at: 0,
                tags: vec![],
            })
            .unwrap();

        let result = admin_get_virtual_model(State(state), Path("my-model".to_string())).await;
        assert!(result.is_ok());
        let Json(resp) = result.unwrap();
        assert_eq!(resp["name"], "my-model");
    }

    #[tokio::test]
    async fn test_admin_get_virtual_model_not_found() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let result = admin_get_virtual_model(State(state), Path("nope".to_string())).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_admin_delete_virtual_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        state
            .model_registry
            .register_virtual(crate::virtual_model::VirtualModel {
                name: "del-me".to_string(),
                description: "Delete me".to_string(),
                base_model: "llama3:8b".to_string(),
                base_provider: None,
                enrichment: EnrichmentConfig::default(),
                profile: None,
                system_prompt: None,
                published: false,
                created_at: 0,
                tags: vec![],
            })
            .unwrap();

        let result =
            admin_delete_virtual_model(State(state.clone()), Path("del-me".to_string())).await;
        assert!(result.is_ok());
        assert!(state.model_registry.get_virtual("del-me").is_none());
    }

    #[tokio::test]
    async fn test_admin_delete_virtual_model_not_found() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let result = admin_delete_virtual_model(State(state), Path("nope".to_string())).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_admin_publish_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let Json(resp) =
            admin_publish_model(State(state.clone()), Path("llama3:8b".to_string()), None).await;
        assert_eq!(resp["published"], "llama3:8b");
        assert!(state.model_registry.is_published("llama3:8b"));
    }

    #[tokio::test]
    async fn test_admin_unpublish_model() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        state
            .model_registry
            .set_published("llama3:8b", crate::config::AiProvider::Ollama, true);
        assert!(state.model_registry.is_published("llama3:8b"));

        let Json(resp) =
            admin_unpublish_model(State(state.clone()), Path("llama3:8b".to_string())).await;
        assert_eq!(resp["unpublished"], "llama3:8b");
        assert!(!state.model_registry.is_published("llama3:8b"));
    }

    #[tokio::test]
    async fn test_admin_list_models() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());

        // Add a virtual model
        state
            .model_registry
            .register_virtual(crate::virtual_model::VirtualModel {
                name: "v1".to_string(),
                description: "V1".to_string(),
                base_model: "llama3:8b".to_string(),
                base_provider: None,
                enrichment: EnrichmentConfig::default(),
                profile: None,
                system_prompt: None,
                published: true,
                created_at: 0,
                tags: vec![],
            })
            .unwrap();

        let Json(resp) = admin_list_models(State(state)).await;
        assert!(resp["physical"].is_array());
        assert!(resp["virtual"].is_array());
        let virtuals = resp["virtual"].as_array().unwrap();
        assert_eq!(virtuals.len(), 1);
        assert_eq!(virtuals[0]["name"], "v1");
    }

    #[tokio::test]
    async fn test_admin_publish_with_display_name() {
        let config = ServerConfig::default();
        let state = build_app_state(config, AiAssistant::new());
        let req = PublishModelRequest {
            provider: Some(crate::config::AiProvider::Ollama),
            display_name: Some("My Llama".to_string()),
        };
        let _ = admin_publish_model(
            State(state.clone()),
            Path("llama3:8b".to_string()),
            Some(Json(req)),
        )
        .await;

        let info = state.model_registry.get_published("llama3:8b").unwrap();
        assert_eq!(info.display_name, Some("My Llama".to_string()));
    }

    #[cfg(feature = "eval")]
    #[tokio::test]
    async fn the_gates_of_the_configuration_are_the_ones_that_check() {
        let gates = r#"{"enrichment": {"quality_gates": [
            {"name": "ours", "metric": "citation_coverage", "threshold": 0.9, "action": "fail"}
        ]}}"#;
        let scores = serde_json::json!({ "citation_coverage": 0.5, "confidence": 0.0 });
        for (config, passed) in [("{}", None), (gates, Some(false))] {
            let config: ServerConfig = serde_json::from_str(config).unwrap();
            let state = AxumServer::new(config).state();
            let mcp = state.mcp_server.clone();
            let shown = verify_config_handler(State(state.clone())).await.unwrap().0;
            assert_eq!(shown["quality_gates_enabled"], passed.is_some());
            let said = quality_check_handler(State(state), Json(scores.clone())).await;
            assert_eq!(said.ok().map(|said| said.0["passed"] == true), passed);
            let ask = serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": { "name": "run_quality_gates", "arguments": scores } });
            let said = mcp
                .unwrap()
                .read()
                .unwrap()
                .handle_message(&ask.to_string());
            // Without ours, the usual ones ask for confidence and not for citations
            let name = if passed.is_some() {
                "ours"
            } else {
                "min-confidence"
            };
            assert!(format!("{said:?}").contains(name), "{said:?}");
        }
        for wrong in [
            r#"{"name": "x", "metric": "beauty", "threshold": 0.5}"#,
            r#"{"name": "x", "metric": "confidence", "threshold": 5}"#,
        ] {
            assert!(serde_json::from_str::<crate::quality_gates::QualityGate>(wrong).is_err());
        }
    }
}
