//! MCP JSON-RPC Batching.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::types::McpError;

/// A standalone JSON-RPC 2.0 request used within batch operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: serde_json::Value,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

impl JsonRpcRequest {
    pub fn new(id: serde_json::Value, method: &str) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.to_string(),
            params: None,
        }
    }

    pub fn with_params(mut self, params: serde_json::Value) -> Self {
        self.params = Some(params);
        self
    }
}

/// A standalone JSON-RPC 2.0 response used within batch operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<McpError>,
}

impl JsonRpcResponse {
    pub fn success(id: serde_json::Value, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn error(id: serde_json::Value, error: McpError) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Configuration for a batch of JSON-RPC requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchConfig {
    pub max_batch_size: usize,
    /// Whether [`BatchExecutor::execute`] runs all the requests at the same time,
    /// or one after another.
    pub parallel_execution: bool,
    /// How long a request of [`BatchExecutor::execute`] may take. The answer to one
    /// that takes longer is an error. Its function is not stopped.
    pub timeout_per_request_ms: u64,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 50,
            parallel_execution: true,
            timeout_per_request_ms: 30_000,
        }
    }
}

/// A batch of JSON-RPC requests with associated configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchRequest {
    pub requests: Vec<JsonRpcRequest>,
    pub config: BatchConfig,
}

/// The aggregated result of executing a batch of JSON-RPC requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchResponse {
    pub responses: Vec<JsonRpcResponse>,
    pub total_duration_ms: u64,
    pub errors: usize,
}

/// Executor that validates, creates, and correlates JSON-RPC batches.
pub struct BatchExecutor {
    config: BatchConfig,
}

impl BatchExecutor {
    /// Create a `BatchExecutor` with the given configuration.
    pub fn new(config: BatchConfig) -> Self {
        Self { config }
    }

    /// Create a `BatchExecutor` using `BatchConfig::default()`.
    pub fn with_defaults() -> Self {
        Self {
            config: BatchConfig::default(),
        }
    }

    /// Validate that a batch meets the configured constraints.
    ///
    /// Returns `Err` if the batch is empty or exceeds `max_batch_size`.
    pub fn validate_batch(&self, batch: &BatchRequest) -> Result<(), String> {
        if batch.requests.is_empty() {
            return Err("Batch must contain at least one request".to_string());
        }
        if batch.requests.len() > self.config.max_batch_size {
            return Err(format!(
                "Batch size {} exceeds maximum of {}",
                batch.requests.len(),
                self.config.max_batch_size
            ));
        }
        Ok(())
    }

    /// Package a list of requests into a `BatchRequest` using the executor's config.
    pub fn create_batch(&self, requests: Vec<JsonRpcRequest>) -> BatchRequest {
        BatchRequest {
            requests,
            config: self.config.clone(),
        }
    }

    /// Run each request of a batch with `handler`, as the configuration of the batch
    /// says. The responses are in the order of the requests.
    ///
    /// Returns `Err`, and runs nothing, if the batch is not valid.
    pub fn execute<F>(&self, batch: &BatchRequest, handler: F) -> Result<BatchResponse, String>
    where
        F: Fn(&JsonRpcRequest) -> Result<serde_json::Value, McpError> + Send + Sync + 'static,
    {
        self.validate_batch(batch)?;
        let start = Instant::now();
        let limit = Duration::from_millis(batch.config.timeout_per_request_ms);
        let handler = Arc::new(handler);
        let run = |request: &JsonRpcRequest| {
            let (done, answer) = mpsc::channel();
            let (handler, request) = (Arc::clone(&handler), request.clone());
            std::thread::spawn(move || {
                // Nobody listens if it took too long
                let _ = done.send(handler(&request));
            });
            (Instant::now(), answer)
        };
        type Running = (Instant, mpsc::Receiver<Result<serde_json::Value, McpError>>);
        let finish = |id: &serde_json::Value, (started, answer): Running| {
            let left = limit.saturating_sub(started.elapsed());
            let result = answer.recv_timeout(left).unwrap_or_else(|e| {
                Err(McpError::internal_error(&match e {
                    RecvTimeoutError::Timeout => format!("no answer in {limit:?}"),
                    RecvTimeoutError::Disconnected => "the request broke its handler".to_string(),
                }))
            });
            match result {
                Ok(value) => JsonRpcResponse::success(id.clone(), value),
                Err(error) => JsonRpcResponse::error(id.clone(), error),
            }
        };
        let responses: Vec<JsonRpcResponse> = if batch.config.parallel_execution {
            let running: Vec<Running> = batch.requests.iter().map(run).collect();
            let ids = batch.requests.iter().map(|r| &r.id);
            ids.zip(running).map(|(id, r)| finish(id, r)).collect()
        } else {
            let requests = batch.requests.iter();
            requests.map(|r| finish(&r.id, run(r))).collect()
        };
        Ok(BatchResponse {
            errors: responses.iter().filter(|r| r.error.is_some()).count(),
            responses,
            total_duration_ms: start.elapsed().as_millis() as u64,
        })
    }

    /// Correlate a list of responses to the original batch, computing summary stats.
    ///
    /// Responses are matched to requests by their JSON-RPC `id` field. Any response
    /// whose `error` field is `Some` is counted as an error.
    pub fn correlate_responses(
        &self,
        batch: &BatchRequest,
        responses: Vec<JsonRpcResponse>,
    ) -> BatchResponse {
        // Build a set of request IDs for correlation
        let request_ids: std::collections::HashSet<String> =
            batch.requests.iter().map(|r| r.id.to_string()).collect();

        // Filter to only responses whose id matches a request in the batch
        let correlated: Vec<JsonRpcResponse> = responses
            .into_iter()
            .filter(|r| request_ids.contains(&r.id.to_string()))
            .collect();

        let errors = correlated.iter().filter(|r| r.error.is_some()).count();

        BatchResponse {
            responses: correlated,
            total_duration_ms: 0, // Caller should set real timing
            errors,
        }
    }

    /// Access the executor's configuration.
    pub fn config(&self) -> &BatchConfig {
        &self.config
    }
}

#[cfg(test)]
mod execution {
    use super::*;
    use serde_json::json;
    use std::sync::Barrier;

    fn batch(parallel: bool, millis: u64, methods: &[&str]) -> (BatchExecutor, BatchRequest) {
        let executor = BatchExecutor::new(BatchConfig {
            max_batch_size: 3,
            parallel_execution: parallel,
            timeout_per_request_ms: millis,
        });
        let requests = methods.iter().enumerate();
        let requests = requests
            .map(|(i, m)| JsonRpcRequest::new(json!(i), m))
            .collect();
        let batch = executor.create_batch(requests);
        (executor, batch)
    }

    #[test]
    fn the_requests_of_a_batch_run_together_if_it_says_so() {
        // Each of them waits for the other one
        let run = |parallel: bool, millis: u64| {
            let (executor, batch) = batch(parallel, millis, &["a", "b"]);
            let both = Barrier::new(2);
            let handler = move |request: &JsonRpcRequest| {
                both.wait();
                Ok(json!(request.method))
            };
            executor.execute(&batch, handler).unwrap()
        };
        let together = run(true, 20_000);
        assert_eq!(together.errors, 0);
        assert_eq!(together.responses[1].result, Some(json!("b")));
        // One after another, the first one never finds the second
        let first = &run(false, 50).responses[0];
        assert!(first
            .error
            .as_ref()
            .unwrap()
            .message
            .contains("no answer in 50ms"));
    }

    #[test]
    fn a_batch_says_what_failed_and_refuses_what_is_too_big() {
        let (executor, small) = batch(false, 20_000, &["good", "bad", "panics"]);
        let handler = |request: &JsonRpcRequest| match request.method.as_str() {
            "good" => Ok(json!(1)),
            "bad" => Err(McpError::method_not_found("bad")),
            _ => panic!("on purpose"),
        };
        let answers = executor.execute(&small, handler).unwrap();
        assert_eq!((answers.responses.len(), answers.errors), (3, 2));
        assert_eq!(answers.responses[1].error.as_ref().unwrap().code, -32601);
        let (executor, big) = batch(false, 1, &["a", "b", "c", "d"]);
        assert!(executor.execute(&big, |_| Ok(json!(1))).is_err());
    }
}
