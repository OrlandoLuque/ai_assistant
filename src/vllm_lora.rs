//! V103.1: vLLM LoRA hot-swap client.
//!
//! vLLM launched with `--enable-lora` exposes two endpoints to mount and
//! unmount LoRA adapters without restarting the engine:
//!
//! - `POST /v1/load_lora_adapter` — body `{"lora_name": "...", "lora_path": "..."}`
//! - `POST /v1/unload_lora_adapter` — body `{"lora_name": "..."}`
//!
//! After a successful load, the adapter appears in `/v1/models` with the
//! supplied `lora_name` as its `id` and the base model as its `parent`. Use
//! that `lora_name` as the `model` field in chat/completions requests to
//! route inference through the adapter.
//!
//! This module is a thin JSON-over-HTTP client — no caching, no retries
//! beyond the single call. Detect whether LoRA is enabled via
//! [`crate::vllm_capability::VLlmCapability::supports_lora`] first.

use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use serde::{Deserialize, Serialize};

/// Request body for `POST /v1/load_lora_adapter`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadLoraRequest {
    /// Name to register the adapter under. Used as the `model` field in
    /// subsequent chat/completions requests.
    pub lora_name: String,
    /// Absolute path (or HuggingFace repo) to the adapter weights. Must be
    /// reachable from the vLLM process (inside the container if Dockerised).
    pub lora_path: String,
}

/// Request body for `POST /v1/unload_lora_adapter`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnloadLoraRequest {
    /// Name previously registered via [`LoadLoraRequest`].
    pub lora_name: String,
}

/// Load a LoRA adapter into a running vLLM server.
///
/// `base_url` is the vLLM root (e.g. `http://localhost:8000`). Returns
/// `Err` if the server cannot be reached or answers something that is not a
/// 2xx, with what it says: vLLM explains there that runtime loading is off, or
/// that the adapter does not fit the model.
pub fn load_lora_adapter(base_url: &str, lora_name: &str, lora_path: &str) -> Result<(), String> {
    load_lora_adapter_with(&UreqClient, base_url, lora_name, lora_path)
}

/// [`load_lora_adapter`] over another transport.
pub fn load_lora_adapter_with(
    client: &dyn HttpClient,
    base_url: &str,
    lora_name: &str,
    lora_path: &str,
) -> Result<(), String> {
    let body = LoadLoraRequest {
        lora_name: lora_name.to_string(),
        lora_path: lora_path.to_string(),
    };
    order(client, base_url, "load_lora_adapter", &body, 60)
}

/// Unload a previously loaded LoRA adapter.
pub fn unload_lora_adapter(base_url: &str, lora_name: &str) -> Result<(), String> {
    unload_lora_adapter_with(&UreqClient, base_url, lora_name)
}

/// [`unload_lora_adapter`] over another transport.
pub fn unload_lora_adapter_with(
    client: &dyn HttpClient,
    base_url: &str,
    lora_name: &str,
) -> Result<(), String> {
    let body = UnloadLoraRequest {
        lora_name: lora_name.to_string(),
    };
    order(client, base_url, "unload_lora_adapter", &body, 30)
}

/// The answer to these is text and not JSON, so only its status is looked at.
fn order(
    client: &dyn HttpClient,
    base_url: &str,
    what: &str,
    body: &impl Serialize,
    seconds: u64,
) -> Result<(), String> {
    let url = format!("{}/v1/{what}", base_url.trim_end_matches('/'));
    let asked = || {
        let request = HttpRequest::post_json(&url, &serde_json::to_value(body)?)?;
        let request = request.timeout(std::time::Duration::from_secs(seconds));
        client.send(&request)?.error_for_status()
    };
    asked().map_err(|e: anyhow::Error| format!("POST {url}: {e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::CannedHttpClient;

    #[test]
    fn a_refusal_says_why_and_a_text_answer_is_enough() {
        let fine = CannedHttpClient::new(200, "Success: LoRA adapter 'a' added");
        load_lora_adapter_with(&fine, "http://v:8000/", "a", "/a").unwrap();
        assert_eq!(fine.seen().url, "http://v:8000/v1/load_lora_adapter");
        unload_lora_adapter_with(&fine, "http://v:8000", "a").unwrap();
        assert_eq!(fine.seen().url, "http://v:8000/v1/unload_lora_adapter");
        let refusing = CannedHttpClient::new(400, "runtime LoRA updating is not enabled");
        let error = load_lora_adapter_with(&refusing, "http://v", "a", "/a").unwrap_err();
        assert!(error.contains("not enabled"), "{error}");
    }

    #[test]
    fn load_lora_request_serializes_expected_fields() {
        let req = LoadLoraRequest {
            lora_name: "math-tutor".into(),
            lora_path: "/models/math-tutor-lora".into(),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["lora_name"], "math-tutor");
        assert_eq!(json["lora_path"], "/models/math-tutor-lora");
    }

    #[test]
    fn unload_lora_request_serializes_expected_fields() {
        let req = UnloadLoraRequest {
            lora_name: "math-tutor".into(),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["lora_name"], "math-tutor");
        assert_eq!(json.as_object().unwrap().len(), 1);
    }

    #[test]
    fn load_returns_err_when_server_unreachable() {
        let res = load_lora_adapter("http://127.0.0.1:1", "x", "/tmp/x");
        assert!(res.is_err());
    }

    #[test]
    fn unload_returns_err_when_server_unreachable() {
        let res = unload_lora_adapter("http://127.0.0.1:1", "x");
        assert!(res.is_err());
    }
}
