//! Home Assistant, over its REST API.

use super::backend::{
    validate_backend_url, validate_domain, validate_entity_id, validate_service_name, DeviceState,
    HomeBackend, HomeConfig,
};
use crate::http_client::{HttpClient, HttpRequest, UnverifiedTlsClient, UreqClient};

/// Home Assistant REST API backend.
pub struct HomeAssistantBackend {
    base_url: String,
    token: String,
    timeout_secs: u64,
    verify_ssl: bool,
}

impl HomeAssistantBackend {
    /// The server at `base_url`, with its long-lived access token.
    ///
    /// # Errors
    ///
    /// If the address is one of those [`validate_backend_url`] refuses.
    pub fn new(config: &HomeConfig) -> Result<Self, String> {
        validate_backend_url(&config.base_url)?;
        Ok(Self {
            base_url: config.base_url.trim_end_matches('/').to_string(),
            token: config.token.clone(),
            timeout_secs: config.timeout_secs,
            verify_ssl: config.verify_ssl,
        })
    }

    fn get(&self, path: &str) -> Result<serde_json::Value, String> {
        self.send(HttpRequest::get(format!("{}{}", self.base_url, path)))
    }

    fn post(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
        let request = HttpRequest::post_json(format!("{}{}", self.base_url, path), body);
        self.send(request.map_err(|e| format!("JSON error: {e:#}"))?)
    }

    fn send(&self, request: HttpRequest) -> Result<serde_json::Value, String> {
        let request = request
            .header("Authorization", format!("Bearer {}", self.token))
            .timeout(std::time::Duration::from_secs(self.timeout_secs));
        let client: &dyn HttpClient = match self.verify_ssl {
            true => &UreqClient,
            false => &UnverifiedTlsClient,
        };
        let read = client.send(&request).and_then(|response| {
            response.error_for_status()?;
            response.json()
        });
        read.map_err(|e| format!("HTTP {} error: {e:#}", request.method.as_str()))
    }

    fn parse_state(item: &serde_json::Value) -> DeviceState {
        DeviceState {
            entity_id: item
                .get("entity_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            name: item
                .get("attributes")
                .and_then(|a| a.get("friendly_name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            state: item
                .get("state")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            attributes: item
                .get("attributes")
                .cloned()
                .unwrap_or(serde_json::json!({})),
            last_changed: item
                .get("last_changed")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        }
    }
}

impl HomeBackend for HomeAssistantBackend {
    fn list_devices(&self, domain: Option<&str>) -> Result<Vec<DeviceState>, String> {
        let states = self.get("/api/states")?;
        let arr = states
            .as_array()
            .ok_or("Expected JSON array from /api/states")?;
        let devices: Vec<DeviceState> = arr
            .iter()
            .filter(|item| {
                if let Some(d) = domain {
                    item.get("entity_id")
                        .and_then(|v| v.as_str())
                        .map(|id| id.starts_with(&format!("{}.", d)))
                        .unwrap_or(false)
                } else {
                    true
                }
            })
            .map(Self::parse_state)
            .collect();
        Ok(devices)
    }

    fn get_device(&self, entity_id: &str) -> Result<DeviceState, String> {
        validate_entity_id(entity_id)?;
        let path = format!("/api/states/{}", entity_id);
        let item = self.get(&path)?;
        if item.get("entity_id").is_none() {
            return Err(format!("Device not found: {}", entity_id));
        }
        Ok(Self::parse_state(&item))
    }

    fn call_service(
        &self,
        domain: &str,
        service: &str,
        entity_id: &str,
        data: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        validate_entity_id(entity_id)?;
        validate_domain(domain)?;
        validate_service_name(service)?;

        let path = format!("/api/services/{}/{}", domain, service);
        let mut body = data.cloned().unwrap_or(serde_json::json!({}));
        if let Some(obj) = body.as_object_mut() {
            obj.insert("entity_id".into(), serde_json::json!(entity_id));
        }
        self.post(&path, &body)
    }

    fn list_scenes(&self) -> Result<Vec<DeviceState>, String> {
        self.list_devices(Some("scene"))
    }

    fn list_automations(&self) -> Result<Vec<DeviceState>, String> {
        self.list_devices(Some("automation"))
    }
}
