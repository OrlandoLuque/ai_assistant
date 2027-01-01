//! HomeBackend trait and shared types for home automation backends.

use serde::{Deserialize, Serialize};

/// State of a home automation device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceState {
    /// Entity ID (e.g., "light.living_room", "climate.bedroom").
    pub entity_id: String,
    /// Friendly name.
    pub name: String,
    /// Current state ("on", "off", "25.3", "heating", "idle", etc.).
    pub state: String,
    /// Device-specific attributes (brightness, color_temp, temperature, etc.).
    pub attributes: serde_json::Value,
    /// Last state change timestamp (ISO 8601).
    pub last_changed: String,
}

/// Configuration for a home automation backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct HomeConfig {
    /// What [`HomeConfig::open`] opens: `home_assistant`, `openhab` or `mqtt`.
    pub backend_type: String,
    /// The address of the server, or of the MQTT broker.
    pub base_url: String,
    /// Access token, for Home Assistant and OpenHAB.
    #[serde(skip_serializing)]
    pub token: String,
    /// Verify the server's certificate. Off, anyone on the way can pass for it
    /// and get the token.
    pub verify_ssl: bool,
    /// HTTP timeout in seconds.
    pub timeout_secs: u64,
}

with_setters!(HomeConfig {
    with_backend_type -> backend_type: String,
    with_base_url -> base_url: String,
    with_token -> token: String,
    with_verify_ssl -> verify_ssl: bool,
    with_timeout_secs -> timeout_secs: u64,
});

impl Default for HomeConfig {
    fn default() -> Self {
        Self {
            backend_type: "home_assistant".into(),
            base_url: "http://homeassistant.local:8123".into(),
            token: String::new(),
            verify_ssl: true,
            timeout_secs: 10,
        }
    }
}

impl HomeConfig {
    /// The settings of the environment, for the servers: `AI_HOME_URL`, and with it
    /// `AI_HOME_TYPE` (`home_assistant` if it is not there) and `AI_HOME_TOKEN`.
    /// `None` without the address: there is no house to guess.
    pub fn from_env() -> Option<Self> {
        Self::from_vars(|name| std::env::var(name).ok())
    }

    fn from_vars(var: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let said = |name| var(name).filter(|value| !value.trim().is_empty());
        let mut config = Self::default().with_base_url(said("AI_HOME_URL")?);
        if let Some(kind) = said("AI_HOME_TYPE") {
            config.backend_type = kind;
        }
        config.token = said("AI_HOME_TOKEN").unwrap_or_default();
        Some(config)
    }

    /// The backend that `backend_type` says, with the rest of the settings.
    ///
    /// # Errors
    ///
    /// If there is no such type, or it cannot do what is set here: MQTT does not
    /// use a token, and only speaks `mqtt://`, without encryption. For the rest of its
    /// settings, and for CoAP, whose devices are registered one by one, make the
    /// backend itself.
    pub fn open(&self) -> Result<Box<dyn HomeBackend>, String> {
        match self.backend_type.as_str() {
            "home_assistant" => Ok(Box::new(super::HomeAssistantBackend::new(self)?)),
            "openhab" => {
                let token = Some(self.token.clone()).filter(|token| !token.is_empty());
                let config = super::OpenHabConfig::default()
                    .with_base_url(self.base_url.clone())
                    .with_api_token(token)
                    .with_timeout_secs(self.timeout_secs)
                    .with_verify_ssl(self.verify_ssl);
                Ok(Box::new(super::OpenHabBackend::new(config)?))
            }
            "mqtt" | "mqtt_bridge" => {
                let plain = self.base_url.starts_with("mqtt://");
                if !self.token.is_empty() || !plain {
                    return Err(
                        "MQTT takes its login from MqttConfig, not a token, and only speaks \
                                mqtt://, which is not encrypted"
                            .to_string(),
                    );
                }
                let config = super::MqttConfig::default()
                    .with_broker_url(self.base_url.clone())
                    .with_use_tls(false)
                    .with_allow_insecure_mqtt(true);
                Ok(Box::new(super::MqttHomeBackend::new(config)?))
            }
            other => Err(format!(
                "no home backend '{other}': home_assistant, openhab or mqtt"
            )),
        }
    }
}

/// Abstraction over home automation platforms. Calls may come from several
/// threads at once: a backend with state of its own locks it itself.
pub trait HomeBackend: Send + Sync {
    /// List all devices, or those of a domain: light, switch, sensor, climate,
    /// cover, media_player, fan, lock, scene, automation, binary_sensor...
    fn list_devices(&self, domain: Option<&str>) -> Result<Vec<DeviceState>, String>;
    /// The state of one device.
    fn get_device(&self, entity_id: &str) -> Result<DeviceState, String>;
    /// Call a service («turn_on», «set_temperature») of a domain («light») on a
    /// device, with the data of that service, if any (brightness, temperature).
    fn call_service(
        &self,
        domain: &str,
        service: &str,
        entity_id: &str,
        data: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, String>;
    /// List the scenes.
    fn list_scenes(&self) -> Result<Vec<DeviceState>, String>;
    /// List the automations.
    fn list_automations(&self) -> Result<Vec<DeviceState>, String>;
}

// ============================================================================
// Validation (shared security helpers)
// ============================================================================

pub fn validate_entity_id(entity_id: &str) -> Result<(), String> {
    if !entity_id.contains('.') {
        return Err(format!(
            "Invalid entity_id '{}': expected 'domain.name'",
            entity_id
        ));
    }
    if entity_id.contains("..") || entity_id.contains('/') || entity_id.contains('\\') {
        return Err("Invalid entity_id: path traversal characters".into());
    }
    if entity_id.len() > 256 {
        return Err("Entity ID too long".into());
    }
    Ok(())
}

pub fn validate_domain(domain: &str) -> Result<(), String> {
    if domain.is_empty() || domain.len() > 64 {
        return Err("Invalid domain length".into());
    }
    if !domain
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!(
            "Invalid domain '{}': alphanumeric and underscore only",
            domain
        ));
    }
    Ok(())
}

pub fn validate_service_name(service: &str) -> Result<(), String> {
    if service.is_empty() || service.len() > 64 {
        return Err("Invalid service name length".into());
    }
    if !service
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!(
            "Invalid service '{}': alphanumeric and underscore only",
            service
        ));
    }
    Ok(())
}

pub fn extract_domain(entity_id: &str) -> Result<String, String> {
    validate_entity_id(entity_id)?;
    entity_id
        .split('.')
        .next()
        .map(|s| s.to_string())
        .ok_or_else(|| format!("Cannot extract domain from '{}'", entity_id))
}

/// Validate a broker/service URL for SSRF.
///
/// Home hubs legitimately live on the LAN, so — unlike the general
/// [`crate::ssrf`] guard — private/loopback ranges are intentionally NOT
/// blocked here. Only cloud-metadata endpoints are denied, including the
/// non-AWS/GCP ones (Alibaba, Oracle) and integer-encoded IP forms that the
/// old substring check missed (e.g. `http://2852039166/` == 169.254.169.254).
pub fn validate_backend_url(url: &str) -> Result<(), String> {
    let lower = url.to_lowercase();
    // Metadata hostnames.
    if lower.contains("metadata.google") {
        return Err("Blocked: SSRF target (metadata endpoint)".into());
    }
    // Resolve the host — decoding encoded-IP forms — and block metadata IPs.
    if let Some(host) = crate::ssrf::extract_host(url) {
        if crate::ssrf::parse_host_ip(host).is_some_and(|ip| is_cloud_metadata_ip(&ip)) {
            return Err("Blocked: SSRF target (metadata endpoint)".into());
        }
    }
    // Literal fallback for hosts we cannot parse.
    if lower.contains("169.254.")
        || lower.contains("100.100.100.200")
        || lower.contains("192.0.0.192")
    {
        return Err("Blocked: SSRF target (metadata endpoint)".into());
    }
    Ok(())
}

/// True if `ip` is a well-known cloud instance-metadata address. Covers the
/// link-local range used by AWS/Azure/GCP/DigitalOcean plus the Alibaba and
/// Oracle OCI classic endpoints. Does **not** match general private ranges.
fn is_cloud_metadata_ip(ip: &std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            (o[0] == 169 && o[1] == 254) // 169.254.0.0/16 (169.254.169.254, ...)
                || o == [100, 100, 100, 200] // Alibaba Cloud
                || o == [192, 0, 0, 192] // Oracle OCI classic
        }
        std::net::IpAddr::V6(_) => false,
    }
}

#[cfg(test)]
mod backend_url_tests {
    use super::validate_backend_url;

    #[test]
    fn blocks_cloud_metadata_including_encoded_and_non_aws() {
        // AWS/Azure/GCP link-local metadata, literal and integer-encoded.
        assert!(validate_backend_url("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(validate_backend_url("http://2852039166/latest/meta-data/").is_err());
        assert!(validate_backend_url("http://metadata.google.internal/").is_err());
        // Non-AWS/GCP metadata endpoints the old substring check missed.
        assert!(validate_backend_url("http://100.100.100.200/").is_err()); // Alibaba
        assert!(validate_backend_url("http://192.0.0.192/").is_err()); // Oracle
    }

    #[test]
    fn allows_lan_hosts() {
        // Home hubs live on the LAN — private ranges must NOT be blocked here.
        assert!(validate_backend_url("http://192.168.1.50:8123/").is_ok());
        assert!(validate_backend_url("http://10.0.0.5/").is_ok());
        assert!(validate_backend_url("http://homeassistant.local:8123/").is_ok());
        assert!(validate_backend_url("https://api.example.com/").is_ok());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_an_address_there_is_no_house() {
        let from = |vars: &[(&str, &str)]| {
            HomeConfig::from_vars(|name| {
                let found = vars.iter().find(|(n, _)| *n == name);
                found.map(|(_, value)| value.to_string())
            })
        };
        assert!(from(&[("AI_HOME_TOKEN", "t")]).is_none());
        assert!(from(&[("AI_HOME_URL", " ")]).is_none());
        let url = ("AI_HOME_URL", "http://h");
        let plain = from(&[url]).unwrap();
        assert_eq!(
            (plain.backend_type.as_str(), plain.token.as_str()),
            ("home_assistant", "")
        );
        let all = from(&[url, ("AI_HOME_TYPE", "openhab"), ("AI_HOME_TOKEN", "t")]).unwrap();
        let said = (
            all.base_url.as_str(),
            all.backend_type.as_str(),
            all.token.as_str(),
        );
        assert_eq!(said, ("http://h", "openhab", "t"));
    }

    #[test]
    fn test_invalid_entity_id() {
        assert!(validate_entity_id("no_dot_here").is_err());
        assert!(validate_entity_id("light.living").is_ok());
        assert!(validate_entity_id("../../etc/passwd").is_err());
        assert!(validate_entity_id("light.a/b").is_err());
    }

    #[test]
    fn test_validate_domain() {
        assert!(validate_domain("light").is_ok());
        assert!(validate_domain("climate").is_ok());
        assert!(validate_domain("media_player").is_ok());
        assert!(validate_domain("").is_err());
        assert!(validate_domain("light;DROP TABLE").is_err());
    }

    #[test]
    fn test_validate_service_name() {
        assert!(validate_service_name("turn_on").is_ok());
        assert!(validate_service_name("set_temperature").is_ok());
        assert!(validate_service_name("").is_err());
        assert!(validate_service_name("turn_on; rm -rf /").is_err());
    }

    #[test]
    fn the_backend_that_was_said_is_the_one_opened() {
        let open = |kind: &str, url: &str| {
            let config = HomeConfig {
                backend_type: kind.to_string(),
                base_url: url.to_string(),
                timeout_secs: 5,
                ..Default::default()
            };
            config.open()
        };
        let refused = |kind: &str, url: &str| open(kind, url).err().unwrap_or_default();
        assert!(refused("generic_rest", "http://localhost").contains("openhab"));
        // There is no encryption in the MQTT of here: better now than at each order.
        assert!(refused("mqtt", "mqtts://localhost:8883").contains("mqtt://"));
        let list = r#"[{"friendly_name": "desk", "type": "Router"}]"#;
        let broker = super::super::mqtt_client::fake::Broker::start(
            0,
            vec![("zigbee2mqtt/bridge/devices", list)],
        );
        let house = open("mqtt", &broker.url).unwrap();
        assert_eq!(house.list_devices(None).unwrap()[0].name, "desk");
        let config = HomeConfig {
            backend_type: "mqtt".to_string(),
            base_url: broker.url.clone(),
            token: "t".to_string(),
            ..Default::default()
        };
        assert!(config.open().is_err(), "MQTT has no token");

        let metadata = refused("home_assistant", "http://2852039166");
        assert!(metadata.contains("Blocked"), "{metadata}");

        // The answer of a device of each: only the right one asks for it so.
        let asked = |kind: &str, answer: &str| {
            use std::io::{BufRead, BufReader, Write};
            let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", server.local_addr().unwrap());
            let answer = answer.to_string();
            let served = std::thread::spawn(move || {
                let (mut client, _) = server.accept().unwrap();
                let mut lines = BufReader::new(client.try_clone().unwrap()).lines();
                let first = lines.next().unwrap().unwrap();
                let _ = lines.find(|line| line.as_ref().is_ok_and(|l| l.is_empty()));
                let size = answer.len();
                write!(
                    client,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {size}\r\n\r\n{answer}"
                )
                .unwrap();
                first
            });
            let backend = open(kind, &url).unwrap();
            let listed = backend.list_devices(None);
            (served.join().unwrap(), listed.unwrap().len())
        };
        let (path, _) = asked("home_assistant", "[]");
        assert!(path.starts_with("GET /api/states "), "{path}");
        let (path, _) = asked("openhab", "[]");
        assert!(path.starts_with("GET /rest/items"), "{path}");
    }
}
