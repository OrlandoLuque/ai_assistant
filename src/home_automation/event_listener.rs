//! HomeEventListener — background event listener for device state changes.
//!
//! Connects to Home Assistant SSE, OpenHAB SSE, or MQTT subscriptions and keeps
//! the device state changes: [`HomeEventListenerManager::recent_changes`] has the
//! last ones, and [`HomeEventListenerManager::with_handler`] gets each as it comes.
//!
//! Each listener is a thread that connects again when the connection is lost.
//! Until V678 a subscription was written down and nobody listened.

use super::custom_device::{validate_custom_device, CustomDeviceDefinition, StateSource};
use super::mqtt_client::{Login, MqttConnection};
use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How many changes are kept for [`HomeEventListenerManager::recent_changes`].
const KEPT: usize = 1000;
/// A home that says nothing for this long is taken for gone, and connected again.
const SILENCE: Duration = Duration::from_secs(90);

/// Configuration for the event listener.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EventListenerConfig {
    /// Not read here: a listener starts when it is subscribed.
    pub auto_start: bool,
    /// Reconnect delay in milliseconds after disconnect.
    pub reconnect_delay_ms: u64,
    /// Max reconnection attempts before giving up (0 = infinite).
    pub max_reconnect_attempts: u32,
    /// What to keep: entity ids, where a `*` stands for anything (empty = all).
    pub entity_filter: Vec<String>,
}

with_setters!(EventListenerConfig {
    with_auto_start -> auto_start: bool,
    with_reconnect_delay_ms -> reconnect_delay_ms: u64,
    with_max_reconnect_attempts -> max_reconnect_attempts: u32,
    with_entity_filter -> entity_filter: Vec<String>,
});

impl Default for EventListenerConfig {
    fn default() -> Self {
        Self {
            auto_start: false,
            reconnect_delay_ms: 5000,
            max_reconnect_attempts: 0,
            entity_filter: Vec::new(),
        }
    }
}

/// Handle to a running event listener.
pub struct ListenerHandle {
    /// Unique listener ID.
    pub id: String,
    /// Source being listened to.
    pub source: ListenerSource,
    /// Cancellation flag.
    cancel: Arc<AtomicBool>,
    /// Whether the listener is currently connected.
    connected: Arc<AtomicBool>,
}

impl ListenerHandle {
    /// Create a new listener handle.
    pub fn new(id: String, source: ListenerSource) -> Self {
        Self {
            id,
            source,
            cancel: Arc::new(AtomicBool::new(false)),
            connected: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Cancel this listener.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Check if cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Check if connected.
    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    /// Get the cancellation token for sharing with background tasks.
    pub fn cancel_token(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// Get the connection status flag for sharing.
    pub fn connected_flag(&self) -> Arc<AtomicBool> {
        self.connected.clone()
    }
}

/// Source type for event listener.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ListenerSource {
    /// Home Assistant SSE stream.
    HomeAssistantSse { url: String, token: String },
    /// OpenHAB SSE stream.
    OpenHabSse { url: String },
    /// MQTT topic subscription.
    MqttSubscription {
        broker_url: String,
        topics: Vec<String>,
    },
}

impl std::fmt::Display for ListenerSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HomeAssistantSse { url, .. } => write!(f, "HA SSE: {}", url),
            Self::OpenHabSse { url } => write!(f, "OpenHAB SSE: {}", url),
            Self::MqttSubscription { broker_url, topics } => {
                write!(f, "MQTT: {} ({} topics)", broker_url, topics.len())
            }
        }
    }
}

type Handler = Arc<dyn Fn(&DeviceStateChange) + Send + Sync>;

/// Where the changes of every listener end.
#[derive(Clone, Default)]
struct Changes {
    kept: Arc<Mutex<VecDeque<DeviceStateChange>>>,
    handler: Option<Handler>,
    filter: Vec<String>,
}

impl Changes {
    fn add(&self, change: DeviceStateChange) {
        let wanted = |pattern: &String| matches(pattern, &change.entity_id);
        if !self.filter.is_empty() && !self.filter.iter().any(wanted) {
            return;
        }
        if let Some(handler) = &self.handler {
            handler(&change);
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() == KEPT {
            kept.pop_front();
        }
        kept.push_back(change);
    }
}

/// `light.*` and the like.
fn matches(pattern: &str, id: &str) -> bool {
    let mut parts = pattern.split('*');
    let Some(mut rest) = id.strip_prefix(parts.next().unwrap_or_default()) else {
        return false;
    };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else {
        return rest.is_empty();
    };
    for part in parts {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// Manages active event listeners.
pub struct HomeEventListenerManager {
    listeners: Vec<ListenerHandle>,
    config: EventListenerConfig,
    changes: Changes,
    http: Arc<dyn HttpClient>,
    devices: Vec<(CustomDeviceDefinition, Arc<AtomicBool>)>,
}

impl HomeEventListenerManager {
    pub fn new(config: EventListenerConfig) -> Self {
        let changes = Changes {
            filter: config.entity_filter.clone(),
            ..Changes::default()
        };
        Self {
            listeners: Vec::new(),
            config,
            changes,
            http: Arc::new(UreqClient),
            devices: Vec::new(),
        }
    }

    /// Calls `handler` with each change, from the thread of its listener. For the
    /// listeners that are started after this.
    pub fn with_handler(
        mut self,
        handler: impl Fn(&DeviceStateChange) + Send + Sync + 'static,
    ) -> Self {
        self.changes.handler = Some(Arc::new(handler));
        self
    }

    /// Reads through `http` instead of the network.
    pub fn with_http(mut self, http: Arc<dyn HttpClient>) -> Self {
        self.http = http;
        self
    }

    /// The last changes, oldest first. The thousand most recent are kept.
    pub fn recent_changes(&self) -> Vec<DeviceStateChange> {
        let kept = self.changes.kept.lock().unwrap_or_else(|e| e.into_inner());
        kept.iter().cloned().collect()
    }

    /// Start a new listener. Returns the listener ID.
    ///
    /// That the source is not there is not an error here: the listener keeps
    /// trying, as [`EventListenerConfig`] says, and [`Self::active_listeners`]
    /// tells whether it is connected.
    pub fn subscribe(&mut self, source: ListenerSource) -> Result<String, String> {
        // Validate source
        match &source {
            ListenerSource::HomeAssistantSse { url, .. } => {
                super::backend::validate_backend_url(url)?;
            }
            ListenerSource::OpenHabSse { url } => {
                super::backend::validate_backend_url(url)?;
            }
            ListenerSource::MqttSubscription { broker_url, topics } => {
                super::backend::validate_backend_url(broker_url)?;
                if broker_url.starts_with("mqtts://") {
                    return Err("MQTT over TLS is not available".to_string());
                }
                if topics.is_empty() {
                    return Err("there is no topic to listen to".to_string());
                }
                for topic in topics {
                    super::mqtt_backend::MqttHomeBackend::validate_topic(topic)?;
                }
            }
        }

        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = format!("listener-{}", NEXT.fetch_add(1, Ordering::Relaxed));
        let handle = ListenerHandle::new(id.clone(), source.clone());
        let (cancel, connected) = (handle.cancel_token(), handle.connected_flag());
        let (changes, http) = (self.changes.clone(), self.http.clone());
        let name = id.clone();
        let (delay, attempts) = (
            Duration::from_millis(self.config.reconnect_delay_ms),
            self.config.max_reconnect_attempts,
        );
        std::thread::Builder::new()
            .name(id.clone())
            .spawn(move || {
                let mut failed = 0;
                while !cancel.load(Ordering::SeqCst) {
                    let result = match &source {
                        ListenerSource::HomeAssistantSse { url, token } => {
                            let request = HttpRequest::get(url)
                                .header("Authorization", format!("Bearer {token}"));
                            let parse = parse_ha_state_changed;
                            read_sse(&*http, request, parse, &changes, &cancel, &connected)
                        }
                        ListenerSource::OpenHabSse { url } => {
                            let (request, parse) =
                                (HttpRequest::get(url), parse_openhab_state_changed);
                            read_sse(&*http, request, parse, &changes, &cancel, &connected)
                        }
                        ListenerSource::MqttSubscription { broker_url, topics } => {
                            read_mqtt(broker_url, topics, &name, &changes, &cancel, &connected)
                        }
                    };
                    // One that had connected starts to count again
                    let had_connected = connected.swap(false, Ordering::SeqCst);
                    failed = if had_connected { 1 } else { failed + 1 };
                    if let Err(e) = result {
                        log::warn!("{name}: {e}");
                    }
                    if attempts > 0 && failed > attempts {
                        log::warn!("{name}: gave up after {attempts} attempts");
                        cancel.store(true, Ordering::SeqCst);
                    }
                    sleep_unless(&cancel, delay);
                }
            })
            .map_err(|e| format!("the listener did not start: {e}"))?;

        self.listeners.push(handle);
        Ok(id)
    }

    /// Registers a device of one's own and starts to read its state, which
    /// arrives with the other changes.
    ///
    /// Only [`StateSource::RestPoll`] can be read from here: the other two need a
    /// broker or an HTTP route that the definition does not name. Those, the
    /// alerts and a command target are errors, because nothing would act on them.
    pub fn register_device(&mut self, device: CustomDeviceDefinition) -> Result<(), String> {
        validate_custom_device(&device)?;
        let (url, every) = match &device.state_source {
            StateSource::RestPoll { url, interval_secs } => {
                (url.clone(), Duration::from_secs(*interval_secs))
            }
            StateSource::MqttTopic(topic) => {
                return Err(format!(
                    "a device does not say which broker has {topic:?}: subscribe to it instead"
                ))
            }
            StateSource::WebhookInbound { .. } => {
                return Err("there is no HTTP route here to receive a webhook".to_string())
            }
        };
        if device.command_target.is_some() {
            return Err("nothing here sends commands to a custom device".to_string());
        }
        if !device.alerts.is_empty() {
            return Err("nothing here fires the alerts of a custom device".to_string());
        }
        self.unregister_device(&device.entity_id);
        if self.devices.len() >= super::custom_device::MAX_CUSTOM_DEVICES {
            return Err(format!("there are already {} devices", self.devices.len()));
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let (stop, http, changes) = (cancel.clone(), self.http.clone(), self.changes.clone());
        let id = device.entity_id.clone();
        let schema = device.attributes_schema.clone();
        std::thread::Builder::new()
            .name(format!("device-{id}"))
            .spawn(move || {
                let mut old = "unknown".to_string();
                while !stop.load(Ordering::SeqCst) {
                    match read_state(&*http, &url) {
                        Ok((new, attributes)) if new != old => {
                            let problems: Vec<String> = schema
                                .iter()
                                .flat_map(|schema| schema.problems_of(&attributes))
                                .map(|problem| problem.to_string())
                                .collect();
                            if !problems.is_empty() {
                                log::warn!("{id}: {}", problems.join("; "));
                            }
                            let change = DeviceStateChange {
                                entity_id: id.clone(),
                                old_state: std::mem::replace(&mut old, new.clone()),
                                new_state: new,
                                attributes,
                                problems,
                            };
                            changes.add(change);
                        }
                        Ok(_) => {}
                        Err(e) => log::warn!("{id}: {e}"),
                    }
                    sleep_unless(&stop, every);
                }
            })
            .map_err(|e| format!("the device is not being read: {e}"))?;
        self.devices.push((device, cancel));
        Ok(())
    }

    /// Stops reading a device. `false` if it was not registered.
    pub fn unregister_device(&mut self, entity_id: &str) -> bool {
        let before = self.devices.len();
        self.devices.retain(|(device, cancel)| {
            let stays = device.entity_id != entity_id;
            if !stays {
                cancel.store(true, Ordering::SeqCst);
            }
            stays
        });
        self.devices.len() < before
    }

    /// The devices registered with [`Self::register_device`].
    pub fn devices(&self) -> impl Iterator<Item = &CustomDeviceDefinition> {
        self.devices.iter().map(|(device, _)| device)
    }

    /// Stop a listener by ID.
    pub fn unsubscribe(&mut self, listener_id: &str) -> bool {
        if let Some(handle) = self.listeners.iter().find(|h| h.id == listener_id) {
            handle.cancel();
            true
        } else {
            false
        }
    }

    /// Stop all listeners.
    pub fn unsubscribe_all(&mut self) {
        for handle in &self.listeners {
            handle.cancel();
        }
    }

    /// List active listeners.
    pub fn active_listeners(&self) -> Vec<ListenerStatus> {
        self.listeners
            .iter()
            .filter(|h| !h.is_cancelled())
            .map(|h| ListenerStatus {
                id: h.id.clone(),
                source: h.source.to_string(),
                connected: h.is_connected(),
            })
            .collect()
    }

    /// Cleanup cancelled listeners.
    pub fn cleanup(&mut self) {
        self.listeners.retain(|h| !h.is_cancelled());
    }

    /// Get the listener config.
    pub fn config(&self) -> &EventListenerConfig {
        &self.config
    }
}

impl Drop for HomeEventListenerManager {
    fn drop(&mut self) {
        self.unsubscribe_all();
        for (_, cancel) in &self.devices {
            cancel.store(true, Ordering::SeqCst);
        }
    }
}

fn sleep_unless(cancel: &AtomicBool, time: Duration) {
    let until = Instant::now() + time;
    while !cancel.load(Ordering::SeqCst) {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        std::thread::sleep(left.min(Duration::from_millis(200)));
    }
}

/// Until the stream ends or the listener is cancelled.
fn read_sse(
    http: &dyn HttpClient,
    request: HttpRequest,
    parse: fn(&str) -> Option<DeviceStateChange>,
    changes: &Changes,
    cancel: &AtomicBool,
    connected: &AtomicBool,
) -> Result<(), String> {
    let request = request
        .header("Accept", "text/event-stream")
        // A day: what ends a stream is its silence
        .long_lived(Duration::from_secs(24 * 3600), SILENCE);
    let mut stream = http
        .send_streaming(&request)
        .map_err(|e| format!("{e:#}"))?;
    stream.error_for_status().map_err(|e| format!("{e:#}"))?;
    connected.store(true, Ordering::SeqCst);
    for line in BufReader::new(stream.body).lines() {
        if cancel.load(Ordering::SeqCst) {
            return Ok(());
        }
        let line = line.map_err(|e| e.to_string())?;
        if let Some(change) = line.strip_prefix("data:").and_then(|d| parse(d.trim())) {
            changes.add(change);
        }
    }
    Ok(())
}

fn read_mqtt(
    broker_url: &str,
    topics: &[String],
    client_id: &str,
    changes: &Changes,
    cancel: &AtomicBool,
    connected: &AtomicBool,
) -> Result<(), String> {
    let client_id = format!("ai_assistant_{}_{client_id}", std::process::id());
    let login = Login {
        client_id: &client_id,
        username: None,
        password: None,
        keepalive_secs: 60,
    };
    let mut connection = MqttConnection::open(broker_url, &login)?;
    connection.subscribe(topics)?;
    connected.store(true, Ordering::SeqCst);
    let mut last_states = std::collections::HashMap::new();
    let mut pinged = Instant::now();
    while !cancel.load(Ordering::SeqCst) {
        if let Some((topic, payload)) = connection.next_message(Duration::from_millis(500))? {
            let (new_state, attributes) = state_of(&String::from_utf8_lossy(&payload));
            let old = last_states.insert(topic.clone(), new_state.clone());
            changes.add(DeviceStateChange {
                entity_id: topic,
                old_state: old.unwrap_or_else(|| "unknown".to_string()),
                new_state,
                attributes,
                problems: Vec::new(),
            });
        }
        if pinged.elapsed() > Duration::from_secs(30) {
            connection.ping()?;
            pinged = Instant::now();
        }
    }
    Ok(())
}

fn read_state(http: &dyn HttpClient, url: &str) -> Result<(String, serde_json::Value), String> {
    let request = HttpRequest::get(url).timeout(Duration::from_secs(10));
    let response = http.send(&request).map_err(|e| format!("{e:#}"))?;
    response.error_for_status().map_err(|e| format!("{e:#}"))?;
    let text = response.text().map_err(|e| format!("{e:#}"))?;
    Ok(state_of(&text))
}

/// The `state` of a JSON object, with the rest as attributes; or the text itself.
fn state_of(text: &str) -> (String, serde_json::Value) {
    if let Ok(serde_json::Value::Object(mut all)) = serde_json::from_str(text) {
        if let Some(state) = all.remove("state") {
            let state = match state {
                serde_json::Value::String(s) => s,
                other => other.to_string(),
            };
            return (state, serde_json::Value::Object(all));
        }
    }
    (text.trim().to_string(), serde_json::json!({}))
}

impl Default for HomeEventListenerManager {
    fn default() -> Self {
        Self::new(EventListenerConfig::default())
    }
}

/// Status of an active listener.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListenerStatus {
    pub id: String,
    pub source: String,
    pub connected: bool,
}

/// Parse a Home Assistant SSE state_changed event.
pub fn parse_ha_state_changed(sse_data: &str) -> Option<DeviceStateChange> {
    let json: serde_json::Value = serde_json::from_str(sse_data).ok()?;

    if json.get("event_type")?.as_str()? != "state_changed" {
        return None;
    }

    let data = json.get("data")?;
    let entity_id = data.get("entity_id")?.as_str()?.to_string();

    let old_state = data
        .get("old_state")
        .and_then(|s| s.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let new_state = data
        .get("new_state")
        .and_then(|s| s.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let attributes = data
        .get("new_state")
        .and_then(|s| s.get("attributes"))
        .cloned()
        .unwrap_or(serde_json::json!({}));

    Some(DeviceStateChange {
        entity_id,
        old_state,
        new_state,
        attributes,
        problems: Vec::new(),
    })
}

/// Parse an OpenHAB SSE ItemStateChangedEvent.
pub fn parse_openhab_state_changed(sse_data: &str) -> Option<DeviceStateChange> {
    let json: serde_json::Value = serde_json::from_str(sse_data).ok()?;

    let event_type = json.get("type")?.as_str()?;
    if event_type != "ItemStateChangedEvent" {
        return None;
    }

    let topic = json.get("topic")?.as_str()?;
    // Topic format: "openhab/items/{item_name}/statechanged"
    let parts: Vec<&str> = topic.split('/').collect();
    let item_name = parts.get(2)?;

    let payload_str = json.get("payload")?.as_str()?;
    let payload: serde_json::Value = serde_json::from_str(payload_str).ok()?;

    let old_state = payload
        .get("oldType")
        .and_then(|v| v.as_str())
        .map(|t| {
            payload
                .get("oldValue")
                .and_then(|v| v.as_str())
                .unwrap_or(t)
                .to_string()
        })
        .unwrap_or_else(|| "unknown".into());

    let new_state = payload
        .get("type")
        .and_then(|v| v.as_str())
        .map(|t| {
            payload
                .get("value")
                .and_then(|v| v.as_str())
                .unwrap_or(t)
                .to_string()
        })
        .unwrap_or_else(|| "unknown".into());

    Some(DeviceStateChange {
        entity_id: format!("sensor.{}", item_name.to_lowercase()),
        old_state,
        new_state,
        attributes: serde_json::json!({}),
        problems: Vec::new(),
    })
}

/// A device state change event (parsed from SSE/MQTT).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceStateChange {
    /// From MQTT, the topic.
    pub entity_id: String,
    pub old_state: String,
    pub new_state: String,
    pub attributes: serde_json::Value,
    /// What is not as the `attributes_schema` of the device says. Empty if it is, or if
    /// it has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_listener_handle_lifecycle() {
        let handle = ListenerHandle::new(
            "test-1".into(),
            ListenerSource::HomeAssistantSse {
                url: "http://ha.local:8123/api/stream".into(),
                token: "test".into(),
            },
        );
        assert!(!handle.is_cancelled());
        assert!(!handle.is_connected());
        handle.cancel();
        assert!(handle.is_cancelled());
    }

    #[test]
    fn test_manager_subscribe_unsubscribe() {
        let mut mgr = HomeEventListenerManager::default();
        let id = mgr
            .subscribe(ListenerSource::OpenHabSse {
                url: "http://openhab.local:8080/rest/events".into(),
            })
            .expect("subscribe");
        assert_eq!(mgr.active_listeners().len(), 1);

        assert!(mgr.unsubscribe(&id));
        mgr.cleanup();
        assert_eq!(mgr.active_listeners().len(), 0);
    }

    /// The first change, or none after five seconds.
    fn first_change(manager: &HomeEventListenerManager) -> Option<DeviceStateChange> {
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until {
            if let Some(change) = manager.recent_changes().first() {
                return Some(change.clone());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }

    #[test]
    fn a_listener_listens() {
        let event = r#"{"event_type":"state_changed","data":{"entity_id":"light.living","old_state":{"state":"off"},"new_state":{"state":"on"}}}"#;
        let other = event.replace("light.living", "sun.sun");
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(
            200,
            &format!("data: ping\n\ndata: {other}\n\ndata: {event}\n\n"),
        );
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let list = seen.clone();
        let config = EventListenerConfig::default().with_entity_filter(vec!["light.*".to_string()]);
        let mut manager = HomeEventListenerManager::new(config)
            .with_handler(move |c| list.lock().unwrap().push(c.entity_id.clone()));
        let url = server.url();
        let source = ListenerSource::HomeAssistantSse {
            url,
            token: "abc".into(),
        };
        manager.subscribe(source).expect("subscribed");
        let change = first_change(&manager).expect("a change");
        assert_eq!(
            (change.entity_id.as_str(), change.new_state.as_str()),
            ("light.living", "on")
        );
        assert_eq!(*seen.lock().unwrap(), ["light.living"]);
        let head = server
            .last_request_head()
            .expect("a request")
            .to_lowercase();
        assert!(head.contains("authorization: bearer abc"), "{head}");
    }

    #[test]
    fn a_listener_of_mqtt_listens() {
        use super::super::mqtt_client::fake::Broker;
        let broker = Broker::start(0, vec![("z/lamp", r#"{"state":"ON","brightness":9}"#)]);
        let mut manager = HomeEventListenerManager::default();
        let topics = vec!["z/+".to_string()];
        let broker_url = broker.url.clone();
        manager
            .subscribe(ListenerSource::MqttSubscription { broker_url, topics })
            .expect("subscribed");
        let change = first_change(&manager).expect("a change");
        assert_eq!(
            (change.entity_id.as_str(), change.new_state.as_str()),
            ("z/lamp", "ON")
        );
        assert_eq!(change.attributes["brightness"], 9);
        assert!(manager.active_listeners()[0].connected);
    }

    #[test]
    fn a_listener_with_nobody_there_gives_up_when_told() {
        let config = EventListenerConfig::default()
            .with_reconnect_delay_ms(1)
            .with_max_reconnect_attempts(2);
        let mut manager = HomeEventListenerManager::new(config);
        let broker_url = "mqtt://127.0.0.1:1".to_string();
        let topics = vec!["a".to_string()];
        manager
            .subscribe(ListenerSource::MqttSubscription { broker_url, topics })
            .expect("subscribed");
        let until = Instant::now() + Duration::from_secs(30);
        while !manager.active_listeners().is_empty() {
            assert!(Instant::now() < until, "it is still trying");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_registered_device_is_read_and_what_nobody_would_do_is_refused() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(200, r#"{"state": 21.5, "unit": "C"}"#);
        let mut manager = HomeEventListenerManager::default();
        let source = StateSource::RestPoll {
            url: "http://greenhouse.example/state".into(),
            interval_secs: 60,
        };
        struct To(String);
        impl HttpClient for To {
            fn send(&self, _: &HttpRequest) -> anyhow::Result<crate::http_client::HttpResponse> {
                UreqClient.send(&HttpRequest::get(&self.0))
            }
            fn send_streaming(
                &self,
                _: &HttpRequest,
            ) -> anyhow::Result<crate::http_client::HttpStream> {
                anyhow::bail!("nobody asks for a stream here")
            }
        }
        manager = manager.with_http(Arc::new(To(server.url())));
        let polled = source.clone();
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "unit": { "type": "string", "enum": ["F", "K"] } },
        });
        let schema = crate::structured::SchemaProperty::from_json(&schema).expect("a schema");
        let device = CustomDeviceDefinition::new("Greenhouse", "sensor.temp", "sensor", source)
            .with_attributes_schema(Some(schema));
        manager.register_device(device.clone()).expect("registered");
        let change = first_change(&manager).expect("a change");
        assert_eq!(
            (change.entity_id.as_str(), change.new_state.as_str()),
            ("sensor.temp", "21.5")
        );
        // It is told all the same, and what is not as it should is said
        assert_eq!(change.problems.len(), 1, "{:?}", change.problems);
        assert!(change.problems[0].contains("unit"), "{:?}", change.problems);
        assert_eq!(manager.devices().count(), 1);
        for refused in [
            device
                .clone()
                .with_state_source(StateSource::MqttTopic("a/b".into())),
            device
                .clone()
                .with_state_source(StateSource::WebhookInbound { path: "/a".into() }),
            device.with_command_target(Some(
                super::super::custom_device::CommandTarget::RestPost {
                    url: "http://greenhouse.example/set".into(),
                },
            )),
        ] {
            assert!(manager.register_device(refused).is_err());
        }
        let mut alerting =
            CustomDeviceDefinition::new("Greenhouse", "sensor.temp", "sensor", polled);
        alerting.alerts = vec![super::super::custom_device::ThresholdAlert {
            attribute: "state".into(),
            condition: super::super::custom_device::AlertCondition::Changed,
            action: crate::event_source::EventAction::Notify,
            cooldown_secs: 60,
            message_template: String::new(),
        }];
        let error = manager.register_device(alerting).unwrap_err();
        assert!(error.contains("alerts"), "{error}");
        assert!(manager.unregister_device("sensor.temp"));
        assert_eq!(manager.devices().count(), 0);
    }

    #[test]
    fn a_pattern_matches_with_its_asterisks() {
        for (pattern, id, expected) in [
            ("light.living", "light.living", true),
            ("light.living", "light.living2", false),
            ("light.*", "light.living", true),
            ("light.*", "lights.living", false),
            ("*.living", "light.living", true),
            ("*.living", "light.kitchen", false),
            ("light.*_1", "light.a_1", true),
            ("*a*b*", "xaxbx", true),
            ("*a*b*", "xbxax", false),
        ] {
            assert_eq!(matches(pattern, id), expected, "{pattern} {id}");
        }
    }

    #[test]
    fn test_manager_ssrf_blocked() {
        let mut mgr = HomeEventListenerManager::default();
        let result = mgr.subscribe(ListenerSource::HomeAssistantSse {
            url: "http://169.254.169.254/api/stream".into(),
            token: "x".into(),
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_ha_state_changed() {
        let sse = r#"{"event_type":"state_changed","data":{"entity_id":"light.living","old_state":{"state":"off"},"new_state":{"state":"on","attributes":{"brightness":255}}}}"#;
        let change = parse_ha_state_changed(sse).expect("parse");
        assert_eq!(change.entity_id, "light.living");
        assert_eq!(change.old_state, "off");
        assert_eq!(change.new_state, "on");
        assert_eq!(change.attributes["brightness"], 255);
    }

    #[test]
    fn test_parse_ha_ignores_non_state_changed() {
        let sse = r#"{"event_type":"call_service","data":{}}"#;
        assert!(parse_ha_state_changed(sse).is_none());
    }

    #[test]
    fn test_parse_openhab_state_changed() {
        let sse = r#"{"type":"ItemStateChangedEvent","topic":"openhab/items/LivingTemp/statechanged","payload":"{\"type\":\"Decimal\",\"value\":\"23.5\",\"oldType\":\"Decimal\",\"oldValue\":\"22.0\"}"}"#;
        let change = parse_openhab_state_changed(sse).expect("parse");
        assert_eq!(change.entity_id, "sensor.livingtemp");
        assert_eq!(change.old_state, "22.0");
        assert_eq!(change.new_state, "23.5");
    }

    #[test]
    fn test_listener_source_display() {
        let src = ListenerSource::MqttSubscription {
            broker_url: "mqtt://localhost:1883".into(),
            topics: vec!["home/#".into(), "sensors/#".into()],
        };
        assert!(src.to_string().contains("2 topics"));
    }
}
