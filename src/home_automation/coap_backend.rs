//! CoAP Home Backend — lightweight UDP protocol for constrained IoT devices.
//!
//! Implements GET/PUT operations for sensor reading and actuator control.
//! OBSERVE support for real-time value change notifications.
//! Feature-gated under `coap` feature flag.
//!
//! CoAP (RFC 7252) uses UDP with confirmable messages, exponential backoff
//! retransmission, and optional observation for subscriptions.

use super::backend::{validate_entity_id, DeviceState, HomeBackend};
use super::event_listener::DeviceStateChange;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Configuration
// ============================================================================

/// CoAP backend configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CoapConfig {
    /// Default timeout for CON messages in milliseconds (default: 5000).
    pub default_timeout_ms: u64,
    /// Max retransmissions per request (default: 4, per CoAP spec).
    pub max_retransmissions: u32,
    /// Whether [`CoapBackend::observe`] may be used. Off, it is an error.
    pub observe_enabled: bool,
    /// How many devices can be observed at once (#25). One more is an error.
    pub max_observe_subscriptions: usize,
    /// Rate limit: max outbound requests per second (#24).
    pub max_requests_per_second: u32,
}

with_setters!(CoapConfig {
    with_default_timeout_ms -> default_timeout_ms: u64,
    with_max_retransmissions -> max_retransmissions: u32,
    with_observe_enabled -> observe_enabled: bool,
    with_max_observe_subscriptions -> max_observe_subscriptions: usize,
    with_max_requests_per_second -> max_requests_per_second: u32,
});

impl Default for CoapConfig {
    fn default() -> Self {
        Self {
            default_timeout_ms: 5000,
            max_retransmissions: 4,
            observe_enabled: false,
            max_observe_subscriptions: 50,
            max_requests_per_second: 10,
        }
    }
}

/// A registered CoAP device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoapDeviceEntry {
    /// Entity ID (e.g., "sensor.factory_temp_1").
    pub entity_id: String,
    /// Device address.
    pub address: String,
    /// Port (default: 5683 for coap, 5684 for coaps).
    pub port: u16,
    /// CoAP resource path (e.g., "/sensors/temperature").
    pub resource_path: String,
    /// Friendly name.
    pub name: String,
    /// Device domain (sensor, switch, light, etc.).
    pub domain: String,
    /// Last known value.
    pub last_value: Option<String>,
    /// Last read timestamp.
    pub last_read: u64,
}

// ============================================================================
// Simple CoAP Message (minimal implementation)
// ============================================================================

/// CoAP message type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoapType {
    Confirmable = 0,
    NonConfirmable = 1,
    Acknowledgement = 2,
    Reset = 3,
}

/// CoAP method code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoapCode {
    Get = 1,      // 0.01
    Post = 2,     // 0.02
    Put = 3,      // 0.03
    Delete = 4,   // 0.04
    Content = 69, // 2.05 (response)
}

/// Minimal CoAP message encoder/decoder.
struct CoapMessage {
    msg_type: CoapType,
    code: CoapCode,
    message_id: u16,
    token: Vec<u8>,
    options: Vec<(u16, Vec<u8>)>,
    payload: Vec<u8>,
}

impl CoapMessage {
    fn new(msg_type: CoapType, code: CoapCode, message_id: u16) -> Self {
        Self {
            msg_type,
            code,
            message_id,
            token: Vec::new(),
            options: Vec::new(),
            payload: Vec::new(),
        }
    }

    fn with_token(mut self, token: Vec<u8>) -> Self {
        self.token = token;
        self
    }

    fn with_uri_path(mut self, path: &str) -> Self {
        // URI-Path option (number 11), split by "/"
        for segment in path.split('/').filter(|s| !s.is_empty()) {
            self.options.push((11, segment.as_bytes().to_vec()));
        }
        self
    }

    fn with_option(mut self, number: u16, value: Vec<u8>) -> Self {
        self.options.push((number, value));
        self
    }

    /// The number in an option: its bytes, the most significant first. Nothing is 0.
    fn number_in(&self, option: u16) -> Option<u32> {
        let (_, value) = self.options.iter().find(|(number, _)| *number == option)?;
        (value.len() <= 4).then(|| value.iter().fold(0, |n, byte| n << 8 | u32::from(*byte)))
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.payload).to_string()
    }

    fn with_payload(mut self, payload: Vec<u8>) -> Self {
        self.payload = payload;
        self
    }

    /// Encode to bytes (RFC 7252 Section 3).
    fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        // Header: Ver(2) | Type(2) | TKL(4) | Code(8) | Message ID(16)
        let ver: u8 = 1;
        let tkl = self.token.len() as u8;
        let first_byte = (ver << 6) | ((self.msg_type as u8) << 4) | (tkl & 0x0F);
        buf.push(first_byte);
        buf.push(self.code as u8);
        buf.push((self.message_id >> 8) as u8);
        buf.push((self.message_id & 0xFF) as u8);

        // Token
        buf.extend_from_slice(&self.token);

        // Options (sorted by number, delta-encoded)
        let mut sorted_options = self.options.clone();
        sorted_options.sort_by_key(|(num, _)| *num);
        let mut prev_num: u16 = 0;
        for (num, value) in &sorted_options {
            let delta = num - prev_num;
            let length = value.len() as u16;

            // Simple case: delta and length both < 13
            if delta < 13 && length < 13 {
                buf.push(((delta as u8) << 4) | (length as u8));
            } else {
                // Extended encoding (simplified — handles most cases)
                if delta < 13 {
                    buf.push(((delta as u8) << 4) | 13);
                    buf.push((length - 13) as u8);
                } else {
                    buf.push((13 << 4) | if length < 13 { length as u8 } else { 13 });
                    buf.push((delta - 13) as u8);
                    if length >= 13 {
                        buf.push((length - 13) as u8);
                    }
                }
            }
            buf.extend_from_slice(value);
            prev_num = *num;
        }

        // Payload marker + payload
        if !self.payload.is_empty() {
            buf.push(0xFF); // Payload marker
            buf.extend_from_slice(&self.payload);
        }

        buf
    }

    /// Decode from bytes (minimal — extracts code and payload).
    fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < 4 {
            return None;
        }
        let tkl = (data[0] & 0x0F) as usize;
        let code = data[1];
        let message_id = ((data[2] as u16) << 8) | (data[3] as u16);
        let msg_type = match (data[0] >> 4) & 0x03 {
            0 => CoapType::Confirmable,
            1 => CoapType::NonConfirmable,
            2 => CoapType::Acknowledgement,
            3 => CoapType::Reset,
            _ => CoapType::NonConfirmable,
        };

        let token = if tkl > 0 && data.len() >= 4 + tkl {
            data[4..4 + tkl].to_vec()
        } else {
            Vec::new()
        };

        // `get`, because a truncated datagram may declare a token (tkl, 0-15) that is
        // longer than what it brings
        let (options, payload) = read_options(data.get(4 + tkl..).unwrap_or_default());

        let coap_code = match code {
            1 => CoapCode::Get,
            2 => CoapCode::Post,
            3 => CoapCode::Put,
            4 => CoapCode::Delete,
            69 => CoapCode::Content,
            _ => CoapCode::Content, // Treat unknown as content response
        };

        Some(Self {
            msg_type,
            code: coap_code,
            message_id,
            token,
            options,
            payload,
        })
    }
}

/// The options and the payload of a message (RFC 7252, section 3.1). What cannot be
/// read ends the options, and then there is no payload.
fn read_options(mut rest: &[u8]) -> (Vec<(u16, Vec<u8>)>, Vec<u8>) {
    /// A number of four bits, which may go on in one or two bytes more.
    fn number(nibble: u8, rest: &mut &[u8]) -> Option<u16> {
        let more = match nibble {
            0..=12 => return Some(nibble.into()),
            13 => 1,
            14 => 2,
            _ => return None,
        };
        let (bytes, after) = (rest.get(..more)?, rest.get(more..)?);
        *rest = after;
        match bytes {
            [one] => Some(u16::from(*one) + 13),
            [high, low] => u16::from_be_bytes([*high, *low]).checked_add(269),
            _ => None,
        }
    }
    let mut options = Vec::new();
    let mut option = 0u16;
    while let Some((&first, after)) = rest.split_first() {
        rest = after;
        if first == 0xFF {
            return (options, rest.to_vec());
        }
        let Some(delta) = number(first >> 4, &mut rest) else {
            break;
        };
        let Some(length) = number(first & 0x0F, &mut rest).map(usize::from) else {
            break;
        };
        let (Some(next), Some(value)) = (option.checked_add(delta), rest.get(..length)) else {
            break;
        };
        options.push((next, value.to_vec()));
        (option, rest) = (next, &rest[length..]);
    }
    (options, Vec::new())
}

// ============================================================================
// CoAP Backend
// ============================================================================

/// CoAP-based backend for constrained IoT devices.
pub struct CoapBackend {
    config: CoapConfig,
    devices: Arc<Mutex<HashMap<String, CoapDeviceEntry>>>,
    message_counter: Arc<Mutex<u16>>,
    /// Rate limiter: timestamps of recent requests.
    request_times: Arc<Mutex<Vec<u64>>>,
    /// How many devices are being observed.
    observing: Arc<AtomicUsize>,
}

impl std::fmt::Debug for CoapBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoapBackend")
            .field("observe_enabled", &self.config.observe_enabled)
            .finish()
    }
}

impl CoapBackend {
    pub fn new(config: CoapConfig) -> Self {
        Self {
            config,
            devices: Arc::new(Mutex::new(HashMap::new())),
            message_counter: Arc::new(Mutex::new(0)),
            request_times: Arc::new(Mutex::new(Vec::new())),
            observing: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Register a CoAP device.
    pub fn register_device(&self, entry: CoapDeviceEntry) -> Result<(), String> {
        let mut devices = self
            .devices
            .lock()
            .map_err(|e| format!("Lock error: {}", e))?;
        devices.insert(entry.entity_id.clone(), entry);
        Ok(())
    }

    /// Get next message ID.
    fn next_message_id(&self) -> u16 {
        let mut counter = self
            .message_counter
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *counter = counter.wrapping_add(1);
        *counter
    }

    /// Check rate limit (#24).
    fn check_rate_limit(&self) -> Result<(), String> {
        let now = now_epoch();
        let mut times = self
            .request_times
            .lock()
            .map_err(|e| format!("Lock: {}", e))?;
        times.retain(|&t| now - t < 1); // Keep last second
        if times.len() as u32 >= self.config.max_requests_per_second {
            return Err(format!(
                "CoAP rate limit: {} req/s (max {})",
                times.len(),
                self.config.max_requests_per_second
            ));
        }
        times.push(now);
        Ok(())
    }

    fn coap_get(&self, addr: &str, port: u16, path: &str) -> Result<String, String> {
        let request = self.request(CoapCode::Get).with_uri_path(path);
        self.ask(addr, port, &request)
    }

    fn coap_put(&self, addr: &str, port: u16, path: &str, payload: &str) -> Result<String, String> {
        let request = self
            .request(CoapCode::Put)
            .with_uri_path(path)
            .with_payload(payload.as_bytes().to_vec());
        self.ask(addr, port, &request)
    }

    fn request(&self, code: CoapCode) -> CoapMessage {
        CoapMessage::new(CoapType::Confirmable, code, self.next_message_id())
            .with_token(generate_token())
    }

    /// A socket for a device: from here on the system only hands over what it sends.
    fn socket_to(addr: &str, port: u16) -> Result<UdpSocket, String> {
        let target: SocketAddr = format!("{}:{}", addr, port)
            .parse()
            .map_err(|e| format!("Address parse error: {}", e))?;
        let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("UDP bind error: {}", e))?;
        socket
            .connect(target)
            .map_err(|e| format!("UDP connect error: {}", e))?;
        Ok(socket)
    }

    fn ask(&self, addr: &str, port: u16, request: &CoapMessage) -> Result<String, String> {
        let socket = Self::socket_to(addr, port)?;
        Ok(self.exchange(&socket, request)?.text())
    }

    /// Send a request, again if nobody answers, and wait for its answer: it comes
    /// from the device and carries the token of the request. Anything else that
    /// arrives is not looked at.
    fn exchange(&self, socket: &UdpSocket, request: &CoapMessage) -> Result<CoapMessage, String> {
        self.check_rate_limit()?;
        let data = request.encode();
        let mut wait = Duration::from_millis(self.config.default_timeout_ms);
        for _ in 0..=self.config.max_retransmissions {
            socket
                .send(&data)
                .map_err(|e| format!("UDP send error: {}", e))?;
            let until = Instant::now() + wait;
            loop {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                socket
                    .set_read_timeout(Some(left))
                    .map_err(|e| format!("Timeout error: {}", e))?;
                let mut buf = [0u8; 1500];
                match socket.recv(&mut buf) {
                    Ok(len) => {
                        let answer = &buf[..len];
                        if let Some(result) = answer_to(request, answer) {
                            acknowledge(socket, answer);
                            return result;
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) =>
                    {
                        break
                    }
                    Err(e) => return Err(format!("UDP recv error: {}", e)),
                }
            }
            wait = wait.mul_f32(1.5);
        }
        Err("CoAP request timed out after retransmissions".into())
    }

    /// Asks a device to tell its changes (RFC 7641) and calls `on_change` with each one,
    /// in another thread, until the [`CoapObservation`] is dropped. The value it has now
    /// is the first one. [`list_devices`](HomeBackend::list_devices) has the last one.
    ///
    /// It is an error if `observe_enabled` is off, if `max_observe_subscriptions` are
    /// already open, or if the device answers but does not say that it will go on telling.
    pub fn observe(
        &self,
        entity_id: &str,
        on_change: impl Fn(DeviceStateChange) + Send + 'static,
    ) -> Result<CoapObservation, String> {
        if !self.config.observe_enabled {
            return Err("observe_enabled is off in the CoAP configuration".to_string());
        }
        let device = {
            let devices = self.devices.lock().map_err(|e| format!("Lock: {e}"))?;
            devices
                .get(entity_id)
                .cloned()
                .ok_or_else(|| format!("CoAP device not found: {entity_id}"))?
        };
        let place = Place::take(&self.observing, self.config.max_observe_subscriptions)?;

        let socket = Self::socket_to(&device.address, device.port)?;
        let asking = self
            .request(CoapCode::Get)
            .with_uri_path(&device.resource_path)
            .with_option(OBSERVE, Vec::new());
        let first = self.exchange(&socket, &asking)?;
        if first.number_in(OBSERVE).is_none() {
            return Err(format!(
                "{entity_id} answers, but it does not tell its changes"
            ));
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let (devices, ids) = (self.devices.clone(), self.message_counter.clone());
        let id = entity_id.to_string();
        let thread = std::thread::Builder::new()
            .name(format!("coap-{id}"))
            .spawn(move || {
                let _place = place;
                let mut old = "unknown".to_string();
                let tell = |new: String| {
                    if let Some(device) = devices
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(&id)
                    {
                        device.last_value = Some(new.clone());
                        device.last_read = now_epoch();
                    }
                    if new != old {
                        on_change(DeviceStateChange {
                            entity_id: id.clone(),
                            old_state: std::mem::replace(&mut old, new.clone()),
                            new_state: new,
                            attributes: serde_json::json!({}),
                            problems: Vec::new(),
                        });
                    }
                };
                watch(&socket, asking, first, &ids, &stop, tell)
                    .unwrap_or_else(|e| log::warn!("{id} is no longer observed: {e}"));
            })
            .map_err(|e| format!("the device is not being observed: {e}"))?;
        Ok(CoapObservation {
            cancel,
            thread: Some(thread),
        })
    }
}

/// Number of the option with which a change is asked for and told (RFC 7641).
const OBSERVE: u16 = 6;
/// Number of the option that says for how many seconds a value is good.
const MAX_AGE: u16 = 14;

/// One of the observations that there can be at once.
struct Place(Arc<AtomicUsize>);

impl Place {
    fn take(taken: &Arc<AtomicUsize>, most: usize) -> Result<Self, String> {
        let one_more = |n: usize| (n < most).then_some(n + 1);
        match taken.fetch_update(Ordering::SeqCst, Ordering::SeqCst, one_more) {
            Ok(_) => Ok(Self(taken.clone())),
            Err(n) => Err(format!(
                "{n} devices are observed already (max_observe_subscriptions: {most})"
            )),
        }
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A device is telling its changes while this lives. See [`CoapBackend::observe`].
#[must_use = "it stops observing when it is dropped"]
pub struct CoapObservation {
    cancel: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CoapObservation {
    /// Whether the device goes on telling. It may have said that it will not.
    pub fn is_active(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }
}

impl Drop for CoapObservation {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            // `on_change` may be what drops it, and a thread cannot wait for itself
            if thread.thread().id() != std::thread::current().id() {
                let _ = thread.join();
            }
        }
    }
}

/// Reads what the device goes on telling, until `stop`. The changes carry the token of
/// the request. They may arrive out of order, and then the old one does not count.
fn watch(
    socket: &UdpSocket,
    mut asking: CoapMessage,
    first: CoapMessage,
    ids: &Mutex<u16>,
    stop: &AtomicBool,
    mut tell: impl FnMut(String),
) -> Result<(), String> {
    let next_id = || {
        let mut id = ids.lock().unwrap_or_else(|e| e.into_inner());
        *id = id.wrapping_add(1);
        *id
    };
    let good_for = |m: &CoapMessage| Duration::from_secs(m.number_in(MAX_AGE).unwrap_or(60).into());
    let mut last = (first.number_in(OBSERVE).unwrap_or(0), Instant::now());
    let mut lasts = good_for(&first);
    tell(first.text());

    socket
        .set_read_timeout(Some(Duration::from_millis(200)))
        .map_err(|e| e.to_string())?;
    let mut asked_again = 0;
    let mut buf = [0u8; 1500];
    while !stop.load(Ordering::SeqCst) {
        // Past its time and a margin, the device may have forgotten: it is asked again
        // with the same token, which is not one more observation
        if last.1.elapsed() > lasts + Duration::from_secs(10) * (asked_again + 1) {
            if asked_again == 4 {
                return Err("the device has stopped answering".to_string());
            }
            asked_again += 1;
            asking.message_id = next_id();
            let _ = socket.send(&asking.encode());
        }
        let Ok(len) = socket.recv(&mut buf) else {
            continue;
        };
        let datagram = &buf[..len];
        let Some(told) = answer_to(&asking, datagram) else {
            continue;
        };
        acknowledge(socket, datagram);
        let told = told?;
        let Some(number) = told.number_in(OBSERVE) else {
            tell(told.text());
            return Err("the device will not tell more changes".to_string());
        };
        if is_newer(number, last.0, last.1.elapsed()) {
            last = (number, Instant::now());
            lasts = good_for(&told);
            asked_again = 0;
            tell(told.text());
        }
    }
    asking.message_id = next_id();
    asking.options.retain(|(number, _)| *number != OBSERVE);
    let _ = socket.send(&asking.with_option(OBSERVE, vec![1]).encode());
    Ok(())
}

/// Whether a change is later than the last one (RFC 7641, section 3.4): the number has
/// 24 bits and starts again.
fn is_newer(number: u32, last: u32, since: Duration) -> bool {
    const HALF: u32 = 1 << 23;
    (last < number && number - last < HALF)
        || (last > number && last - number > HALF)
        || since > Duration::from_secs(128)
}

/// An empty acknowledgement, if it asks for one: so it is not sent again.
fn acknowledge(socket: &UdpSocket, datagram: &[u8]) {
    if CoapMessage::decode(datagram).is_some_and(|m| m.msg_type == CoapType::Confirmable) {
        let _ = socket.send(&[0x60, 0, datagram[2], datagram[3]]);
    }
}

/// What a datagram answers to a request, or `None` if it is not its answer.
fn answer_to(request: &CoapMessage, datagram: &[u8]) -> Option<Result<CoapMessage, String>> {
    let message = CoapMessage::decode(datagram)?;
    if message.msg_type == CoapType::Reset && message.message_id == request.message_id {
        return Some(Err("The device refused the CoAP request".into()));
    }
    // The first three bits of the code are its class: 2 is done, 4 and 5 are errors
    let (class, detail) = (datagram[1] >> 5, datagram[1] & 0x1F);
    if message.token != request.token || class < 2 {
        return None;
    }
    Some(match class {
        2 => Ok(message),
        _ => Err(
            format!("The device answered {class}.{detail:02} {}", message.text())
                .trim_end()
                .to_string(),
        ),
    })
}

impl HomeBackend for CoapBackend {
    fn list_devices(&self, domain: Option<&str>) -> Result<Vec<DeviceState>, String> {
        let devices = self.devices.lock().map_err(|e| format!("Lock: {}", e))?;
        Ok(devices
            .values()
            .filter(|d| match domain {
                Some(dom) => d.domain == dom,
                None => true,
            })
            .map(|d| DeviceState {
                entity_id: d.entity_id.clone(),
                name: d.name.clone(),
                state: d.last_value.clone().unwrap_or_else(|| "unknown".into()),
                attributes: serde_json::json!({
                    "address": d.address,
                    "port": d.port,
                    "resource_path": d.resource_path,
                    "protocol": "coap",
                }),
                last_changed: format_epoch(d.last_read),
            })
            .collect())
    }

    fn get_device(&self, entity_id: &str) -> Result<DeviceState, String> {
        validate_entity_id(entity_id)?;
        let devices = self.devices.lock().map_err(|e| format!("Lock: {}", e))?;
        let device = devices
            .get(entity_id)
            .ok_or_else(|| format!("CoAP device not found: {}", entity_id))?;

        // Try to read current value via CoAP GET
        let value = match self.coap_get(&device.address, device.port, &device.resource_path) {
            Ok(v) => v,
            Err(_) => device
                .last_value
                .clone()
                .unwrap_or_else(|| "unavailable".into()),
        };

        Ok(DeviceState {
            entity_id: device.entity_id.clone(),
            name: device.name.clone(),
            state: value,
            attributes: serde_json::json!({
                "address": device.address,
                "port": device.port,
                "resource_path": device.resource_path,
                "protocol": "coap",
            }),
            last_changed: format_epoch(device.last_read),
        })
    }

    fn call_service(
        &self,
        _domain: &str,
        _service: &str,
        entity_id: &str,
        data: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        validate_entity_id(entity_id)?;
        let devices = self.devices.lock().map_err(|e| format!("Lock: {}", e))?;
        let device = devices
            .get(entity_id)
            .ok_or_else(|| format!("CoAP device not found: {}", entity_id))?;

        let payload = data.map(|d| d.to_string()).unwrap_or_default();

        // Validate payload size (#3)
        if payload.len() > 65536 {
            return Err("Payload too large for CoAP (max 64KB)".into());
        }

        let result = self.coap_put(
            &device.address,
            device.port,
            &device.resource_path,
            &payload,
        )?;
        Ok(serde_json::json!({
            "sent": true,
            "entity_id": entity_id,
            "response": result,
        }))
    }

    fn list_scenes(&self) -> Result<Vec<DeviceState>, String> {
        Ok(Vec::new()) // CoAP devices don't have scenes
    }

    fn list_automations(&self) -> Result<Vec<DeviceState>, String> {
        Ok(Vec::new()) // CoAP devices don't have automations
    }
}

// ============================================================================
// Helpers
// ============================================================================

fn now_epoch() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn format_epoch(epoch: u64) -> String {
    chrono::DateTime::from_timestamp(epoch as i64, 0)
        .map(|dt| dt.to_rfc3339())
        .unwrap_or_else(|| "unknown".into())
}

/// Four random bytes. With the time in them, whoever wants to answer in the place
/// of the device could guess them.
fn generate_token() -> Vec<u8> {
    uuid::Uuid::new_v4().as_bytes()[..4].to_vec()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_truncated_datagram_no_panic() {
        // Regression: a datagram whose declared token length (tkl, low nibble of
        // byte 0, up to 15) exceeds its actual length must not panic the payload
        // slice `data[4 + tkl..]`.
        for data in [
            vec![0x05u8, 0, 0, 0],     // tkl=5, only 4 bytes
            vec![0x0F, 1, 0, 0, 0, 0], // tkl=15, 6 bytes
            vec![0x0F, 1, 0, 0, 0xFF], // tkl=15, payload marker but truncated
            vec![0x00, 0, 0, 0],       // tkl=0, minimal valid
        ] {
            let _ = CoapMessage::decode(&data); // must not panic
        }
    }

    #[test]
    fn test_coap_config_default() {
        let config = CoapConfig::default();
        assert_eq!(config.default_timeout_ms, 5000);
        assert_eq!(config.max_retransmissions, 4);
        assert!(!config.observe_enabled);
        assert_eq!(config.max_observe_subscriptions, 50);
    }

    #[test]
    fn test_coap_message_encode_decode() {
        let msg = CoapMessage::new(CoapType::Confirmable, CoapCode::Get, 42)
            .with_token(vec![0xAB, 0xCD])
            .with_uri_path("/sensors/temp")
            .with_payload(b"hello".to_vec());

        let encoded = msg.encode();
        assert!(encoded.len() > 4); // At least header

        let decoded = CoapMessage::decode(&encoded).expect("decode");
        assert_eq!(decoded.message_id, 42);
        assert_eq!(decoded.token, vec![0xAB, 0xCD]);
        // Payload should be present after the marker
        assert!(!decoded.payload.is_empty());
    }

    #[test]
    fn test_coap_device_registration() {
        let backend = CoapBackend::new(CoapConfig::default());
        backend
            .register_device(CoapDeviceEntry {
                entity_id: "sensor.factory_temp".into(),
                address: "192.168.1.50".into(),
                port: 5683,
                resource_path: "/sensors/temperature".into(),
                name: "Factory Temperature".into(),
                domain: "sensor".into(),
                last_value: Some("22.5".into()),
                last_read: 1000,
            })
            .expect("register");

        let devices = backend.list_devices(None).expect("list");
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].entity_id, "sensor.factory_temp");
        assert_eq!(devices[0].state, "22.5");

        let sensors = backend.list_devices(Some("sensor")).expect("list");
        assert_eq!(sensors.len(), 1);

        let lights = backend.list_devices(Some("light")).expect("list");
        assert_eq!(lights.len(), 0);
    }

    #[test]
    fn test_coap_device_not_found() {
        let backend = CoapBackend::new(CoapConfig::default());
        let result = backend.get_device("sensor.nonexistent");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not found"));
    }

    #[test]
    fn test_coap_rate_limit() {
        let mut config = CoapConfig::default();
        config.max_requests_per_second = 2;
        let backend = CoapBackend::new(config);

        assert!(backend.check_rate_limit().is_ok());
        assert!(backend.check_rate_limit().is_ok());
        assert!(backend.check_rate_limit().is_err()); // Third should fail
    }

    #[test]
    fn test_coap_scenes_automations_empty() {
        let backend = CoapBackend::new(CoapConfig::default());
        assert!(backend.list_scenes().unwrap().is_empty());
        assert!(backend.list_automations().unwrap().is_empty());
    }

    #[test]
    fn test_coap_payload_size_limit() {
        let backend = CoapBackend::new(CoapConfig::default());
        backend
            .register_device(CoapDeviceEntry {
                entity_id: "switch.test".into(),
                address: "192.168.1.50".into(),
                port: 5683,
                resource_path: "/switch".into(),
                name: "Test".into(),
                domain: "switch".into(),
                last_value: None,
                last_read: 0,
            })
            .unwrap();

        // Giant payload should be rejected
        let huge = serde_json::json!({ "data": "x".repeat(70000) });
        let result = backend.call_service("switch", "set", "switch.test", Some(&huge));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("too large"));
    }

    #[test]
    fn only_the_answer_of_the_device_to_this_request_is_an_answer() {
        let device = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = device.local_addr().unwrap().port();
        let backend = CoapBackend::new(CoapConfig {
            default_timeout_ms: 2000,
            max_retransmissions: 1,
            ..Default::default()
        });
        std::thread::spawn(move || {
            for refuse in [false, true] {
                let mut buf = [0u8; 1500];
                let (len, from) = device.recv_from(&mut buf).unwrap();
                let asked = CoapMessage::decode(&buf[..len]).unwrap();
                let answer = |token: Vec<u8>, text: &str| {
                    CoapMessage::new(
                        CoapType::Acknowledgement,
                        CoapCode::Content,
                        asked.message_id,
                    )
                    .with_token(token)
                    .with_payload(text.as_bytes().to_vec())
                    .encode()
                };
                device.send_to(&answer(vec![1], "false"), from).unwrap();
                let mut good = answer(asked.token.clone(), "21.5");
                if refuse {
                    good[1] = (4 << 5) | 4;
                }
                device.send_to(&good, from).unwrap();
            }
        });
        let read = || backend.coap_get("127.0.0.1", port, "/temperature");
        assert_eq!(read().unwrap(), "21.5");
        assert!(read().unwrap_err().contains("4.04"));
    }

    #[test]
    fn the_options_are_read_as_they_are_written() {
        // Numbers and lengths that take one byte, and a 0xFF that is not the end
        let options = vec![
            (6u16, vec![0xFF, 2]),
            (11, b"a name of more than twelve".to_vec()),
            (60, Vec::new()),
        ];
        let mut message = CoapMessage::new(CoapType::Confirmable, CoapCode::Content, 7)
            .with_token(vec![1, 2])
            .with_payload(b"21.5".to_vec());
        message.options = options.clone();
        let read = CoapMessage::decode(&message.encode()).unwrap();
        assert_eq!(
            (read.options.clone(), read.text()),
            (options, "21.5".into())
        );
        assert_eq!(read.number_in(6), Some(0xFF02));
        assert_eq!((read.number_in(60), read.number_in(14)), (Some(0), None));
        // And the two-byte number: option 300 = 269 + 31
        let (options, payload) = read_options(&[0xE0, 0, 31, 0xFF, b'x']);
        assert_eq!((options, payload), (vec![(300, vec![])], vec![b'x']));
    }

    #[test]
    fn the_last_change_is_the_one_with_the_later_number() {
        let soon = Duration::from_secs(1);
        assert!(is_newer(6, 5, soon) && !is_newer(5, 5, soon) && !is_newer(4, 5, soon));
        assert!(is_newer(1, (1 << 24) - 1, soon));
        assert!(!is_newer((1 << 24) - 1, 1, soon));
        assert!(is_newer(4, 5, Duration::from_secs(129)));
    }

    fn observable(port: u16, most: usize, enabled: bool) -> CoapBackend {
        let backend = CoapBackend::new(CoapConfig {
            default_timeout_ms: 2000,
            observe_enabled: enabled,
            max_observe_subscriptions: most,
            ..Default::default()
        });
        backend
            .register_device(CoapDeviceEntry {
                entity_id: "sensor.t".into(),
                address: "127.0.0.1".into(),
                port,
                resource_path: "/t".into(),
                name: "T".into(),
                domain: "sensor".into(),
                last_value: None,
                last_read: 0,
            })
            .unwrap();
        backend
    }

    /// The socket of a device, that does not wait for ever.
    fn a_device() -> UdpSocket {
        let device = UdpSocket::bind("127.0.0.1:0").unwrap();
        let wait = Some(Duration::from_secs(10));
        device.set_read_timeout(wait).unwrap();
        device
    }

    /// Takes a request and answers each `(number, text)`: a `None` is an answer that
    /// does not say that more will come.
    fn tell(device: &UdpSocket, all: &[(Option<u8>, &str)]) -> SocketAddr {
        let mut buf = [0u8; 1500];
        let (len, from) = device.recv_from(&mut buf).unwrap();
        let asked = CoapMessage::decode(&buf[..len]).unwrap();
        assert_eq!(asked.number_in(OBSERVE), Some(0));
        for (number, text) in all {
            let mut told =
                CoapMessage::new(CoapType::Confirmable, CoapCode::Content, asked.message_id)
                    .with_token(asked.token.clone())
                    .with_payload(text.as_bytes().to_vec());
            told.options = number.iter().map(|n| (OBSERVE, vec![*n])).collect();
            device.send_to(&told.encode(), from).unwrap();
            // It is acknowledged, or the device would send it again
            let (len, _) = device.recv_from(&mut buf).unwrap();
            assert_eq!((len, buf[0], buf[1]), (4, 0x60, 0));
        }
        from
    }

    #[test]
    fn a_device_tells_its_changes_until_it_is_dropped() {
        let device = a_device();
        let backend = observable(device.local_addr().unwrap().port(), 1, true);
        let (changed, changes) = std::sync::mpsc::channel();
        let telling = std::thread::spawn(move || {
            // The third one is late: it was sent before the second
            let all = [
                (Some(5), "20"),
                (Some(7), "21"),
                (Some(6), "20.5"),
                (Some(8), "22"),
            ];
            tell(&device, &all);
            device
        });
        let observation = backend
            .observe("sensor.t", move |change| {
                let _ = changed.send((change.old_state, change.new_state));
            })
            .unwrap();
        let seen: Vec<_> = (0..3)
            .map(|_| changes.recv_timeout(Duration::from_secs(10)).unwrap().1)
            .collect();
        assert_eq!(seen, ["20", "21", "22"]);
        let now = &backend.list_devices(None).unwrap()[0];
        assert_eq!(now.state, "22");

        // Nobody else fits, until this one ends
        let full = backend.observe("sensor.t", |_| {}).err().unwrap();
        assert!(full.contains("max_observe_subscriptions"), "{full}");
        let device = telling.join().unwrap();
        assert!(observation.is_active());
        drop(observation);
        assert_eq!(backend.observing.load(Ordering::SeqCst), 0);
        let mut buf = [0u8; 1500];
        let (len, _) = device.recv_from(&mut buf).unwrap();
        let bye = CoapMessage::decode(&buf[..len]).unwrap();
        assert_eq!(bye.number_in(OBSERVE), Some(1));
    }

    #[test]
    fn what_will_not_be_told_is_an_error() {
        let device = a_device();
        let port = device.local_addr().unwrap().port();
        let off = observable(port, 1, false).observe("sensor.t", |_| {});
        assert!(off.err().unwrap().contains("observe_enabled"));

        let backend = observable(port, 1, true);
        let telling = std::thread::spawn(move || tell(&device, &[(None, "20")]));
        let error = backend.observe("sensor.t", |_| {}).err().unwrap();
        assert!(error.contains("does not tell its changes"), "{error}");
        telling.join().unwrap();
        assert_eq!(backend.observing.load(Ordering::SeqCst), 0);
    }
}
