//! Who offers a service in the local network: mDNS (RFC 6762) with DNS-SD (RFC 6763).
//!
//! [`browse`] asks the network and waits for the answers. [`Announcer`] (feature `p2p`)
//! answers for a service of ours.
//!
//! Whoever is in the network can answer anything: what is found here is where something
//! may be, never who it is.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// Where everybody listens: 224.0.0.251, port 5353.
const EVERYBODY: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(224, 0, 0, 251)), 5353);

const A: u16 = 1;
const PTR: u16 = 12;
const TXT: u16 = 16;
const AAAA: u16 = 28;
const SRV: u16 = 33;
#[cfg(feature = "p2p")]
const ANY: u16 = 255;

/// The most services that are kept: an answer is free to send.
const MOST: usize = 256;

/// Something that offers the service that was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Found {
    /// The name it gives itself.
    pub instance: String,
    /// The name of its machine.
    pub host: String,
    /// Its port.
    pub port: u16,
    /// Its addresses. If it says none, the one it answered from.
    pub addresses: Vec<IpAddr>,
    /// What else it says: a text without `=` has an empty value.
    pub txt: HashMap<String, String>,
}

/// Asks the local network who offers `service` (`_mqtt._tcp.local.`) and gathers what
/// answers during `wait`.
///
/// It goes out through the network that the system uses by default. An error is that it
/// could not be asked; that nobody answers is an empty list.
pub fn browse(service: &str, wait: Duration) -> Result<Vec<Found>, String> {
    browse_at(service, wait, EVERYBODY)
}

fn browse_at(service: &str, wait: Duration, at: SocketAddr) -> Result<Vec<Found>, String> {
    // From a port that is not 5353, whoever answers does it to us and not to everybody
    let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("UDP bind error: {e}"))?;
    let service = Name::from_text(service);
    let mut heard = Heard::default();
    // Each question, twice at most: a datagram may be lost
    let mut asked: HashMap<(Name, u16), (u8, Instant)> = HashMap::new();
    let end = Instant::now() + wait;
    let mut buf = [0u8; 9000];
    loop {
        let now = Instant::now();
        if now >= end {
            break;
        }
        for question in heard.missing(&service) {
            let (times, last) = asked.entry(question.clone()).or_insert((0, now));
            if *times == 0 || (*times == 1 && now - *last > Duration::from_secs(1)) {
                (*times, *last) = (*times + 1, now);
                let packet = Packet::question(question);
                socket
                    .send_to(&packet.encode(), at)
                    .map_err(|e| format!("the network cannot be asked: {e}"))?;
            }
        }
        let patience = (end - now).min(Duration::from_millis(200));
        socket
            .set_read_timeout(Some(patience.max(Duration::from_millis(1))))
            .map_err(|e| format!("Timeout error: {e}"))?;
        // What is not read is that nobody has answered yet, or a refusal of somebody
        if let Ok((len, from)) = socket.recv_from(&mut buf) {
            if let Some(packet) = Packet::decode(&buf[..len]).filter(|p| p.answer) {
                heard.add(&service, packet.records, from.ip());
            }
        }
    }
    Ok(heard.found())
}

/// What has been answered so far.
#[derive(Default)]
struct Heard {
    /// The instances, and who named each one.
    instances: Vec<(Name, IpAddr)>,
    places: HashMap<Name, (Name, u16)>,
    texts: HashMap<Name, HashMap<String, String>>,
    addresses: HashMap<Name, Vec<IpAddr>>,
}

impl Heard {
    fn add(&mut self, service: &Name, records: Vec<Record>, from: IpAddr) {
        for record in records {
            match record.data {
                Data::Pointer(instance) if record.name == *service => {
                    let known = self.instances.iter().any(|(name, _)| *name == instance);
                    if !known && self.instances.len() < MOST {
                        self.instances.push((instance, from));
                    }
                }
                Data::Place { port, host } if self.places.len() < MOST => {
                    self.places.insert(record.name, (host, port));
                }
                Data::Text(text) if self.texts.len() < MOST => {
                    self.texts.insert(record.name, text);
                }
                Data::Address(ip) if self.addresses.len() < MOST => {
                    let all = self.addresses.entry(record.name).or_default();
                    if !all.contains(&ip) && all.len() < 16 {
                        all.push(ip);
                    }
                }
                _ => {}
            }
        }
    }

    /// What has to be asked: who there is, and what those have not said.
    fn missing(&self, service: &Name) -> Vec<(Name, u16)> {
        let mut questions = vec![(service.clone(), PTR)];
        for (instance, _) in &self.instances {
            match self.places.get(instance) {
                None => questions.push((instance.clone(), SRV)),
                Some((host, _)) if !self.addresses.contains_key(host) => {
                    questions.push((host.clone(), A));
                }
                Some(_) => {}
            }
        }
        questions
    }

    /// Those of which the place is known.
    fn found(mut self) -> Vec<Found> {
        let mut all = Vec::new();
        for (instance, from) in std::mem::take(&mut self.instances) {
            let Some((host, port)) = self.places.get(&instance) else {
                continue;
            };
            let addresses = self.addresses.get(host).cloned();
            all.push(Found {
                instance: instance.0.first().cloned().unwrap_or_default(),
                host: host.to_string(),
                port: *port,
                addresses: addresses.unwrap_or_else(|| vec![from]),
                txt: self.texts.remove(&instance).unwrap_or_default(),
            });
        }
        all
    }
}

// ---- the packets of DNS (RFC 1035) ----

/// A name by its labels. In one of them there may be dots and spaces.
#[derive(Debug, Clone)]
struct Name(Vec<String>);

impl Name {
    fn from_text(text: &str) -> Self {
        let labels = text.split('.').filter(|label| !label.is_empty());
        Self(labels.map(str::to_string).collect())
    }

    #[cfg(feature = "p2p")]
    fn under(label: &str, rest: &Name) -> Self {
        let mut labels = vec![label.to_string()];
        labels.extend(rest.0.iter().cloned());
        Self(labels)
    }

    fn encode(&self, to: &mut Vec<u8>) {
        for label in &self.0 {
            let bytes = &label.as_bytes()[..label.len().min(63)];
            to.push(bytes.len() as u8);
            to.extend_from_slice(bytes);
        }
        to.push(0);
    }

    /// The name that starts in `at`, which ends up behind it. Its end may be elsewhere in
    /// the packet (section 4.1.4), always before: so it ends.
    fn decode(packet: &[u8], at: &mut usize) -> Option<Self> {
        let mut labels = Vec::new();
        let (mut here, mut jumped, mut length) = (*at, false, 0);
        loop {
            let first = usize::from(*packet.get(here)?);
            match first >> 6 {
                0 if first == 0 => {
                    if !jumped {
                        *at = here + 1;
                    }
                    return Some(Self(labels));
                }
                0 => {
                    let label = packet.get(here + 1..here + 1 + first)?;
                    length += first + 1;
                    if length > 255 {
                        return None;
                    }
                    labels.push(String::from_utf8_lossy(label).to_string());
                    here += 1 + first;
                }
                3 => {
                    let to = (first & 0x3F) << 8 | usize::from(*packet.get(here + 1)?);
                    if !jumped {
                        *at = here + 2;
                    }
                    if to >= here {
                        return None;
                    }
                    (here, jumped) = (to, true);
                }
                _ => return None,
            }
        }
    }
}

impl PartialEq for Name {
    /// Capital letters do not count in a name.
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(&other.0)
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
    }
}

impl Eq for Name {}

impl std::hash::Hash for Name {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for label in &self.0 {
            label.to_ascii_lowercase().hash(state);
        }
    }
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.join("."))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Data {
    Pointer(Name),
    Place { port: u16, host: Name },
    Text(HashMap<String, String>),
    Address(IpAddr),
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    name: Name,
    seconds: u32,
    data: Data,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Packet {
    id: u16,
    answer: bool,
    questions: Vec<(Name, u16)>,
    records: Vec<Record>,
}

impl Packet {
    fn question(question: (Name, u16)) -> Self {
        Self {
            questions: vec![question],
            ..Self::default()
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // An answer comes from who knows it (the AA bit)
        let flags: u16 = if self.answer { 0x8400 } else { 0 };
        let counts = [self.questions.len() as u16, self.records.len() as u16, 0, 0];
        for number in [self.id, flags].into_iter().chain(counts) {
            out.extend(number.to_be_bytes());
        }
        for (name, kind) in &self.questions {
            name.encode(&mut out);
            out.extend(kind.to_be_bytes());
            out.extend(1u16.to_be_bytes());
        }
        for record in &self.records {
            let mut data = Vec::new();
            let kind = match &record.data {
                Data::Pointer(name) => {
                    name.encode(&mut data);
                    PTR
                }
                Data::Place { port, host } => {
                    data.extend([0, 0, 0, 0]);
                    data.extend(port.to_be_bytes());
                    host.encode(&mut data);
                    SRV
                }
                Data::Text(text) => {
                    for (key, value) in text {
                        let pair = format!("{key}={value}");
                        let bytes = &pair.as_bytes()[..pair.len().min(255)];
                        data.push(bytes.len() as u8);
                        data.extend_from_slice(bytes);
                    }
                    if data.is_empty() {
                        data.push(0);
                    }
                    TXT
                }
                Data::Address(IpAddr::V4(ip)) => {
                    data.extend(ip.octets());
                    A
                }
                Data::Address(IpAddr::V6(ip)) => {
                    data.extend(ip.octets());
                    AAAA
                }
                Data::Other => continue,
            };
            record.name.encode(&mut out);
            out.extend(kind.to_be_bytes());
            out.extend(1u16.to_be_bytes());
            out.extend(record.seconds.to_be_bytes());
            out.extend((data.len() as u16).to_be_bytes());
            out.extend(data);
        }
        out
    }

    /// `None` if it is not a packet of DNS. What is cut short gives what it brought.
    fn decode(packet: &[u8]) -> Option<Self> {
        let number = |at: usize| -> Option<u16> {
            let bytes = packet.get(at..at + 2)?;
            Some(u16::from_be_bytes([bytes[0], bytes[1]]))
        };
        let mut this = Self {
            id: number(0)?,
            answer: number(2)? & 0x8000 != 0,
            ..Self::default()
        };
        let records = [number(6)?, number(8)?, number(10)?];
        let records: usize = records.into_iter().map(usize::from).sum();
        let mut at = 12;
        for _ in 0..number(4)? {
            let name = Name::decode(packet, &mut at)?;
            this.questions.push((name, number(at)?));
            at += 4;
        }
        for _ in 0..records {
            let Some(record) = Record::decode(packet, &mut at) else {
                break;
            };
            this.records.push(record);
        }
        Some(this)
    }
}

impl Record {
    fn decode(packet: &[u8], at: &mut usize) -> Option<Self> {
        let name = Name::decode(packet, at)?;
        let fixed: [u8; 10] = packet.get(*at..*at + 10)?.try_into().ok()?;
        let [k0, k1, _, _, s0, s1, s2, s3, l0, l1] = fixed;
        let start = *at + 10;
        let end = start + usize::from(u16::from_be_bytes([l0, l1]));
        let bytes = packet.get(start..end)?;
        *at = end;
        let data = match (u16::from_be_bytes([k0, k1]), bytes) {
            (PTR, _) => Data::Pointer(Name::decode(packet, &mut start.clone())?),
            (SRV, [_, _, _, _, p0, p1, ..]) => Data::Place {
                port: u16::from_be_bytes([*p0, *p1]),
                host: Name::decode(packet, &mut (start + 6))?,
            },
            (TXT, _) => Data::Text(read_text(bytes)),
            (A, _) => <[u8; 4]>::try_from(bytes)
                .map_or(Data::Other, |ip| Data::Address(Ipv4Addr::from(ip).into())),
            (AAAA, _) => <[u8; 16]>::try_from(bytes)
                .map_or(Data::Other, |ip| Data::Address(Ipv6Addr::from(ip).into())),
            _ => Data::Other,
        };
        Some(Self {
            name,
            seconds: u32::from_be_bytes([s0, s1, s2, s3]),
            data,
        })
    }
}

fn read_text(mut bytes: &[u8]) -> HashMap<String, String> {
    let mut all = HashMap::new();
    while let Some((&length, rest)) = bytes.split_first() {
        let Some(pair) = rest.get(..usize::from(length)) else {
            break;
        };
        let pair = String::from_utf8_lossy(pair);
        let (key, value) = pair.split_once('=').unwrap_or((&pair, ""));
        if !key.is_empty() {
            all.entry(key.to_string())
                .or_insert_with(|| value.to_string());
        }
        bytes = &rest[usize::from(length)..];
    }
    all
}

// ---- answering ----

/// Answers, while it lives, that a service of ours is here.
#[cfg(feature = "p2p")]
#[must_use = "it stops answering when it is dropped"]
pub struct Announcer {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "p2p")]
impl Announcer {
    /// `instance` is the name of this one among those of `service`, and `port` where it
    /// listens. What is in `txt` is read by everybody in the network.
    pub fn start(
        service: &str,
        instance: &str,
        port: u16,
        txt: HashMap<String, String>,
    ) -> Result<Self, String> {
        use socket2::{Domain, Protocol, Socket, Type};
        let socket = || -> std::io::Result<UdpSocket> {
            let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
            // The port is everybody's: the system has its own mDNS there
            socket.set_reuse_address(true)?;
            #[cfg(unix)]
            socket.set_reuse_port(true)?;
            socket.bind(&SocketAddr::from((Ipv4Addr::UNSPECIFIED, EVERYBODY.port())).into())?;
            let socket = UdpSocket::from(socket);
            if let IpAddr::V4(group) = EVERYBODY.ip() {
                socket.join_multicast_v4(&group, &Ipv4Addr::UNSPECIFIED)?;
            }
            Ok(socket)
        };
        let socket = socket().map_err(|e| format!("mDNS cannot be listened to: {e}"))?;
        Self::on(socket, Ours::new(service, instance, port, txt))
    }

    fn on(socket: UdpSocket, ours: Ours) -> Result<Self, String> {
        use std::sync::atomic::{AtomicBool, Ordering};
        socket
            .set_read_timeout(Some(Duration::from_millis(250)))
            .map_err(|e| e.to_string())?;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::Builder::new()
            .name("mdns".to_string())
            .spawn(move || {
                let mut buf = [0u8; 9000];
                while !stopped.load(Ordering::SeqCst) {
                    let Ok((len, from)) = socket.recv_from(&mut buf) else {
                        continue;
                    };
                    let Some(asked) = Packet::decode(&buf[..len]).filter(|p| !p.answer) else {
                        continue;
                    };
                    if let Some(answer) = ours.answer(&asked, from, address_towards(from)) {
                        let to = if from.port() == EVERYBODY.port() {
                            EVERYBODY
                        } else {
                            from
                        };
                        let _ = socket.send_to(&answer.encode(), to);
                    }
                }
            })
            .map_err(|e| format!("nobody answers mDNS: {e}"))?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}

#[cfg(feature = "p2p")]
impl Drop for Announcer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Our address in the network where `other` is. Nothing is sent.
#[cfg(feature = "p2p")]
fn address_towards(other: SocketAddr) -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect(other).ok()?;
    Some(socket.local_addr().ok()?.ip())
}

/// What is said of our service.
#[cfg(feature = "p2p")]
struct Ours {
    service: Name,
    instance: Name,
    host: Name,
    port: u16,
    txt: HashMap<String, String>,
}

#[cfg(feature = "p2p")]
impl Ours {
    fn new(service: &str, instance: &str, port: u16, txt: HashMap<String, String>) -> Self {
        let service = Name::from_text(service);
        Self {
            instance: Name::under(instance, &service),
            host: Name(vec![instance.to_string(), "local".to_string()]),
            service,
            port,
            txt,
        }
    }

    /// `None` if it does not ask for anything of ours.
    fn answer(&self, asked: &Packet, from: SocketAddr, address: Option<IpAddr>) -> Option<Packet> {
        let one = |kind: u16, wanted: u16| kind == wanted || kind == ANY;
        let ours = asked.questions.iter().any(|(name, kind)| {
            (*name == self.service && one(*kind, PTR))
                || (*name == self.instance && (one(*kind, SRV) || one(*kind, TXT)))
                || (*name == self.host && one(*kind, A))
        });
        if !ours {
            return None;
        }
        // Who asks from another port is not listening to everybody: it gets its question
        // back, and a short time (RFC 6762, section 6.7)
        let simple = from.port() != EVERYBODY.port();
        let record = |name: &Name, seconds: u32, data: Data| Record {
            name: name.clone(),
            seconds: if simple { seconds.min(10) } else { seconds },
            data,
        };
        let place = Data::Place {
            port: self.port,
            host: self.host.clone(),
        };
        let mut records = vec![
            record(&self.service, 4500, Data::Pointer(self.instance.clone())),
            record(&self.instance, 120, place),
            record(&self.instance, 4500, Data::Text(self.txt.clone())),
        ];
        records.extend(address.map(|ip| record(&self.host, 120, Data::Address(ip))));
        Some(Packet {
            id: if simple { asked.id } else { 0 },
            answer: true,
            questions: if simple {
                asked.questions.clone()
            } else {
                Vec::new()
            },
            records,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(text: &str) -> Name {
        Name::from_text(text)
    }

    fn record(of: &str, data: Data) -> Record {
        Record {
            name: name(of),
            seconds: 120,
            data,
        }
    }

    #[test]
    fn a_packet_is_read_as_it_was_written() {
        let txt = HashMap::from([("path".to_string(), "/a=b".to_string())]);
        let packet = Packet {
            id: 7,
            answer: true,
            questions: vec![(name("_x._tcp.local."), PTR)],
            records: vec![
                record(
                    "_x._tcp.local",
                    Data::Pointer(Name(vec!["Mr. X".into(), "_x".into()])),
                ),
                record(
                    "X.local",
                    Data::Place {
                        port: 8123,
                        host: name("x.local"),
                    },
                ),
                record("X.local", Data::Text(txt)),
                record("x.local", Data::Address("192.168.1.9".parse().unwrap())),
                record("x.local", Data::Address("fe80::1".parse().unwrap())),
            ],
        };
        assert_eq!(Packet::decode(&packet.encode()), Some(packet));
    }

    #[test]
    fn the_end_of_a_name_may_be_elsewhere() {
        // "local" in 12, and in 19 "x" followed by "go on in 12"
        let mut packet = vec![0u8; 12];
        packet.extend(b"\x05local\x00\x01x\xC0\x0C");
        let mut at = 19;
        assert_eq!(Name::decode(&packet, &mut at), Some(name("X.local")));
        assert_eq!(at, packet.len());
        // To itself, or further on, would have no end
        for to in [19u8, 21] {
            let mut packet = packet.clone();
            packet[22] = to;
            assert_eq!(Name::decode(&packet, &mut 19), None, "{to}");
        }
    }

    #[test]
    fn what_is_cut_short_does_no_harm() {
        let full = Packet {
            id: 1,
            answer: true,
            questions: vec![(name("a.b"), PTR)],
            records: vec![
                record("a.b", Data::Pointer(name("c.a.b"))),
                record(
                    "c.a.b",
                    Data::Place {
                        port: 1,
                        host: name("h"),
                    },
                ),
            ],
        }
        .encode();
        for end in 0..full.len() {
            let _ = Packet::decode(&full[..end]);
        }
        let mut lying = full.clone();
        for at in 0..full.len() {
            lying[at] = 0xFF;
            let _ = Packet::decode(&lying);
        }
    }

    /// Answers each question with what `say` gives, until nobody asks.
    fn network(say: impl Fn(&Name, u16) -> Vec<Record> + Send + 'static) -> SocketAddr {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let at = socket.local_addr().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        std::thread::spawn(move || {
            let mut buf = [0u8; 9000];
            while let Ok((len, from)) = socket.recv_from(&mut buf) {
                let asked = Packet::decode(&buf[..len]).unwrap();
                let (name, kind) = &asked.questions[0];
                let answer = Packet {
                    answer: true,
                    records: say(name, *kind),
                    ..Packet::default()
                };
                let _ = socket.send_to(&answer.encode(), from);
            }
        });
        at
    }

    #[test]
    fn what_was_not_said_at_first_is_asked() {
        let at = network(|_, kind| match kind {
            PTR => vec![
                record("_x._tcp.local", Data::Pointer(name("one._x._tcp.local"))),
                record("_x._tcp.local", Data::Pointer(name("lost._x._tcp.local"))),
                // It is not what was asked for
                record("_y._tcp.local", Data::Pointer(name("two._y._tcp.local"))),
            ],
            SRV => ["one._x._tcp.local", "two._y._tcp.local"]
                .map(|of| {
                    let host = name("h.local");
                    record(of, Data::Place { port: 1883, host })
                })
                .into(),
            A => vec![record(
                "H.local",
                Data::Address("10.0.0.5".parse().unwrap()),
            )],
            _ => Vec::new(),
        });
        let found = browse_at("_x._tcp.local.", Duration::from_millis(800), at).unwrap();
        // Of the lost one nobody says where it is
        let expected = Found {
            instance: "one".to_string(),
            host: "h.local".to_string(),
            port: 1883,
            addresses: vec!["10.0.0.5".parse().unwrap()],
            txt: HashMap::new(),
        };
        assert_eq!(found, [expected]);
    }

    #[test]
    fn nobody_is_an_empty_list() {
        let at = network(|_, _| Vec::new());
        let found = browse_at("_x._tcp.local.", Duration::from_millis(50), at);
        assert_eq!(found, Ok(Vec::new()));
    }

    #[cfg(feature = "p2p")]
    #[test]
    fn who_announces_is_found() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let at = socket.local_addr().unwrap();
        let txt = HashMap::from([("id".to_string(), "peer_1".to_string())]);
        let ours = Ours::new("_x._tcp.local.", "peer 1", 4000, txt.clone());
        let announcer = Announcer::on(socket, ours).unwrap();
        let browse = |service| browse_at(service, Duration::from_millis(500), at).unwrap();
        let found = browse("_X._tcp.local.");
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].instance.as_str(), found[0].port),
            ("peer 1", 4000)
        );
        assert_eq!(found[0].addresses, ["127.0.0.1".parse::<IpAddr>().unwrap()]);
        assert_eq!(found[0].txt, txt);
        assert!(browse("_other._tcp.local.").is_empty());
        drop(announcer);
        assert!(browse("_x._tcp.local.").is_empty());
    }

    #[cfg(feature = "p2p")]
    #[test]
    fn who_listens_to_everybody_gets_no_question_back() {
        let ours = Ours::new("_x._tcp.local.", "one", 4000, HashMap::new());
        let mut asked = Packet::question((name("_x._tcp.local"), PTR));
        asked.id = 9;
        let to = |port: u16| {
            let from = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
            ours.answer(&asked, from, None).unwrap()
        };
        let (everybody, alone) = (to(5353), to(40000));
        assert_eq!((everybody.id, everybody.questions.len()), (0, 0));
        assert_eq!((alone.id, alone.questions.len()), (9, 1));
        assert!(alone.records.iter().all(|r| r.seconds <= 10));
        assert_eq!(everybody.records[0].seconds, 4500);
    }
}
