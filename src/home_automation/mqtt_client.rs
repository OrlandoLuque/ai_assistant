// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! The part of MQTT 3.1.1 that a home needs: log in to a broker, publish a
//! command and wait until the broker says it has it, and read what arrives on
//! some topics. Without TLS: a broker that asks for it is refused by name.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// How long a broker may take to accept the connection or to answer.
const PATIENCE: Duration = Duration::from_secs(10);
/// The largest message that is read. The protocol allows 256 MB.
const LARGEST: usize = 4 * 1024 * 1024;

const CONNACK: u8 = 2;
const PUBLISH: u8 = 3;
const PUBACK: u8 = 4;
const SUBACK: u8 = 9;

pub(super) struct Login<'a> {
    pub client_id: &'a str,
    pub username: Option<&'a str>,
    pub password: Option<&'a str>,
    pub keepalive_secs: u64,
}

pub(super) struct MqttConnection {
    stream: TcpStream,
    // What has arrived and is not a whole packet yet
    pending: Vec<u8>,
}

impl MqttConnection {
    pub fn open(broker_url: &str, login: &Login) -> Result<Self, String> {
        let address = broker_url
            .strip_prefix("mqtt://")
            .or_else(|| broker_url.strip_prefix("tcp://"))
            .ok_or("MQTT over TLS is not available: only `mqtt://` brokers can be reached")?
            .trim_end_matches('/');
        let address = if address.contains(':') {
            address.to_string()
        } else {
            format!("{address}:1883")
        };
        let failed = |e: std::io::Error| format!("the MQTT broker at {address}: {e}");
        let mut last = Err(format!("the MQTT broker at {address}: no such host"));
        for at in address.to_socket_addrs().map_err(failed)? {
            last = TcpStream::connect_timeout(&at, PATIENCE).map_err(failed);
            if last.is_ok() {
                break;
            }
        }
        let stream = last?;
        stream.set_read_timeout(Some(PATIENCE)).map_err(failed)?;
        stream.set_write_timeout(Some(PATIENCE)).map_err(failed)?;
        let mut connection = Self {
            stream,
            pending: Vec::new(),
        };

        let mut flags = 0x02; // a clean session
        let mut texts = text(login.client_id)?;
        if let Some(name) = login.username {
            flags |= 0x80;
            texts.extend(text(name)?);
            // Without a name there can be no password in 3.1.1
            if let Some(password) = login.password {
                flags |= 0x40;
                texts.extend(text(password)?);
            }
        }
        let mut body = text("MQTT")?;
        body.extend([4, flags]);
        let keepalive = u16::try_from(login.keepalive_secs).unwrap_or(u16::MAX);
        body.extend(keepalive.to_be_bytes());
        body.extend(texts);
        connection.send(0x10, &body)?;
        match connection.wait_for(CONNACK)?.get(1) {
            Some(0) => Ok(connection),
            Some(4 | 5) => Err("the MQTT broker refused the user name or the password".into()),
            code => Err(format!("the MQTT broker refused the connection: {code:?}")),
        }
    }

    /// Publishes and waits for the broker to say it has it.
    pub fn publish(&mut self, topic: &str, payload: &[u8]) -> Result<(), String> {
        let mut body = text(topic)?;
        body.extend([0, 1]); // the number of this message
        body.extend(payload);
        self.send(0x32, &body)?; // at least once
        self.wait_for(PUBACK).map(|_| ())
    }

    pub fn subscribe(&mut self, topics: &[String]) -> Result<(), String> {
        let mut body = vec![0, 1];
        for topic in topics {
            body.extend(text(topic)?);
            body.push(0); // at most once
        }
        self.send(0x82, &body)?;
        let answer = self.wait_for(SUBACK)?;
        match answer
            .get(2..)
            .unwrap_or_default()
            .iter()
            .position(|c| *c == 0x80)
        {
            Some(i) => Err(format!("the MQTT broker refused {:?}", topics.get(i))),
            None => Ok(()),
        }
    }

    /// The next message, as its topic and its content. `None` if none arrives in
    /// `wait`.
    pub fn next_message(&mut self, wait: Duration) -> Result<Option<(String, Vec<u8>)>, String> {
        self.stream
            .set_read_timeout(Some(wait.max(Duration::from_millis(1))))
            .map_err(|e| e.to_string())?;
        while let Some((head, body)) = self.packet()? {
            if head >> 4 != PUBLISH {
                continue;
            }
            let wrong = "the MQTT broker sent a message cut short";
            let length = body.get(..2).ok_or(wrong)?;
            let end = 2 + usize::from(u16::from_be_bytes([length[0], length[1]]));
            let topic = String::from_utf8_lossy(body.get(2..end).ok_or(wrong)?).to_string();
            // A message that wants an answer carries its number after the topic
            let numbered = head & 0x06 != 0;
            let from = if numbered { end + 2 } else { end };
            return Ok(Some((topic, body.get(from..).ok_or(wrong)?.to_vec())));
        }
        Ok(None)
    }

    /// Tells the broker that this end is still here.
    pub fn ping(&mut self) -> Result<(), String> {
        self.send(0xC0, &[])
    }

    fn send(&mut self, head: u8, body: &[u8]) -> Result<(), String> {
        let mut packet = vec![head];
        let mut length = body.len();
        loop {
            let digit = (length % 128) as u8;
            length /= 128;
            packet.push(if length > 0 { digit | 0x80 } else { digit });
            if length == 0 {
                break;
            }
        }
        packet.extend(body);
        self.stream
            .write_all(&packet)
            .map_err(|e| format!("the MQTT broker: {e}"))
    }

    fn wait_for(&mut self, kind: u8) -> Result<Vec<u8>, String> {
        while let Some((head, body)) = self.packet()? {
            if head >> 4 == kind {
                return Ok(body);
            }
        }
        Err("the MQTT broker did not answer".to_string())
    }

    /// A whole packet. `None` when the read ran out of time; what had arrived
    /// stays for the next call.
    fn packet(&mut self) -> Result<Option<(u8, Vec<u8>)>, String> {
        loop {
            if let Some((start, length)) = lengths(&self.pending)? {
                if self.pending.len() >= start + length {
                    let rest = self.pending.split_off(start + length);
                    let packet = std::mem::replace(&mut self.pending, rest);
                    return Ok(Some((packet[0], packet[start..].to_vec())));
                }
            }
            let mut chunk = [0u8; 4096];
            match self.stream.read(&mut chunk) {
                Ok(0) => return Err("the MQTT broker closed the connection".to_string()),
                Ok(n) => self.pending.extend(&chunk[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Ok(None)
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(format!("the MQTT broker: {e}")),
            }
        }
    }
}

impl Drop for MqttConnection {
    fn drop(&mut self) {
        let _ = self.send(0xE0, &[]);
    }
}

/// Where the body of the packet starts and how long it is, once they have arrived.
fn lengths(bytes: &[u8]) -> Result<Option<(usize, usize)>, String> {
    let mut length = 0usize;
    for (i, digit) in bytes.iter().skip(1).enumerate() {
        if i == 4 {
            return Err("the MQTT broker sent something that is not MQTT".to_string());
        }
        length += usize::from(digit & 0x7F) << (7 * i);
        if digit & 0x80 == 0 {
            if length > LARGEST {
                return Err(format!("the MQTT broker sent {length} bytes at once"));
            }
            return Ok(Some((i + 2, length)));
        }
    }
    Ok(None)
}

fn text(value: &str) -> Result<Vec<u8>, String> {
    let length = u16::try_from(value.len()).map_err(|_| "a text too long for MQTT")?;
    let mut out = length.to_be_bytes().to_vec();
    out.extend(value.as_bytes());
    Ok(out)
}

/// A broker that says yes to everything, for the tests of the three files that
/// talk to one. It keeps the packets it gets and sends `messages` to whoever
/// subscribes.
#[cfg(test)]
pub(super) mod fake {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    pub struct Broker {
        pub url: String,
        pub packets: Arc<Mutex<Vec<(u8, Vec<u8>)>>>,
    }

    impl Broker {
        pub fn start(accepts: u8, messages: Vec<(&'static str, &'static str)>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
            let url = format!("mqtt://{}", listener.local_addr().expect("its address"));
            let packets: Arc<Mutex<Vec<(u8, Vec<u8>)>>> = Arc::default();
            let seen = packets.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut peer = MqttConnection {
                        stream,
                        pending: Vec::new(),
                    };
                    while let Ok(Some((head, body))) = peer.packet() {
                        seen.lock().expect("the list").push((head, body));
                        let _ = match head >> 4 {
                            1 => peer.send(0x20, &[0, accepts]),
                            3 => peer.send(0x40, &[0, 1]),
                            8 => {
                                let _ = peer.send(0x90, &[0, 1, 0]);
                                for (topic, payload) in &messages {
                                    let mut body = text(topic).expect("short");
                                    body.extend(payload.as_bytes());
                                    let _ = peer.send(0x30, &body);
                                }
                                Ok(())
                            }
                            _ => Ok(()),
                        };
                    }
                }
            });
            Self { url, packets }
        }

        /// What was published, as topic and content.
        pub fn published(&self) -> Vec<(String, String)> {
            let packets = self.packets.lock().expect("the list");
            packets
                .iter()
                .filter(|(head, _)| head >> 4 == PUBLISH)
                .map(|(_, body)| {
                    let end = 2 + usize::from(body[1]);
                    let read = |b: &[u8]| String::from_utf8_lossy(b).to_string();
                    (read(&body[2..end]), read(&body[end + 2..]))
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    const LOGIN: Login = Login {
        client_id: "test",
        username: Some("ana"),
        password: Some("secret"),
        keepalive_secs: 30,
    };

    #[test]
    fn it_logs_in_and_publishes() {
        let broker = fake::Broker::start(0, vec![]);
        let long = "x".repeat(300);
        let mut connection = MqttConnection::open(&broker.url, &LOGIN).expect("connects");
        connection
            .publish("a/b", long.as_bytes())
            .expect("published");
        assert_eq!(broker.published(), [("a/b".to_string(), long)]);
        let hello = broker.packets.lock().unwrap()[0].1.clone();
        assert_eq!(
            hello,
            b"\x00\x04MQTT\x04\xC2\x00\x1E\x00\x04test\x00\x03ana\x00\x06secret"
        );
    }

    #[test]
    fn a_message_that_the_broker_never_took_is_not_published() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
        let url = format!("mqtt://{}", listener.local_addr().expect("its address"));
        let broker = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("the client");
            let mut peer = MqttConnection {
                stream,
                pending: Vec::new(),
            };
            peer.packet().expect("the login");
            peer.send(0x20, &[0, 0]).expect("the answer");
            peer.packet().expect("the message"); // and it goes away
        });
        let mut connection = MqttConnection::open(&url, &LOGIN).expect("connects");
        assert!(connection.publish("a/b", b"x").is_err());
        broker.join().expect("the broker");
    }

    #[test]
    fn what_a_broker_refuses_is_an_error() {
        let broker = fake::Broker::start(5, vec![]);
        let error = MqttConnection::open(&broker.url, &LOGIN).err().expect("no");
        assert!(error.contains("password"), "{error}");
        let error = MqttConnection::open("mqtts://localhost", &LOGIN)
            .err()
            .expect("no");
        assert!(error.contains("TLS"), "{error}");
    }

    #[test]
    fn it_reads_what_arrives_on_a_topic() {
        let broker = fake::Broker::start(0, vec![("a/b", "one"), ("a/c", "")]);
        let mut connection = MqttConnection::open(&broker.url, &LOGIN).expect("connects");
        connection
            .subscribe(&["a/+".to_string()])
            .expect("subscribed");
        let wait = Duration::from_secs(5);
        let first = connection.next_message(wait).expect("reads").expect("one");
        assert_eq!(first, ("a/b".to_string(), b"one".to_vec()));
        let second = connection.next_message(wait).expect("reads").expect("two");
        assert_eq!(second, ("a/c".to_string(), Vec::new()));
        let short = Duration::from_millis(30);
        assert!(connection
            .next_message(short)
            .expect("still open")
            .is_none());
    }

    #[test]
    fn a_length_that_is_not_one_is_refused() {
        assert_eq!(lengths(&[0x30, 0x80]), Ok(None));
        assert_eq!(lengths(&[0x30, 0x80, 0x01]), Ok(Some((3, 128))));
        assert!(lengths(&[0x30, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]).is_err());
        assert!(lengths(&[0x30, 0xFF, 0xFF, 0xFF, 0x7F]).is_err());
    }
}
