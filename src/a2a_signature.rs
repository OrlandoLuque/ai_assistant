//! What an A2A agent signs, and how whoever asked checks it.
//!
//! The signature is over the question too: the method, the request id and its
//! parameters. So a result is not taken for the answer to something else, nor
//! for the answer to a question that was changed on the way.
//!
//! It proves that the holder of a key said it. It does not prove that it is
//! true, nor who holds the key: that is what
//! [`A2AClient::with_agent_key`](crate::a2a_protocol::A2AClient::with_agent_key)
//! is for.

use crate::error::AiError;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

/// The key an agent signs its results with (Ed25519).
#[derive(Clone)]
pub struct AgentKey(SigningKey);

impl AgentKey {
    /// A new one. It is lost with the process: for one that stays, see
    /// [`load_or_create`](Self::load_or_create).
    pub fn random() -> Self {
        // Each UUID has 122 random bits of the system's generator.
        let mut seed = Sha256::new();
        for _ in 0..3 {
            seed.update(uuid::Uuid::new_v4().as_bytes());
        }
        Self::from_bytes(seed.finalize().into())
    }

    /// The key whose secret is `secret`.
    pub fn from_bytes(secret: [u8; 32]) -> Self {
        Self(SigningKey::from_bytes(&secret))
    }

    /// The key kept in `path`, or a new one that is kept there. On Unix only
    /// its owner can read the file; on Windows, whoever can read its folder.
    pub fn load_or_create(path: impl AsRef<Path>) -> Result<Self, AiError> {
        let path = path.as_ref();
        let failed = |e: &dyn std::fmt::Display| {
            AiError::Other(format!("agent key {}: {e}", path.display()))
        };
        let key = Self::random();
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(path) {
            Ok(mut file) => {
                use std::io::Write;
                file.write_all(hex(&key.0.to_bytes()).as_bytes())
                    .and_then(|()| file.sync_all())
                    .map_err(|e| failed(&e))?;
                Ok(key)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let text = std::fs::read_to_string(path).map_err(|e| failed(&e))?;
                let secret = bytes::<32>(text.trim())
                    .ok_or_else(|| failed(&"it is not 64 hexadecimal digits"))?;
                Ok(Self::from_bytes(secret))
            }
            Err(e) => Err(failed(&e)),
        }
    }

    /// The public half, which others check the signature with: 64 hexadecimal
    /// digits.
    pub fn public(&self) -> String {
        hex(self.0.verifying_key().as_bytes())
    }

    pub(crate) fn sign(&self, said: &Value) -> AgentSignature {
        AgentSignature {
            agent_key: self.public(),
            value: hex(&self.0.sign(text_of(said).as_bytes()).to_bytes()),
        }
    }
}

impl std::fmt::Debug for AgentKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AgentKey({}, secret not shown)", self.public())
    }
}

/// The signature that comes with a result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSignature {
    /// The public key of who signs, in hexadecimal.
    pub agent_key: String,
    /// The Ed25519 signature, in hexadecimal.
    pub value: String,
}

impl AgentSignature {
    /// Whether the holder of `agent_key` signed `said`.
    pub(crate) fn is_of(&self, said: &Value) -> bool {
        let check = || {
            let key = VerifyingKey::from_bytes(&bytes::<32>(&self.agent_key)?).ok()?;
            let signature = Signature::from_bytes(&bytes::<64>(&self.value)?);
            key.verify_strict(text_of(said).as_bytes(), &signature).ok()
        };
        check().is_some()
    }
}

/// What is signed of an answer.
pub(crate) fn answer_to(method: &str, id: &Value, params: &Value, result: &Value) -> Value {
    serde_json::json!({ "method": method, "id": id, "params": params, "result": result })
}

/// `said` as text, always the same one: without spaces, and the fields of each
/// object in order.
fn text_of(said: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Object(fields) => {
                let mut fields: Vec<_> = fields.iter().collect();
                fields.sort_by(|a, b| a.0.cmp(b.0));
                out.push('{');
                for (i, (name, value)) in fields.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&Value::from(name.as_str()).to_string());
                    out.push(':');
                    write(value, out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    // As whoever gets it reads it: a decimal number may lose its last digit on
    // the way through text.
    let read = serde_json::from_str(&said.to_string()).unwrap_or_else(|_| said.clone());
    let mut out = String::from("a2a-signature-1\n");
    write(&read, &mut out);
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn bytes<const N: usize>(text: &str) -> Option<[u8; N]> {
    if text.len() != 2 * N || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0; N];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(text.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_signature_is_of_what_was_signed_and_of_nothing_else() {
        let key = AgentKey::from_bytes([7; 32]);
        let said = json!({ "b": [1, "two", null], "a": { "d": 0.1, "c": "\n\u{f1}" } });
        let signature = key.sign(&said);
        assert!(signature.is_of(&said));
        // The order of the fields is not part of what is said.
        let text = r#"{"a":{"c":"\n\u00f1","d":0.1},"b":[1,"two",null]}"#;
        assert!(signature.is_of(&serde_json::from_str(text).unwrap()));
        assert!(!signature.is_of(&json!({ "b": ["two", 1, null], "a": said["a"] })));

        let mut other = signature.clone();
        other.agent_key = AgentKey::from_bytes([8; 32]).public();
        assert!(!other.is_of(&said));
        for broken in ["", "zz", "\u{f1}"] {
            let mut bad = signature.clone();
            bad.value = broken.to_string();
            assert!(!bad.is_of(&said));
        }
    }

    #[test]
    fn what_is_signed_has_the_question_and_is_always_written_the_same() {
        let said = |params: Value| text_of(&answer_to("m", &json!(1), &params, &json!("ok")));
        assert_eq!(
            said(json!({ "b": [2, true], "a": null })),
            "a2a-signature-1\n\
             {\"id\":1,\"method\":\"m\",\"params\":{\"a\":null,\"b\":[2,true]},\"result\":\"ok\"}"
        );
        assert_ne!(said(json!({ "pay": 1 })), said(json!({ "pay": 2 })));
    }

    #[test]
    fn a_number_with_decimals_survives_the_trip() {
        let key = AgentKey::random();
        for n in [0.1 + 0.2, 1.0 / 3.0, 1e-300, 123_456_789.123_456_78, 5e22] {
            let signature = key.sign(&json!({ "n": n }));
            let arrived: Value = serde_json::from_str(&json!({ "n": n }).to_string()).unwrap();
            assert!(signature.is_of(&arrived), "{n}");
        }
    }

    #[test]
    fn a_kept_key_is_the_same_the_next_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("agent.key");
        let first = AgentKey::load_or_create(&path).unwrap();
        assert_eq!(
            AgentKey::load_or_create(&path).unwrap().public(),
            first.public()
        );
        assert_ne!(AgentKey::random().public(), first.public());
        std::fs::write(&path, "not a key").unwrap();
        assert!(AgentKey::load_or_create(&path).is_err(), "nor replaced");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not a key");
        let secret = hex(&first.0.to_bytes());
        assert!(!format!("{first:?}").contains(&secret));
    }
}
