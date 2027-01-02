//! Knowledge that the nodes of a cluster share.
//!
//! [`SharedRag`] puts the chunks of the shared documents in the store of the cluster, which
//! keeps copies in several nodes: they answer although the one that shared them is off. To
//! search, each node looks among the ones it keeps, and who asks joins what they say.
//!
//! A document is private unless somebody says otherwise. One that is shared can be read by
//! **every** node of the cluster; with
//! [`encrypt_shared`](DistributedRagConfig::encrypt_shared), only by those that have the key.
//! And the nodes that are asked see the question.

use crate::content_encryption::{
    ContentEncryptor, EncryptedContent, EncryptionAlgorithm, EncryptionKey,
};
use crate::distributed::{NodeId, NodeMessage};
use crate::distributed_network::NetworkNode;
use crate::distributed_rag::{
    DistributedRagConfig, DistributedRagResult, DocumentScope, SharedChunkMeta,
};
use crate::rag::{KnowledgeChunk, RagDb};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Where the chunks are in the store of the cluster.
const PLACE: &str = "rag/";

/// The most chunks that a node gives to one question, whatever it is asked for.
const MOST_PER_ANSWER: usize = 100;

/// The knowledge this node shares, and what the others share with it. See the
/// [module](self).
pub struct SharedRag {
    node: Arc<NetworkNode>,
    config: DistributedRagConfig,
    cipher: Option<ContentEncryptor>,
    ours: Mutex<Ours>,
    index: Mutex<Option<Index>>,
}

#[derive(Default)]
struct Ours {
    /// The documents whose scope has been said.
    scopes: HashMap<String, DocumentScope>,
    /// What is shared of each document: where, and what.
    shared: HashMap<String, HashMap<String, Vec<u8>>>,
}

/// What this node keeps, ready to search.
struct Index {
    keys: HashSet<String>,
    kept: Kept,
}

struct Kept {
    db: RagDb,
    /// The chunk, and how it is in the store.
    chunks: Vec<(SharedChunkMeta, Vec<u8>)>,
}

/// A chunk as it is kept.
#[derive(Serialize, Deserialize)]
enum Stored {
    Plain(SharedChunkMeta),
    Encrypted { nonce: Vec<u8>, text: Vec<u8> },
}

impl SharedRag {
    /// Shares over `node` from now on, and answers the searches of the others, until it is
    /// dropped. `key` is the one of `encrypt_shared`, the same in every node: 32 bytes of
    /// AES-256-GCM. With it, and without `encrypt_shared`, what the others encrypt can be
    /// read.
    pub fn start(
        node: Arc<NetworkNode>,
        config: DistributedRagConfig,
        key: Option<EncryptionKey>,
    ) -> Result<Arc<Self>, String> {
        if !config.enabled {
            return Err("distributed RAG is off: `enabled` is false".to_string());
        }
        if config.encrypt_shared && key.is_none() {
            return Err("encrypt_shared is on and there is no key".to_string());
        }
        let real = |key: &EncryptionKey| {
            cfg!(feature = "aes-gcm")
                && matches!(key.algorithm, EncryptionAlgorithm::Aes256Gcm)
                && key.key.len() == 32
        };
        if key.as_ref().is_some_and(|key| !real(key)) {
            return Err(
                "the key has to be one of 32 bytes for AES-256-GCM, with the feature `aes-gcm`"
                    .to_string(),
            );
        }
        let (lasts, again) = (config.shared_chunk_ttl_secs, config.refresh_interval_secs);
        if lasts > 0 && again >= lasts {
            return Err(format!(
                "what is shared lasts {lasts} s and is renewed every {again}: it would be lost \
                 in between"
            ));
        }
        let cipher = key
            .map(|mut key| {
                // Each node may have called it something else
                key.id = "shared".to_string();
                let mut cipher = ContentEncryptor::new();
                cipher.add_key(key);
                cipher.set_active_key("shared").map(|()| cipher)
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let this = Arc::new(Self {
            node,
            config,
            cipher,
            ours: Mutex::default(),
            index: Mutex::default(),
        });
        let weak = Arc::downgrade(&this);
        this.node.add_answers(move |_, asked| match asked {
            NodeMessage::RagSearch { query, limit } => {
                let limit = (*limit).min(MOST_PER_ANSWER);
                let found = weak.upgrade()?.kept_here(query, limit);
                Some(NodeMessage::RagFound {
                    chunks: found.into_iter().map(|(_, stored)| stored).collect(),
                })
            }
            _ => None,
        });
        // Without an end, or without a time to renew it, there is nothing to renew
        if lasts > 0 && again > 0 {
            let weak = Arc::downgrade(&this);
            std::thread::Builder::new()
                .name("shared-rag".to_string())
                .spawn(move || {
                    let mut last = Instant::now();
                    while let Some(this) = weak.upgrade() {
                        if last.elapsed() >= Duration::from_secs(again) {
                            last = Instant::now();
                            this.renew();
                        }
                        drop(this);
                        std::thread::sleep(Duration::from_millis(200));
                    }
                })
                .map_err(|e| format!("nobody would renew what is shared: {e}"))?;
        }
        Ok(this)
    }

    fn ours(&self) -> MutexGuard<'_, Ours> {
        self.ours.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Says whether this document is shared, from the next [`sync`](Self::sync) on. The
    /// ones of which nobody says it have `default_scope`.
    pub fn set_scope(&self, source: &str, scope: DocumentScope) {
        self.ours().scopes.insert(source.to_string(), scope);
    }

    /// Whether this document is shared.
    pub fn scope_of(&self, source: &str) -> DocumentScope {
        let said = self.ours().scopes.get(source).copied();
        said.unwrap_or(self.config.default_scope)
    }

    /// Makes what is shared be what there is now in `db` of the documents that are shared.
    /// How many chunks were added or taken away.
    pub fn sync(&self, db: &RagDb) -> Result<usize, String> {
        let sources = db.list_indexed_sources().map_err(|e| e.to_string())?;
        let mut wanted = HashMap::new();
        for (source, ..) in sources {
            if self.scope_of(&source) == DocumentScope::Shared {
                let chunks = db.chunks_of(&source).map_err(|e| e.to_string())?;
                wanted.insert(source, chunks);
            }
        }
        let gone: Vec<String> = {
            let ours = self.ours();
            let shared = ours.shared.keys();
            shared
                .filter(|s| !wanted.contains_key(*s))
                .cloned()
                .collect()
        };
        let mut changes = 0;
        for source in gone {
            changes += self.share(&source, &[])?;
        }
        for (source, chunks) in wanted {
            changes += self.share(&source, &chunks)?;
        }
        Ok(changes)
    }

    /// Of `source` these chunks are shared, and no others.
    fn share(&self, source: &str, chunks: &[KnowledgeChunk]) -> Result<usize, String> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut old = self.ours().shared.remove(source).unwrap_or_default();
        let mut shared = HashMap::new();
        let mut changes = 0;
        let mut failed = None;
        for chunk in chunks {
            let hash = crate::sha256::sha256_hex(
                format!("{source}\0{}\0{}", chunk.section, chunk.content).as_bytes(),
            );
            let key = format!("{PLACE}{hash}");
            if let Some(known) = old.remove(&key) {
                shared.insert(key, known);
                continue;
            }
            let meta = SharedChunkMeta {
                chunk_hash: hash,
                source: source.to_string(),
                document_id: source.to_string(),
                owner_node: self.node.node_id().to_hex(),
                content: chunk.content.clone(),
                section: chunk.section.clone(),
                base_score: 0.0,
                tokens: chunk.token_count,
                // The store makes it expire, and it is renewed there
                ttl_secs: 0,
                created_at: now,
            };
            let stored = self
                .wrap(meta)
                .and_then(|stored| self.put(&key, &stored).map(|()| stored));
            match stored {
                Ok(stored) => {
                    shared.insert(key, stored);
                    changes += 1;
                }
                Err(e) => failed = Some(e),
            }
        }
        for key in old.keys() {
            self.node.delete(key)?;
            changes += 1;
        }
        if !shared.is_empty() {
            self.ours().shared.insert(source.to_string(), shared);
        }
        match failed {
            Some(e) => Err(format!("'{source}' is not shared whole: {e}")),
            None => Ok(changes),
        }
    }

    fn put(&self, key: &str, stored: &[u8]) -> Result<(), String> {
        match self.config.shared_chunk_ttl_secs {
            0 => self.node.store(key, stored.to_vec()),
            secs => {
                let lasts = Duration::from_secs(secs);
                self.node.store_with_ttl(key, stored.to_vec(), lasts)
            }
        }
    }

    /// Puts again what is ours, so that it does not expire.
    fn renew(&self) {
        let all: Vec<(String, Vec<u8>)> = {
            let ours = self.ours();
            let chunks = ours.shared.values().flatten();
            chunks
                .map(|(key, stored)| (key.clone(), stored.clone()))
                .collect()
        };
        for (key, stored) in all {
            // It may have stopped being shared meanwhile
            let still = self
                .ours()
                .shared
                .values()
                .any(|all| all.contains_key(&key));
            if still {
                if let Err(e) = self.put(&key, &stored) {
                    log::warn!("a shared chunk was not renewed: {e}");
                }
            }
        }
    }

    fn wrap(&self, meta: SharedChunkMeta) -> Result<Vec<u8>, String> {
        let stored = match &self.cipher {
            Some(cipher) if self.config.encrypt_shared => {
                let plain = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
                let hidden = cipher.encrypt(&plain).map_err(|e| e.to_string())?;
                Stored::Encrypted {
                    nonce: hidden.nonce,
                    text: hidden.ciphertext,
                }
            }
            _ => Stored::Plain(meta),
        };
        serde_json::to_vec(&stored).map_err(|e| e.to_string())
    }

    /// `None` if it is not a chunk, or it is encrypted with a key that is not ours.
    fn unwrap(&self, stored: &[u8]) -> Option<SharedChunkMeta> {
        match serde_json::from_slice(stored).ok()? {
            Stored::Plain(meta) => Some(meta),
            Stored::Encrypted { nonce, text } => {
                let hidden = EncryptedContent {
                    ciphertext: text,
                    nonce,
                    algorithm: EncryptionAlgorithm::Aes256Gcm,
                    key_id: "shared".to_string(),
                };
                let plain = self.cipher.as_ref()?.decrypt(&hidden).ok()?;
                serde_json::from_slice(&plain).ok()
            }
        }
    }

    /// The best of what this node keeps, whoever shared it, as it is in the store: one that
    /// is encrypted goes encrypted.
    fn kept_here(&self, query: &str, limit: usize) -> Vec<(SharedChunkMeta, Vec<u8>)> {
        let keys: HashSet<String> = self.node.local_keys(PLACE).into_iter().collect();
        let mut index = self.index.lock().unwrap_or_else(|e| e.into_inner());
        if index.as_ref().is_none_or(|index| index.keys != keys) {
            let stored = keys.iter().filter_map(|key| self.node.local_get(key));
            let chunks = stored.filter_map(|stored| Some((self.unwrap(&stored)?, stored)));
            match Kept::new(chunks.collect()) {
                Ok(kept) => *index = Some(Index { keys, kept }),
                Err(e) => {
                    log::error!("what the cluster shares cannot be searched: {e}");
                    return Vec::new();
                }
            }
        }
        let found = index.as_ref().map(|index| index.kept.best(query, limit));
        found.unwrap_or_default()
    }

    /// The best `max_distributed_chunks` for `query` of what the cluster shares, leaving out
    /// what is in `local`.
    ///
    /// Who does not answer in `query_timeout_secs` is not waited for. If `cancellable`, it
    /// ends with what it has as soon as `cancel` is `true`.
    pub fn search(
        &self,
        query: &str,
        local: &[KnowledgeChunk],
        cancel: Option<&AtomicBool>,
    ) -> (Vec<SharedChunkMeta>, DistributedRagResult) {
        let most = self.config.max_distributed_chunks;
        let until = Instant::now() + Duration::from_secs(self.config.query_timeout_secs);
        let (tell, answers) = mpsc::channel();
        let peers: Vec<NodeId> = self.node.peers().into_iter().map(|(id, ..)| id).collect();
        let mut waiting = peers.len();
        for peer in peers {
            let (node, tell) = (Arc::clone(&self.node), tell.clone());
            let question = NodeMessage::RagSearch {
                query: query.to_string(),
                // Some may be repeated, or be here already
                limit: most.saturating_add(local.len()),
            };
            std::thread::spawn(move || {
                let _ = tell.send((peer, node.request(&peer, question)));
            });
        }
        let limit = most.saturating_add(local.len());
        let mut found = vec![(self.node.node_id(), self.kept_here(query, limit))];
        let cancelled =
            || self.config.cancellable && cancel.is_some_and(|c| c.load(Ordering::SeqCst));
        while waiting > 0 && !cancelled() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                log::warn!("{waiting} nodes have not answered the search in time");
                break;
            }
            match answers.recv_timeout(left.min(Duration::from_millis(50))) {
                Ok((peer, Ok(NodeMessage::RagFound { chunks }))) => {
                    waiting -= 1;
                    let chunks = chunks.into_iter().take(MOST_PER_ANSWER);
                    let chunks = chunks.filter_map(|c| Some((self.unwrap(&c)?, c)));
                    found.push((peer, chunks.collect()));
                }
                Ok((peer, other)) => {
                    waiting -= 1;
                    log::debug!("node {peer} does not search what is shared: {other:?}");
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        let here: HashSet<(&str, &str)> = local
            .iter()
            .map(|c| (c.source.as_str(), c.content.as_str()))
            .collect();
        let (mut seen, mut from) = (HashSet::new(), HashMap::new());
        let mut all = Vec::new();
        for (peer, chunks) in found {
            for (meta, stored) in chunks {
                let known = here.contains(&(meta.source.as_str(), meta.content.as_str()));
                if !known && seen.insert(meta.chunk_hash.clone()) {
                    from.insert(meta.chunk_hash.clone(), peer);
                    all.push((meta, stored));
                }
            }
        }
        // The notes of each node are of its own part: they are not compared
        let best = Kept::new(all).map(|kept| kept.best(query, most));
        let best: Vec<SharedChunkMeta> = match best {
            Ok(best) => best.into_iter().map(|(meta, _)| meta).collect(),
            Err(e) => {
                log::error!("what the cluster answers cannot be ordered: {e}");
                Vec::new()
            }
        };
        let who = best.iter().filter_map(|meta| from.get(&meta.chunk_hash));
        let mut who: Vec<String> = who.map(NodeId::to_hex).collect();
        who.sort();
        who.dedup();
        let result = DistributedRagResult {
            local_chunks: local.len(),
            distributed_chunks: best.len(),
            total_chunks: local.len() + best.len(),
            contributing_nodes: who,
        };
        (best, result)
    }
}

impl Kept {
    fn new(chunks: Vec<(SharedChunkMeta, Vec<u8>)>) -> Result<Self, String> {
        let db = RagDb::in_memory().map_err(|e| e.to_string())?;
        let of = |(id, (meta, _)): (usize, &(SharedChunkMeta, Vec<u8>))| KnowledgeChunk {
            id: id as i64 + 1,
            source: meta.source.clone(),
            section: meta.section.clone(),
            content: meta.content.clone(),
            token_count: 0,
        };
        db.add_chunks(chunks.iter().enumerate().map(of))
            .map_err(|e| e.to_string())?;
        Ok(Self { db, chunks })
    }

    /// The same order that a search in the knowledge of this machine gives.
    fn best(&self, query: &str, limit: usize) -> Vec<(SharedChunkMeta, Vec<u8>)> {
        let found = self.db.search_knowledge(query, usize::MAX, limit);
        let found = found.unwrap_or_else(|e| {
            log::error!("the search in what is shared failed: {e}");
            Vec::new()
        });
        let chunks = found.iter().filter_map(|chunk| {
            let at = usize::try_from(chunk.id).ok()?.checked_sub(1)?;
            self.chunks.get(at).cloned()
        });
        chunks.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed_network::tests::{a_cluster, eventually};

    const MANUAL: &str = "# Pump\n\nThe pump needs oil every ninety days.\n\n# Valve\n\n\
                          The valve opens to the left.\n";

    fn on() -> DistributedRagConfig {
        DistributedRagConfig {
            enabled: true,
            default_scope: DocumentScope::Shared,
            ..Default::default()
        }
    }

    fn a_db(documents: &[(&str, &str)]) -> RagDb {
        let db = RagDb::in_memory().expect("a database");
        for (source, text) in documents {
            db.index_document(source, text).expect("indexed");
        }
        db
    }

    fn texts(found: &[SharedChunkMeta]) -> String {
        let texts: Vec<&str> = found.iter().map(|m| m.content.as_str()).collect();
        texts.join("|")
    }

    /// Two nodes that know each other.
    fn two() -> ([Arc<NetworkNode>; 2], Vec<tempfile::TempDir>) {
        let (nodes, dirs) = a_cluster([|c| c, |c| c]);
        let [a, b] = nodes.map(Arc::new);
        a.connect(b.local_addr()).expect("connected");
        eventually("each has the other", || b.peer_count() == 1);
        ([a, b], dirs)
    }

    #[test]
    fn one_finds_what_the_other_shares_and_only_that() {
        let ([a, b], _dirs) = two();
        let ours = SharedRag::start(a, on(), None).unwrap();
        let theirs = SharedRag::start(b.clone(), on(), None).unwrap();
        theirs.set_scope("diary", DocumentScope::Private);
        let mut db = a_db(&[("manual", MANUAL), ("diary", "My pump and I.")]);
        assert!(theirs.sync(&db).unwrap() > 0);
        assert_eq!(theirs.sync(&db), Ok(0), "nothing has changed");

        let (found, said) = ours.search("pump oil", &[], None);
        assert!(texts(&found).contains("ninety days"), "{found:?}");
        assert!(!texts(&found).contains("My pump"), "{found:?}");
        assert_eq!(found[0].owner_node, b.node_id().to_hex());
        assert_eq!(said.distributed_chunks, found.len());
        assert!(!said.contributing_nodes.is_empty());

        // What is here already is not repeated
        let local = db.search_knowledge("pump oil", 1000, 10).unwrap();
        let (again, said) = ours.search("pump oil", &local, None);
        assert!(!texts(&again).contains("ninety days"), "{again:?}");
        assert_eq!(said.local_chunks, local.len());

        // A new version takes the place of the old one, and one that is no longer
        // shared goes
        db.index_document("manual", "# Pump\n\nThe pump needs oil every week.\n")
            .unwrap();
        theirs.sync(&db).unwrap();
        eventually("the old one is gone", || {
            let found = texts(&ours.search("pump oil", &[], None).0);
            found.contains("every week") && !found.contains("ninety")
        });
        theirs.set_scope("manual", DocumentScope::Private);
        theirs.sync(&db).unwrap();
        eventually("it is private", || {
            ours.search("pump oil", &[], None).0.is_empty()
        });
        db = a_db(&[]);
        assert_eq!(theirs.sync(&db), Ok(0));
    }

    #[test]
    fn no_more_than_it_says() {
        let ([a, b], _dirs) = two();
        let config = DistributedRagConfig {
            max_distributed_chunks: 2,
            ..on()
        };
        let ours = SharedRag::start(a, config, None).unwrap();
        let theirs = SharedRag::start(b, on(), None).unwrap();
        let notes: Vec<(String, String)> = (0..5)
            .map(|n| (format!("note{n}"), format!("The pump number {n}.")))
            .collect();
        let notes: Vec<(&str, &str)> = notes.iter().map(|(a, b)| (&**a, &**b)).collect();
        theirs.sync(&a_db(&notes)).unwrap();
        assert_eq!(ours.search("pump", &[], None).0.len(), 2);
    }

    #[cfg(feature = "aes-gcm")]
    #[test]
    fn without_the_key_what_is_encrypted_is_not_found() {
        let ([a, b], _dirs) = two();
        let key = |byte: u8| {
            let algorithm = EncryptionAlgorithm::Aes256Gcm;
            Some(EncryptionKey::new("mine", vec![byte; 32], algorithm))
        };
        let config = DistributedRagConfig {
            encrypt_shared: true,
            ..on()
        };
        let theirs = SharedRag::start(b.clone(), config, key(7)).unwrap();
        theirs.sync(&a_db(&[("manual", MANUAL)])).unwrap();
        for stored in b.local_keys(PLACE) {
            let stored = b.local_get(&stored).unwrap();
            assert!(!String::from_utf8_lossy(&stored).contains("pump"));
        }
        for (key, finds) in [(None, false), (key(8), false), (key(7), true)] {
            let ours = SharedRag::start(a.clone(), on(), key).unwrap();
            let found = ours.search("pump oil", &[], None).0;
            assert_eq!(!found.is_empty(), finds);
        }
    }

    #[test]
    fn what_is_shared_lasts_while_somebody_renews_it() {
        let ([a, b], _dirs) = two();
        let config = DistributedRagConfig {
            shared_chunk_ttl_secs: 2,
            refresh_interval_secs: 1,
            ..on()
        };
        let ours = SharedRag::start(a, on(), None).unwrap();
        let theirs = SharedRag::start(b, config, None).unwrap();
        theirs.sync(&a_db(&[("manual", MANUAL)])).unwrap();
        std::thread::sleep(Duration::from_millis(3500));
        assert!(!ours.search("pump oil", &[], None).0.is_empty(), "renewed");
        drop(theirs);
        eventually("nobody renews it", || {
            ours.search("pump oil", &[], None).0.is_empty()
        });
    }

    #[test]
    fn who_does_not_answer_is_not_waited_for() {
        let ([a, b], _dirs) = two();
        b.add_answers(|_, asked| {
            matches!(asked, NodeMessage::RagSearch { .. })
                .then(|| std::thread::sleep(Duration::from_secs(5)));
            None
        });
        let search = |secs, cancellable, cancel: bool| {
            let config = DistributedRagConfig {
                query_timeout_secs: secs,
                cancellable,
                ..on()
            };
            let ours = SharedRag::start(a.clone(), config, None).unwrap();
            let cancel = AtomicBool::new(cancel);
            let start = Instant::now();
            ours.search("pump", &[], Some(&cancel));
            start.elapsed()
        };
        assert!(search(1, true, true) < Duration::from_millis(900));
        for waited in [search(1, false, true), search(1, true, false)] {
            assert!(waited >= Duration::from_millis(900), "{waited:?}");
            assert!(waited < Duration::from_millis(1900), "{waited:?}");
        }
    }

    #[test]
    fn what_cannot_be_done_is_said_at_the_start() {
        let ([a], _dirs) = a_cluster([|c| c]);
        let a = Arc::new(a);
        let why = |config, key| SharedRag::start(a.clone(), config, key).err().unwrap();
        assert!(why(DistributedRagConfig::default(), None).contains("enabled"));
        let encrypted = DistributedRagConfig {
            encrypt_shared: true,
            ..on()
        };
        assert!(why(encrypted.clone(), None).contains("no key"));
        let toy = EncryptionKey::new("toy", vec![1; 32], EncryptionAlgorithm::Xor);
        assert!(why(encrypted, Some(toy)).contains("AES-256-GCM"));
        let lost = DistributedRagConfig {
            shared_chunk_ttl_secs: 10,
            refresh_interval_secs: 10,
            ..on()
        };
        assert!(why(lost, None).contains("in between"));
    }
}
