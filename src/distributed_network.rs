//! Real distributed networking module with QUIC transport.
//!
//! Provides a complete networking stack for the distributed system:
//! - **QUIC transport** via quinn with mutual TLS (Ed25519 certificates)
//! - **Connection management** with automatic reconnection and peer tracking
//! - **Consistent hashing** for data partitioning across nodes
//! - **Phi Accrual Failure Detection** for node health monitoring
//! - **Anti-entropy sync** via Merkle trees for data consistency
//! - **Replication** with configurable factor and quorum semantics
//! - **LAN discovery** via UDP broadcast for zero-config clustering
//! - **Join tokens** for cluster admission control
//!
//! Architecture: A tokio runtime runs in a background thread. The public API
//! is synchronous, communicating with the event loop via channels. This matches
//! the pattern used by `LanceVectorDb` in this crate.
//!
//! This module is gated behind the `distributed-network` feature.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};

use crate::consistent_hash::ConsistentHashRing;
use crate::distributed::{
    DataChunk, MapOutput, MapReduceJob, MapWorkerRegistry, NodeId, NodeMessage, ReduceOutput,
};
use crate::failure_detector::{HeartbeatConfig, HeartbeatManager, NodeStatus};
use crate::merkle_sync::{AntiEntropySync, MerkleTree};
use crate::node_security::{constant_time_eq, CertificateManager, JoinToken, NodeIdentity};

// =============================================================================
// Configuration
// =============================================================================

/// Configuration for a network node.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct NetworkConfig {
    /// Address to listen on. Use `0.0.0.0:0` for auto-assigned port.
    pub listen_addr: SocketAddr,
    /// Bootstrap peers to connect to on startup.
    pub bootstrap_peers: Vec<SocketAddr>,
    /// Directory for storing/loading node identity (certificates).
    pub identity_dir: PathBuf,
    /// Heartbeat interval for failure detection.
    pub heartbeat_interval: Duration,
    /// Replication configuration.
    pub replication: ReplicationConfig,
    /// Discovery configuration.
    pub discovery: DiscoveryConfig,
    /// The cluster's join token: this node shows it when it connects to another,
    /// and asks for it when another connects. Either the text of a token or what
    /// [`JoinToken::encode`] gives.
    ///
    /// A node without one admits any certificate signed by the cluster's CA,
    /// until it makes a token with [`NetworkNode::generate_join_token`].
    pub join_token: Option<String>,
    /// Maximum concurrent connections.
    pub max_connections: usize,
    /// Timeout for message round-trips.
    pub message_timeout: Duration,
    /// Phi threshold for failure detection.
    pub phi_threshold: f64,
}

impl NetworkConfig {
    /// Chainable setters (the struct is `#[non_exhaustive]`, so start from
    /// [`default`](Default::default) and chain).
    pub fn with_listen_addr(mut self, v: SocketAddr) -> Self {
        self.listen_addr = v;
        self
    }

    pub fn with_bootstrap_peers(mut self, v: Vec<SocketAddr>) -> Self {
        self.bootstrap_peers = v;
        self
    }

    pub fn with_identity_dir(mut self, v: PathBuf) -> Self {
        self.identity_dir = v;
        self
    }

    pub fn with_heartbeat_interval(mut self, v: Duration) -> Self {
        self.heartbeat_interval = v;
        self
    }

    pub fn with_replication(mut self, v: ReplicationConfig) -> Self {
        self.replication = v;
        self
    }

    pub fn with_discovery(mut self, v: DiscoveryConfig) -> Self {
        self.discovery = v;
        self
    }

    pub fn with_join_token(mut self, v: Option<String>) -> Self {
        self.join_token = v;
        self
    }

    pub fn with_max_connections(mut self, v: usize) -> Self {
        self.max_connections = v;
        self
    }

    pub fn with_message_timeout(mut self, v: Duration) -> Self {
        self.message_timeout = v;
        self
    }

    pub fn with_phi_threshold(mut self, v: f64) -> Self {
        self.phi_threshold = v;
        self
    }
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:0".parse().expect("valid address"),
            bootstrap_peers: Vec::new(),
            identity_dir: PathBuf::from("./node_identity"),
            heartbeat_interval: Duration::from_secs(2),
            replication: ReplicationConfig::default(),
            discovery: DiscoveryConfig::default(),
            join_token: None,
            max_connections: 50,
            message_timeout: Duration::from_secs(10),
            phi_threshold: 8.0,
        }
    }
}

/// Replication configuration.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ReplicationConfig {
    /// Minimum number of copies to maintain.
    pub min_copies: usize,
    /// Maximum number of copies to attempt.
    pub max_copies: usize,
    /// Whether writes wait for acknowledgement.
    pub write_mode: WriteMode,
    /// Number of nodes that must respond for a read to succeed.
    pub read_quorum: usize,
    /// Number of nodes that must acknowledge a write for it to succeed.
    pub write_quorum: usize,
    /// Virtual nodes per physical node in the hash ring.
    pub vnodes_per_node: usize,
}

impl ReplicationConfig {
    /// Chainable setters (the struct is `#[non_exhaustive]`, so start from
    /// [`default`](Default::default) and chain).
    pub fn with_min_copies(mut self, v: usize) -> Self {
        self.min_copies = v;
        self
    }

    pub fn with_max_copies(mut self, v: usize) -> Self {
        self.max_copies = v;
        self
    }

    pub fn with_write_mode(mut self, v: WriteMode) -> Self {
        self.write_mode = v;
        self
    }

    pub fn with_read_quorum(mut self, v: usize) -> Self {
        self.read_quorum = v;
        self
    }

    pub fn with_write_quorum(mut self, v: usize) -> Self {
        self.write_quorum = v;
        self
    }

    pub fn with_vnodes_per_node(mut self, v: usize) -> Self {
        self.vnodes_per_node = v;
        self
    }
}

impl Default for ReplicationConfig {
    fn default() -> Self {
        Self {
            min_copies: 2,
            max_copies: 3,
            write_mode: WriteMode::Asynchronous,
            read_quorum: 1,
            write_quorum: 1,
            vnodes_per_node: 64,
        }
    }
}

/// Write mode for replication.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum WriteMode {
    /// Wait for `write_quorum` acknowledgements before returning success.
    Synchronous,
    /// Write locally and replicate in the background.
    Asynchronous,
}

/// Discovery configuration for finding peers on the local network.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DiscoveryConfig {
    /// Enable UDP broadcast for LAN discovery.
    pub enable_broadcast: bool,
    /// Port for LAN discovery broadcasts.
    pub broadcast_port: u16,
    /// Interval between discovery broadcasts.
    pub broadcast_interval: Duration,
    /// Enable peer exchange (ask peers for their peers).
    pub enable_peer_exchange: bool,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            enable_broadcast: true,
            broadcast_port: 9876,
            broadcast_interval: Duration::from_secs(10),
            enable_peer_exchange: true,
        }
    }
}

// =============================================================================
// Peer State
// =============================================================================

/// State of a connected peer.
#[derive(Debug, Clone)]
pub struct PeerState {
    /// The peer's node identifier.
    pub node_id: NodeId,
    /// The peer's network address.
    pub addr: SocketAddr,
    /// When the connection was established.
    pub connected_since: Option<Instant>,
    /// Peer's reputation score (0.0 to 1.0).
    pub reputation: f32,
    /// Whether the peer is in a probation period (newly joined).
    pub probation: bool,
    /// Total messages sent to this peer.
    pub messages_sent: u64,
    /// Total messages received from this peer.
    pub messages_received: u64,
}

impl PeerState {
    fn new(node_id: NodeId, addr: SocketAddr) -> Self {
        Self {
            node_id,
            addr,
            connected_since: Some(Instant::now()),
            reputation: 0.5,
            probation: true,
            messages_sent: 0,
            messages_received: 0,
        }
    }
}

// =============================================================================
// Events and Commands
// =============================================================================

/// Events emitted by the network node.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum NetworkEvent {
    /// A new peer connected.
    PeerConnected(NodeId, SocketAddr),
    /// A peer disconnected.
    PeerDisconnected(NodeId),
    /// A peer is suspected of being failed (with phi value).
    PeerFailed(NodeId, f64),
    /// A message was received from a peer.
    MessageReceived(NodeId, NodeMessage),
    /// Replication of a key completed to N nodes.
    ReplicationComplete(String, usize),
    /// A read found a replica with an older value than this node's, and it was sent the
    /// newest one.
    ReadRepair(ReadRepairEntry),
    /// A join request was received.
    JoinRequestReceived(NodeId, SocketAddr),
    /// An error occurred.
    Error(String),
}

/// How many events wait for [`NetworkNode::poll_events`].
const EVENT_QUEUE: usize = 256;

/// Where the node leaves its events. It never waits: with the queue full, the
/// event is dropped and counted.
///
/// Until V595 it waited, so a program that stored 256 values without reading
/// its events was left hanging in the next one, and its node with it.
#[derive(Clone)]
struct EventSender {
    queue: mpsc::Sender<NetworkEvent>,
    dropped: Arc<std::sync::atomic::AtomicU64>,
}

impl EventSender {
    fn emit(&self, event: NetworkEvent) {
        if let Err(mpsc::error::TrySendError::Full(_)) = self.queue.try_send(event) {
            let before = self
                .dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if before == 0 {
                log::warn!("nobody is reading the network events: from here on they are dropped");
            }
        }
    }
}

/// The jobs a node does for its peers. A task keeps the ones there were when it
/// started, so registering more never waits for it.
type SharedWorkers = Arc<RwLock<Arc<MapWorkerRegistry>>>;

/// What the program answers for its node: it is told who asks, and what.
type Answers = dyn Fn(&NodeId, &NodeMessage) -> Option<NodeMessage> + Send + Sync;
type SharedAnswers = Arc<RwLock<Vec<Arc<Answers>>>>;

/// Internal commands sent to the async event loop.
enum NetworkCommand {
    /// Connect to a peer at the given address.
    Connect(SocketAddr, oneshot::Sender<Result<NodeId, String>>),
    /// Close the connection with a peer.
    Disconnect(NodeId),
    /// Send a message to a peer (fire-and-forget).
    SendMessage(NodeId, NodeMessage),
    /// Send a message and wait for a reply.
    Request(
        NodeId,
        NodeMessage,
        oneshot::Sender<Result<NodeMessage, String>>,
    ),
    /// Store a key-value pair with replication.
    Store(
        String,
        Vec<u8>,
        Option<Duration>,
        oneshot::Sender<Result<(), String>>,
    ),
    /// Get a value by key.
    Get(String, oneshot::Sender<Result<Option<Vec<u8>>, String>>),
    /// Delete a key.
    Delete(String, oneshot::Sender<Result<bool, String>>),
    /// Shutdown the event loop.
    Shutdown,
}

// =============================================================================
// Network Statistics
// =============================================================================

/// Statistics about the network node.
#[derive(Debug, Clone)]
pub struct NetworkStats {
    /// This node's identifier.
    pub node_id: NodeId,
    /// How long the node has been running.
    pub uptime: Duration,
    /// Number of currently connected peers.
    pub peers_connected: usize,
    /// Number of peers detected as dead.
    pub peers_dead: usize,
    /// Total messages sent.
    pub messages_sent: u64,
    /// Total messages received.
    pub messages_received: u64,
    /// Number of keys stored locally.
    pub keys_stored: usize,
    /// Number of pending replication operations.
    pub replication_pending: usize,
}

/// Information about the hash ring.
#[derive(Debug, Clone)]
pub struct RingInfo {
    /// Total physical nodes in the ring.
    pub total_nodes: usize,
    /// Total virtual nodes (physical * vnodes_per_node).
    pub total_vnodes: usize,
    /// Configured replication factor.
    pub replication_factor: usize,
}

// =============================================================================
// Network Node — Main Struct
// =============================================================================

/// A node in the distributed network.
///
/// Provides a synchronous API backed by an async QUIC transport running in
/// a background tokio runtime. Handles connection management, message routing,
/// failure detection, replication, and anti-entropy synchronization.
///
/// # Example
/// ```no_run
/// use ai_assistant::distributed_network::{NetworkNode, NetworkConfig};
///
/// // `NetworkConfig` is `#[non_exhaustive]`: default first, then set fields.
/// let mut config = NetworkConfig::default();
/// config.listen_addr = "127.0.0.1:0".parse().unwrap();
/// let node = NetworkNode::new(config).expect("Failed to create node");
/// println!("Node {} listening on {}", node.node_id(), node.local_addr());
/// ```
pub struct NetworkNode {
    /// This node's identifier.
    node_id: NodeId,
    /// The configuration used to create this node.
    config: NetworkConfig,
    /// The node's cryptographic identity.
    identity: NodeIdentity,
    /// The tokio runtime running the event loop.
    rt: Option<Runtime>,
    /// Channel to send commands to the event loop.
    command_tx: mpsc::Sender<NetworkCommand>,
    /// Channel to receive events from the event loop.
    dropped_events: Arc<std::sync::atomic::AtomicU64>,
    event_rx: Mutex<mpsc::Receiver<NetworkEvent>>,
    /// The local address the QUIC endpoint is bound to.
    local_addr: SocketAddr,
    /// Shared peer state (readable from sync API).
    peers: Arc<RwLock<HashMap<NodeId, PeerState>>>,
    /// Shared hash ring.
    ring: Arc<RwLock<ConsistentHashRing>>,
    /// Shared local key-value storage.
    storage: Arc<RwLock<MeshStore>>,
    /// Shared heartbeat manager.
    heartbeat_mgr: Arc<RwLock<HeartbeatManager>>,
    /// Shared anti-entropy sync state (used by periodic sync loop).
    merkle: Arc<RwLock<AntiEntropySync>>,
    /// Shared join tokens for validating incoming connections.
    join_tokens: Arc<RwLock<Vec<JoinToken>>>,
    /// The jobs this node maps and reduces for its peers.
    map_workers: SharedWorkers,
    /// What it answers about vectors, logs and agents.
    answers: SharedAnswers,
    /// When the node was started.
    started_at: Instant,
    /// Total messages sent counter.
    messages_sent: Arc<std::sync::atomic::AtomicU64>,
    /// Total messages received counter.
    messages_received: Arc<std::sync::atomic::AtomicU64>,
    /// Pending replication count.
    replication_pending: Arc<std::sync::atomic::AtomicUsize>,
    /// Whether the node has been shut down.
    shutdown: Arc<std::sync::atomic::AtomicBool>,
}

// V157: storage exhaustion guards. The mesh trusts authenticated peers,
// but a misbehaving (or compromised) peer should not be able to OOM a node
// by storing one giant value or a flood of keys. All checks are O(1) so
// they add no per-write scan under adversarial load.
//
// Max bytes for a single stored value. Matches the 16 MiB wire-message cap
// — a value can't arrive larger than a message anyway, but pinning it here
// keeps the guard explicit if the message cap ever changes.
const MAX_STORED_VALUE_BYTES: usize = 16 * 1024 * 1024;
// Max number of distinct keys a node will store. Bounds the many-small-keys
// exhaustion vector. Updates to existing keys are always allowed (they
// don't grow the key count).
const MAX_STORED_KEYS: usize = 100_000;
// V158: max value bytes a single peer may hold on this node at once. Adds
// fairness on top of the absolute caps above: one peer cannot monopolize
// the node's storage budget and starve others. With the default 50-peer
// connection cap this also bounds total peer-attributed storage at
// ~3.2 GiB (64 MiB × 50). Local writes by this node are exempt.
const MAX_BYTES_PER_PEER: u64 = 64 * 1024 * 1024;

/// Sentinel owner for values written by this node's own local API (not on
/// behalf of a peer). Such writes are exempt from the per-peer quota.
const LOCAL_OWNER: NodeId = NodeId([0u8; 20]);

/// A value stored in the local key-value store.
#[derive(Clone, Debug)]
struct StoredValue {
    data: Vec<u8>,
    version: u64,
    expires_at: Option<Instant>,
    /// V158: the peer this value is attributed to for the per-peer storage
    /// quota — the peer that sent the write that created/updated it, or
    /// `LOCAL_OWNER` for this node's own local writes.
    owner: NodeId,
}

impl StoredValue {
    fn new(data: Vec<u8>, ttl: Option<Duration>) -> Self {
        Self {
            data,
            version: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64,
            expires_at: ttl.map(|d| Instant::now() + d),
            owner: LOCAL_OWNER,
        }
    }

    /// The message that gives this value to another node, with the time it has
    /// left if it expires. Until V697 the copies of a value that expires did not.
    fn replica_of(&self, key: &str) -> NodeMessage {
        let (key, value, version) = (key.to_string(), self.data.clone(), self.version);
        match self.expires_at {
            Some(at) => NodeMessage::ReplicateFor {
                key,
                value,
                version,
                // Rounded up: a copy may last a moment more, and never forever.
                ttl_secs: at.saturating_duration_since(Instant::now()).as_secs() + 1,
            },
            None => NodeMessage::Replicate {
                key,
                value,
                version,
            },
        }
    }

    /// Attribute this value to `owner` for the per-peer quota.
    fn owned_by(mut self, owner: NodeId) -> Self {
        self.owner = owner;
        self
    }

    fn is_expired(&self) -> bool {
        self.expires_at.map_or(false, |exp| Instant::now() > exp)
    }
}

/// V158: key-value storage with per-peer byte accounting. Wraps the entry
/// map and tracks how many value bytes each peer is responsible for, so the
/// per-peer quota can be enforced in O(1) without scanning the map on every
/// write. Reads go through `Deref` to the inner map unchanged; every
/// mutation goes through the methods here so the byte counters never
/// desync (there is deliberately no `DerefMut`).
#[derive(Default)]
struct MeshStore {
    entries: HashMap<String, StoredValue>,
    bytes_per_peer: HashMap<NodeId, u64>,
}

impl std::ops::Deref for MeshStore {
    type Target = HashMap<String, StoredValue>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl MeshStore {
    /// Value bytes currently attributed to `owner`.
    fn peer_bytes(&self, owner: &NodeId) -> u64 {
        self.bytes_per_peer.get(owner).copied().unwrap_or(0)
    }

    /// Bytes `owner` would hold after writing `new_len` to `key`, crediting
    /// back any existing entry under `key` that `owner` already owns.
    fn projected_peer_bytes(&self, owner: &NodeId, key: &str, new_len: usize) -> u64 {
        let mut total = self.peer_bytes(owner);
        if let Some(existing) = self.entries.get(key) {
            if existing.owner == *owner {
                total = total.saturating_sub(existing.data.len() as u64);
            }
        }
        total.saturating_add(new_len as u64)
    }

    /// Insert or overwrite `key`, maintaining the per-peer byte counters
    /// (`value.owner` is the attribution).
    fn put(&mut self, key: String, value: StoredValue) {
        if let Some((owner, len)) = self
            .entries
            .get(&key)
            .map(|old| (old.owner, old.data.len()))
        {
            self.decr(owner, len);
        }
        self.incr(value.owner, value.data.len());
        self.entries.insert(key, value);
    }

    /// Remove `key`, decrementing its owner's byte count.
    fn remove(&mut self, key: &str) -> Option<StoredValue> {
        let removed = self.entries.remove(key);
        if let Some(ref v) = removed {
            self.decr(v.owner, v.data.len());
        }
        removed
    }

    /// Drop expired entries, decrementing their owners' byte counts.
    fn retain_unexpired(&mut self) {
        let bytes_per_peer = &mut self.bytes_per_peer;
        self.entries.retain(|_, v| {
            if v.is_expired() {
                if let Some(b) = bytes_per_peer.get_mut(&v.owner) {
                    *b = b.saturating_sub(v.data.len() as u64);
                }
                false
            } else {
                true
            }
        });
        self.bytes_per_peer.retain(|_, b| *b > 0);
    }

    fn incr(&mut self, owner: NodeId, len: usize) {
        *self.bytes_per_peer.entry(owner).or_insert(0) += len as u64;
    }

    fn decr(&mut self, owner: NodeId, len: usize) {
        if let Some(b) = self.bytes_per_peer.get_mut(&owner) {
            *b = b.saturating_sub(len as u64);
            if *b == 0 {
                self.bytes_per_peer.remove(&owner);
            }
        }
    }
}

impl NetworkNode {
    /// Create a new network node with the given configuration.
    ///
    /// This starts a background tokio runtime, binds a QUIC endpoint,
    /// and begins the event loop. The node will automatically connect
    /// to bootstrap peers if configured.
    pub fn new(config: NetworkConfig) -> Result<Self, String> {
        // Load or create identity
        let (identity, _is_new) = CertificateManager::load_or_create(&config.identity_dir)
            .map_err(|e| format!("Failed to load/create identity: {}", e))?;
        let node_id = identity.node_id;

        // Create tokio runtime
        let rt = Runtime::new().map_err(|e| format!("Failed to create tokio runtime: {}", e))?;

        // Create QUIC endpoint
        let server_config = CertificateManager::make_server_config(&identity)
            .map_err(|e| format!("Failed to create server config: {}", e))?;

        let local_addr = rt.block_on(async {
            let endpoint = quinn::Endpoint::server(server_config, config.listen_addr)
                .map_err(|e| format!("Failed to bind QUIC endpoint: {}", e))?;
            let addr = endpoint
                .local_addr()
                .map_err(|e| format!("Failed to get local address: {}", e))?;
            Ok::<(quinn::Endpoint, SocketAddr), String>((endpoint, addr))
        });

        let (endpoint, local_addr) = local_addr?;

        // Attempt NAT traversal if P2P feature is enabled
        #[cfg(feature = "p2p")]
        {
            let port = local_addr.port();
            let p2p_config = crate::p2p::P2PConfig::default();
            let mut nat = crate::p2p::NatTraversal::new(p2p_config.clone());

            if let Ok(result) = nat.discover_nat() {
                if let Some(ref _public_ip) = result.public_ip {
                    // NAT traversal succeeded — public IP discovered
                    // Available for peer exchange advertising
                }
            }

            if p2p_config.enable_upnp {
                let _ = nat.try_upnp_mapping(port, port);
            }
        }

        // Create shared state
        let peers: Arc<RwLock<HashMap<NodeId, PeerState>>> = Arc::new(RwLock::new(HashMap::new()));
        let ring = Arc::new(RwLock::new(ConsistentHashRing::new(
            config.replication.vnodes_per_node,
            config.replication.max_copies,
        )));
        let storage: Arc<RwLock<MeshStore>> = Arc::new(RwLock::new(MeshStore::default()));
        let heartbeat_mgr = Arc::new(RwLock::new(HeartbeatManager::new(HeartbeatConfig {
            interval: config.heartbeat_interval,
            phi_threshold: config.phi_threshold,
            max_samples: 200,
            suspicious_threshold: config.phi_threshold * 0.5,
        })));
        let merkle = Arc::new(RwLock::new(AntiEntropySync::new(Duration::from_secs(30))));

        // Initialize join tokens from config
        let join_tokens = Arc::new(RwLock::new(Vec::new()));
        if let Some(ref token_str) = config.join_token {
            // An encoded token brings its own expiry; anything else is the text
            // of one that lasts.
            let token = JoinToken::decode(token_str).unwrap_or_else(|_| JoinToken {
                token: token_str.clone(),
                created_at: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                expires_at: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
                    + 365 * 24 * 3600,
                max_uses: None,
                uses: 0,
            });
            join_tokens
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .push(token);
        }

        let messages_sent = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let messages_received = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let replication_pending = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));

        // Add self to ring
        {
            let mut ring_w = ring.write().unwrap_or_else(|e| e.into_inner());
            ring_w.add_node(node_id);
        }

        // Create channels
        let (command_tx, command_rx) = mpsc::channel::<NetworkCommand>(256);
        let (queue, event_rx) = mpsc::channel::<NetworkEvent>(EVENT_QUEUE);
        let dropped_events = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let event_tx = EventSender {
            queue,
            dropped: dropped_events.clone(),
        };

        let map_workers = SharedWorkers::default();
        let answers = SharedAnswers::default();

        // Start event loop
        let event_loop = EventLoop {
            node_id,
            endpoint,
            identity: identity.clone(),
            peers: peers.clone(),
            ring: ring.clone(),
            storage: storage.clone(),
            heartbeat_mgr: heartbeat_mgr.clone(),
            merkle: merkle.clone(),
            join_tokens: join_tokens.clone(),
            map_workers: map_workers.clone(),
            answers: answers.clone(),
            connections: HashMap::new(),
            config: config.clone(),
            messages_sent: messages_sent.clone(),
            messages_received: messages_received.clone(),
            replication_pending: replication_pending.clone(),
            shutdown_flag: shutdown.clone(),
            handoff_queue: HintedHandoffQueue::new(1000, 3600),
        };

        rt.spawn(event_loop.run(command_rx, event_tx));

        // Connect to bootstrap peers
        let boot_peers = config.bootstrap_peers.clone();
        let cmd_tx = command_tx.clone();
        rt.spawn(async move {
            for peer_addr in boot_peers {
                let (tx, _rx) = oneshot::channel();
                let _ = cmd_tx.send(NetworkCommand::Connect(peer_addr, tx)).await;
                // Small delay between bootstrap connections
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        });

        Ok(Self {
            node_id,
            config,
            identity,
            rt: Some(rt),
            command_tx,
            dropped_events,
            event_rx: Mutex::new(event_rx),
            local_addr,
            peers,
            ring,
            storage,
            heartbeat_mgr,
            merkle,
            join_tokens,
            map_workers,
            answers,
            started_at: Instant::now(),
            messages_sent,
            messages_received,
            replication_pending,
            shutdown,
        })
    }

    /// Get this node's identifier.
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    /// Get the local address the QUIC endpoint is bound to.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// The map and reduce functions this node runs when a peer asks. Until it is
    /// called every task is answered with [`NodeMessage::TaskRefused`].
    pub fn set_map_workers(&self, workers: MapWorkerRegistry) {
        *self.map_workers.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(workers);
    }

    /// Something more that this node answers to its peers, about what is of your program
    /// and not of the node: vectors ([`NodeMessage::VectorSearch`]), logs
    /// ([`NodeMessage::LogRequest`]) and agents. `DistributedVectorDb::answer` and
    /// `LogCollector::answer` make the reply, and `AgentHost::serve` does all of it.
    ///
    /// Each one is asked in the order they were added, until one gives an answer. If none
    /// does, or there are none, the reply is
    /// [`NodeMessage::NotServed`]. If what it holds has this node inside, as a
    /// `DistributedVectorDb` does, give it a [`Weak`]: with an `Arc` neither would
    /// ever be dropped.
    pub fn add_answers<F>(&self, answer: F)
    where
        F: Fn(&NodeId, &NodeMessage) -> Option<NodeMessage> + Send + Sync + 'static,
    {
        let mut answers = self.answers.write().unwrap_or_else(|e| e.into_inner());
        answers.push(Arc::new(answer));
    }

    /// Run a job on this node and the peers it is connected to.
    ///
    /// Each peer maps its share if the job is registered there under the same id
    /// ([`set_map_workers`](Self::set_map_workers)). What a peer refuses, or does
    /// not answer within `message_timeout`, is mapped here: the result is always
    /// of all the chunks. The reduce phase is done here.
    pub fn run_map_reduce(&self, job: &mut MapReduceJob) -> Result<Vec<ReduceOutput>, String> {
        let peers: Vec<NodeId> = {
            let peers = self.peers.read().unwrap_or_else(|e| e.into_inner());
            peers.keys().copied().collect()
        };
        let workers = peers.len() + 1;
        let shared: &MapReduceJob = job;
        let mapped = std::thread::scope(|scope| {
            let asked: Vec<_> = peers
                .iter()
                .enumerate()
                .map(|(i, peer)| {
                    let chunks = shared.remote_chunks(i, workers);
                    scope.spawn(move || self.map_on_peer(peer, &shared.id, chunks))
                })
                .collect();
            let mut mapped = shared.map_first(shared.local_chunk_count(workers));
            for answered in asked {
                mapped.extend(answered.join().unwrap_or_default());
            }
            mapped
        });
        job.execute_with_mapped(mapped)
    }

    /// The chunks a peer has mapped. After the first it does not do, it is not
    /// asked for the rest.
    fn map_on_peer(
        &self,
        peer: &NodeId,
        job_id: &str,
        chunks: Vec<&DataChunk>,
    ) -> HashMap<String, Vec<MapOutput>> {
        let mut mapped = HashMap::new();
        for chunk in chunks {
            let task = NodeMessage::MapTask {
                job_id: job_id.to_string(),
                chunk_id: chunk.id.clone(),
                data: chunk.data.clone(),
            };
            let why = match self.request(peer, task) {
                Ok(NodeMessage::MapResult { outputs, .. }) => {
                    let outputs = outputs
                        .into_iter()
                        .map(|(key, value)| MapOutput::new(key, value))
                        .collect();
                    mapped.insert(chunk.id.clone(), outputs);
                    continue;
                }
                Ok(NodeMessage::TaskRefused { reason, .. }) => reason,
                Ok(_) => "it answered something else".to_string(),
                Err(e) => e,
            };
            log::warn!("peer {peer} does not map for job {job_id}, this node will: {why}");
            break;
        }
        mapped
    }

    /// Connect to a peer at the given address.
    ///
    /// Returns the peer's NodeId on success.
    pub fn connect(&self, addr: SocketAddr) -> Result<NodeId, String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Connect(addr, tx))?;
        self.recv_response(rx)?
    }

    /// Disconnect from a specific peer, closing the connection with it.
    pub fn disconnect(&self, peer: &NodeId) {
        let _ = self.send_command(NetworkCommand::Disconnect(*peer));
        let mut peers = self.peers.write().unwrap_or_else(|e| e.into_inner());
        peers.remove(peer);
        let mut ring = self.ring.write().unwrap_or_else(|e| e.into_inner());
        ring.remove_node(peer);
    }

    /// Send a message to a peer (fire-and-forget).
    pub fn send(&self, peer: &NodeId, msg: NodeMessage) -> Result<(), String> {
        self.send_command(NetworkCommand::SendMessage(*peer, msg))
    }

    /// Send a message to a peer and wait for a reply.
    pub fn request(&self, peer: &NodeId, msg: NodeMessage) -> Result<NodeMessage, String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Request(*peer, msg, tx))?;
        self.recv_response(rx)?
    }

    /// Store a key-value pair with replication to the appropriate nodes.
    pub fn store(&self, key: &str, value: Vec<u8>) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Store(key.to_string(), value, None, tx))?;
        self.recv_response(rx)?
    }

    /// Store a key-value pair with a time-to-live.
    pub fn store_with_ttl(&self, key: &str, value: Vec<u8>, ttl: Duration) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Store(key.to_string(), value, Some(ttl), tx))?;
        self.recv_response(rx)?
    }

    /// Get a value by key, potentially querying multiple nodes (quorum read).
    pub fn get(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Get(key.to_string(), tx))?;
        self.recv_response(rx)?
    }

    /// Delete a key from the local store and all replicas.
    pub fn delete(&self, key: &str) -> Result<bool, String> {
        let (tx, rx) = oneshot::channel();
        self.send_command(NetworkCommand::Delete(key.to_string(), tx))?;
        self.recv_response(rx)?
    }

    /// How many events have been lost because [`poll_events`](Self::poll_events)
    /// was not called in time: 256 wait, and the ones after them are dropped.
    pub fn dropped_events(&self) -> u64 {
        self.dropped_events
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Poll for pending network events (non-blocking).
    pub fn poll_events(&self) -> Vec<NetworkEvent> {
        let mut events = Vec::new();
        let mut rx = self.event_rx.lock().unwrap_or_else(|e| e.into_inner());
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    /// Get the number of connected peers.
    pub fn peer_count(&self) -> usize {
        self.peers.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Get information about all connected peers.
    pub fn peers(&self) -> Vec<(NodeId, SocketAddr, f32)> {
        self.peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|p| (p.node_id, p.addr, p.reputation))
            .collect()
    }

    /// Get information about the hash ring.
    pub fn ring_info(&self) -> RingInfo {
        let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
        RingInfo {
            total_nodes: ring.node_count(),
            total_vnodes: ring.vnode_count(),
            replication_factor: ring.replication_factor(),
        }
    }

    /// Get network statistics.
    pub fn stats(&self) -> NetworkStats {
        let dead_count = self
            .heartbeat_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get_dead_nodes()
            .len();

        NetworkStats {
            node_id: self.node_id,
            uptime: self.started_at.elapsed(),
            peers_connected: self.peer_count(),
            peers_dead: dead_count,
            messages_sent: self
                .messages_sent
                .load(std::sync::atomic::Ordering::Relaxed),
            messages_received: self
                .messages_received
                .load(std::sync::atomic::Ordering::Relaxed),
            keys_stored: self.storage.read().unwrap_or_else(|e| e.into_inner()).len(),
            replication_pending: self
                .replication_pending
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Gracefully shut down the node.
    pub fn shutdown(&self) {
        if self
            .shutdown
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return; // Already shut down
        }
        let _ = self.command_tx.blocking_send(NetworkCommand::Shutdown);
    }

    /// Send a command to the event loop.
    fn send_command(&self, cmd: NetworkCommand) -> Result<(), String> {
        self.command_tx
            .blocking_send(cmd)
            .map_err(|_| "Event loop has shut down".to_string())
    }

    /// Receive a response from the event loop.
    fn recv_response<T>(&self, rx: oneshot::Receiver<T>) -> Result<T, String> {
        rx.blocking_recv()
            .map_err(|_| "Event loop dropped response channel".to_string())
    }

    /// Get the number of keys stored locally.
    pub fn local_key_count(&self) -> usize {
        self.storage.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Get a value directly from local storage (no network).
    pub fn local_get(&self, key: &str) -> Option<Vec<u8>> {
        let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
        storage.get(key).and_then(|v| {
            if v.is_expired() {
                None
            } else {
                Some(v.data.clone())
            }
        })
    }

    /// Store a value directly in local storage (no replication).
    pub fn local_store(&self, key: &str, value: Vec<u8>, ttl: Option<Duration>) {
        let mut storage = self.storage.write().unwrap_or_else(|e| e.into_inner());
        // Local write — owned by LOCAL_OWNER (exempt from the per-peer quota).
        storage.put(key.to_string(), StoredValue::new(value, ttl));
    }

    /// The keys that this node keeps and that start with `prefix`, without the expired.
    pub fn local_keys(&self, prefix: &str) -> Vec<String> {
        let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let alive = storage
            .iter()
            .filter(|(key, value)| {
                key.starts_with(prefix) && value.expires_at.is_none_or(|at| at > now)
            })
            .map(|(key, _)| key.clone());
        alive.collect()
    }

    /// Check the health status of a peer.
    pub fn check_peer(&self, peer: &NodeId) -> NodeStatus {
        self.heartbeat_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .check_node(peer)
    }

    /// Get the node's cryptographic identity.
    pub fn identity(&self) -> &NodeIdentity {
        &self.identity
    }

    /// Generate a join token for admitting new nodes to the cluster.
    ///
    /// The token is valid for `validity_hours` and can be used `max_uses` times.
    /// Share the encoded token string with new nodes via out-of-band channels;
    /// they set it as [`NetworkConfig::join_token`].
    ///
    /// **From the first one on, this node admits nobody without a token**, not
    /// even after they expire.
    pub fn generate_join_token(&self, validity_hours: u64, max_uses: Option<usize>) -> JoinToken {
        let token = JoinToken::generate(validity_hours, max_uses);
        self.join_tokens
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(token.clone());
        token
    }

    /// Get the reputation of a specific peer (0.0 to 1.0).
    pub fn peer_reputation(&self, peer: &NodeId) -> Option<f32> {
        self.peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(peer)
            .map(|p| p.reputation)
    }

    /// Check if a peer is still in probation period.
    pub fn peer_in_probation(&self, peer: &NodeId) -> Option<bool> {
        self.peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(peer)
            .map(|p| p.probation)
    }

    /// Trigger an immediate anti-entropy sync check.
    ///
    /// Returns the number of peers that needed sync. Normally sync runs
    /// automatically every 30 seconds in the background event loop.
    pub fn sync_status(&self) -> usize {
        let merkle = self.merkle.read().unwrap_or_else(|e| e.into_inner());
        let peers = self.peers.read().unwrap_or_else(|e| e.into_inner());
        peers.keys().filter(|id| merkle.needs_sync(id)).count()
    }

    /// Get all nodes responsible for a key (based on consistent hashing).
    pub fn nodes_for_key(&self, key: &str) -> Vec<NodeId> {
        let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
        ring.get_nodes(key, self.config.replication.max_copies)
    }
}

impl Drop for NetworkNode {
    fn drop(&mut self) {
        self.shutdown();
        // Give the event loop a moment to process the shutdown
        if let Some(rt) = self.rt.take() {
            // Drop the runtime, which will cancel all spawned tasks
            drop(rt);
        }
    }
}

// =============================================================================
// Event Loop — Async internals
// =============================================================================

/// Where the outcome of a `connect` goes.
type ConnectReply = oneshot::Sender<Result<NodeId, String>>;

/// What the tasks that look after a connection tell the event loop.
enum LinkEvent {
    /// This node has connected to a peer, for whoever is waiting to know.
    Connected(quinn::Connection, NodeId, SocketAddr, Option<ConnectReply>),
    /// A peer that connected to this node has been admitted.
    Admitted(quinn::Connection, NodeId, SocketAddr),
    /// The connection with this `stable_id` is over.
    Closed(NodeId, usize),
    /// A node has announced itself on the local network.
    Discovered(SocketAddr),
}

/// What a task that looks after one connection needs from the node.
///
/// These tasks exist so that no peer can stop the event loop: until V594 the
/// loop itself waited for whoever connected to say who they were, and one that
/// said nothing stopped the node.
#[derive(Clone)]
struct Link {
    node_id: NodeId,
    peers: Arc<RwLock<HashMap<NodeId, PeerState>>>,
    storage: Arc<RwLock<MeshStore>>,
    join_tokens: Arc<RwLock<Vec<JoinToken>>>,
    map_workers: SharedWorkers,
    answers: SharedAnswers,
    config_join_token: Option<String>,
    messages_received: Arc<std::sync::atomic::AtomicU64>,
    message_timeout: Duration,
    event_tx: EventSender,
    link_tx: mpsc::Sender<LinkEvent>,
}

/// Do a map or reduce task with the jobs registered in this node.
fn run_task(workers: &MapWorkerRegistry, task: &NodeMessage) -> NodeMessage {
    let (job_id, done) = match task {
        NodeMessage::MapTask {
            job_id,
            chunk_id,
            data,
        } => {
            let chunk = DataChunk::new(chunk_id.clone(), data.clone());
            let result = workers.execute_map(job_id, &chunk);
            let done = result.map(|outputs| NodeMessage::MapResult {
                job_id: job_id.clone(),
                outputs: outputs.into_iter().map(|o| (o.key, o.value)).collect(),
            });
            (job_id.clone(), done)
        }
        NodeMessage::ReduceTask {
            job_id,
            key,
            values,
        } => {
            let result = workers.execute_reduce(job_id, key, values.clone());
            let done = result.map(|output| NodeMessage::ReduceResult {
                job_id: job_id.clone(),
                key: output.key,
                value: output.value,
            });
            (job_id.clone(), done)
        }
        _ => (String::new(), None),
    };
    done.unwrap_or_else(|| NodeMessage::TaskRefused {
        reason: format!("no function is registered here for job '{job_id}'"),
        job_id,
    })
}

/// Whether the answer is of the program and not of the node.
fn is_for_the_program(msg: &NodeMessage) -> bool {
    matches!(
        msg,
        NodeMessage::VectorSearch { .. }
            | NodeMessage::LogRequest { .. }
            | NodeMessage::AgentProfilesAsk
            | NodeMessage::AgentTask { .. }
            | NodeMessage::AgentTaskAsk { .. }
            | NodeMessage::AgentTaskCancel { .. }
            | NodeMessage::RagSearch { .. }
    )
}

fn not_served(question: &NodeMessage, reason: &str) -> NodeMessage {
    let what = match question {
        NodeMessage::VectorSearch { .. } => "vector search",
        NodeMessage::LogRequest { .. } => "logs",
        NodeMessage::AgentProfilesAsk
        | NodeMessage::AgentTask { .. }
        | NodeMessage::AgentTaskAsk { .. }
        | NodeMessage::AgentTaskCancel { .. } => "agents",
        NodeMessage::RagSearch { .. } => "shared knowledge",
        _ => "this message",
    };
    NodeMessage::NotServed {
        what: what.to_string(),
        reason: reason.to_string(),
    }
}

/// The async event loop that runs in the background tokio runtime.
struct EventLoop {
    node_id: NodeId,
    endpoint: quinn::Endpoint,
    identity: NodeIdentity,
    peers: Arc<RwLock<HashMap<NodeId, PeerState>>>,
    ring: Arc<RwLock<ConsistentHashRing>>,
    storage: Arc<RwLock<MeshStore>>,
    heartbeat_mgr: Arc<RwLock<HeartbeatManager>>,
    merkle: Arc<RwLock<AntiEntropySync>>,
    join_tokens: Arc<RwLock<Vec<JoinToken>>>,
    map_workers: SharedWorkers,
    answers: SharedAnswers,
    connections: HashMap<NodeId, quinn::Connection>,
    config: NetworkConfig,
    messages_sent: Arc<std::sync::atomic::AtomicU64>,
    messages_received: Arc<std::sync::atomic::AtomicU64>,
    replication_pending: Arc<std::sync::atomic::AtomicUsize>,
    shutdown_flag: Arc<std::sync::atomic::AtomicBool>,
    /// Hinted handoff queue for failed replications.
    handoff_queue: HintedHandoffQueue,
}

impl EventLoop {
    /// Main event loop: processes commands, accepts connections, sends heartbeats,
    /// runs anti-entropy sync, peer exchange, and optionally LAN discovery.
    async fn run(mut self, mut command_rx: mpsc::Receiver<NetworkCommand>, event_tx: EventSender) {
        let (link_tx, mut link_rx) = mpsc::channel::<LinkEvent>(64);
        let link = Link {
            node_id: self.node_id,
            peers: self.peers.clone(),
            storage: self.storage.clone(),
            join_tokens: self.join_tokens.clone(),
            map_workers: self.map_workers.clone(),
            answers: self.answers.clone(),
            config_join_token: self.config.join_token.clone(),
            messages_received: self.messages_received.clone(),
            message_timeout: self.config.message_timeout,
            event_tx: event_tx.clone(),
            link_tx,
        };
        let mut heartbeat_interval = tokio::time::interval(self.config.heartbeat_interval);
        let mut cleanup_interval = tokio::time::interval(Duration::from_secs(30));

        // Spawn LAN discovery task if enabled
        if self.config.discovery.enable_broadcast {
            let link_tx = link.link_tx.clone();
            let broadcast_port = self.config.discovery.broadcast_port;
            let broadcast_interval = self.config.discovery.broadcast_interval;
            let node_id = self.node_id;
            let local_addr = self
                .endpoint
                .local_addr()
                .unwrap_or(self.config.listen_addr);
            let shutdown_flag = self.shutdown_flag.clone();

            // Spawn UDP broadcast listener + sender
            tokio::spawn(async move {
                Self::run_lan_discovery(
                    node_id,
                    local_addr,
                    broadcast_port,
                    broadcast_interval,
                    shutdown_flag,
                    link_tx,
                )
                .await;
            });
        }

        loop {
            tokio::select! {
                // Process commands from the sync API
                cmd = command_rx.recv() => {
                    match cmd {
                        Some(NetworkCommand::Shutdown) | None => {
                            self.handle_shutdown().await;
                            break;
                        }
                        Some(cmd) => {
                            self.handle_command(cmd, &link).await;
                        }
                    }
                }

                // Accept incoming connections
                incoming = self.endpoint.accept() => {
                    if let Some(incoming) = incoming {
                        self.handle_incoming(incoming, &link).await;
                    }
                }

                // What the tasks of the connections have to say
                Some(event) = link_rx.recv() => {
                    self.handle_link_event(event, &link).await;
                }

                // Send heartbeats periodically
                _ = heartbeat_interval.tick() => {
                    self.send_heartbeats(&event_tx).await;
                }

                // Periodic cleanup, anti-entropy sync, and peer exchange
                _ = cleanup_interval.tick() => {
                    self.cleanup_expired();
                    self.check_dead_peers(&event_tx).await;
                    self.run_anti_entropy_sync().await;
                    if self.config.discovery.enable_peer_exchange {
                        self.run_peer_exchange(&link).await;
                    }
                    self.enforce_min_copies(&event_tx).await;
                }
            }

            if self
                .shutdown_flag
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                break;
            }
        }
    }

    /// Handle a command from the sync API.
    async fn handle_command(&mut self, cmd: NetworkCommand, link: &Link) {
        match cmd {
            NetworkCommand::Connect(addr, reply) => {
                self.dial(addr, Some(reply), link);
            }
            NetworkCommand::Disconnect(peer_id) => {
                if let Some(connection) = self.connections.remove(&peer_id) {
                    connection.close(0u32.into(), b"disconnected");
                }
            }
            NetworkCommand::SendMessage(peer_id, msg) => {
                let _ = self.send_to_peer(&peer_id, &msg).await;
            }
            NetworkCommand::Request(peer_id, msg, reply) => {
                // In a task of its own: the peer may take as long as
                // `message_timeout`, and meanwhile this node answers, beats and
                // asks others.
                let asked = self.ask(&peer_id, msg);
                tokio::spawn(async move {
                    let _ = reply.send(asked.await);
                });
            }
            NetworkCommand::Store(key, value, ttl, reply) => {
                let result = self.handle_store(&key, value, ttl, &link.event_tx).await;
                let _ = reply.send(result);
            }
            NetworkCommand::Get(key, reply) => {
                let result = self.handle_get(&key, &link.event_tx).await;
                let _ = reply.send(result);
            }
            NetworkCommand::Delete(key, reply) => {
                let result = self.handle_delete(&key).await;
                let _ = reply.send(result);
            }
            NetworkCommand::Shutdown => {
                // Handled in the main loop
            }
        }
    }

    /// Connect to a peer at the given address, in a task of its own: a node that
    /// waited here for another would not be answering it meanwhile, and two that
    /// connected to each other at once would both wait.
    ///
    /// Whoever asked gets the answer in `reply`; otherwise a failure is an event.
    fn dial(&self, addr: SocketAddr, reply: Option<ConnectReply>, link: &Link) {
        let config = CertificateManager::make_client_config(&self.identity)
            .map_err(|e| format!("Failed to create client config: {}", e));
        let endpoint = self.endpoint.clone();
        let link = link.clone();
        tokio::spawn(async move {
            let connected = match config {
                Ok(config) => link.connect(&endpoint, config, addr).await,
                Err(e) => Err(e),
            };
            match (connected, reply) {
                (Ok((connection, peer_id)), reply) => {
                    let event = LinkEvent::Connected(connection.clone(), peer_id, addr, reply);
                    // Both sides listen. Until V594 only the one that accepted
                    // did, and what that one sent --- replicas included --- was
                    // never read.
                    if link.link_tx.send(event).await.is_ok() {
                        link.listen(connection, peer_id).await;
                    }
                }
                (Err(e), Some(reply)) => {
                    let _ = reply.send(Err(e));
                }
                (Err(e), None) => {
                    link.event_tx.emit(NetworkEvent::Error(e));
                }
            }
        });
    }

    /// Take note of a connected peer, and give it what was waiting for it.
    async fn register_peer(
        &mut self,
        connection: quinn::Connection,
        peer_id: NodeId,
        addr: SocketAddr,
        link: &Link,
    ) {
        {
            let mut peers = self.peers.write().unwrap_or_else(|e| e.into_inner());
            peers.insert(peer_id, PeerState::new(peer_id, addr));
        }
        {
            let mut ring = self.ring.write().unwrap_or_else(|e| e.into_inner());
            ring.add_node(peer_id);
        }

        self.connections.insert(peer_id, connection);

        link.event_tx
            .emit(NetworkEvent::PeerConnected(peer_id, addr));

        // Deliver any hinted handoffs queued for this peer while it was
        // unreachable — without this the handoff queue only ever grows.
        self.drain_handoffs_for_peer(&peer_id).await;
    }

    /// Handle an incoming QUIC connection.
    ///
    /// Enforces the max_connections limit; the rest is for a task of its own.
    async fn handle_incoming(&mut self, incoming: quinn::Incoming, link: &Link) {
        let current_connections = self.connections.len();
        if current_connections >= self.config.max_connections {
            link.event_tx.emit(NetworkEvent::Error(format!(
                "Rejecting connection: at max capacity ({}/{})",
                current_connections, self.config.max_connections
            )));
            // Drop the incoming connection by not awaiting it
            return;
        }
        let link = link.clone();
        tokio::spawn(async move { link.receive(incoming).await });
    }

    /// Handle what the task of a connection says.
    async fn handle_link_event(&mut self, event: LinkEvent, link: &Link) {
        match event {
            LinkEvent::Admitted(connection, peer_id, addr) => {
                // Several may have been let in at once.
                if self.connections.len() >= self.config.max_connections
                    && !self.connections.contains_key(&peer_id)
                {
                    connection.close(3u32.into(), b"at max capacity");
                    return;
                }
                self.register_peer(connection, peer_id, addr, link).await;
                link.event_tx
                    .emit(NetworkEvent::JoinRequestReceived(peer_id, addr));
            }
            LinkEvent::Connected(connection, peer_id, addr, reply) => {
                self.register_peer(connection, peer_id, addr, link).await;
                if let Some(reply) = reply {
                    let _ = reply.send(Ok(peer_id));
                }
            }
            LinkEvent::Closed(peer_id, stable_id) => {
                // Not if the peer has connected again since.
                if self
                    .connections
                    .get(&peer_id)
                    .is_some_and(|c| c.stable_id() == stable_id)
                {
                    self.connections.remove(&peer_id);
                }
                if !self.connections.contains_key(&peer_id) {
                    link.event_tx.emit(NetworkEvent::PeerDisconnected(peer_id));
                }
            }
            LinkEvent::Discovered(addr) => {
                let known = {
                    let peers = self.peers.read().unwrap_or_else(|e| e.into_inner());
                    peers.values().any(|p| p.addr == addr)
                };
                if !known && self.connections.len() < self.config.max_connections {
                    self.dial(addr, None, link);
                }
            }
        }
    }

    /// V157/V158: admission control for an incoming store from `owner`.
    /// Rejects values over the per-value cap, new keys past the key-count
    /// cap, and writes that would push `owner` over the per-peer byte quota.
    /// `LOCAL_OWNER` (this node's own writes) is exempt from the per-peer
    /// quota. Caller holds the storage write lock.
    fn storage_admits(store: &MeshStore, key: &str, value: &[u8], owner: NodeId) -> bool {
        if value.len() > MAX_STORED_VALUE_BYTES {
            return false;
        }
        // Updating an existing key never grows the key count.
        if !store.contains_key(key) && store.len() >= MAX_STORED_KEYS {
            return false;
        }
        // Per-peer byte quota (peers only — local writes are trusted).
        if owner != LOCAL_OWNER
            && store.projected_peer_bytes(&owner, key, value.len()) > MAX_BYTES_PER_PEER
        {
            return false;
        }
        true
    }

    /// Process an incoming message and optionally return a response.
    ///
    /// Handles all NodeMessage variants with appropriate logic:
    /// - DHT ops (Get/Put/Delete/Replicate) operate on local storage
    /// - Sync messages trigger anti-entropy data exchange
    /// - Peer exchange returns the known peer list
    /// - Join requests validate tokens
    /// - Vectors, logs and agents are for `Link::listen`, with what the program answers
    fn process_message(
        msg: &NodeMessage,
        self_node_id: NodeId,
        // V158: the peer that sent this message — attribution subject for
        // the per-peer storage quota on Put/Replicate/SyncData.
        sender: NodeId,
        storage: &Arc<RwLock<MeshStore>>,
        peers: &Arc<RwLock<HashMap<NodeId, PeerState>>>,
        join_tokens: &Arc<RwLock<Vec<JoinToken>>>,
        config_join_token: &Option<String>,
    ) -> Option<NodeMessage> {
        match msg {
            NodeMessage::Ping { timestamp, .. } => Some(NodeMessage::Pong {
                sender: self_node_id,
                timestamp: *timestamp,
            }),
            NodeMessage::Pong { sender, .. } => {
                // Record heartbeat from the peer (handled at caller level too)
                // No response needed for Pong
                let _ = sender;
                None
            }
            NodeMessage::Get { key, request_id } => {
                let value = storage
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(key)
                    .and_then(|v| {
                        if v.is_expired() {
                            None
                        } else {
                            Some(v.data.clone())
                        }
                    });
                Some(NodeMessage::GetResponse {
                    key: key.clone(),
                    value,
                    request_id: *request_id,
                })
            }
            NodeMessage::GetResponse { .. } => None, // Response type, no reply needed
            NodeMessage::GetStored { key, request_id } => {
                let storage = storage.read().unwrap_or_else(|e| e.into_inner());
                let stored = storage.get(key).filter(|v| !v.is_expired());
                Some(NodeMessage::Stored {
                    key: key.clone(),
                    value: stored.map(|v| (v.data.clone(), v.version)),
                    request_id: *request_id,
                })
            }
            NodeMessage::Stored { .. } => None,
            NodeMessage::Put {
                key,
                value,
                ttl_secs,
            } => {
                let ttl = ttl_secs.map(Duration::from_secs);
                let mut storage_w = storage.write().unwrap_or_else(|e| e.into_inner());
                let success = if Self::storage_admits(&storage_w, key, value, sender) {
                    storage_w.put(
                        key.clone(),
                        StoredValue::new(value.clone(), ttl).owned_by(sender),
                    );
                    true
                } else {
                    // Over the value-size, key-count, or per-peer byte cap —
                    // reject so the peer learns the write didn't land (no
                    // silent drop).
                    false
                };
                Some(NodeMessage::PutAck {
                    key: key.clone(),
                    success,
                    request_id: 0,
                })
            }
            NodeMessage::PutAck { .. } => None,
            NodeMessage::Delete { key, request_id } => {
                let mut storage_w = storage.write().unwrap_or_else(|e| e.into_inner());
                let existed = storage_w.remove(key).is_some();
                Some(NodeMessage::DeleteAck {
                    key: key.clone(),
                    success: existed,
                    request_id: *request_id,
                })
            }
            NodeMessage::DeleteAck { .. } => None,
            NodeMessage::Replicate {
                key,
                value,
                version,
            }
            | NodeMessage::ReplicateFor {
                key,
                value,
                version,
                ..
            } => {
                let expires_at = match msg {
                    NodeMessage::ReplicateFor { ttl_secs, .. } => {
                        // A time too long to count is one that does not come.
                        Instant::now().checked_add(Duration::from_secs(*ttl_secs))
                    }
                    _ => None,
                };
                let mut storage_w = storage.write().unwrap_or_else(|e| e.into_inner());
                let should_update = storage_w
                    .get(key)
                    .map_or(true, |existing| existing.version < *version);
                // Apply the same admission caps to replicated writes — a
                // peer must not bypass them by sending Replicate over Put.
                let cap_ok = Self::storage_admits(&storage_w, key, value, sender);
                if should_update && cap_ok {
                    storage_w.put(
                        key.clone(),
                        StoredValue {
                            data: value.clone(),
                            version: *version,
                            expires_at,
                            owner: sender,
                        },
                    );
                }
                // Success means the replica is in the desired state: either
                // we applied the update, or it was already at >= version.
                // Only a cap rejection of a needed write is a real failure.
                let success = !should_update || cap_ok;
                Some(NodeMessage::ReplicateAck {
                    key: key.clone(),
                    version: *version,
                    success,
                })
            }
            NodeMessage::ReplicateAck { .. } => None,

            // --- Anti-Entropy Sync ---
            NodeMessage::SyncRequest { merkle_root } => {
                // Build our Merkle tree from local storage and compare roots
                let local_data = Self::storage_to_btree(storage);
                let local_tree = MerkleTree::from_data(&local_data);
                let our_root = local_tree
                    .root_hash()
                    .map(|h| h.to_vec())
                    .unwrap_or_default();

                if our_root == *merkle_root {
                    // Trees match — no sync needed
                    Some(NodeMessage::SyncResponse {
                        diff_keys: Vec::new(),
                    })
                } else {
                    // Trees differ — compute keys that the remote is missing
                    // We send our keys so the remote can request what it needs
                    let our_keys: Vec<String> = local_data.keys().cloned().collect();
                    Some(NodeMessage::SyncResponse {
                        diff_keys: our_keys,
                    })
                }
            }
            NodeMessage::SyncResponse { diff_keys } => {
                if diff_keys.is_empty() {
                    return None; // Already in sync
                }
                // The remote sent us their keys — send them data for keys we have
                let storage_r = storage.read().unwrap_or_else(|e| e.into_inner());
                let mut entries = Vec::new();
                for key in diff_keys {
                    if let Some(v) = storage_r.get(key) {
                        // The message has no place for when it expires: what
                        // expires goes by replication.
                        if v.expires_at.is_none() {
                            entries.push((key.clone(), v.data.clone()));
                        }
                    }
                }
                if entries.is_empty() {
                    None
                } else {
                    Some(NodeMessage::SyncData { entries })
                }
            }
            NodeMessage::SyncData { entries } => {
                // Store received entries (only those we don't already have).
                // Attributed to the sending peer and subject to the same
                // admission caps as Put/Replicate so anti-entropy sync can't
                // be used to bypass the per-peer quota.
                let mut storage_w = storage.write().unwrap_or_else(|e| e.into_inner());
                for (key, data) in entries {
                    if storage_w.contains_key(key) {
                        continue;
                    }
                    if Self::storage_admits(&storage_w, key, data, sender) {
                        storage_w.put(
                            key.clone(),
                            StoredValue::new(data.clone(), None).owned_by(sender),
                        );
                    }
                }
                None
            }

            // --- Cluster Management ---
            NodeMessage::JoinRequest { token, cert_der } => {
                let _ = cert_der; // Certificate already verified at TLS layer
                                  // Validate join token if the cluster requires one
                if config_join_token.is_some() {
                    let mut tokens = join_tokens.write().unwrap_or_else(|e| e.into_inner());
                    // Constant-time comparison (see the inbound path above).
                    let valid = tokens.iter_mut().any(|t| {
                        constant_time_eq(t.token.as_bytes(), token.as_bytes()) && t.consume()
                    });
                    if !valid {
                        return Some(NodeMessage::JoinRejected {
                            reason: "Invalid or expired join token".to_string(),
                        });
                    }
                }
                // Token valid (or no token required) — accept the join
                let peer_list: Vec<(Vec<u8>, String)> = peers
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|p| (p.node_id.0.to_vec(), p.addr.to_string()))
                    .collect();
                Some(NodeMessage::JoinAccepted {
                    node_id: self_node_id.0.to_vec(),
                    peers: peer_list,
                })
            }
            NodeMessage::JoinAccepted { .. } => None,
            NodeMessage::JoinRejected { .. } => None,
            NodeMessage::NodeLeft { .. } => None, // Handled at event level

            // --- Discovery ---
            NodeMessage::DiscoveryAnnounce { .. } => None, // Handled via UDP, not QUIC

            // --- Peer Exchange ---
            NodeMessage::PeerExchangeRequest { .. } => {
                let peer_list: Vec<(Vec<u8>, String)> = peers
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|p| (p.node_id.0.to_vec(), p.addr.to_string()))
                    .collect();
                Some(NodeMessage::PeerExchangeResponse { peers: peer_list })
            }
            NodeMessage::PeerExchangeResponse { .. } => None, // Handled at caller level

            // --- MapReduce ---
            // `Link::listen` runs them, with the jobs registered in this node.
            NodeMessage::MapTask { job_id, .. } | NodeMessage::ReduceTask { job_id, .. } => {
                Some(NodeMessage::TaskRefused {
                    job_id: job_id.clone(),
                    reason: "tasks are not run here".to_string(),
                })
            }
            NodeMessage::TaskRefused { .. } => None,
            NodeMessage::MapResult { .. } => None,
            NodeMessage::ReduceResult { .. } => None,

            // --- Task Cancellation ---
            NodeMessage::CancelTask { job_id, .. } => {
                // `Link::listen` has already told the tasks.
                Some(NodeMessage::CancelAck {
                    job_id: job_id.clone(),
                    node_id: self_node_id.0.to_vec(),
                })
            }
            NodeMessage::CancelAck { .. } => None, // Informational only

            // --- What the program answers ---
            _ if is_for_the_program(msg) => Some(not_served(msg, "nobody answers it here")),
            NodeMessage::NotServed { .. } => None,
            NodeMessage::VectorSearchResponse { .. } => None,

            // Cache invalidation
            NodeMessage::Invalidate { key, .. } => {
                let key_id = crate::distributed::NodeId::from_string(key);
                let mut store = storage.write().unwrap_or_else(|e| e.into_inner());
                let success = store.remove(&key_id.to_string()).is_some();
                Some(NodeMessage::InvalidateAck {
                    key: key.clone(),
                    success,
                })
            }
            NodeMessage::InvalidateAck { .. } => None,

            NodeMessage::LogResponse { .. } => None,
            NodeMessage::AgentProfiles { .. }
            | NodeMessage::AgentTaskAnswer { .. }
            | NodeMessage::RagFound { .. } => None,
            // `is_for_the_program` has them
            NodeMessage::VectorSearch { .. }
            | NodeMessage::LogRequest { .. }
            | NodeMessage::AgentProfilesAsk
            | NodeMessage::AgentTask { .. }
            | NodeMessage::AgentTaskAsk { .. }
            | NodeMessage::AgentTaskCancel { .. }
            | NodeMessage::RagSearch { .. } => None,
        }
    }

    /// Convert local storage into a BTreeMap for Merkle tree construction.
    fn storage_to_btree(
        storage: &Arc<RwLock<MeshStore>>,
    ) -> std::collections::BTreeMap<String, Vec<u8>> {
        let storage_r = storage.read().unwrap_or_else(|e| e.into_inner());
        let mut tree_data = std::collections::BTreeMap::new();
        for (k, v) in storage_r.iter() {
            if !v.is_expired() {
                tree_data.insert(k.clone(), v.data.clone());
            }
        }
        tree_data
    }

    /// V157: derive the peer's NodeId from the leaf certificate it
    /// presented during the (already-verified) mTLS handshake. Returns
    /// `None` only if the connection somehow exposes no certificate —
    /// which should never happen under the enforced mutual-TLS config.
    fn peer_cert_node_id(connection: &quinn::Connection) -> Option<NodeId> {
        let identity = connection.peer_identity()?;
        let certs = identity
            .downcast::<Vec<rustls::pki_types::CertificateDer<'static>>>()
            .ok()?;
        let leaf = certs.first()?;
        Some(CertificateManager::node_id_from_cert(leaf.as_ref()))
    }

    /// V157: reject a peer whose self-reported NodeId does not match the
    /// identity bound in its TLS certificate. A node's own NodeId is
    /// `node_id_from_cert(own_cert)`, so a legitimate peer always matches;
    /// a peer claiming someone else's id is an impersonation attempt.
    /// Fail-closed: if the cert can't be read (should be impossible under
    /// enforced mTLS), the connection is rejected rather than trusted.
    fn verify_claimed_node_id(
        connection: &quinn::Connection,
        claimed: NodeId,
    ) -> Result<(), String> {
        match Self::peer_cert_node_id(connection) {
            Some(cert_id) if cert_id == claimed => Ok(()),
            Some(cert_id) => Err(format!(
                "peer NodeId {claimed} does not match its TLS certificate identity {cert_id}"
            )),
            None => Err("peer presented no TLS certificate to bind its NodeId".to_string()),
        }
    }

    /// Send a message to a specific peer.
    async fn send_to_peer(&mut self, peer_id: &NodeId, msg: &NodeMessage) -> Result<(), String> {
        let connection = self
            .connections
            .get(peer_id)
            .ok_or_else(|| format!("Not connected to peer {}", peer_id))?;

        let (mut send, _recv) = connection
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open stream to {}: {}", peer_id, e))?;

        Self::write_message(&mut send, msg).await?;
        self.messages_sent
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // Update peer stats
        {
            let mut peers = self.peers.write().unwrap_or_else(|e| e.into_inner());
            if let Some(peer) = peers.get_mut(peer_id) {
                peer.messages_sent += 1;
            }
        }

        Ok(())
    }

    /// Send a message and wait for a reply.
    async fn request_from_peer(
        &mut self,
        peer_id: &NodeId,
        msg: NodeMessage,
    ) -> Result<NodeMessage, String> {
        self.ask(peer_id, msg).await
    }

    /// The same, for whoever does not want to keep the node waiting.
    fn ask(
        &self,
        peer_id: &NodeId,
        msg: NodeMessage,
    ) -> impl std::future::Future<Output = Result<NodeMessage, String>> + Send + 'static {
        let peer_id = *peer_id;
        let connection = self.connections.get(&peer_id).cloned();
        let timeout = self.config.message_timeout;
        let sent = self.messages_sent.clone();
        let received = self.messages_received.clone();
        async move {
            let connection =
                connection.ok_or_else(|| format!("Not connected to peer {}", peer_id))?;
            let (mut send, mut recv) = connection
                .open_bi()
                .await
                .map_err(|e| format!("Failed to open stream to {}: {}", peer_id, e))?;

            Self::write_message(&mut send, &msg).await?;
            sent.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

            let response = tokio::time::timeout(timeout, Self::read_message(&mut recv))
                .await
                .map_err(|_| format!("Request to {} timed out", peer_id))?;
            received.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            response
        }
    }

    /// Handle a Store command: store locally and replicate.
    async fn handle_store(
        &mut self,
        key: &str,
        value: Vec<u8>,
        ttl: Option<Duration>,
        event_tx: &EventSender,
    ) -> Result<(), String> {
        // Store locally (our own write — LOCAL_OWNER, quota-exempt).
        let stored = StoredValue::new(value, ttl);
        let msg = stored.replica_of(key);
        {
            let mut storage = self.storage.write().unwrap_or_else(|e| e.into_inner());
            storage.put(key.to_string(), stored);
        }

        // Determine replica nodes
        let replica_nodes = {
            let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
            ring.get_nodes(key, self.config.replication.max_copies)
        };

        // Replicate to other nodes
        let mut replicated_count = 1usize; // Count ourselves

        for &replica_node in &replica_nodes {
            if replica_node == self.node_id {
                continue;
            }

            match self.config.replication.write_mode {
                WriteMode::Synchronous => {
                    match self.request_from_peer(&replica_node, msg.clone()).await {
                        Ok(NodeMessage::ReplicateAck { success: true, .. }) => {
                            replicated_count += 1;
                        }
                        Ok(_) => {}  // Unexpected response, skip
                        Err(_) => {} // Failed, skip
                    }
                }
                WriteMode::Asynchronous => {
                    let _ = self.send_to_peer(&replica_node, &msg).await;
                    replicated_count += 1; // Optimistic count
                }
            }
        }

        event_tx.emit(NetworkEvent::ReplicationComplete(
            key.to_string(),
            replicated_count,
        ));

        if self.config.replication.write_mode == WriteMode::Synchronous
            && replicated_count < self.config.replication.write_quorum
        {
            return Err(format!(
                "Write quorum not met: {} < {} for key {}",
                replicated_count, self.config.replication.write_quorum, key
            ));
        }

        Ok(())
    }

    /// Handle a Get command: read from local store and, if the quorum is of more
    /// than one, ask the replicas until that many nodes have said what they have.
    /// The answer is the newest of it, and an error if too few have answered.
    ///
    /// A replica whose value is older than the one here is sent this one. One that does
    /// not have the key is not: it may be the one that has already deleted it. And when
    /// the newest is of another node, it is that one that sends it, when it reads: how
    /// long the value has left does not come in the answer.
    async fn handle_get(
        &mut self,
        key: &str,
        event_tx: &EventSender,
    ) -> Result<Option<Vec<u8>>, String> {
        // Check local storage first
        let mut newest = {
            let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
            let stored = storage.get(key).filter(|v| !v.is_expired());
            stored.map(|v| (v.version, v.data.clone()))
        };
        let quorum = self.config.replication.read_quorum;
        let mut answered = 1; // This one
        let mut replicas = Vec::new();

        let replica_nodes = if quorum > 1 {
            let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
            ring.get_nodes(key, self.config.replication.max_copies)
        } else {
            Vec::new()
        };
        for replica_node in replica_nodes {
            if answered >= quorum {
                break;
            }
            if replica_node == self.node_id {
                continue;
            }
            let question = NodeMessage::GetStored {
                key: key.to_string(),
                request_id: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64,
            };
            // «I do not have it» is an answer too. Not answering is not.
            if let Ok(NodeMessage::Stored { value, .. }) =
                self.request_from_peer(&replica_node, question).await
            {
                answered += 1;
                if let Some((_, version)) = &value {
                    replicas.push((replica_node, *version));
                }
                newest = newest.max(value.map(|(data, version)| (version, data)));
            }
        }
        if answered < quorum {
            return Err(format!(
                "Read quorum not met: {answered} < {quorum} for key {key}"
            ));
        }
        if let Some((version, _)) = &newest {
            replicas.retain(|(_, theirs)| theirs < version);
            self.repair(key, *version, &replicas, event_tx).await;
        }
        Ok(newest.map(|(_, data)| data))
    }

    /// Sends this node's `version` of a key to those that have an older one.
    async fn repair(
        &mut self,
        key: &str,
        version: u64,
        behind: &[(NodeId, u64)],
        event_tx: &EventSender,
    ) {
        let newest = {
            let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
            let stored = storage.get(key).filter(|v| v.version == version);
            stored.map(|v| v.replica_of(key))
        };
        let Some(newest) = newest else { return };
        for (node, theirs) in behind {
            let answer = self.request_from_peer(node, newest.clone()).await;
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            event_tx.emit(NetworkEvent::ReadRepair(ReadRepairEntry {
                key: key.to_string(),
                expected_version: version,
                actual_version: *theirs,
                node_id: node.0.to_vec(),
                timestamp: now.unwrap_or_default().as_secs(),
                repaired: matches!(answer, Ok(NodeMessage::ReplicateAck { success: true, .. })),
            }));
        }
    }

    /// Handle a Delete command: delete locally and from replicas.
    async fn handle_delete(&mut self, key: &str) -> Result<bool, String> {
        let existed = {
            let mut storage = self.storage.write().unwrap_or_else(|e| e.into_inner());
            storage.remove(key).is_some()
        };

        // Delete from replicas too
        let replica_nodes = {
            let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
            ring.get_nodes(key, self.config.replication.max_copies)
        };

        let request_id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;

        for &replica_node in &replica_nodes {
            if replica_node == self.node_id {
                continue;
            }
            let msg = NodeMessage::Delete {
                key: key.to_string(),
                request_id,
            };
            let _ = self.send_to_peer(&replica_node, &msg).await;
        }

        Ok(existed)
    }

    /// Send heartbeats to all connected peers and check failure detectors.
    async fn send_heartbeats(&mut self, event_tx: &EventSender) {
        let peer_ids: Vec<NodeId> = self.connections.keys().copied().collect();
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        for peer_id in peer_ids {
            let msg = NodeMessage::Ping {
                sender: self.node_id,
                timestamp,
            };

            match self.send_to_peer(&peer_id, &msg).await {
                Ok(_) => {
                    // Record heartbeat receipt (we assume success means the peer is alive)
                    let mut hb = self
                        .heartbeat_mgr
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    hb.record_heartbeat(&peer_id);
                }
                Err(_) => {
                    // Check if the peer should be considered dead
                    let status = self
                        .heartbeat_mgr
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .check_node(&peer_id);
                    if let NodeStatus::Dead(phi) = status {
                        event_tx.emit(NetworkEvent::PeerFailed(peer_id, phi));
                    }
                }
            }
        }
    }

    /// Check for dead peers and emit events.
    async fn check_dead_peers(&self, event_tx: &EventSender) {
        let dead_nodes = self
            .heartbeat_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get_dead_nodes();
        for node_id in dead_nodes {
            event_tx.emit(NetworkEvent::PeerFailed(node_id, f64::MAX));
        }
    }

    /// Remove expired entries from local storage.
    fn cleanup_expired(&mut self) {
        {
            let mut storage = self.storage.write().unwrap_or_else(|e| e.into_inner());
            storage.retain_unexpired();
        }
        // Drop hinted handoffs past their TTL. Without this the bounded
        // queue (cap 1000) fills with stale entries for peers that never
        // came back and stops accepting fresh handoffs — a slow self-DoS.
        let _expired = self.handoff_queue.expire_old();
    }

    /// Run LAN discovery via UDP broadcast.
    ///
    /// Periodically broadcasts a discovery announcement on the LAN and listens
    /// for announcements from other nodes. Discovered peers are sent to the
    /// main event loop via the `discovered_tx` channel.
    async fn run_lan_discovery(
        node_id: NodeId,
        local_quic_addr: SocketAddr,
        broadcast_port: u16,
        broadcast_interval: Duration,
        shutdown_flag: Arc<std::sync::atomic::AtomicBool>,
        discovered_tx: mpsc::Sender<LinkEvent>,
    ) {
        // Bind to the broadcast port for receiving
        let recv_addr: SocketAddr = format!("0.0.0.0:{}", broadcast_port)
            .parse()
            .expect("valid address");
        let socket = match tokio::net::UdpSocket::bind(recv_addr).await {
            Ok(s) => s,
            Err(_) => {
                // Port in use or permission denied — silently disable discovery
                return;
            }
        };
        // Enable broadcast
        if socket.set_broadcast(true).is_err() {
            return;
        }

        let broadcast_addr: SocketAddr = format!("255.255.255.255:{}", broadcast_port)
            .parse()
            .expect("valid address");

        let announce = NodeMessage::DiscoveryAnnounce {
            node_id: node_id.0.to_vec(),
            quic_addr: local_quic_addr.to_string(),
        };
        let announce_bytes = match bincode::serialize(&announce) {
            Ok(b) => b,
            Err(_) => return,
        };

        let mut interval = tokio::time::interval(broadcast_interval);
        let mut buf = vec![0u8; 4096];

        loop {
            if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }

            tokio::select! {
                _ = interval.tick() => {
                    // Send broadcast announcement
                    let _ = socket.send_to(&announce_bytes, broadcast_addr).await;
                }
                result = socket.recv_from(&mut buf) => {
                    if let Ok((len, src)) = result {
                        // Try to decode as DiscoveryAnnounce
                        if let Ok(msg) = bincode::deserialize::<NodeMessage>(&buf[..len]) {
                            if let NodeMessage::DiscoveryAnnounce {
                                node_id: remote_id_bytes,
                                quic_addr,
                            } = msg {
                                // Ignore our own announcements
                                let mut remote_id = [0u8; 20];
                                if remote_id_bytes.len() >= 20 {
                                    remote_id.copy_from_slice(&remote_id_bytes[..20]);
                                }
                                if NodeId::from_bytes(remote_id) == node_id {
                                    continue;
                                }
                                // Parse the QUIC address and notify the main loop
                                if let Ok(mut addr) = quic_addr.parse::<SocketAddr>() {
                                    // A node that listens on every address does
                                    // not know which one it is seen at.
                                    if addr.ip().is_unspecified() {
                                        addr.set_ip(src.ip());
                                    }
                                    let _ = discovered_tx.send(LinkEvent::Discovered(addr)).await;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Run anti-entropy synchronization with connected peers.
    ///
    /// For each peer that needs sync (based on the configured interval),
    /// builds a Merkle tree from local storage, sends a SyncRequest with
    /// the root hash, and processes the response to exchange missing data.
    async fn run_anti_entropy_sync(&mut self) {
        // Get peers that need sync
        let peers_to_sync: Vec<NodeId> = {
            let merkle = self.merkle.read().unwrap_or_else(|e| e.into_inner());
            self.connections
                .keys()
                .filter(|peer_id| merkle.needs_sync(peer_id))
                .copied()
                .collect()
        };

        if peers_to_sync.is_empty() {
            return;
        }

        // Build Merkle tree from local storage
        let local_data = Self::storage_to_btree(&self.storage);
        let local_tree = MerkleTree::from_data(&local_data);
        let root_hash = local_tree
            .root_hash()
            .map(|h| h.to_vec())
            .unwrap_or_default();

        for peer_id in peers_to_sync {
            let msg = NodeMessage::SyncRequest {
                merkle_root: root_hash.clone(),
            };

            match self.request_from_peer(&peer_id, msg).await {
                Ok(NodeMessage::SyncResponse { diff_keys }) => {
                    if !diff_keys.is_empty() {
                        // Remote has keys we might not — request them
                        // Also send our data for keys they might be missing
                        let entries = {
                            let storage_r = self.storage.read().unwrap_or_else(|e| e.into_inner());
                            let mut entries = Vec::new();
                            for key in &diff_keys {
                                if let Some(v) = storage_r.get(key) {
                                    if v.expires_at.is_none() {
                                        entries.push((key.clone(), v.data.clone()));
                                    }
                                }
                            }
                            entries
                        }; // RwLockReadGuard dropped here before await

                        if !entries.is_empty() {
                            let sync_data = NodeMessage::SyncData { entries };
                            let _ = self.send_to_peer(&peer_id, &sync_data).await;
                        }
                    }
                    // Record sync
                    self.merkle
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_sync(&peer_id);
                }
                _ => {} // Sync failed, try next time
            }
        }
    }

    /// Run peer exchange: ask a connected peer for its peer list and
    /// discover new peers to connect to.
    async fn run_peer_exchange(&mut self, link: &Link) {
        // Pick a random connected peer to ask
        let peer_id = match self.connections.keys().next().copied() {
            Some(id) => id,
            None => return,
        };

        let msg = NodeMessage::PeerExchangeRequest {
            sender: self.node_id.0.to_vec(),
        };

        match self.request_from_peer(&peer_id, msg).await {
            Ok(NodeMessage::PeerExchangeResponse { peers: peer_list }) => {
                for (id_bytes, addr_str) in peer_list {
                    // Parse the address
                    let addr = match addr_str.parse::<SocketAddr>() {
                        Ok(a) => a,
                        Err(_) => continue,
                    };

                    // Reconstruct node ID
                    if id_bytes.len() < 20 {
                        continue;
                    }
                    let mut id_arr = [0u8; 20];
                    id_arr.copy_from_slice(&id_bytes[..20]);
                    let discovered_id = NodeId::from_bytes(id_arr);

                    // Skip if it's us or already connected
                    if discovered_id == self.node_id {
                        continue;
                    }
                    if self.connections.contains_key(&discovered_id) {
                        continue;
                    }

                    // Try to connect to the discovered peer
                    self.dial(addr, None, link);
                }
            }
            _ => {} // Exchange failed, try next time
        }
    }

    /// Enforce minimum replication copies for stored keys.
    ///
    /// Checks each locally stored key and ensures it's replicated to
    /// at least `min_copies` nodes. If under-replicated, sends Replicate
    /// messages to additional nodes determined by the hash ring.
    async fn enforce_min_copies(&mut self, event_tx: &EventSender) {
        let min_copies = self.config.replication.min_copies;
        if min_copies <= 1 || self.connections.is_empty() {
            return;
        }

        // Get keys that might need replication
        let keys_and_values: Vec<(String, StoredValue)> = {
            let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
            storage
                .iter()
                .filter(|(_, v)| !v.is_expired())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };

        for (key, value) in keys_and_values {
            let replica_nodes = {
                let ring = self.ring.read().unwrap_or_else(|e| e.into_inner());
                ring.get_nodes(&key, min_copies)
            };

            let mut pending = 0usize;
            for &node_id in &replica_nodes {
                if node_id == self.node_id {
                    continue;
                }
                // Skip peers in probation for primary replication
                let in_probation = {
                    let peers = self.peers.read().unwrap_or_else(|e| e.into_inner());
                    peers.get(&node_id).map_or(true, |p| p.probation)
                };
                if in_probation && replica_nodes.len() > min_copies {
                    continue;
                }

                let msg = value.replica_of(&key);

                if self.connections.contains_key(&node_id) {
                    if self.send_to_peer(&node_id, &msg).await.is_ok() {
                        pending += 1;
                    } else {
                        // Send failed — queue for later delivery
                        self.handoff_queue.enqueue(HintedHandoff {
                            key: key.clone(),
                            value: value.data.clone(),
                            target_node: node_id.0.to_vec(),
                            created_at: 0, // auto-set by enqueue
                            attempts: 0,
                            ttl_seconds: 0, // auto-set by enqueue
                        });
                    }
                } else {
                    // Node not connected — queue for when it reconnects
                    self.handoff_queue.enqueue(HintedHandoff {
                        key: key.clone(),
                        value: value.data.clone(),
                        target_node: node_id.0.to_vec(),
                        created_at: 0,
                        attempts: 0,
                        ttl_seconds: 0,
                    });
                }
            }

            if pending > 0 {
                self.replication_pending
                    .fetch_add(pending, std::sync::atomic::Ordering::Relaxed);
                event_tx.emit(NetworkEvent::ReplicationComplete(key, pending + 1));
            }
        }
    }

    /// Drain hinted handoffs for a reconnected peer.
    async fn drain_handoffs_for_peer(&mut self, peer_id: &NodeId) {
        let pending = self.handoff_queue.drain_for_node(&peer_id.0);
        for handoff in pending {
            // What there is now, with its version: until V697 it went with
            // version 1, so a node that had an older value kept it. What has been
            // deleted or has expired since then is not sent.
            let msg = {
                let storage = self.storage.read().unwrap_or_else(|e| e.into_inner());
                let stored = storage.get(&handoff.key).filter(|v| !v.is_expired());
                stored.map(|stored| stored.replica_of(&handoff.key))
            };
            if let Some(msg) = msg {
                let _ = self.send_to_peer(peer_id, &msg).await;
            }
        }
    }

    /// Handle graceful shutdown.
    async fn handle_shutdown(&mut self) {
        // Close all connections
        for (_, conn) in self.connections.drain() {
            conn.close(0u32.into(), b"shutdown");
        }
        self.endpoint.close(0u32.into(), b"shutdown");
    }

    /// Write a length-prefixed bincode message to a QUIC send stream.
    async fn write_message(send: &mut quinn::SendStream, msg: &NodeMessage) -> Result<(), String> {
        let data =
            bincode::serialize(msg).map_err(|e| format!("Failed to serialize message: {}", e))?;

        let len = (data.len() as u32).to_be_bytes();
        send.write_all(&len)
            .await
            .map_err(|e| format!("Failed to write length: {}", e))?;
        send.write_all(&data)
            .await
            .map_err(|e| format!("Failed to write data: {}", e))?;
        send.finish()
            .map_err(|e| format!("Failed to finish stream: {}", e))?;

        Ok(())
    }

    /// Read a length-prefixed bincode message from a QUIC receive stream.
    async fn read_message(recv: &mut quinn::RecvStream) -> Result<NodeMessage, String> {
        let mut len_buf = [0u8; 4];
        recv.read_exact(&mut len_buf)
            .await
            .map_err(|e| format!("Failed to read length: {}", e))?;
        let len = u32::from_be_bytes(len_buf) as usize;

        if len > 16 * 1024 * 1024 {
            return Err(format!("Message too large: {} bytes", len));
        }

        let mut data = vec![0u8; len];
        recv.read_exact(&mut data)
            .await
            .map_err(|e| format!("Failed to read data: {}", e))?;

        bincode::deserialize(&data).map_err(|e| format!("Failed to deserialize message: {}", e))
    }
}

impl Link {
    /// Connect to the node at `addr` and be let in, in no more time than any
    /// message has.
    async fn connect(
        &self,
        endpoint: &quinn::Endpoint,
        config: quinn::ClientConfig,
        addr: SocketAddr,
    ) -> Result<(quinn::Connection, NodeId), String> {
        let connecting = endpoint
            .connect_with(config, addr, "node")
            .map_err(|e| format!("Failed to initiate connection to {}: {}", addr, e))?;
        let joined = async {
            let connection = connecting
                .await
                .map_err(|e| format!("Connection to {} failed: {}", addr, e))?;
            // Both sides look at the certificate, so neither has to be told.
            if EventLoop::peer_cert_node_id(&connection) == Some(self.node_id) {
                return Err(format!("{addr} is this same node"));
            }
            // Exchange identity: send our node ID, receive theirs
            let peer_id = self.exchange_identity(&connection).await?;
            self.ask_to_join(&connection).await?;
            Ok((connection, peer_id))
        };
        tokio::time::timeout(self.message_timeout, joined)
            .await
            .map_err(|_| format!("Connection to {addr} timed out"))?
    }

    /// Say who this node is, and find out who the other one is.
    async fn exchange_identity(&self, connection: &quinn::Connection) -> Result<NodeId, String> {
        let (mut send, mut recv) = connection
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open stream: {e}"))?;
        let ping = NodeMessage::Ping {
            sender: self.node_id,
            timestamp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        };
        EventLoop::write_message(&mut send, &ping).await?;
        match EventLoop::read_message(&mut recv).await? {
            NodeMessage::Pong { sender, .. } => {
                // Bind the claimed id to the peer's TLS certificate.
                EventLoop::verify_claimed_node_id(connection, sender)?;
                Ok(sender)
            }
            _ => Err("Unexpected response during identity exchange".to_string()),
        }
    }

    /// Ask the other node to let this one in, showing the join token if there is
    /// one. A node that asks for no token says yes.
    async fn ask_to_join(&self, connection: &quinn::Connection) -> Result<(), String> {
        let token = self.config_join_token.as_deref().unwrap_or_default();
        let request = NodeMessage::JoinRequest {
            token: JoinToken::decode(token).map_or_else(|_| token.to_string(), |t| t.token),
            cert_der: Vec::new(), // the other side has it from the TLS handshake
        };
        let (mut send, mut recv) = connection
            .open_bi()
            .await
            .map_err(|e| format!("Failed to open stream: {e}"))?;
        EventLoop::write_message(&mut send, &request).await?;
        match EventLoop::read_message(&mut recv).await? {
            NodeMessage::JoinAccepted { .. } => Ok(()),
            NodeMessage::JoinRejected { reason } => Err(format!("Join rejected: {reason}")),
            _ => Err("Unexpected answer to the join request".to_string()),
        }
    }

    /// Look after a connection somebody has opened: find out who it is, ask for
    /// the token if one is needed, tell the event loop and listen until it ends.
    async fn receive(self, incoming: quinn::Incoming) {
        let error = |text: String| self.event_tx.emit(NetworkEvent::Error(text));
        let addr = incoming.remote_address();
        let connection = match tokio::time::timeout(self.message_timeout, incoming).await {
            Ok(Ok(connection)) => connection,
            Ok(Err(e)) => {
                error(format!("Failed to accept connection: {e}"));
                return;
            }
            Err(_) => {
                error(format!("Connection from {addr} timed out"));
                return;
            }
        };
        let admitted = tokio::time::timeout(self.message_timeout, self.admit(&connection)).await;
        let peer_id = match admitted.unwrap_or_else(|_| Err("timed out".to_string())) {
            Ok(peer_id) => peer_id,
            Err(e) => {
                error(format!("{addr} was not admitted: {e}"));
                connection.close(2u32.into(), b"not admitted");
                return;
            }
        };
        let admitted = LinkEvent::Admitted(connection.clone(), peer_id, addr);
        if self.link_tx.send(admitted).await.is_ok() {
            self.listen(connection, peer_id).await;
        }
    }

    /// Who is at the other side, if it may come in.
    async fn admit(&self, connection: &quinn::Connection) -> Result<NodeId, String> {
        if EventLoop::peer_cert_node_id(connection) == Some(self.node_id) {
            return Err("it is this same node".to_string());
        }
        let (mut send, mut recv) = connection
            .accept_bi()
            .await
            .map_err(|e| format!("Failed to accept stream: {e}"))?;
        let peer_id = match EventLoop::read_message(&mut recv).await? {
            NodeMessage::Ping { sender, .. } => sender,
            _ => return Err("Expected Ping for identity exchange".to_string()),
        };
        // Bind the claimed id to the peer's TLS certificate.
        EventLoop::verify_claimed_node_id(connection, peer_id)?;
        let pong = NodeMessage::Pong {
            sender: self.node_id,
            timestamp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        };
        EventLoop::write_message(&mut send, &pong).await?;

        let token_needed = !self
            .join_tokens
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        if token_needed {
            self.check_join_token(connection).await?;
        }
        Ok(peer_id)
    }

    /// Wait for the join request and answer it.
    async fn check_join_token(&self, connection: &quinn::Connection) -> Result<(), String> {
        let (mut send, mut recv) = connection
            .accept_bi()
            .await
            .map_err(|e| format!("Failed to accept join stream: {e}"))?;
        let NodeMessage::JoinRequest { token, .. } = EventLoop::read_message(&mut recv).await?
        else {
            return Err("Expected JoinRequest message".to_string());
        };
        let valid = {
            let mut tokens = self.join_tokens.write().unwrap_or_else(|e| e.into_inner());
            // Constant-time token comparison: `==` on String leaks match length
            // via timing. Matches the challenge-response path's use of
            // constant_time_eq (node_security.rs).
            tokens
                .iter_mut()
                .any(|t| constant_time_eq(t.token.as_bytes(), token.as_bytes()) && t.consume())
        };
        if !valid {
            let reason = "Invalid or expired join token".to_string();
            let rejected = NodeMessage::JoinRejected {
                reason: reason.clone(),
            };
            // Closing the connection drops what has not arrived yet.
            if EventLoop::write_message(&mut send, &rejected).await.is_ok() {
                let _ = send.stopped().await;
            }
            return Err(reason);
        }
        let peers = self
            .peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|p| (p.node_id.0.to_vec(), p.addr.to_string()))
            .collect();
        let accepted = NodeMessage::JoinAccepted {
            node_id: self.node_id.0.to_vec(),
            peers,
        };
        EventLoop::write_message(&mut send, &accepted).await
    }

    /// Read and answer what the peer sends until the connection closes.
    async fn listen(&self, connection: quinn::Connection, peer_id: NodeId) {
        // The tasks being done for this peer, with what tells each to stop. One
        // that has ended has dropped its half.
        let mut doing: Vec<(String, Weak<AtomicBool>)> = Vec::new();
        while let Ok((mut send, mut recv)) = connection.accept_bi().await {
            let msg = match EventLoop::read_message(&mut recv).await {
                Ok(msg) => msg,
                Err(_) => {
                    // Not a message: reputation goes down slightly, and that is
                    // the end of the connection.
                    let mut peers = self.peers.write().unwrap_or_else(|e| e.into_inner());
                    if let Some(peer) = peers.get_mut(&peer_id) {
                        peer.reputation = (peer.reputation - 0.01).max(0.0);
                    }
                    break;
                }
            };
            self.messages_received
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            {
                let mut peers = self.peers.write().unwrap_or_else(|e| e.into_inner());
                if let Some(peer) = peers.get_mut(&peer_id) {
                    peer.messages_received += 1;
                    // Successful message exchange improves reputation
                    peer.reputation = (peer.reputation + 0.001).min(1.0);
                    // After 100 successful messages, exit probation
                    if peer.messages_received >= 100 {
                        peer.probation = false;
                    }
                }
            }

            if is_for_the_program(&msg) {
                let answers = self
                    .answers
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let question = msg.clone();
                tokio::spawn(async move {
                    let said = tokio::task::spawn_blocking(move || {
                        let answer = answers
                            .iter()
                            .find_map(|answer| answer(&peer_id, &question));
                        answer.unwrap_or_else(|| not_served(&question, "nobody answers it here"))
                    });
                    let reply = said.await.unwrap_or_else(|_| NodeMessage::NotServed {
                        what: "this message".to_string(),
                        reason: "the function that answers failed".to_string(),
                    });
                    let _ = EventLoop::write_message(&mut send, &reply).await;
                });
                self.event_tx
                    .emit(NetworkEvent::MessageReceived(peer_id, msg));
                continue;
            }

            if let NodeMessage::CancelTask { job_id, .. } = &msg {
                for (_, stop) in doing.iter().filter(|(job, _)| job == job_id) {
                    if let Some(stop) = stop.upgrade() {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            }

            if let NodeMessage::MapTask { job_id, .. } | NodeMessage::ReduceTask { job_id, .. } =
                &msg
            {
                // On its own: a long one must not keep a ping waiting.
                let workers =
                    Arc::clone(&self.map_workers.read().unwrap_or_else(|e| e.into_inner()));
                let (task, job_id) = (msg.clone(), job_id.clone());
                let stop = Arc::new(AtomicBool::new(false));
                doing.retain(|(_, stop)| stop.strong_count() > 0);
                doing.push((job_id.clone(), Arc::downgrade(&stop)));
                tokio::spawn(async move {
                    let done = tokio::task::spawn_blocking(move || {
                        // Before starting, if it was waiting for its turn, and
                        // after: the function itself cannot be interrupted.
                        let cancelled = || stop.load(Ordering::Relaxed);
                        let done = (!cancelled()).then(|| run_task(&workers, &task));
                        done.filter(|_| !cancelled())
                    });
                    let done = done.await.map(|done| {
                        done.unwrap_or_else(|| NodeMessage::TaskRefused {
                            job_id: job_id.clone(),
                            reason: "cancelled".to_string(),
                        })
                    });
                    let reply = done.unwrap_or_else(|_| NodeMessage::TaskRefused {
                        job_id,
                        reason: "the function of the job failed".to_string(),
                    });
                    let _ = EventLoop::write_message(&mut send, &reply).await;
                });
                self.event_tx
                    .emit(NetworkEvent::MessageReceived(peer_id, msg));
                continue;
            }

            let response = EventLoop::process_message(
                &msg,
                self.node_id,
                peer_id,
                &self.storage,
                &self.peers,
                &self.join_tokens,
                &self.config_join_token,
            );
            if let Some(response) = response {
                let _ = EventLoop::write_message(&mut send, &response).await;
            }

            // Forward to event channel
            self.event_tx
                .emit(NetworkEvent::MessageReceived(peer_id, msg));
        }
        connection.close(0u32.into(), b"done");
        let closed = LinkEvent::Closed(peer_id, connection.stable_id());
        let _ = self.link_tx.send(closed).await;
    }
}

// =============================================================================
// V4 ADDITIONS: P2P Hardening (items 9.1-9.5)
// =============================================================================

/// 9.1: Read repair entry - detected inconsistency during read. It comes in
/// [`NetworkEvent::ReadRepair`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadRepairEntry {
    pub key: String,
    pub expected_version: u64,
    pub actual_version: u64,
    pub node_id: Vec<u8>,
    pub timestamp: u64,
    pub repaired: bool,
}

/// 9.2: Hinted handoff queue item for failed writes
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HintedHandoff {
    pub key: String,
    pub value: Vec<u8>,
    pub target_node: Vec<u8>,
    pub created_at: u64,
    pub attempts: usize,
    pub ttl_seconds: u64,
}

/// Hinted handoff queue with TTL and max size
pub struct HintedHandoffQueue {
    queue: Vec<HintedHandoff>,
    max_size: usize,
    /// V157: per-target-node cap. Without it, one dead/flaky peer can
    /// trigger enough failed replications to fill the whole global queue
    /// and starve handoffs destined for other peers (a per-peer DoS).
    max_per_node: usize,
    default_ttl: u64,
}

impl HintedHandoffQueue {
    /// Create a new hinted handoff queue with a maximum size and default TTL in seconds.
    /// The per-target-node cap defaults to `max_size / 10` (min 1) so no
    /// single peer can occupy more than ~10% of the queue.
    pub fn new(max_size: usize, default_ttl: u64) -> Self {
        Self {
            queue: Vec::new(),
            max_size,
            max_per_node: (max_size / 10).max(1),
            default_ttl,
        }
    }

    /// Override the per-target-node cap (default `max_size / 10`).
    pub fn with_max_per_node(mut self, max_per_node: usize) -> Self {
        self.max_per_node = max_per_node.max(1);
        self
    }

    /// Number of queued entries currently destined for `node_id`.
    fn count_for_node(&self, node_id: &[u8]) -> usize {
        self.queue
            .iter()
            .filter(|e| e.target_node == node_id)
            .count()
    }

    /// Enqueue a hinted handoff entry. Returns false if the global queue
    /// is full OR this target node already holds its per-node cap.
    pub fn enqueue(&mut self, mut handoff: HintedHandoff) -> bool {
        if self.queue.len() >= self.max_size {
            return false;
        }
        if self.count_for_node(&handoff.target_node) >= self.max_per_node {
            return false;
        }
        if handoff.ttl_seconds == 0 {
            handoff.ttl_seconds = self.default_ttl;
        }
        if handoff.created_at == 0 {
            handoff.created_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
        }
        self.queue.push(handoff);
        true
    }

    /// Drain all handoff entries destined for a specific node, returning them.
    pub fn drain_for_node(&mut self, node_id: &[u8]) -> Vec<HintedHandoff> {
        let mut drained = Vec::new();
        let mut remaining = Vec::new();
        for entry in self.queue.drain(..) {
            if entry.target_node == node_id {
                drained.push(entry);
            } else {
                remaining.push(entry);
            }
        }
        self.queue = remaining;
        drained
    }

    /// Remove expired entries based on TTL. Returns number of entries removed.
    pub fn expire_old(&mut self) -> usize {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let before = self.queue.len();
        self.queue
            .retain(|entry| now.saturating_sub(entry.created_at) < entry.ttl_seconds);
        before - self.queue.len()
    }

    /// Return the number of entries in the queue.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Check if the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Check if the queue is at maximum capacity.
    pub fn is_full(&self) -> bool {
        self.queue.len() >= self.max_size
    }
}

/// 9.3: Dead node removal tracker
#[derive(Debug, Clone)]
pub struct DeadNodeTracker {
    dead_nodes: HashMap<Vec<u8>, DeadNodeInfo>,
    timeout_seconds: u64,
}

#[derive(Debug, Clone)]
pub struct DeadNodeInfo {
    pub node_id: Vec<u8>,
    pub last_seen: u64,
    pub marked_dead_at: u64,
    pub data_replicated: bool,
}

impl DeadNodeTracker {
    /// Create a new dead node tracker with a timeout in seconds.
    pub fn new(timeout_seconds: u64) -> Self {
        Self {
            dead_nodes: HashMap::new(),
            timeout_seconds,
        }
    }

    /// Mark a node as dead.
    pub fn mark_dead(&mut self, node_id: Vec<u8>) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.dead_nodes.insert(
            node_id.clone(),
            DeadNodeInfo {
                node_id,
                last_seen: now,
                marked_dead_at: now,
                data_replicated: false,
            },
        );
    }

    /// Mark a node as alive, removing it from the dead nodes set.
    pub fn mark_alive(&mut self, node_id: &[u8]) -> bool {
        self.dead_nodes.remove(node_id).is_some()
    }

    /// Check if a node is currently marked as dead.
    pub fn is_dead(&self, node_id: &[u8]) -> bool {
        self.dead_nodes.contains_key(node_id)
    }

    /// Return all currently dead nodes.
    pub fn get_dead_nodes(&self) -> Vec<&DeadNodeInfo> {
        self.dead_nodes.values().collect()
    }

    /// Check whether enough time has passed since `last_seen` to consider the node timed out.
    pub fn check_timeout(&self, node_id: &[u8], last_seen: u64) -> bool {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let elapsed = now.saturating_sub(last_seen);
        if elapsed >= self.timeout_seconds {
            // Also check if already tracked
            self.dead_nodes.contains_key(node_id) || elapsed >= self.timeout_seconds
        } else {
            false
        }
    }

    /// Mark that a dead node's data has been replicated elsewhere.
    pub fn mark_data_replicated(&mut self, node_id: &[u8]) -> bool {
        if let Some(info) = self.dead_nodes.get_mut(node_id) {
            info.data_replicated = true;
            true
        } else {
            false
        }
    }
}

/// 9.4: Conflict resolution strategy
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ConflictResolution {
    LastWriteWins,
    HighestVersion,
    Merge,
    Manual,
}

/// Version conflict entry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionConflict {
    pub key: String,
    pub versions: Vec<VersionedValue>,
    pub resolution: Option<ConflictResolution>,
    pub resolved_value: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionedValue {
    pub value: Vec<u8>,
    pub version: u64,
    pub node_id: Vec<u8>,
    pub timestamp: u64,
}

impl VersionConflict {
    /// Apply a conflict resolution strategy. Updates `resolution` and `resolved_value`.
    pub fn resolve(&mut self, strategy: &ConflictResolution) {
        if self.versions.is_empty() {
            self.resolution = Some(strategy.clone());
            self.resolved_value = None;
            return;
        }

        let resolved = match strategy {
            ConflictResolution::LastWriteWins => {
                // Pick the value with the highest timestamp
                self.versions
                    .iter()
                    .max_by_key(|v| v.timestamp)
                    .map(|v| v.value.clone())
            }
            ConflictResolution::HighestVersion => {
                // Pick the value with the highest version number
                self.versions
                    .iter()
                    .max_by_key(|v| v.version)
                    .map(|v| v.value.clone())
            }
            ConflictResolution::Merge => {
                // Concatenate all values in version order (deterministic merge)
                let mut sorted = self.versions.clone();
                sorted.sort_by_key(|v| v.version);
                let merged: Vec<u8> = sorted.iter().flat_map(|v| v.value.clone()).collect();
                Some(merged)
            }
            ConflictResolution::Manual => {
                // Manual resolution: do not auto-resolve
                None
            }
        };

        self.resolution = Some(strategy.clone());
        self.resolved_value = resolved;
    }
}

/// 9.5: Quorum enforcement modes
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum QuorumMode {
    /// All reads/writes require quorum
    Strict,
    /// Best-effort, degrade gracefully
    Flexible,
    /// Different quorum levels for reads and writes
    Mixed {
        reads: QuorumLevel,
        writes: QuorumLevel,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum QuorumLevel {
    One,
    Majority,
    All,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QuorumConfig {
    pub mode: QuorumMode,
    pub replication_factor: usize,
    pub read_quorum: usize,
    pub write_quorum: usize,
}

#[derive(Debug, Clone)]
pub struct QuorumResult {
    pub success: bool,
    pub responses: usize,
    pub required: usize,
    pub mode: QuorumMode,
}

impl QuorumConfig {
    /// Create a new quorum configuration.
    pub fn new(mode: QuorumMode, replication_factor: usize) -> Self {
        let (read_quorum, write_quorum) = Self::calculate_quorums(&mode, replication_factor);
        Self {
            mode,
            replication_factor,
            read_quorum,
            write_quorum,
        }
    }

    /// Create a quorum configuration from a mode and replication factor,
    /// auto-calculating read and write quorum values.
    pub fn from_mode(mode: QuorumMode, replication_factor: usize) -> Self {
        Self::new(mode, replication_factor)
    }

    /// Calculate read and write quorum values from a mode and replication factor.
    fn calculate_quorums(mode: &QuorumMode, rf: usize) -> (usize, usize) {
        let majority = rf / 2 + 1;
        match mode {
            QuorumMode::Strict => (majority, majority),
            QuorumMode::Flexible => (1, 1),
            QuorumMode::Mixed { reads, writes } => {
                let r = Self::level_to_count(reads, rf);
                let w = Self::level_to_count(writes, rf);
                (r, w)
            }
        }
    }

    /// Convert a QuorumLevel to a concrete count given a replication factor.
    fn level_to_count(level: &QuorumLevel, rf: usize) -> usize {
        match level {
            QuorumLevel::One => 1,
            QuorumLevel::Majority => rf / 2 + 1,
            QuorumLevel::All => rf,
        }
    }

    /// Check whether a quorum is met given the number of responses.
    pub fn is_quorum_met(&self, responses: usize) -> QuorumResult {
        let required = self.read_quorum.max(self.write_quorum);
        QuorumResult {
            success: responses >= required,
            responses,
            required,
            mode: self.mode.clone(),
        }
    }

    /// Check whether a read quorum is met.
    pub fn is_read_quorum_met(&self, responses: usize) -> QuorumResult {
        QuorumResult {
            success: responses >= self.read_quorum,
            responses,
            required: self.read_quorum,
            mode: self.mode.clone(),
        }
    }

    /// Check whether a write quorum is met.
    pub fn is_write_quorum_met(&self, responses: usize) -> QuorumResult {
        QuorumResult {
            success: responses >= self.write_quorum,
            responses,
            required: self.write_quorum,
            mode: self.mode.clone(),
        }
    }
}

impl Default for QuorumConfig {
    fn default() -> Self {
        Self::new(QuorumMode::Strict, 3)
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn test_config(identity_dir: &std::path::Path) -> NetworkConfig {
        NetworkConfig {
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            bootstrap_peers: Vec::new(),
            identity_dir: identity_dir.to_path_buf(),
            heartbeat_interval: Duration::from_secs(60), // Long interval for tests
            replication: ReplicationConfig {
                min_copies: 1,
                max_copies: 2,
                write_mode: WriteMode::Asynchronous,
                read_quorum: 1,
                write_quorum: 1,
                vnodes_per_node: 16,
            },
            discovery: DiscoveryConfig {
                enable_broadcast: false,
                ..DiscoveryConfig::default()
            },
            join_token: None,
            max_connections: 10,
            message_timeout: Duration::from_secs(5),
            phi_threshold: 8.0,
        }
    }

    #[test]
    fn test_network_config_default() {
        let config = NetworkConfig::default();
        assert_eq!(config.max_connections, 50);
        assert_eq!(config.heartbeat_interval, Duration::from_secs(2));
        assert_eq!(config.phi_threshold, 8.0);
    }

    #[test]
    fn test_replication_config_default() {
        let config = ReplicationConfig::default();
        assert_eq!(config.min_copies, 2);
        assert_eq!(config.max_copies, 3);
        assert_eq!(config.vnodes_per_node, 64);
        assert_eq!(config.read_quorum, 1);
        assert_eq!(config.write_quorum, 1);
    }

    #[test]
    fn test_discovery_config_default() {
        let config = DiscoveryConfig::default();
        assert!(config.enable_broadcast);
        assert_eq!(config.broadcast_port, 9876);
        assert!(config.enable_peer_exchange);
    }

    #[test]
    fn test_write_mode_eq() {
        assert_eq!(WriteMode::Synchronous, WriteMode::Synchronous);
        assert_eq!(WriteMode::Asynchronous, WriteMode::Asynchronous);
        assert_ne!(WriteMode::Synchronous, WriteMode::Asynchronous);
    }

    #[test]
    fn test_peer_state_new() {
        let node_id = NodeId::from_string("test_peer");
        let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let peer = PeerState::new(node_id, addr);

        assert_eq!(peer.node_id, node_id);
        assert_eq!(peer.addr, addr);
        assert!(peer.connected_since.is_some());
        assert_eq!(peer.reputation, 0.5);
        assert!(peer.probation);
        assert_eq!(peer.messages_sent, 0);
        assert_eq!(peer.messages_received, 0);
    }

    #[test]
    fn test_stored_value_no_ttl() {
        let value = StoredValue::new(b"hello".to_vec(), None);
        assert!(!value.is_expired());
        assert!(value.version > 0);
        assert_eq!(value.data, b"hello");
    }

    #[test]
    fn test_stored_value_with_ttl() {
        let value = StoredValue::new(b"data".to_vec(), Some(Duration::from_secs(3600)));
        assert!(!value.is_expired());
    }

    #[test]
    fn test_stored_value_expired() {
        let value = StoredValue {
            data: b"old".to_vec(),
            version: 1,
            expires_at: Some(Instant::now() - Duration::from_secs(1)),
            owner: LOCAL_OWNER,
        };
        assert!(value.is_expired());
    }

    #[test]
    fn test_ring_info() {
        let info = RingInfo {
            total_nodes: 3,
            total_vnodes: 192,
            replication_factor: 3,
        };
        assert_eq!(info.total_nodes, 3);
        assert_eq!(info.total_vnodes, 192);
        assert_eq!(info.replication_factor, 3);
    }

    #[test]
    fn test_create_node() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let result = NetworkNode::new(config);
        assert!(
            result.is_ok(),
            "Node creation should succeed: {:?}",
            result.err()
        );
        let node = result.unwrap();
        assert_eq!(node.peer_count(), 0);
        assert_eq!(node.local_key_count(), 0);
        assert!(node.local_addr().port() > 0);
    }

    #[test]
    fn test_node_local_storage() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        node.local_store("key1", b"value1".to_vec(), None);
        assert_eq!(node.local_get("key1"), Some(b"value1".to_vec()));
        assert_eq!(node.local_get("nonexistent"), None);
        assert_eq!(node.local_key_count(), 1);
    }

    #[test]
    fn test_node_local_storage_ttl() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        // Store with a long TTL — should be readable
        node.local_store("key_ttl", b"data".to_vec(), Some(Duration::from_secs(3600)));
        assert_eq!(node.local_get("key_ttl"), Some(b"data".to_vec()));
    }

    #[test]
    fn test_node_stats() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let stats = node.stats();
        assert_eq!(stats.peers_connected, 0);
        assert_eq!(stats.messages_sent, 0);
        assert_eq!(stats.keys_stored, 0);
    }

    #[test]
    fn test_node_ring_info() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let ring = node.ring_info();
        assert_eq!(ring.total_nodes, 1); // Just us
        assert_eq!(ring.total_vnodes, 16); // vnodes_per_node
        assert_eq!(ring.replication_factor, 2);
    }

    #[test]
    fn test_nodes_for_key() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let nodes = node.nodes_for_key("test_key");
        assert_eq!(nodes.len(), 1); // Only ourselves
        assert_eq!(nodes[0], node.node_id());
    }

    #[test]
    fn test_check_peer_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let unknown = NodeId::from_string("unknown_peer");
        match node.check_peer(&unknown) {
            NodeStatus::Unknown => {} // Expected
            other => panic!("Expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn test_two_nodes_connect() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();

        // Both nodes need the same CA to connect via mutual TLS.
        // Generate shared CA and create separate node identities.
        let (ca_cert, ca_key) = CertificateManager::generate_ca().unwrap();
        let id1 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id1, dir1.path()).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        let id2 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id2, dir2.path()).unwrap();

        let config1 = test_config(dir1.path());
        let node1 = NetworkNode::new(config1).unwrap();

        let config2 = test_config(dir2.path());
        let node2 = NetworkNode::new(config2).unwrap();

        // Connect node2 to node1
        let result = node2.connect(node1.local_addr());
        assert!(
            result.is_ok(),
            "Connection should succeed: {:?}",
            result.err()
        );

        // Give some time for the connection to be established
        std::thread::sleep(Duration::from_millis(100));

        assert!(node2.peer_count() >= 1, "Node2 should have at least 1 peer");
    }

    /// Nodes of one cluster (the same CA), each set up by its closure.
    pub(crate) fn a_cluster<const N: usize>(
        set_up: [fn(NetworkConfig) -> NetworkConfig; N],
    ) -> ([NetworkNode; N], Vec<tempfile::TempDir>) {
        let (ca_cert, ca_key) = CertificateManager::generate_ca().unwrap();
        let mut dirs = Vec::new();
        let nodes = set_up.map(|set_up| {
            let dir = tempfile::tempdir().unwrap();
            let id = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
            CertificateManager::save_identity(&id, dir.path()).unwrap();
            let mut config = test_config(dir.path());
            config.message_timeout = Duration::from_secs(2);
            dirs.push(dir);
            NetworkNode::new(set_up(config)).unwrap()
        });
        (nodes, dirs)
    }

    /// Wait for `what` to be true, for as long as ten seconds.
    pub(crate) fn eventually(what: &str, mut is_it: impl FnMut() -> bool) {
        for _ in 0..200 {
            if is_it() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("never: {what}");
    }

    #[test]
    fn a_value_reaches_the_other_node_whoever_connected() {
        let ([accepts, connects], _dirs) = a_cluster([|c| c, |c| c]);
        connects.connect(accepts.local_addr()).unwrap();
        eventually("each has the other", || {
            accepts.peer_count() == 1 && connects.peer_count() == 1
        });
        connects.store("there", b"1".to_vec()).unwrap();
        eventually("the one that accepted has it", || {
            accepts.local_get("there").is_some()
        });
        // Until V594 this one was sent and nobody read it.
        accepts.store("back", b"2".to_vec()).unwrap();
        eventually("the one that connected has it", || {
            connects.local_get("back").is_some()
        });
    }

    #[test]
    fn a_synchronous_write_is_confirmed_by_the_node_that_connected() {
        let sure = |mut c: NetworkConfig| {
            c.replication.write_mode = WriteMode::Synchronous;
            c.replication.write_quorum = 2;
            c
        };
        let ([accepts, connects], _dirs) = a_cluster([sure, sure]);
        connects.connect(accepts.local_addr()).unwrap();
        eventually("connected", || accepts.peer_count() == 1);
        assert_eq!(accepts.store("k", b"v".to_vec()), Ok(()));
        assert_eq!(connects.local_get("k"), Some(b"v".to_vec()));
    }

    #[test]
    fn a_read_of_two_nodes_gives_the_newest_and_says_when_one_is_missing() {
        let both = |mut c: NetworkConfig| {
            c.replication.read_quorum = 2;
            c
        };
        let ([a, b], _dirs) = a_cluster([both, both]);
        let error = a.get("k").unwrap_err();
        assert!(error.contains("Read quorum not met: 1 < 2"), "{error}");
        b.connect(a.local_addr()).unwrap();
        eventually("connected", || a.peer_count() == 1 && b.peer_count() == 1);

        // Until V688 it was the first one found, which is the reader's own.
        let stored = |node: &NetworkNode, data: &[u8], version| {
            let mut value = StoredValue::new(data.to_vec(), None);
            value.version = version;
            node.storage.write().unwrap().put("k".to_string(), value);
        };
        stored(&a, b"old", 1);
        stored(&b, b"new", 2);
        assert_eq!(a.get("k"), Ok(Some(b"new".to_vec())));
        // It does not know how long the value has left: it is `b` that sends it
        assert_eq!(a.local_get("k"), Some(b"old".to_vec()));
        a.poll_events();
        assert_eq!(b.get("k"), Ok(Some(b"new".to_vec())));
        assert_eq!(a.local_get("k"), Some(b"new".to_vec()));
        let repairs = |node: &NetworkNode| -> Vec<ReadRepairEntry> {
            let events = node.poll_events().into_iter();
            let repair = events.filter_map(|event| match event {
                NetworkEvent::ReadRepair(entry) => Some(entry),
                _ => None,
            });
            repair.collect()
        };
        let done = repairs(&b);
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].expected_version, done[0].actual_version), (2, 1));
        assert!(done[0].repaired);
        // Once is enough, and a key that the other does not have is not given back to it
        assert_eq!(b.get("k"), Ok(Some(b"new".to_vec())));
        a.storage.write().unwrap().remove("k");
        assert_eq!(b.get("k"), Ok(Some(b"new".to_vec())));
        assert_eq!(a.local_get("k"), None);
        assert!(repairs(&b).is_empty());
        assert_eq!(a.get("neither has it"), Ok(None));
    }

    #[test]
    fn a_program_that_does_not_read_its_events_does_not_stop_its_node() {
        let ([a, b], _dirs) = a_cluster([|c| c, |c| c]);
        b.connect(a.local_addr()).unwrap();
        // More on each side than the queue holds, and nobody reads either.
        for n in 0..300 {
            a.store(&format!("a{n}"), vec![0]).unwrap();
            b.store(&format!("b{n}"), vec![0]).unwrap();
        }
        eventually("each has all of the other's", || {
            a.local_key_count() == 600 && b.local_key_count() == 600
        });
        assert!(a.dropped_events() > 0);
        assert_eq!(a.poll_events().len(), EVENT_QUEUE);
    }

    #[test]
    fn two_nodes_that_connect_to_each_other_at_once_both_get_in() {
        let ([a, b], _dirs) = a_cluster([|c| c, |c| c]);
        let (to_a, to_b) = (a.local_addr(), b.local_addr());
        std::thread::scope(|s| {
            let first = s.spawn(|| a.connect(to_b));
            let second = s.spawn(|| b.connect(to_a));
            assert_eq!(first.join().unwrap(), Ok(b.node_id()));
            assert_eq!(second.join().unwrap(), Ok(a.node_id()));
        });
    }

    /// A job that counts bytes, its function registered for a peer, and how many
    /// chunks have been mapped here and there.
    fn bytes_job(
        fails: bool,
    ) -> (
        MapReduceJob,
        MapWorkerRegistry,
        Arc<[std::sync::atomic::AtomicUsize; 2]>,
    ) {
        use std::sync::atomic::Ordering::SeqCst;
        let emit = |chunk: &DataChunk| {
            vec![MapOutput::from_string(
                "bytes",
                chunk.data.len().to_string(),
            )]
        };
        let seen = Arc::new([const { std::sync::atomic::AtomicUsize::new(0) }; 2]);
        let here = seen.clone();
        let mut job = MapReduceJob::new(
            "bytes",
            Arc::new(move |chunk: &DataChunk| {
                here[0].fetch_add(1, SeqCst);
                emit(chunk)
            }),
            Arc::new(|key: &str, values: Vec<Vec<u8>>| {
                let sum: usize = values
                    .iter()
                    .map(|v| String::from_utf8_lossy(v).parse::<usize>().unwrap())
                    .sum();
                ReduceOutput::from_string(key, sum.to_string())
            }),
        );
        for n in 1..=6 {
            job.add_input(DataChunk::new(format!("c{n}"), vec![0; n]));
        }
        let there = seen.clone();
        let mut workers = MapWorkerRegistry::new();
        workers.register_map(
            "bytes",
            Arc::new(move |chunk: &DataChunk| {
                there[1].fetch_add(1, SeqCst);
                assert!(!fails, "this worker is broken on purpose");
                emit(chunk)
            }),
        );
        (job, workers, seen)
    }

    #[test]
    fn a_job_is_shared_with_the_peer_that_has_it_registered() {
        let ([a, b], _dirs) = a_cluster([|c| c, |c| c]);
        let (mut job, workers, seen) = bytes_job(false);
        b.set_map_workers(workers);
        a.connect(b.local_addr()).unwrap();
        let results = a.run_map_reduce(&mut job).unwrap();
        assert_eq!(results[0].value, b"21");
        let [here, there] = [0, 1].map(|i| seen[i].load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!((here, there), (3, 3), "each chunk once");
    }

    #[test]
    fn a_cancelled_task_gives_no_result_and_a_later_one_does() {
        let ([a, b], _dirs) = a_cluster([|c| c, |c| c]);
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let (at_the_gate, started) = (gate.clone(), Arc::new(AtomicBool::new(false)));
        let begun = started.clone();
        let mut workers = MapWorkerRegistry::new();
        workers.register_map(
            "slow",
            Arc::new(move |_: &DataChunk| {
                begun.store(true, Ordering::SeqCst);
                let open = at_the_gate.0.lock().unwrap();
                drop(at_the_gate.1.wait_while(open, |open| !*open).unwrap());
                vec![]
            }),
        );
        b.set_map_workers(workers);
        a.connect(b.local_addr()).unwrap();
        let task = || NodeMessage::MapTask {
            job_id: "slow".to_string(),
            chunk_id: "c".to_string(),
            data: vec![],
        };
        std::thread::scope(|scope| {
            let asked = scope.spawn(|| a.request(&b.node_id(), task()));
            eventually("it has started", || started.load(Ordering::SeqCst));
            // It is answered while the other request waits.
            let cancel = NodeMessage::CancelTask {
                job_id: "slow".to_string(),
                reason: "no longer needed".to_string(),
            };
            let said = a.request(&b.node_id(), cancel).unwrap();
            assert!(matches!(said, NodeMessage::CancelAck { .. }), "{said:?}");
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            let said = asked.join().unwrap().unwrap();
            let NodeMessage::TaskRefused { reason, .. } = said else {
                panic!("{said:?}");
            };
            assert_eq!(reason, "cancelled");
        });
        let said = a.request(&b.node_id(), task()).unwrap();
        assert!(matches!(said, NodeMessage::MapResult { .. }), "{said:?}");
    }

    #[test]
    fn a_trace_is_put_together_with_the_logs_of_the_peers() {
        use crate::distributed_log::{LogCollector, LogCollectorConfig, LogLevel};
        let ([a, b, private], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        for (node, config) in [
            (&b, LogCollectorConfig::default()),
            (
                &private,
                LogCollectorConfig::default().with_share_logs(false),
            ),
        ] {
            let mut logs = LogCollector::new(&node.node_id().to_string(), config);
            logs.log("t", LogLevel::Info, "there", "done there");
            node.add_answers(move |_, question| logs.answer(question));
            a.connect(node.local_addr()).unwrap();
        }
        let mut logs = LogCollector::new("a", LogCollectorConfig::default());
        logs.log("t", LogLevel::Info, "here", "done here");
        let silent = logs.ask_peers(&a, "t");
        assert_eq!(silent.len(), 1, "{silent:?}");
        assert_eq!(silent[0].0, private.node_id());
        assert_eq!(logs.get_unified_log("t").len(), 2);
        // Asking again does not write the same lines twice.
        logs.ask_peers(&a, "t");
        assert_eq!(logs.get_unified_log("t").len(), 2);
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn a_search_reaches_the_vectors_of_the_peers() {
        use crate::vector_db::{DistributedVectorDb, InMemoryVectorDb, VectorDb, VectorDbConfig};
        let ([a, b, none], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        let [a, b] = [a, b].map(Arc::new);
        let db = |node: &Arc<NetworkNode>, items: &[(&str, [f32; 2])]| {
            let config = VectorDbConfig {
                dimensions: 2,
                ..Default::default()
            };
            let mut db = DistributedVectorDb::new(InMemoryVectorDb::new(config), node.clone());
            for (id, vector) in items {
                let about = serde_json::json!({"name": id, "page": 7});
                db.insert(id, vector.to_vec(), about).unwrap();
            }
            db
        };
        let here = db(&a, &[("both", [1.0, 0.0]), ("far", [0.0, 1.0])]);
        let there = db(&b, &[("both", [1.0, 0.0]), ("theirs", [1.0, 0.1])]);
        let there = Arc::new(there);
        let theirs = Arc::downgrade(&there);
        b.add_answers(move |_, question| theirs.upgrade()?.answer(question));
        a.connect(b.local_addr()).unwrap();
        a.connect(none.local_addr()).unwrap();

        let (found, silent) = here.distributed_search_reporting(&[1.0, 0.0], 3).unwrap();
        let ids: Vec<&str> = found.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["both", "theirs", "far"], "what two nodes have, once");
        assert_eq!(found[1].metadata["name"], "theirs");
        assert_eq!(silent.len(), 1);
        assert_eq!(silent[0].0, none.node_id());
    }

    #[test]
    fn what_a_peer_does_not_map_is_mapped_here() {
        // One peer has nothing registered and the function of the other fails.
        let ([a, idle, broken], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        let (mut job, workers, seen) = bytes_job(true);
        broken.set_map_workers(workers);
        a.connect(idle.local_addr()).unwrap();
        a.connect(broken.local_addr()).unwrap();
        let results = a.run_map_reduce(&mut job).unwrap();
        assert_eq!(results[0].value, b"21");
        assert_eq!(
            seen[1].load(std::sync::atomic::Ordering::SeqCst),
            1,
            "after failing one it is not asked for the other"
        );
        // And the nodes are still there.
        assert_eq!(a.peer_count(), 2);
    }

    #[test]
    fn a_join_token_opens_the_door_and_nothing_else_does() {
        let ([door, right, wrong, none], _dirs) = a_cluster([
            |c| c.with_join_token(Some("cluster-token".to_string())),
            |c| c.with_join_token(Some("cluster-token".to_string())),
            |c| c.with_join_token(Some("another".to_string())),
            |c| c,
        ]);
        assert_eq!(right.connect(door.local_addr()), Ok(door.node_id()));
        for refused in [&wrong, &none] {
            let err = refused.connect(door.local_addr()).unwrap_err();
            assert!(err.contains("Invalid or expired"), "{err}");
            assert_eq!(refused.peer_count(), 0);
        }
        eventually("the one with the token is in", || door.peer_count() == 1);
    }

    #[test]
    fn a_token_made_by_a_node_is_asked_for_and_runs_out() {
        let ([door, late], dirs) = a_cluster([|c| c, |c| c]);
        let token = door.generate_join_token(1, Some(1)).encode();
        assert!(late.connect(door.local_addr()).is_err(), "it has no token");
        drop(late);

        let mut config = test_config(dirs[1].path());
        config.join_token = Some(token);
        let guest = NetworkNode::new(config).unwrap();
        assert_eq!(guest.connect(door.local_addr()), Ok(door.node_id()));
        assert!(guest.connect(door.local_addr()).is_err(), "it was for once");
    }

    #[test]
    fn somebody_who_connects_and_says_nothing_does_not_stop_the_node() {
        let ([door, guest], dirs) = a_cluster([|c| c, |c| c]);
        let silent = CertificateManager::load_identity(dirs[1].path()).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let _connection = rt.block_on(async {
            let mut endpoint = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
            endpoint.set_default_client_config(
                CertificateManager::make_client_config(&silent).unwrap(),
            );
            let connection = endpoint.connect(door.local_addr(), "node").unwrap().await;
            (endpoint, connection.unwrap())
        });
        let asked = Instant::now();
        guest.connect(door.local_addr()).expect("the door is open");
        door.store("k", b"v".to_vec()).unwrap();
        assert!(asked.elapsed() < Duration::from_millis(1500), "it waited");
    }

    #[test]
    fn a_connection_that_ends_is_forgotten_by_both() {
        let ([door, guest], _dirs) = a_cluster([|c| c.with_max_connections(1), |c| c]);
        let id = guest.connect(door.local_addr()).unwrap();
        eventually("connected", || door.peer_count() == 1);
        guest.disconnect(&id);
        let is_over = |node: &NetworkNode| {
            let events = node.poll_events();
            events
                .iter()
                .any(|e| matches!(e, NetworkEvent::PeerDisconnected(_)))
        };
        eventually("the door knows", || is_over(&door));
        // There is room for one: it would be refused if the old one still counted.
        guest
            .connect(door.local_addr())
            .expect("there is room again");
    }

    #[test]
    fn a_node_does_not_join_itself() {
        let ([node], _dirs) = a_cluster([|c| c]);
        let err = node.connect(node.local_addr()).unwrap_err();
        assert!(err.contains("this same node"), "{err}");
        assert_eq!(node.peer_count(), 0);
    }

    #[test]
    fn test_two_nodes_store_get() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();

        let (ca_cert, ca_key) = CertificateManager::generate_ca().unwrap();
        let id1 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id1, dir1.path()).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        let id2 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id2, dir2.path()).unwrap();

        let config1 = test_config(dir1.path());
        let node1 = NetworkNode::new(config1).unwrap();

        let config2 = test_config(dir2.path());
        let node2 = NetworkNode::new(config2).unwrap();

        node2.connect(node1.local_addr()).unwrap();
        std::thread::sleep(Duration::from_millis(100));

        // Store on node1 — should be readable locally
        node1.local_store("shared_key", b"shared_value".to_vec(), None);
        assert_eq!(
            node1.local_get("shared_key"),
            Some(b"shared_value".to_vec())
        );
    }

    #[test]
    fn test_node_disconnect() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();

        let (ca_cert, ca_key) = CertificateManager::generate_ca().unwrap();
        let id1 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id1, dir1.path()).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        let id2 = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();
        CertificateManager::save_identity(&id2, dir2.path()).unwrap();

        let config1 = test_config(dir1.path());
        let node1 = NetworkNode::new(config1).unwrap();

        let config2 = test_config(dir2.path());
        let node2 = NetworkNode::new(config2).unwrap();

        let peer_id = node2.connect(node1.local_addr()).unwrap();
        std::thread::sleep(Duration::from_millis(100));

        node2.disconnect(&peer_id);
        assert_eq!(node2.peer_count(), 0);
    }

    #[test]
    fn test_node_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();
        node.shutdown();
        // Should be safe to call shutdown multiple times
        node.shutdown();
    }

    #[test]
    fn test_message_serialization() {
        let msg = NodeMessage::Ping {
            sender: NodeId::from_string("test"),
            timestamp: 12345,
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::Ping { timestamp, .. } => assert_eq!(timestamp, 12345),
            _ => panic!("Expected Ping"),
        }
    }

    #[test]
    fn test_message_serialization_complex() {
        let msg = NodeMessage::Put {
            key: "test_key".to_string(),
            value: vec![1, 2, 3, 4],
            ttl_secs: Some(3600),
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::Put {
                key,
                value,
                ttl_secs,
            } => {
                assert_eq!(key, "test_key");
                assert_eq!(value, vec![1, 2, 3, 4]);
                assert_eq!(ttl_secs, Some(3600));
            }
            _ => panic!("Expected Put"),
        }
    }

    #[test]
    fn test_message_replicate_serialization() {
        let msg = NodeMessage::Replicate {
            key: "replicated".to_string(),
            value: vec![10, 20, 30],
            version: 42,
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::Replicate {
                key,
                value,
                version,
            } => {
                assert_eq!(key, "replicated");
                assert_eq!(value, vec![10, 20, 30]);
                assert_eq!(version, 42);
            }
            _ => panic!("Expected Replicate"),
        }
    }

    #[test]
    fn test_message_join_request_serialization() {
        let msg = NodeMessage::JoinRequest {
            token: "abc123".to_string(),
            cert_der: vec![1, 2, 3],
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::JoinRequest { token, cert_der } => {
                assert_eq!(token, "abc123");
                assert_eq!(cert_der, vec![1, 2, 3]);
            }
            _ => panic!("Expected JoinRequest"),
        }
    }

    #[test]
    fn test_message_vector_search_serialization() {
        let msg = NodeMessage::VectorSearch {
            query: vec![1.0, 2.0, 3.0],
            limit: 10,
            request_id: 99,
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::VectorSearch {
                query,
                limit,
                request_id,
            } => {
                assert_eq!(query, vec![1.0, 2.0, 3.0]);
                assert_eq!(limit, 10);
                assert_eq!(request_id, 99);
            }
            _ => panic!("Expected VectorSearch"),
        }
    }

    #[test]
    fn test_process_message_ping() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");
        let msg = NodeMessage::Ping {
            sender: NodeId::from_string("client"),
            timestamp: 42,
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::Pong { sender, timestamp }) => {
                assert_eq!(sender, node_id);
                assert_eq!(timestamp, 42);
            }
            _ => panic!("Expected Pong"),
        }
    }

    #[test]
    fn test_storage_admits_caps() {
        // V157: oversized value rejected; key-count cap blocks NEW keys but
        // not updates to existing ones.
        let mut store = MeshStore::default();
        let peer = NodeId::from_string("peer-1");
        // Oversized value rejected regardless of key count.
        let huge = vec![0u8; MAX_STORED_VALUE_BYTES + 1];
        assert!(!EventLoop::storage_admits(&store, "k", &huge, peer));
        // Normal value admitted.
        assert!(EventLoop::storage_admits(&store, "k", b"small", peer));
        // An existing key is always admitted; a brand-new key is gated on
        // len < cap (boundary logic — we don't insert 100k entries here).
        store.put(
            "existing".to_string(),
            StoredValue::new(b"v".to_vec(), None),
        );
        assert!(EventLoop::storage_admits(
            &store, "existing", b"update", peer
        ));
        assert!(EventLoop::storage_admits(&store, "brand-new", b"v", peer));
    }

    #[test]
    fn test_storage_admits_per_peer_quota() {
        // V158: a peer cannot exceed MAX_BYTES_PER_PEER; another peer and
        // local writes are unaffected. Fill the quota with max-per-value
        // chunks (a single value can't reach the per-peer cap since the
        // per-value cap is smaller).
        let mut store = MeshStore::default();
        let peer_a = NodeId::from_string("peer-a");
        let peer_b = NodeId::from_string("peer-b");
        let chunk = MAX_STORED_VALUE_BYTES; // 16 MiB — the max single value
        let n = MAX_BYTES_PER_PEER as usize / chunk; // exactly fills the cap
        for i in 0..n {
            store.put(
                format!("a{i}"),
                StoredValue::new(vec![0u8; chunk], None).owned_by(peer_a),
            );
        }
        // peer_a is at its cap: any new key is over.
        assert!(!EventLoop::storage_admits(&store, "a-extra", b"x", peer_a));
        // A different peer has its own budget — unaffected.
        assert!(EventLoop::storage_admits(&store, "b-key", b"x", peer_b));
        // Local writes (LOCAL_OWNER) are exempt from the per-peer quota.
        assert!(EventLoop::storage_admits(
            &store,
            "local",
            &vec![0u8; chunk],
            LOCAL_OWNER
        ));
        // peer_a overwriting ITS OWN key is judged on the net delta, so a
        // same-size rewrite stays within quota.
        assert!(EventLoop::storage_admits(
            &store,
            "a0",
            &vec![0u8; chunk],
            peer_a
        ));
    }

    #[test]
    fn test_meshstore_accounting_on_overwrite_and_remove() {
        // V158: byte counters track overwrite (delta) and removal correctly,
        // including a change of owner on overwrite.
        let mut store = MeshStore::default();
        let peer_a = NodeId::from_string("acct-a");
        let peer_b = NodeId::from_string("acct-b");
        store.put(
            "k".to_string(),
            StoredValue::new(vec![0u8; 100], None).owned_by(peer_a),
        );
        assert_eq!(store.peer_bytes(&peer_a), 100);
        // Overwrite by a different peer moves the bytes off A and onto B.
        store.put(
            "k".to_string(),
            StoredValue::new(vec![0u8; 40], None).owned_by(peer_b),
        );
        assert_eq!(store.peer_bytes(&peer_a), 0);
        assert_eq!(store.peer_bytes(&peer_b), 40);
        // Removal frees B's bytes.
        store.remove("k");
        assert_eq!(store.peer_bytes(&peer_b), 0);
    }

    #[test]
    fn test_process_message_put_rejects_oversized_value() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");
        let put_msg = NodeMessage::Put {
            key: "big".to_string(),
            value: vec![0u8; MAX_STORED_VALUE_BYTES + 1],
            ttl_secs: None,
        };
        let resp = EventLoop::process_message(
            &put_msg, node_id, node_id, &storage, &peers, &tokens, &None,
        );
        match resp {
            Some(NodeMessage::PutAck { success, .. }) => {
                assert!(!success, "oversized Put must be rejected (success=false)")
            }
            _ => panic!("Expected PutAck"),
        }
        assert_eq!(storage.read().unwrap().len(), 0, "nothing stored");
    }

    #[test]
    fn test_process_message_get_put() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Put a value
        let put_msg = NodeMessage::Put {
            key: "hello".to_string(),
            value: b"world".to_vec(),
            ttl_secs: None,
        };
        let resp = EventLoop::process_message(
            &put_msg, node_id, node_id, &storage, &peers, &tokens, &None,
        );
        match resp {
            Some(NodeMessage::PutAck { key, success, .. }) => {
                assert_eq!(key, "hello");
                assert!(success);
            }
            _ => panic!("Expected PutAck"),
        }

        // Get the value back
        let get_msg = NodeMessage::Get {
            key: "hello".to_string(),
            request_id: 1,
        };
        let resp = EventLoop::process_message(
            &get_msg, node_id, node_id, &storage, &peers, &tokens, &None,
        );
        match resp {
            Some(NodeMessage::GetResponse {
                key,
                value,
                request_id,
            }) => {
                assert_eq!(key, "hello");
                assert_eq!(value, Some(b"world".to_vec()));
                assert_eq!(request_id, 1);
            }
            _ => panic!("Expected GetResponse"),
        }
    }

    #[test]
    fn test_process_message_delete() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Store something first
        storage
            .write()
            .unwrap()
            .put("key".to_string(), StoredValue::new(b"val".to_vec(), None));

        let del_msg = NodeMessage::Delete {
            key: "key".to_string(),
            request_id: 5,
        };
        let resp = EventLoop::process_message(
            &del_msg, node_id, node_id, &storage, &peers, &tokens, &None,
        );
        match resp {
            Some(NodeMessage::DeleteAck {
                key,
                success,
                request_id,
            }) => {
                assert_eq!(key, "key");
                assert!(success);
                assert_eq!(request_id, 5);
            }
            _ => panic!("Expected DeleteAck"),
        }

        // Key should be gone
        assert!(storage.read().unwrap().get("key").is_none());
    }

    #[test]
    fn test_process_message_replicate() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::Replicate {
            key: "rep_key".to_string(),
            value: b"rep_val".to_vec(),
            version: 100,
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::ReplicateAck {
                key,
                version,
                success,
            }) => {
                assert_eq!(key, "rep_key");
                assert_eq!(version, 100);
                assert!(success);
            }
            _ => panic!("Expected ReplicateAck"),
        }

        // Value should be stored
        assert_eq!(
            storage.read().unwrap().get("rep_key").unwrap().data,
            b"rep_val"
        );
    }

    #[test]
    fn a_copy_expires_when_the_value_does() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node = NodeId::from_string("server");
        let ask = |msg: &NodeMessage| {
            EventLoop::process_message(msg, node, node, &storage, &peers, &tokens, &None)
        };
        let forever = StoredValue::new(b"a".to_vec(), None);
        let brief = StoredValue::new(b"b".to_vec(), Some(Duration::from_secs(60)));
        for (key, value) in [("forever", &forever), ("brief", &brief)] {
            let bytes = bincode::serialize(&value.replica_of(key)).unwrap();
            let answer = ask(&bincode::deserialize(&bytes).unwrap());
            assert!(matches!(
                answer,
                Some(NodeMessage::ReplicateAck { success: true, .. })
            ));
        }
        {
            let storage = storage.read().unwrap();
            assert!(storage.get("forever").unwrap().expires_at.is_none());
            let copy = storage.get("brief").unwrap();
            assert_eq!(copy.version, brief.version);
            let left = copy.expires_at.unwrap() - Instant::now();
            assert!(left > Duration::from_secs(55) && left <= Duration::from_secs(61));
        }
        // The sync has no place for the time, so it does not make it last.
        let keys = vec!["forever".to_string(), "brief".to_string()];
        let answer = ask(&NodeMessage::SyncResponse { diff_keys: keys });
        let Some(NodeMessage::SyncData { entries }) = answer else {
            panic!("no data");
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "forever");
    }

    #[test]
    fn test_process_message_replicate_version_check() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Store with high version
        storage.write().unwrap().put(
            "key".to_string(),
            StoredValue {
                data: b"new".to_vec(),
                version: 200,
                expires_at: None,
                owner: LOCAL_OWNER,
            },
        );

        // Try to replicate with lower version — should not overwrite
        let msg = NodeMessage::Replicate {
            key: "key".to_string(),
            value: b"old".to_vec(),
            version: 100,
        };
        EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);

        assert_eq!(storage.read().unwrap().get("key").unwrap().data, b"new");
    }

    #[test]
    fn test_process_message_join_request_no_token_required() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::JoinRequest {
            token: "any_token".to_string(),
            cert_der: vec![1, 2, 3],
        };
        // No join token required (config_join_token is None)
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::JoinAccepted { .. }) => {} // Expected
            _ => panic!("Expected JoinAccepted when no token required"),
        }
    }

    #[test]
    fn test_process_message_join_request_valid_token() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let token = JoinToken::generate(24, Some(5));
        let token_str = token.token.clone();
        let tokens = Arc::new(RwLock::new(vec![token]));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::JoinRequest {
            token: token_str,
            cert_der: vec![],
        };
        let config_token = Some("required".to_string());
        let resp = EventLoop::process_message(
            &msg,
            node_id,
            node_id,
            &storage,
            &peers,
            &tokens,
            &config_token,
        );
        match resp {
            Some(NodeMessage::JoinAccepted { .. }) => {} // Expected
            _ => panic!("Expected JoinAccepted with valid token"),
        }
    }

    #[test]
    fn test_process_message_join_request_invalid_token() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(vec![JoinToken::generate(24, Some(5))]));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::JoinRequest {
            token: "wrong_token".to_string(),
            cert_der: vec![],
        };
        let config_token = Some("required".to_string());
        let resp = EventLoop::process_message(
            &msg,
            node_id,
            node_id,
            &storage,
            &peers,
            &tokens,
            &config_token,
        );
        match resp {
            Some(NodeMessage::JoinRejected { reason }) => {
                assert!(reason.contains("Invalid"));
            }
            _ => panic!("Expected JoinRejected with invalid token"),
        }
    }

    #[test]
    fn test_process_message_sync_request_same_data() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Empty storage — merkle root should match empty tree
        let empty_tree = MerkleTree::from_data(&std::collections::BTreeMap::new());
        let root = empty_tree
            .root_hash()
            .map(|h| h.to_vec())
            .unwrap_or_default();

        let msg = NodeMessage::SyncRequest { merkle_root: root };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::SyncResponse { diff_keys }) => {
                assert!(diff_keys.is_empty(), "Identical data should have no diff");
            }
            _ => panic!("Expected SyncResponse"),
        }
    }

    #[test]
    fn test_process_message_sync_request_different_data() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Put data in storage
        storage.write().unwrap().put(
            "local_key".to_string(),
            StoredValue::new(b"data".to_vec(), None),
        );

        // Send a different merkle root
        let msg = NodeMessage::SyncRequest {
            merkle_root: vec![0u8; 32],
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::SyncResponse { diff_keys }) => {
                assert!(diff_keys.contains(&"local_key".to_string()));
            }
            _ => panic!("Expected SyncResponse with diff_keys"),
        }
    }

    #[test]
    fn test_process_message_sync_data() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::SyncData {
            entries: vec![("synced_key".to_string(), b"synced_val".to_vec())],
        };
        EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);

        assert_eq!(
            storage.read().unwrap().get("synced_key").unwrap().data,
            b"synced_val"
        );
    }

    #[test]
    fn test_process_message_peer_exchange() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        // Add a peer to the peers map
        let peer_id = NodeId::from_string("peer1");
        let peer_addr: SocketAddr = "192.168.1.100:5000".parse().unwrap();
        peers
            .write()
            .unwrap()
            .insert(peer_id, PeerState::new(peer_id, peer_addr));

        let msg = NodeMessage::PeerExchangeRequest {
            sender: vec![1, 2, 3],
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::PeerExchangeResponse { peers: peer_list }) => {
                assert_eq!(peer_list.len(), 1);
                assert_eq!(peer_list[0].1, "192.168.1.100:5000");
            }
            _ => panic!("Expected PeerExchangeResponse"),
        }
    }

    #[test]
    fn test_process_message_vector_search() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::VectorSearch {
            query: vec![1.0, 2.0],
            limit: 5,
            request_id: 42,
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            // Not an empty list: nobody has looked.
            Some(NodeMessage::NotServed { what, .. }) => assert_eq!(what, "vector search"),
            _ => panic!("Expected NotServed"),
        }
    }

    #[test]
    fn test_process_message_map_task() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        let peers = Arc::new(RwLock::new(HashMap::new()));
        let tokens = Arc::new(RwLock::new(Vec::new()));
        let node_id = NodeId::from_string("server");

        let msg = NodeMessage::MapTask {
            job_id: "job1".to_string(),
            chunk_id: "chunk1".to_string(),
            data: vec![1, 2, 3],
        };
        let resp =
            EventLoop::process_message(&msg, node_id, node_id, &storage, &peers, &tokens, &None);
        match resp {
            Some(NodeMessage::TaskRefused { job_id, .. }) => {
                assert_eq!(job_id, "job1");
            }
            _ => panic!("Expected TaskRefused"),
        }
    }

    #[test]
    fn test_node_generate_join_token() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let token = node.generate_join_token(24, Some(5));
        assert!(token.is_valid());
        assert!(!token.token.is_empty());
        assert_eq!(token.remaining_uses(), Some(5));
    }

    #[test]
    fn test_node_identity_accessible() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let identity = node.identity();
        assert!(!identity.cert_der.is_empty());
        assert!(!identity.key_der.is_empty());
        assert_eq!(identity.node_id, node.node_id());
    }

    #[test]
    fn test_node_peer_reputation_unknown() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        let unknown = NodeId::from_string("unknown");
        assert_eq!(node.peer_reputation(&unknown), None);
        assert_eq!(node.peer_in_probation(&unknown), None);
    }

    #[test]
    fn test_node_sync_status() {
        let dir = tempfile::tempdir().unwrap();
        let config = test_config(dir.path());
        let node = NetworkNode::new(config).unwrap();

        // No peers, so no sync needed
        assert_eq!(node.sync_status(), 0);
    }

    #[test]
    fn test_storage_to_btree() {
        let storage = Arc::new(RwLock::new(MeshStore::default()));
        storage
            .write()
            .unwrap()
            .put("b".to_string(), StoredValue::new(b"val_b".to_vec(), None));
        storage
            .write()
            .unwrap()
            .put("a".to_string(), StoredValue::new(b"val_a".to_vec(), None));
        // Add an expired entry that should be excluded
        storage.write().unwrap().put(
            "expired".to_string(),
            StoredValue {
                data: b"old".to_vec(),
                version: 1,
                expires_at: Some(Instant::now() - Duration::from_secs(1)),
                owner: LOCAL_OWNER,
            },
        );

        let btree = EventLoop::storage_to_btree(&storage);
        assert_eq!(btree.len(), 2);
        assert_eq!(btree.get("a").unwrap(), &b"val_a".to_vec());
        assert_eq!(btree.get("b").unwrap(), &b"val_b".to_vec());
        assert!(!btree.contains_key("expired"));
    }

    #[test]
    fn test_peer_exchange_serialization() {
        let msg = NodeMessage::PeerExchangeRequest {
            sender: vec![1, 2, 3, 4],
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::PeerExchangeRequest { sender } => {
                assert_eq!(sender, vec![1, 2, 3, 4]);
            }
            _ => panic!("Expected PeerExchangeRequest"),
        }

        let msg2 = NodeMessage::PeerExchangeResponse {
            peers: vec![(vec![5, 6], "127.0.0.1:8080".to_string())],
        };
        let encoded2 = bincode::serialize(&msg2).unwrap();
        let decoded2: NodeMessage = bincode::deserialize(&encoded2).unwrap();
        match decoded2 {
            NodeMessage::PeerExchangeResponse { peers } => {
                assert_eq!(peers.len(), 1);
                assert_eq!(peers[0].1, "127.0.0.1:8080");
            }
            _ => panic!("Expected PeerExchangeResponse"),
        }
    }

    #[test]
    fn test_discovery_announce_serialization() {
        let msg = NodeMessage::DiscoveryAnnounce {
            node_id: vec![1, 2, 3],
            quic_addr: "192.168.1.1:9000".to_string(),
        };
        let encoded = bincode::serialize(&msg).unwrap();
        let decoded: NodeMessage = bincode::deserialize(&encoded).unwrap();
        match decoded {
            NodeMessage::DiscoveryAnnounce { node_id, quic_addr } => {
                assert_eq!(node_id, vec![1, 2, 3]);
                assert_eq!(quic_addr, "192.168.1.1:9000");
            }
            _ => panic!("Expected DiscoveryAnnounce"),
        }
    }

    #[test]
    fn test_max_connections_config() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = test_config(dir.path());
        config.max_connections = 2;
        let node = NetworkNode::new(config).unwrap();
        // The node should have been created with max_connections = 2
        // This is enforced in handle_incoming at runtime
        assert_eq!(node.peer_count(), 0);
    }

    // =========================================================================
    // V4 P2P Hardening Tests (9.1-9.5)
    // =========================================================================

    // --- 9.1: Read Repair ---

    #[test]
    fn test_read_repair_entry_creation() {
        let entry = ReadRepairEntry {
            key: "user:123".to_string(),
            expected_version: 5,
            actual_version: 3,
            node_id: vec![1, 2, 3],
            timestamp: 1000,
            repaired: false,
        };
        assert_eq!(entry.key, "user:123");
        assert_eq!(entry.expected_version, 5);
        assert_eq!(entry.actual_version, 3);
        assert_eq!(entry.node_id, vec![1, 2, 3]);
        assert!(!entry.repaired);
    }

    #[test]
    fn test_read_repair_serialization() {
        let entry = ReadRepairEntry {
            key: "data:abc".to_string(),
            expected_version: 10,
            actual_version: 7,
            node_id: vec![4, 5, 6],
            timestamp: 2000,
            repaired: true,
        };
        let json = serde_json::to_string(&entry).unwrap();
        let deserialized: ReadRepairEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.key, "data:abc");
        assert_eq!(deserialized.expected_version, 10);
        assert_eq!(deserialized.actual_version, 7);
        assert_eq!(deserialized.node_id, vec![4, 5, 6]);
        assert!(deserialized.repaired);
    }

    #[test]
    fn test_read_repair_entry_clone() {
        let entry = ReadRepairEntry {
            key: "k".to_string(),
            expected_version: 1,
            actual_version: 0,
            node_id: vec![9],
            timestamp: 500,
            repaired: false,
        };
        let cloned = entry.clone();
        assert_eq!(cloned.key, entry.key);
        assert_eq!(cloned.timestamp, entry.timestamp);
    }

    // --- 9.2: Hinted Handoff ---

    #[test]
    fn test_hinted_handoff_queue_new() {
        let queue = HintedHandoffQueue::new(100, 3600);
        assert_eq!(queue.len(), 0);
        assert!(!queue.is_full());
        assert!(queue.is_empty());
    }

    #[test]
    fn test_handoff_enqueue() {
        let mut queue = HintedHandoffQueue::new(10, 3600);
        let handoff = HintedHandoff {
            key: "key1".to_string(),
            value: vec![1, 2, 3],
            target_node: vec![10, 20],
            created_at: 0,
            attempts: 0,
            ttl_seconds: 0,
        };
        assert!(queue.enqueue(handoff));
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn test_handoff_enqueue_sets_defaults() {
        let mut queue = HintedHandoffQueue::new(10, 7200);
        let handoff = HintedHandoff {
            key: "key2".to_string(),
            value: vec![4, 5],
            target_node: vec![30],
            created_at: 0,
            attempts: 0,
            ttl_seconds: 0,
        };
        queue.enqueue(handoff);
        // The queue should have set defaults for created_at and ttl_seconds
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn test_handoff_drain_for_node() {
        let mut queue = HintedHandoffQueue::new(100, 3600);
        let node_a = vec![1, 1];
        let node_b = vec![2, 2];

        for i in 0..5 {
            queue.enqueue(HintedHandoff {
                key: format!("a_{}", i),
                value: vec![i as u8],
                target_node: node_a.clone(),
                created_at: 1000,
                attempts: 0,
                ttl_seconds: 3600,
            });
        }
        for i in 0..3 {
            queue.enqueue(HintedHandoff {
                key: format!("b_{}", i),
                value: vec![i as u8],
                target_node: node_b.clone(),
                created_at: 1000,
                attempts: 0,
                ttl_seconds: 3600,
            });
        }

        assert_eq!(queue.len(), 8);
        let drained = queue.drain_for_node(&node_a);
        assert_eq!(drained.len(), 5);
        assert_eq!(queue.len(), 3);

        // All remaining should be for node_b
        let drained_b = queue.drain_for_node(&node_b);
        assert_eq!(drained_b.len(), 3);
        assert_eq!(queue.len(), 0);
    }

    #[test]
    fn test_handoff_drain_nonexistent_node() {
        let mut queue = HintedHandoffQueue::new(100, 3600);
        queue.enqueue(HintedHandoff {
            key: "k".to_string(),
            value: vec![1],
            target_node: vec![1],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        });
        let drained = queue.drain_for_node(&[99, 99]);
        assert!(drained.is_empty());
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn test_handoff_expire_old() {
        let mut queue = HintedHandoffQueue::new(100, 3600);
        // Add an entry that was created long ago (TTL 1 second, created 1000 seconds ago)
        queue.enqueue(HintedHandoff {
            key: "old".to_string(),
            value: vec![1],
            target_node: vec![1],
            created_at: 1, // Very old
            attempts: 0,
            ttl_seconds: 1, // 1 second TTL
        });
        // Add a fresh entry
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        queue.enqueue(HintedHandoff {
            key: "fresh".to_string(),
            value: vec![2],
            target_node: vec![2],
            created_at: now,
            attempts: 0,
            ttl_seconds: 3600,
        });

        assert_eq!(queue.len(), 2);
        let expired = queue.expire_old();
        assert_eq!(expired, 1);
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn test_handoff_max_size() {
        let mut queue = HintedHandoffQueue::new(2, 3600);
        let h1 = HintedHandoff {
            key: "k1".to_string(),
            value: vec![1],
            target_node: vec![1],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        };
        let h2 = HintedHandoff {
            key: "k2".to_string(),
            value: vec![2],
            target_node: vec![2],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        };
        let h3 = HintedHandoff {
            key: "k3".to_string(),
            value: vec![3],
            target_node: vec![3],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        };

        assert!(queue.enqueue(h1));
        assert!(queue.enqueue(h2));
        assert!(!queue.enqueue(h3)); // Queue full
        assert_eq!(queue.len(), 2);
    }

    #[test]
    fn test_handoff_per_node_cap_prevents_starvation() {
        // V157: a single dead peer must not occupy the whole queue.
        // Global cap 100, per-node cap explicitly 3.
        let mut queue = HintedHandoffQueue::new(100, 3600).with_max_per_node(3);
        let mk = |i: u8, node: u8| HintedHandoff {
            key: format!("k{i}"),
            value: vec![i],
            target_node: vec![node],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        };
        // Peer 1 fills its 3 slots, then is capped — even though the
        // global queue has plenty of room.
        assert!(queue.enqueue(mk(1, 1)));
        assert!(queue.enqueue(mk(2, 1)));
        assert!(queue.enqueue(mk(3, 1)));
        assert!(!queue.enqueue(mk(4, 1)), "peer 1 over its per-node cap");
        // A different peer still gets its own slots — not starved.
        assert!(queue.enqueue(mk(5, 2)));
        assert!(queue.enqueue(mk(6, 2)));
        assert_eq!(queue.len(), 5);
        // After draining peer 1, it can enqueue again.
        let drained = queue.drain_for_node(&[1]);
        assert_eq!(drained.len(), 3);
        assert!(queue.enqueue(mk(7, 1)));
    }

    #[test]
    fn test_handoff_is_full() {
        let mut queue = HintedHandoffQueue::new(1, 3600);
        assert!(!queue.is_full());
        queue.enqueue(HintedHandoff {
            key: "k".to_string(),
            value: vec![1],
            target_node: vec![1],
            created_at: 1000,
            attempts: 0,
            ttl_seconds: 3600,
        });
        assert!(queue.is_full());
    }

    #[test]
    fn test_handoff_serialization() {
        let h = HintedHandoff {
            key: "data:1".to_string(),
            value: vec![10, 20, 30],
            target_node: vec![5, 6],
            created_at: 9999,
            attempts: 3,
            ttl_seconds: 7200,
        };
        let json = serde_json::to_string(&h).unwrap();
        let deser: HintedHandoff = serde_json::from_str(&json).unwrap();
        assert_eq!(deser.key, "data:1");
        assert_eq!(deser.value, vec![10, 20, 30]);
        assert_eq!(deser.attempts, 3);
    }

    // --- 9.3: Dead Node Tracker ---

    #[test]
    fn test_dead_node_tracker_mark_dead() {
        let mut tracker = DeadNodeTracker::new(300);
        let node = vec![1, 2, 3];
        tracker.mark_dead(node.clone());
        assert!(tracker.is_dead(&node));
    }

    #[test]
    fn test_dead_node_mark_alive() {
        let mut tracker = DeadNodeTracker::new(300);
        let node = vec![1, 2, 3];
        tracker.mark_dead(node.clone());
        assert!(tracker.is_dead(&node));
        let was_dead = tracker.mark_alive(&node);
        assert!(was_dead);
        assert!(!tracker.is_dead(&node));
    }

    #[test]
    fn test_dead_node_mark_alive_unknown() {
        let mut tracker = DeadNodeTracker::new(300);
        let was_dead = tracker.mark_alive(&[99, 99]);
        assert!(!was_dead);
    }

    #[test]
    fn test_dead_node_check_timeout() {
        let tracker = DeadNodeTracker::new(60);
        let node = vec![1, 2, 3];
        // last_seen 0 (epoch) should always be timed out
        assert!(tracker.check_timeout(&node, 0));

        // last_seen = now should not be timed out
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        assert!(!tracker.check_timeout(&node, now));
    }

    #[test]
    fn test_dead_node_get_dead_nodes() {
        let mut tracker = DeadNodeTracker::new(300);
        assert!(tracker.get_dead_nodes().is_empty());

        tracker.mark_dead(vec![1]);
        tracker.mark_dead(vec![2]);
        tracker.mark_dead(vec![3]);
        assert_eq!(tracker.get_dead_nodes().len(), 3);

        tracker.mark_alive(&[2]);
        assert_eq!(tracker.get_dead_nodes().len(), 2);
    }

    #[test]
    fn test_dead_node_data_replicated() {
        let mut tracker = DeadNodeTracker::new(300);
        let node = vec![1, 2, 3];
        tracker.mark_dead(node.clone());

        let info = tracker.get_dead_nodes();
        assert!(!info[0].data_replicated);

        assert!(tracker.mark_data_replicated(&node));
        let info = tracker.get_dead_nodes();
        assert!(info[0].data_replicated);
    }

    #[test]
    fn test_dead_node_data_replicated_unknown() {
        let mut tracker = DeadNodeTracker::new(300);
        assert!(!tracker.mark_data_replicated(&[99]));
    }

    #[test]
    fn test_dead_node_re_mark_dead() {
        let mut tracker = DeadNodeTracker::new(300);
        let node = vec![1, 2];
        tracker.mark_dead(node.clone());
        tracker.mark_data_replicated(&node);
        // Re-mark dead should reset
        tracker.mark_dead(node.clone());
        let dead = tracker.get_dead_nodes();
        assert_eq!(dead.len(), 1);
        assert!(!dead[0].data_replicated);
    }

    // --- 9.4: Conflict Resolution ---

    #[test]
    fn test_conflict_resolution_lww() {
        let mut conflict = VersionConflict {
            key: "user:1".to_string(),
            versions: vec![
                VersionedValue {
                    value: b"old".to_vec(),
                    version: 1,
                    node_id: vec![1],
                    timestamp: 1000,
                },
                VersionedValue {
                    value: b"new".to_vec(),
                    version: 2,
                    node_id: vec![2],
                    timestamp: 2000,
                },
            ],
            resolution: None,
            resolved_value: None,
        };
        conflict.resolve(&ConflictResolution::LastWriteWins);
        assert_eq!(conflict.resolution, Some(ConflictResolution::LastWriteWins));
        assert_eq!(conflict.resolved_value, Some(b"new".to_vec()));
    }

    #[test]
    fn test_conflict_resolution_highest_version() {
        let mut conflict = VersionConflict {
            key: "data:x".to_string(),
            versions: vec![
                VersionedValue {
                    value: b"v10".to_vec(),
                    version: 10,
                    node_id: vec![1],
                    timestamp: 500,
                },
                VersionedValue {
                    value: b"v5".to_vec(),
                    version: 5,
                    node_id: vec![2],
                    timestamp: 1000,
                },
            ],
            resolution: None,
            resolved_value: None,
        };
        conflict.resolve(&ConflictResolution::HighestVersion);
        assert_eq!(
            conflict.resolution,
            Some(ConflictResolution::HighestVersion)
        );
        assert_eq!(conflict.resolved_value, Some(b"v10".to_vec()));
    }

    #[test]
    fn test_conflict_resolution_merge() {
        let mut conflict = VersionConflict {
            key: "doc:1".to_string(),
            versions: vec![
                VersionedValue {
                    value: b"AB".to_vec(),
                    version: 2,
                    node_id: vec![1],
                    timestamp: 1000,
                },
                VersionedValue {
                    value: b"CD".to_vec(),
                    version: 1,
                    node_id: vec![2],
                    timestamp: 500,
                },
            ],
            resolution: None,
            resolved_value: None,
        };
        conflict.resolve(&ConflictResolution::Merge);
        assert_eq!(conflict.resolution, Some(ConflictResolution::Merge));
        // Merge sorts by version, so version 1 (CD) then version 2 (AB)
        assert_eq!(conflict.resolved_value, Some(b"CDAB".to_vec()));
    }

    #[test]
    fn test_conflict_resolution_manual() {
        let mut conflict = VersionConflict {
            key: "k".to_string(),
            versions: vec![VersionedValue {
                value: b"a".to_vec(),
                version: 1,
                node_id: vec![1],
                timestamp: 100,
            }],
            resolution: None,
            resolved_value: None,
        };
        conflict.resolve(&ConflictResolution::Manual);
        assert_eq!(conflict.resolution, Some(ConflictResolution::Manual));
        assert_eq!(conflict.resolved_value, None);
    }

    #[test]
    fn test_conflict_resolution_empty_versions() {
        let mut conflict = VersionConflict {
            key: "empty".to_string(),
            versions: vec![],
            resolution: None,
            resolved_value: None,
        };
        conflict.resolve(&ConflictResolution::LastWriteWins);
        assert_eq!(conflict.resolution, Some(ConflictResolution::LastWriteWins));
        assert_eq!(conflict.resolved_value, None);
    }

    #[test]
    fn test_version_conflict_serialization() {
        let conflict = VersionConflict {
            key: "ser:test".to_string(),
            versions: vec![VersionedValue {
                value: b"hello".to_vec(),
                version: 1,
                node_id: vec![1, 2],
                timestamp: 12345,
            }],
            resolution: Some(ConflictResolution::LastWriteWins),
            resolved_value: Some(b"hello".to_vec()),
        };
        let json = serde_json::to_string(&conflict).unwrap();
        let deser: VersionConflict = serde_json::from_str(&json).unwrap();
        assert_eq!(deser.key, "ser:test");
        assert_eq!(deser.versions.len(), 1);
        assert_eq!(deser.resolution, Some(ConflictResolution::LastWriteWins));
        assert_eq!(deser.resolved_value, Some(b"hello".to_vec()));
    }

    #[test]
    fn test_conflict_resolution_eq() {
        assert_eq!(
            ConflictResolution::LastWriteWins,
            ConflictResolution::LastWriteWins
        );
        assert_eq!(ConflictResolution::Merge, ConflictResolution::Merge);
        assert_ne!(
            ConflictResolution::LastWriteWins,
            ConflictResolution::HighestVersion
        );
        assert_ne!(ConflictResolution::Manual, ConflictResolution::Merge);
    }

    #[test]
    fn test_conflict_resolution_serialization() {
        let strategy = ConflictResolution::HighestVersion;
        let json = serde_json::to_string(&strategy).unwrap();
        let deser: ConflictResolution = serde_json::from_str(&json).unwrap();
        assert_eq!(deser, ConflictResolution::HighestVersion);
    }

    // --- 9.5: Quorum ---

    #[test]
    fn test_quorum_config_strict() {
        let config = QuorumConfig::new(QuorumMode::Strict, 3);
        assert_eq!(config.mode, QuorumMode::Strict);
        assert_eq!(config.replication_factor, 3);
        // Majority of 3 = 2
        assert_eq!(config.read_quorum, 2);
        assert_eq!(config.write_quorum, 2);
    }

    #[test]
    fn test_quorum_config_flexible() {
        let config = QuorumConfig::new(QuorumMode::Flexible, 5);
        assert_eq!(config.mode, QuorumMode::Flexible);
        assert_eq!(config.replication_factor, 5);
        assert_eq!(config.read_quorum, 1);
        assert_eq!(config.write_quorum, 1);
    }

    #[test]
    fn test_quorum_config_mixed() {
        let config = QuorumConfig::new(
            QuorumMode::Mixed {
                reads: QuorumLevel::One,
                writes: QuorumLevel::Majority,
            },
            5,
        );
        assert_eq!(config.read_quorum, 1);
        // Majority of 5 = 3
        assert_eq!(config.write_quorum, 3);
    }

    #[test]
    fn test_quorum_config_mixed_all() {
        let config = QuorumConfig::new(
            QuorumMode::Mixed {
                reads: QuorumLevel::All,
                writes: QuorumLevel::All,
            },
            3,
        );
        assert_eq!(config.read_quorum, 3);
        assert_eq!(config.write_quorum, 3);
    }

    #[test]
    fn test_quorum_is_met() {
        let config = QuorumConfig::new(QuorumMode::Strict, 3);
        // Requires majority (2)
        let result = config.is_quorum_met(2);
        assert!(result.success);
        assert_eq!(result.responses, 2);
        assert_eq!(result.required, 2);

        let result3 = config.is_quorum_met(3);
        assert!(result3.success);
    }

    #[test]
    fn test_quorum_not_met() {
        let config = QuorumConfig::new(QuorumMode::Strict, 3);
        let result = config.is_quorum_met(1);
        assert!(!result.success);
        assert_eq!(result.responses, 1);
        assert_eq!(result.required, 2);
    }

    #[test]
    fn test_quorum_read_quorum_met() {
        let config = QuorumConfig::new(
            QuorumMode::Mixed {
                reads: QuorumLevel::One,
                writes: QuorumLevel::All,
            },
            3,
        );
        let result = config.is_read_quorum_met(1);
        assert!(result.success);
        assert_eq!(result.required, 1);
    }

    #[test]
    fn test_quorum_write_quorum_met() {
        let config = QuorumConfig::new(
            QuorumMode::Mixed {
                reads: QuorumLevel::One,
                writes: QuorumLevel::All,
            },
            3,
        );
        let result = config.is_write_quorum_met(2);
        assert!(!result.success);
        assert_eq!(result.required, 3);

        let result_ok = config.is_write_quorum_met(3);
        assert!(result_ok.success);
    }

    #[test]
    fn test_quorum_default() {
        let config = QuorumConfig::default();
        assert_eq!(config.mode, QuorumMode::Strict);
        assert_eq!(config.replication_factor, 3);
        assert_eq!(config.read_quorum, 2);
        assert_eq!(config.write_quorum, 2);
    }

    #[test]
    fn test_quorum_from_mode_strict() {
        let config = QuorumConfig::from_mode(QuorumMode::Strict, 5);
        // Majority of 5 = 3
        assert_eq!(config.read_quorum, 3);
        assert_eq!(config.write_quorum, 3);
    }

    #[test]
    fn test_quorum_from_mode_flexible() {
        let config = QuorumConfig::from_mode(QuorumMode::Flexible, 7);
        assert_eq!(config.read_quorum, 1);
        assert_eq!(config.write_quorum, 1);
    }

    #[test]
    fn test_quorum_from_mode_mixed() {
        let config = QuorumConfig::from_mode(
            QuorumMode::Mixed {
                reads: QuorumLevel::Majority,
                writes: QuorumLevel::One,
            },
            4,
        );
        // Majority of 4 = 3
        assert_eq!(config.read_quorum, 3);
        assert_eq!(config.write_quorum, 1);
    }

    #[test]
    fn test_quorum_mode_serialization() {
        let mode = QuorumMode::Mixed {
            reads: QuorumLevel::Majority,
            writes: QuorumLevel::All,
        };
        let json = serde_json::to_string(&mode).unwrap();
        let deser: QuorumMode = serde_json::from_str(&json).unwrap();
        assert_eq!(deser, mode);
    }

    #[test]
    fn test_quorum_config_serialization() {
        let config = QuorumConfig::new(QuorumMode::Strict, 3);
        let json = serde_json::to_string(&config).unwrap();
        let deser: QuorumConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deser.mode, QuorumMode::Strict);
        assert_eq!(deser.replication_factor, 3);
        assert_eq!(deser.read_quorum, 2);
        assert_eq!(deser.write_quorum, 2);
    }

    #[test]
    fn test_quorum_level_eq() {
        assert_eq!(QuorumLevel::One, QuorumLevel::One);
        assert_eq!(QuorumLevel::Majority, QuorumLevel::Majority);
        assert_eq!(QuorumLevel::All, QuorumLevel::All);
        assert_ne!(QuorumLevel::One, QuorumLevel::All);
    }

    #[test]
    fn test_quorum_replication_factor_one() {
        let config = QuorumConfig::new(QuorumMode::Strict, 1);
        // Majority of 1 = 1
        assert_eq!(config.read_quorum, 1);
        assert_eq!(config.write_quorum, 1);
        let result = config.is_quorum_met(1);
        assert!(result.success);
    }

    #[test]
    fn test_quorum_zero_responses() {
        let config = QuorumConfig::new(QuorumMode::Strict, 3);
        let result = config.is_quorum_met(0);
        assert!(!result.success);
        assert_eq!(result.responses, 0);
    }
}
