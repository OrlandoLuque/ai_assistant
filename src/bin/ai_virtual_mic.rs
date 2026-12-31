//! ai_virtual_mic — Real-time voice transformation GUI application.
//!
//! A desktop app for real-time audio processing with 4 modes:
//! - **Transform**: Mic -> Effects -> STT -> mood -> TTS (cloned voice) -> output
//! - **Direct**: Same as Transform, output to normal speaker
//! - **Passthrough**: Mic -> Effects chain only -> output
//! - **Monitor**: Mic -> display levels + speech detection (no output)
//!
//! Run: `cargo run --bin ai_virtual_mic --features audio-io`

use ai_assistant::audio_priority_protocol::{
    InterruptPolicy, PriorityTable, ProtocolConfig, ResumeStrategy, SlotId,
};
use ai_assistant::group_queue_host::GroupQueueHostClient;
use ai_assistant::group_queue_runtime::{CaptureMode, GroupQueueRuntime, RuntimeConfig};
use ai_assistant::{
    // Speech providers for STT/TTS
    create_speech_provider,
    AiAssistant,
    AiProvider,
    AudioEffectChain,
    AudioModelInfo,
    AudioModelRegistry,
    AutoGainControl,
    AutoTune,
    DiarizationResult,
    EchoEffect,
    IntelligentNoiseReducer,
    MegaphoneEffect,
    MfccSpeakerVerifier,
    ModelStatus,
    NoiseGate,
    PitchShifter,
    RobotVoice,
    SnoreDetector,
    SpeakerDiarizer,
    SpeakerGate,
    SpeakerIdentification,
    SpeechProvider,
    VoiceAnonymizer,
    VoiceDistorter,
};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use eframe::egui;
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::HeapRb;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{channel, Receiver, Sender},
    Arc, Mutex,
};

#[path = "common/voice_path.rs"]
mod voice_path;

// ============================================================================
// Mode
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
enum Mode {
    Monitor,
    Passthrough,
    /// `Direct` was the same with another output, and the output is chosen apart.
    #[serde(alias = "Direct")]
    Transform,
    Agent,
    GroupQueue,
}

impl Mode {
    fn label(&self) -> &str {
        match self {
            Self::Monitor => "Monitor",
            Self::Passthrough => "Passthrough",
            Self::Transform => "Transform",
            Self::Agent => "Agent",
            Self::GroupQueue => "Group Queue",
        }
    }

    fn description(&self) -> &str {
        match self {
            Self::Monitor => "Display audio levels and speech detection (no output)",
            Self::Passthrough => "Mic -> the effects that are on -> Output",
            Self::Transform => "Mic -> STT -> TTS -> the effects that are on -> Output: your words in another voice",
            Self::Agent => "Mic -> STT -> mood of the words -> AI agent -> TTS -> Output",
            Self::GroupQueue => "Multi-user priority queue via inaudible acoustic beacons",
        }
    }

    fn all() -> &'static [Mode] {
        &[
            Mode::Monitor,
            Mode::Passthrough,
            Mode::Transform,
            Mode::Agent,
            Mode::GroupQueue,
        ]
    }
}

// ============================================================================
// Agent Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
enum ConnectionMode {
    /// AiAssistant runs in-process with local LLM (Ollama, LM Studio)
    Local,
    /// Connect to a remote ai_assistant_server node (OpenAI-compatible API)
    RemoteNode,
    /// Direct LLM provider, no RAG
    DirectProvider,
    /// Full manual configuration
    Custom,
}

impl ConnectionMode {
    fn label(&self) -> &str {
        match self {
            Self::Local => "Local",
            Self::RemoteNode => "Remote Node",
            Self::DirectProvider => "Direct LLM",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct AgentConfig {
    connection: ConnectionMode,
    provider: String,
    provider_url: String,
    #[serde(skip_serializing, default)]
    api_key: String,
    model: String,
    system_prompt: String,
    stt_provider: String,
    tts_provider: String,
    mood_aware: bool,
    /// Name the agent responds to (e.g. "Luna", "Jarvis"). Others can call
    /// this name to address the agent.  If empty the agent listens to everything.
    agent_name: String,
    /// Only respond when the agent's name is mentioned (or context suggests
    /// the speaker is addressing it). When false the agent responds to all speech.
    respond_only_when_addressed: bool,
    /// Wait for silence before playing TTS so the agent doesn't talk over people.
    /// Value is the silence gap in milliseconds that must be detected before the
    /// agent starts speaking its response.
    wait_for_silence_ms: u64,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            connection: ConnectionMode::Local,
            provider: "ollama".to_string(),
            provider_url: "http://localhost:11434".to_string(),
            api_key: String::new(),
            model: "llama3.2".to_string(),
            system_prompt:
                "You are a helpful voice assistant. Keep responses concise and natural for speech."
                    .to_string(),
            stt_provider: "openai".to_string(),
            tts_provider: "piper".to_string(),
            mood_aware: true,
            agent_name: "Luna".to_string(),
            respond_only_when_addressed: true,
            wait_for_silence_ms: 800,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PipelineState {
    Idle,
    Listening,
    Transcribing,
    Thinking,
    /// Agent has a response ready but is waiting for others to stop talking.
    WaitingForSilence,
    Speaking,
}

impl PipelineState {
    fn label(&self) -> &str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening...",
            Self::Transcribing => "Transcribing...",
            Self::Thinking => "Thinking...",
            Self::WaitingForSilence => "Waiting to speak...",
            Self::Speaking => "Speaking...",
        }
    }

    fn color(&self) -> egui::Color32 {
        match self {
            Self::Idle => egui::Color32::GRAY,
            Self::Listening => egui::Color32::from_rgb(0, 200, 80),
            Self::Transcribing => egui::Color32::from_rgb(80, 150, 255),
            Self::Thinking => egui::Color32::from_rgb(255, 180, 50),
            Self::WaitingForSilence => egui::Color32::from_rgb(255, 220, 100),
            Self::Speaking => egui::Color32::from_rgb(180, 100, 255),
        }
    }
}

#[derive(Debug, Clone)]
struct ChatMessage {
    role: String,
    speaker: String,
    text: String,
    mood: String,
    mood_color: egui::Color32,
    timestamp: String,
}

fn mood_color(mood: &str) -> egui::Color32 {
    match mood.to_lowercase().as_str() {
        "happy" | "excited" => egui::Color32::from_rgb(80, 220, 80),
        "sad" | "fearful" => egui::Color32::from_rgb(100, 150, 255),
        "angry" | "frustrated" => egui::Color32::from_rgb(255, 80, 80),
        "confused" => egui::Color32::from_rgb(255, 220, 50),
        "calm" => egui::Color32::from_rgb(80, 220, 220),
        "bored" => egui::Color32::from_rgb(180, 180, 180),
        _ => egui::Color32::GRAY,
    }
}

/// Check if a transcript is addressed to the agent.
///
/// Looks for the agent name (case-insensitive) or contextual cues like
/// "hey", "oye", "tell me", "dime", direct questions after silence, etc.
fn is_addressed_to_agent(transcript: &str, agent_name: &str) -> bool {
    let lower = transcript.to_lowercase();
    let name_lower = agent_name.to_lowercase();

    // Direct name mention
    if !name_lower.is_empty() && lower.contains(&name_lower) {
        return true;
    }

    // Common address patterns (EN + ES)
    let prefixes = [
        "hey ",
        "oye ",
        "eh ",
        "a ver ",
        "escucha ",
        "tell me",
        "dime",
        "cuéntame",
        "explica",
    ];
    for prefix in prefixes {
        if lower.starts_with(prefix) {
            return true;
        }
    }

    // If the transcript ends with '?' it's likely directed at someone
    // (but only if respond_only_when_addressed is on, caller handles this)

    false
}

/// Try to extract a self-introduction from a transcript.
///
/// Detects patterns like "soy Carlos", "me llamo Ana", "I'm John", "my name is Sarah",
/// "call me Bob", "llámame Pedro". Returns the extracted name if found.
fn extract_self_introduction(transcript: &str) -> Option<String> {
    let patterns: &[&str] = &[
        "me llamo ",
        "soy ",
        "mi nombre es ",
        "i'm ",
        "i am ",
        "my name is ",
        "call me ",
        "llámame ",
        "llamame ",
        "dime ",
        "puedes llamarme ",
    ];

    for pattern in patterns {
        // Case-insensitive search on the ORIGINAL transcript: finding the offset
        // in a `to_lowercase()` copy and slicing the original panics when an
        // earlier char changes byte-length under lowercasing (İ→i̇, ß→ss, ﬀ→ff).
        if let Some((_, end)) = ai_assistant::text_util::find_ci_range(transcript, pattern) {
            let after = &transcript[end..];
            // Take the first word(s) as name — up to comma, period, or 2 words
            let name: String = after
                .split([',', '.', '!', '?'])
                .next()
                .unwrap_or("")
                .split_whitespace()
                .take(2) // first + optional last name
                .collect::<Vec<_>>()
                .join(" ");
            if !name.is_empty() && name.len() < 30 {
                // Sanitize: only alphanumeric, spaces, hyphens, apostrophes
                let clean: String = name
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == ' ' || *c == '-' || *c == '\'')
                    .collect();
                if clean.is_empty() {
                    return None;
                }
                // Capitalize first letter
                let mut chars = clean.chars();
                let capitalized = match chars.next() {
                    Some(c) => c.to_uppercase().to_string() + chars.as_str(),
                    None => clean,
                };
                return Some(capitalized);
            }
        }
    }
    None
}

/// Resolve a diarization label ("Speaker 1") to a known name if available.
fn resolve_speaker_name(
    label: &str,
    aliases: &std::collections::HashMap<String, String>,
) -> String {
    if let Some(name) = aliases.get(label) {
        format!("{} ({})", name, label)
    } else {
        label.to_string()
    }
}

/// Something that was said: a recording that ends in a silence.
struct Said {
    samples: Vec<i16>,
    rate: u32,
    speaker: String,
}

/// A voice that is ready to sound.
struct Voice {
    samples: Vec<f32>,
    rate: u32,
}

fn to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| f32::from(s) / 32768.0).collect()
}

/// What is done with what is said: write it down, ask the agent if there is one, and
/// say the answer. Without an agent, it says the same words in another voice.
struct Turns {
    stt: Box<dyn SpeechProvider>,
    tts: Box<dyn SpeechProvider>,
    agent: Option<Arc<Mutex<AiAssistant>>>,
    config: AgentConfig,
    state: Arc<Mutex<PipelineState>>,
    conversation: Arc<Mutex<Vec<ChatMessage>>>,
    aliases: Arc<Mutex<std::collections::HashMap<String, String>>>,
    problem: Arc<Mutex<Option<String>>>,
    effects: Arc<Mutex<AudioEffectChain>>,
}

impl Turns {
    /// Do it in a thread, one thing after the other. The thread ends when nobody can
    /// send to it any more.
    fn in_a_thread(self) -> (Sender<Said>, Receiver<Voice>) {
        let (said, recordings) = channel::<Said>();
        let (voices, ready) = channel();
        std::thread::spawn(move || {
            for recording in recordings {
                let result = self.turn(&recording);
                self.set(PipelineState::Listening);
                let (voice, why) = match result {
                    Ok(voice) => (voice, None),
                    Err(why) => (None, Some(why)),
                };
                if let Ok(mut problem) = self.problem.lock() {
                    *problem = why;
                }
                if voice.is_some_and(|voice| voices.send(voice).is_err()) {
                    return;
                }
            }
        });
        (said, ready)
    }

    fn set(&self, now: PipelineState) {
        if let Ok(mut state) = self.state.lock() {
            *state = now;
        }
    }

    /// The voice for something that was said, or nothing if there is nothing to say.
    fn turn(&self, said: &Said) -> Result<Option<Voice>, String> {
        self.set(PipelineState::Transcribing);
        let words = voice_path::heard(self.stt.as_ref(), &said.samples, said.rate)?;
        if words.is_empty() {
            return Ok(None);
        }
        let Some(agent) = &self.agent else {
            let mut voice = self.say(&words)?;
            if let Ok(mut effects) = self.effects.lock() {
                voice.samples = with_effects(&mut effects, &voice);
            }
            return Ok(Some(voice));
        };

        // Name learning from transcript
        let label = said.speaker.replace(" (new!)", "");
        let speaker = match self.aliases.lock() {
            Ok(mut aliases) => {
                if let Some(real_name) = extract_self_introduction(&words) {
                    aliases.insert(label.clone(), real_name);
                }
                resolve_speaker_name(&label, &aliases)
            }
            Err(_) => label,
        };
        let name = &self.config.agent_name;
        if self.config.respond_only_when_addressed && !is_addressed_to_agent(&words, name) {
            return Ok(None);
        }

        let mood = voice_path::mood_of(&words).filter(|_| self.config.mood_aware);
        let prompt = voice_path::turn(&speaker, mood.as_deref(), &words);
        self.write_down("user", &speaker, &words, mood);
        self.set(PipelineState::Thinking);
        let mut agent = agent.lock().unwrap_or_else(|e| e.into_inner());
        let answer = voice_path::answer(&mut agent, prompt, voice_path::PATIENCE)?;
        drop(agent);
        self.write_down("agent", name, &answer, None);
        self.say(&answer).map(Some)
    }

    fn say(&self, words: &str) -> Result<Voice, String> {
        let (samples, rate) = voice_path::spoken(self.tts.as_ref(), words)?;
        Ok(Voice { samples, rate })
    }

    fn write_down(&self, role: &str, speaker: &str, text: &str, mood: Option<String>) {
        let mood = mood.unwrap_or_default();
        if let Ok(mut conversation) = self.conversation.lock() {
            conversation.push(ChatMessage {
                role: role.to_string(),
                speaker: speaker.to_string(),
                text: text.to_string(),
                mood_color: mood_color(&mood),
                mood,
                timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
            });
        }
    }
}

/// A whole voice through the effects, in the pieces of 20 ms that they expect.
fn with_effects(effects: &mut AudioEffectChain, voice: &Voice) -> Vec<f32> {
    let samples = voice.samples.iter();
    let mut samples: Vec<i16> = samples.map(|s| (s * 32767.0) as i16).collect();
    for piece in samples.chunks_mut((voice.rate as usize / 50).max(1)) {
        effects.process_frame(piece, voice.rate);
    }
    to_f32(&samples)
}

/// Leave something for the status line from another thread.
fn tell(notice: &Mutex<Option<String>>, what: String) {
    if let Ok(mut notice) = notice.lock() {
        *notice = Some(what);
    }
}

struct AgentState {
    config: AgentConfig,
    initialized: bool,
    assistant: Option<Arc<Mutex<AiAssistant>>>,
    conversation: Vec<ChatMessage>,
    pipeline_state: Arc<Mutex<PipelineState>>,
    /// Maps diarization labels ("Speaker 1") to real names ("Carlos").
    /// Updated when someone says "soy X", "I'm X", etc.
    speaker_aliases: Arc<Mutex<std::collections::HashMap<String, String>>>,
}

// ============================================================================
// Audio Device Info
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
enum DeviceKind {
    /// Physical microphone or line-in capture device.
    Microphone,
    /// WASAPI loopback: captures what is being played on an output device
    /// (virtual speaker). On Windows, cpal transparently opens output devices
    /// in loopback mode when used as inputs.
    Loopback,
}

#[derive(Clone)]
struct DeviceInfo {
    name: String,
    /// Stable identifier within the host (index in input_devices or output_devices).
    index: usize,
    config_desc: String,
    kind: DeviceKind,
}

/// Enumerate all available audio INPUT sources:
/// - Physical mics (from `host.input_devices()`).
/// - Output devices as WASAPI loopback (from `host.output_devices()`),
///   so the user can capture audio playing on any speaker / virtual cable.
///
/// The result is microphones first, then loopback entries. The `index`
/// field refers to the position inside each respective host list.
fn list_input_devices() -> Vec<DeviceInfo> {
    let host = cpal::default_host();
    let mut list: Vec<DeviceInfo> = host
        .input_devices()
        .map(|devs| {
            devs.enumerate()
                .map(|(i, d)| {
                    let name = d.name().unwrap_or_else(|_| "Unknown".to_string());
                    let desc = d
                        .default_input_config()
                        .map(|c| format!("{}Hz {}ch", c.sample_rate().0, c.channels()))
                        .unwrap_or_else(|_| "N/A".to_string());
                    DeviceInfo {
                        name,
                        index: i,
                        config_desc: desc,
                        kind: DeviceKind::Microphone,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    // Append output devices as loopback sources (capture-what-you-hear).
    if let Ok(outs) = host.output_devices() {
        for (i, d) in outs.enumerate() {
            let name = d.name().unwrap_or_else(|_| "Unknown".to_string());
            let desc = d
                .default_output_config()
                .map(|c| format!("{}Hz {}ch loopback", c.sample_rate().0, c.channels()))
                .unwrap_or_else(|_| "loopback".to_string());
            list.push(DeviceInfo {
                name: format!("[loopback] {}", name),
                index: i,
                config_desc: desc,
                kind: DeviceKind::Loopback,
            });
        }
    }
    list
}

fn list_output_devices() -> Vec<DeviceInfo> {
    let host = cpal::default_host();
    host.output_devices()
        .map(|devs| {
            devs.enumerate()
                .map(|(i, d)| {
                    let name = d.name().unwrap_or_else(|_| "Unknown".to_string());
                    let desc = d
                        .default_output_config()
                        .map(|c| format!("{}Hz {}ch", c.sample_rate().0, c.channels()))
                        .unwrap_or_else(|_| "N/A".to_string());
                    DeviceInfo {
                        name,
                        index: i,
                        config_desc: desc,
                        kind: DeviceKind::Microphone,
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

// ============================================================================
// Shared Audio State (updated by audio thread, read by GUI)
// ============================================================================

struct AudioState {
    rms: f32,
    peak: f32,
    db: f32,
    is_speech: bool,
    frames_processed: u64,
    /// Current speaker identification/diarization result.
    speaker_name: String,
    speaker_confidence: f32,
    /// Number of distinct speakers detected (diarization mode).
    diarized_count: usize,
    /// Processing latency: time from frame capture to processing complete (microseconds).
    latency_us: u64,
    /// Min/max/avg latency over a rolling window.
    latency_min_us: u64,
    latency_max_us: u64,
    latency_avg_us: u64,
    /// True when the SnoreDetector is currently gating snoring.
    is_snoring: bool,
}

impl Default for AudioState {
    fn default() -> Self {
        Self {
            rms: 0.0,
            peak: 0.0,
            db: -60.0,
            is_speech: false,
            frames_processed: 0,
            speaker_name: String::new(),
            speaker_confidence: 0.0,
            diarized_count: 0,
            latency_us: 0,
            latency_min_us: u64::MAX,
            latency_max_us: 0,
            latency_avg_us: 0,
            is_snoring: false,
        }
    }
}

// ============================================================================
// Tab for bottom panel
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
enum BottomTab {
    Models,
    Speakers,
    AgentConfig,
    GroupQueue,
}

// ============================================================================
// Model download state
// ============================================================================

struct DownloadProgress {
    model_id: String,
    bytes_downloaded: Arc<Mutex<u64>>,
    total_bytes: u64,
    finished: Arc<AtomicBool>,
}

// ============================================================================
// Group Queue UI state
// ============================================================================

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, Default)]
enum GqPreset {
    #[default]
    Flat,
    Squad(u8),
    Meeting,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct GroupQueueUiConfig {
    my_slot: u8,
    slot_count: u8,
    capture_mode: String,     // "vad" / "ptt" / "override" / "continuous"
    interrupt_policy: String, // "hard" / "soft" / "finish"
    resume_strategy: String,  // "restart" / "continue" / "continue5s"
    silence_timeout_ms: u64,
    min_message_ms: u64,
    max_message_ms: u64,
    max_queue: usize,
    preset: GqPreset,
    loopback_input_index: Option<usize>,
}

impl Default for GroupQueueUiConfig {
    fn default() -> Self {
        Self {
            my_slot: 0,
            slot_count: 8,
            capture_mode: "vad".into(),
            interrupt_policy: "soft".into(),
            resume_strategy: "continue5s".into(),
            silence_timeout_ms: 1500,
            min_message_ms: 300,
            max_message_ms: 60_000,
            max_queue: 5,
            preset: GqPreset::Flat,
            loopback_input_index: None,
        }
    }
}

struct GroupQueueState {
    ui_cfg: GroupQueueUiConfig,
    runtime: Option<Arc<Mutex<GroupQueueRuntime>>>,
    /// PTT-down flag shared with the hotkey thread.
    ptt_held: Arc<AtomicBool>,
    /// Override-down flag shared with the hotkey thread.
    override_held: Arc<AtomicBool>,
    /// Whether hotkey thread is running.
    hotkey_thread_started: bool,
    /// Optional network client connected to a GroupQueue host.
    host_client: Option<Arc<GroupQueueHostClient>>,
    /// Host address input in GUI (e.g. "192.168.1.10:9876").
    host_addr_input: String,
    /// Display name sent on join.
    host_display_name: String,
}

impl GroupQueueState {
    fn new() -> Self {
        Self {
            ui_cfg: GroupQueueUiConfig::default(),
            runtime: None,
            ptt_held: Arc::new(AtomicBool::new(false)),
            override_held: Arc::new(AtomicBool::new(false)),
            hotkey_thread_started: false,
            host_client: None,
            host_addr_input: "127.0.0.1:9876".into(),
            host_display_name: "Lander".into(),
        }
    }

    fn build_table(&self) -> PriorityTable {
        // If a host is connected & active, use its authoritative table.
        if let Some(client) = &self.host_client {
            let s = client.status();
            if s.connected {
                return client.snapshot_table();
            }
        }
        match self.ui_cfg.preset {
            GqPreset::Flat => PriorityTable::flat(self.ui_cfg.slot_count),
            GqPreset::Squad(callouts) => PriorityTable::squad(self.ui_cfg.slot_count, callouts),
            GqPreset::Meeting => PriorityTable::meeting(self.ui_cfg.slot_count),
        }
    }

    /// Effective slot for this client: the host-assigned slot if connected,
    /// otherwise the user's manual choice.
    fn effective_slot(&self) -> u8 {
        if let Some(client) = &self.host_client {
            let s = client.status();
            if s.connected {
                if let Some(slot) = s.my_slot {
                    return slot.as_u8();
                }
            }
        }
        self.ui_cfg.my_slot
    }

    /// Effective slot count: host-advertised if connected, otherwise local.
    fn effective_slot_count(&self) -> u8 {
        if let Some(client) = &self.host_client {
            let s = client.status();
            if s.connected {
                return s.slot_count;
            }
        }
        self.ui_cfg.slot_count
    }

    fn build_runtime_config(&self, enabled: bool, sample_rate: u32) -> RuntimeConfig {
        let proto = ProtocolConfig {
            sample_rate,
            slot_count: self.effective_slot_count(),
            silence_timeout_ms: self.ui_cfg.silence_timeout_ms,
            min_message_ms: self.ui_cfg.min_message_ms,
            max_message_ms: self.ui_cfg.max_message_ms,
            max_queue: self.ui_cfg.max_queue,
            ..Default::default()
        };
        RuntimeConfig {
            enabled,
            my_slot: SlotId(self.effective_slot().min(SlotId::MAX)),
            capture_mode: match self.ui_cfg.capture_mode.as_str() {
                "ptt" => CaptureMode::PushToTalk,
                "override" => CaptureMode::OverridePtt,
                "continuous" => CaptureMode::Continuous,
                _ => CaptureMode::Vad,
            },
            interrupt_policy: match self.ui_cfg.interrupt_policy.as_str() {
                "hard" => InterruptPolicy::Hard,
                "finish" => InterruptPolicy::Finish,
                _ => InterruptPolicy::Soft,
            },
            resume_strategy: match self.ui_cfg.resume_strategy.as_str() {
                "restart" => ResumeStrategy::Restart,
                "continue" => ResumeStrategy::Continue,
                _ => ResumeStrategy::Continue5s,
            },
            protocol: proto,
        }
    }
}

// ============================================================================
// App State
// ============================================================================

struct VirtualMicApp {
    // Mode
    mode: Mode,

    // Devices
    input_devices: Vec<DeviceInfo>,
    output_devices: Vec<DeviceInfo>,
    selected_input: usize,
    selected_output: usize,

    // Audio state (shared with audio thread)
    audio_state: Arc<Mutex<AudioState>>,

    // Stream control
    is_running: Arc<AtomicBool>,
    _input_stream: Option<cpal::Stream>,
    _output_stream: Option<cpal::Stream>,

    // Effects
    noise_gate_enabled: bool,
    noise_gate_threshold: f32,
    agc_enabled: bool,
    agc_target: f32,
    // Creative effects
    pitch_shift_enabled: bool,
    pitch_shift_semitones: f32,
    robot_voice_enabled: bool,
    autotune_enabled: bool,
    echo_enabled: bool,
    megaphone_enabled: bool,
    // Industrial noise suppression
    noise_reducer_enabled: bool,
    noise_reducer_ratio: f32,
    // Voice anonymizer
    anonymizer_enabled: bool,
    anonymizer_preset: String, // "light", "medium", "heavy"
    // Voice distorter
    distorter_enabled: bool,
    distorter_preset: String, // "radio", "walkie_talkie", "demon"
    // Snore detector
    snore_detector_enabled: bool,

    // Models
    model_registry: AudioModelRegistry,
    active_downloads: Vec<DownloadProgress>,

    // Speaker identification
    speaker_gate: Arc<Mutex<SpeakerGate>>,
    diarizer: Arc<Mutex<SpeakerDiarizer>>,
    /// true = diarization (auto), false = identification (enrolled profiles)
    use_diarization: bool,
    enrollment_name: String,
    enrollment_seconds: f32,
    is_enrolling: Arc<AtomicBool>,
    enrollment_buffer: Arc<Mutex<Vec<i16>>>,

    // Agent
    agent: AgentState,
    /// Shared conversation updated by processing thread (Agent mode)
    agent_conversation_shared: Arc<Mutex<Vec<ChatMessage>>>,
    /// How something ended that was done in a thread, for the status line.
    notice: Arc<Mutex<Option<String>>>,
    /// The rate of the sound that is being read.
    input_rate: u32,
    /// What went wrong with the last thing that was said, until something goes well.
    problem: Arc<Mutex<Option<String>>>,

    // Input level probes (per-source real-time dB meter for the input dropdown)
    probes_active: bool,
    probe_levels: Arc<Mutex<std::collections::HashMap<(DeviceKind, usize), f32>>>,
    _probe_streams: Vec<cpal::Stream>,

    // Group Queue (acoustic priority protocol)
    group_queue: GroupQueueState,

    // UI
    bottom_tab: Option<BottomTab>,
    status_message: String,
}

impl VirtualMicApp {
    fn new() -> Self {
        let input_devices = list_input_devices();
        let output_devices = list_output_devices();
        let verifier = Box::new(MfccSpeakerVerifier::new());
        let speaker_gate = Arc::new(Mutex::new(SpeakerGate::new(verifier, 0.65)));
        let diarizer_verifier = Box::new(MfccSpeakerVerifier::new());
        let diarizer = Arc::new(Mutex::new(SpeakerDiarizer::with_defaults(
            diarizer_verifier,
        )));

        let mut result = Self {
            mode: Mode::Monitor,
            input_devices,
            output_devices,
            selected_input: 0,
            selected_output: 0,
            audio_state: Arc::new(Mutex::new(AudioState::default())),
            is_running: Arc::new(AtomicBool::new(false)),
            _input_stream: None,
            _output_stream: None,
            noise_gate_enabled: true,
            noise_gate_threshold: -50.0,
            agc_enabled: true,
            agc_target: -18.0,
            pitch_shift_enabled: false,
            pitch_shift_semitones: 0.0,
            robot_voice_enabled: false,
            autotune_enabled: false,
            echo_enabled: false,
            megaphone_enabled: false,
            noise_reducer_enabled: false,
            noise_reducer_ratio: 0.7,
            anonymizer_enabled: false,
            anonymizer_preset: "medium".into(),
            distorter_enabled: false,
            distorter_preset: "radio".into(),
            snore_detector_enabled: false,
            model_registry: AudioModelRegistry::new(),
            active_downloads: Vec::new(),
            speaker_gate,
            diarizer,
            use_diarization: true,
            enrollment_name: String::new(),
            enrollment_seconds: 0.0,
            is_enrolling: Arc::new(AtomicBool::new(false)),
            enrollment_buffer: Arc::new(Mutex::new(Vec::new())),
            probes_active: false,
            probe_levels: Arc::new(Mutex::new(std::collections::HashMap::new())),
            _probe_streams: Vec::new(),
            group_queue: GroupQueueState::new(),
            agent_conversation_shared: Arc::new(Mutex::new(Vec::new())),
            notice: Arc::default(),
            input_rate: 0,
            problem: Arc::default(),
            agent: AgentState {
                config: AgentConfig::default(),
                initialized: false,
                assistant: None,
                conversation: Vec::new(),
                pipeline_state: Arc::new(Mutex::new(PipelineState::Idle)),
                speaker_aliases: Arc::new(Mutex::new(std::collections::HashMap::new())),
            },
            bottom_tab: None,
            status_message: "Ready. Select devices and click Start.".to_string(),
        };
        result.load_config();
        result
    }

    /// Auto-detect virtual audio devices and configure for Discord AI mode.
    ///
    /// Detects VB-Cable (A/B) or VoiceMeeter (Banana/Potato) devices:
    /// - Input: captures Discord Web audio (VB-Cable A Output or VoiceMeeter Output)
    /// - Output: sends AI voice (VB-Cable B Input or VoiceMeeter Aux Input)
    fn apply_discord_preset(&mut self) {
        // ── Find INPUT device (captures what Discord Web plays) ──
        // Priority: VoiceMeeter Output > VB-Cable Output
        let vm_input = self.input_devices.iter().position(|d| {
            let lower = d.name.to_lowercase();
            lower.contains("voicemeeter output") && !lower.contains("aux")
        });
        let cable_a_input = self.input_devices.iter().position(|d| {
            let lower = d.name.to_lowercase();
            lower.contains("cable output")
                && !lower.contains("cable-b")
                && !lower.contains("cable-c")
        });
        let cable_any_input = self
            .input_devices
            .iter()
            .position(|d| d.name.to_lowercase().contains("cable output"));
        let best_input = vm_input.or(cable_a_input).or(cable_any_input);

        // ── Find OUTPUT device (sends AI voice to Discord Web mic) ──
        // Priority: VoiceMeeter Aux Input > VB-Cable B Input > any Cable Input
        let vm_output = self
            .output_devices
            .iter()
            .position(|d| d.name.to_lowercase().contains("voicemeeter aux input"));
        let cable_b_output = self.output_devices.iter().position(|d| {
            let lower = d.name.to_lowercase();
            lower.contains("cable-b input") || lower.contains("cable b input")
        });
        let cable_any_output = self
            .output_devices
            .iter()
            .position(|d| d.name.to_lowercase().contains("cable input"));
        let best_output = vm_output.or(cable_b_output).or(cable_any_output);

        let mut found = Vec::new();
        let mut missing = Vec::new();

        if let Some(idx) = best_input {
            self.selected_input = idx;
            found.push(format!("Input: {}", self.input_devices[idx].name));
        } else {
            missing.push("Virtual output (VoiceMeeter Output / VB-Cable Output)");
        }

        if let Some(idx) = best_output {
            self.selected_output = idx;
            found.push(format!("Output: {}", self.output_devices[idx].name));
        } else {
            missing.push("Virtual input (VoiceMeeter Aux Input / VB-Cable B Input)");
        }

        self.mode = Mode::Agent;
        self.bottom_tab = Some(BottomTab::AgentConfig);
        self.use_diarization = true;

        if missing.is_empty() {
            self.status_message = format!(
                "Discord AI Mode! {}. Configure Discord Web: output: first virtual device, mic: second. Click Start.",
                found.join(", ")
            );
        } else {
            self.status_message = format!(
                "Partially configured. Found: [{}]. Missing: [{}]. Install VoiceMeeter Banana (free) or VB-Cable A+B.",
                if found.is_empty() { "none".to_string() } else { found.join(", ") },
                missing.join(", ")
            );
        }
    }

    fn start_audio(&mut self) {
        if self.is_running.load(Ordering::Relaxed) {
            return;
        }
        if self.mode == Mode::GroupQueue {
            self.start_audio_group_queue();
            return;
        }
        let voices = match self.voices() {
            Ok(voices) => voices,
            Err(why) => {
                self.status_message = format!("Not started: {why}");
                return;
            }
        };

        let host = cpal::default_host();
        // Resolve the selected entry against either input_devices (mic) or
        // output_devices (loopback). cpal on Windows transparently enables
        // WASAPI loopback when we build an input stream on an output device.
        let source = match self.input_devices.get(self.selected_input) {
            Some(d) => d.clone(),
            None => {
                self.status_message = "No input device selected".to_string();
                return;
            }
        };
        let input_device = match source.kind {
            DeviceKind::Microphone => match host.input_devices() {
                Ok(mut devs) => devs.nth(source.index),
                Err(e) => {
                    self.status_message = format!("Error: {}", e);
                    return;
                }
            },
            DeviceKind::Loopback => match host.output_devices() {
                Ok(mut devs) => devs.nth(source.index),
                Err(e) => {
                    self.status_message = format!("Error: {}", e);
                    return;
                }
            },
        };
        let input_device = match input_device {
            Some(d) => d,
            None => {
                self.status_message = "No input device found".to_string();
                return;
            }
        };
        // For loopback we need the OUTPUT config (cpal will open it in loopback
        // mode when we call build_input_stream on it).
        let input_config = match source.kind {
            DeviceKind::Microphone => input_device.default_input_config(),
            DeviceKind::Loopback => input_device.default_output_config(),
        };
        let input_config = match input_config {
            Ok(c) => c,
            Err(e) => {
                self.status_message = format!("No config: {}", e);
                return;
            }
        };

        let sample_rate = input_config.sample_rate().0;
        self.input_rate = sample_rate;
        let channels = input_config.channels() as usize;

        let rb = HeapRb::<f32>::new(sample_rate as usize * 2);
        let (mut producer, mut consumer) = rb.split();

        // Timestamp ring buffer: one timestamp per input callback invocation
        let ts_rb = HeapRb::<std::time::Instant>::new(1024);
        let (mut ts_producer, mut ts_consumer) = ts_rb.split();

        let state = self.audio_state.clone();
        let running = self.is_running.clone();
        let gate = self.speaker_gate.clone();
        let diarizer = self.diarizer.clone();
        let use_diarization = self.use_diarization;
        let enrolling = self.is_enrolling.clone();
        let enroll_buf = self.enrollment_buffer.clone();

        let agent_wait_silence = self.agent.config.wait_for_silence_ms;
        let pipeline_state = self.agent.pipeline_state.clone();

        // Build effect chain
        let mut effect_chain = AudioEffectChain::new();
        if self.noise_gate_enabled {
            effect_chain.add_effect(Box::new(NoiseGate::new(self.noise_gate_threshold)));
        }
        if self.agc_enabled {
            effect_chain.add_effect(Box::new(AutoGainControl::new(self.agc_target)));
        }
        if self.noise_reducer_enabled {
            effect_chain.add_effect(Box::new(IntelligentNoiseReducer::new(
                self.noise_reducer_ratio,
            )));
        }
        if self.pitch_shift_enabled && self.pitch_shift_semitones.abs() > 0.1 {
            effect_chain.add_effect(Box::new(PitchShifter::new(self.pitch_shift_semitones)));
        }
        if self.robot_voice_enabled {
            effect_chain.add_effect(Box::new(RobotVoice::default_robot()));
        }
        if self.autotune_enabled {
            effect_chain.add_effect(Box::new(AutoTune::full()));
        }
        if self.echo_enabled {
            effect_chain.add_effect(Box::new(EchoEffect::default_echo()));
        }
        if self.megaphone_enabled {
            effect_chain.add_effect(Box::new(MegaphoneEffect::default_megaphone()));
        }
        if self.anonymizer_enabled {
            effect_chain.add_effect(Box::new(match self.anonymizer_preset.as_str() {
                "light" => VoiceAnonymizer::light(),
                "heavy" => VoiceAnonymizer::heavy(),
                _ => VoiceAnonymizer::medium(),
            }));
        }
        if self.distorter_enabled {
            effect_chain.add_effect(Box::new(match self.distorter_preset.as_str() {
                "walkie_talkie" => VoiceDistorter::walkie_talkie(),
                "demon" => VoiceDistorter::demon(),
                _ => VoiceDistorter::radio(),
            }));
        }
        if self.snore_detector_enabled {
            effect_chain.add_effect(Box::new(SnoreDetector::default_snore_gate()));
        }
        let effect_chain = Arc::new(Mutex::new(effect_chain));
        let mode = self.mode;

        // Input stream — stamps a timestamp per callback for latency measurement
        let input_stream = input_device
            .build_input_stream(
                &input_config.config(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let _ = ts_producer.try_push(std::time::Instant::now());
                    for &sample in data {
                        let _ = producer.try_push(sample);
                    }
                },
                |err| eprintln!("Input error: {}", err),
                None,
            )
            .map_err(|e| e.to_string())
            .and_then(|stream| stream.play().map(|()| stream).map_err(|e| e.to_string()));
        let input_stream = match input_stream {
            Ok(stream) => Some(stream),
            Err(why) => {
                self.status_message = format!("The input device cannot be opened: {why}");
                return;
            }
        };

        // ── Output stream ───────────────────────────────────────────────
        let mut speaker = None;
        if mode != Mode::Monitor {
            let devices = host.output_devices().ok();
            let device = devices.and_then(|mut devices| devices.nth(self.selected_output));
            let opened = match device {
                Some(device) => voice_path::open_output(&device, sample_rate),
                None => Err("No output device selected".to_string()),
            };
            match opened {
                Ok((stream, out)) => {
                    let _ = stream.play();
                    self._output_stream = Some(stream);
                    speaker = Some(out);
                }
                Err(why) => {
                    self.status_message = why;
                    return;
                }
            }
        }

        // What is said goes to a thread of its own: it takes seconds, and the sound
        // of the microphone has to go on being read.
        if let Ok(mut problem) = self.problem.lock() {
            *problem = None;
        }
        let talk = voices.map(|(stt, tts)| {
            let turns = Turns {
                stt,
                tts,
                agent: (mode == Mode::Agent)
                    .then(|| self.agent.assistant.clone())
                    .flatten(),
                config: self.agent.config.clone(),
                state: pipeline_state.clone(),
                conversation: self.agent_conversation_shared.clone(),
                aliases: self.agent.speaker_aliases.clone(),
                problem: self.problem.clone(),
                effects: effect_chain.clone(),
            };
            turns.in_a_thread()
        });

        // Processing thread
        let process_chain = effect_chain;
        std::thread::spawn(move || {
            let frame_size = (sample_rate as usize) / 50; // 20ms
            let mut frame_buf = Vec::with_capacity(frame_size * channels);

            // What is being said (grows until there is a silence)
            let mut speech_buf: Vec<i16> = Vec::new();
            let mut silence_frames = 0u32;
            let silence_threshold = 25u32; // 25 frames × 20ms = 500ms silence = speech end
            let max_speech_samples = sample_rate as usize * 30; // 30s max
            let mut who = String::new();

            // The voice that waits for the others to stop talking
            let mut voice: Option<Voice> = None;
            let (mut silence_ms, mut waited_ms) = (0u64, 0u64);

            // Accumulate ~1 second for speaker ID (run every 50 frames = 1s)
            let mut speaker_buf: Vec<i16> = Vec::new();
            let mut frame_counter = 0u32;
            // Latency rolling window (last 100 measurements)
            let mut latency_window: Vec<u64> = Vec::with_capacity(100);

            while running.load(Ordering::Relaxed) {
                // Grab the most recent capture timestamp (best-effort)
                let mut capture_ts: Option<std::time::Instant> = None;
                while let Some(ts) = ts_consumer.try_pop() {
                    capture_ts = Some(ts);
                }

                frame_buf.clear();
                let target = frame_size * channels;
                while frame_buf.len() < target {
                    if let Some(s) = consumer.try_pop() {
                        frame_buf.push(s);
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        if !running.load(Ordering::Relaxed) {
                            return;
                        }
                    }
                }

                // Mono mix
                let mono: Vec<f32> = if channels > 1 {
                    frame_buf
                        .chunks(channels)
                        .map(|ch| ch.iter().sum::<f32>() / channels as f32)
                        .collect()
                } else {
                    frame_buf.clone()
                };

                // Convert to i16
                let samples_i16: Vec<i16> = mono
                    .iter()
                    .map(|&s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16)
                    .collect();

                // RMS + peak
                let rms = if mono.is_empty() {
                    0.0
                } else {
                    (mono.iter().map(|&s| s * s).sum::<f32>() / mono.len() as f32).sqrt()
                };
                let peak = mono.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                let db = if rms > 0.0 { 20.0 * rms.log10() } else { -60.0 };
                let is_speech = db > -35.0;

                // Collect samples for enrollment if active
                if enrolling.load(Ordering::Relaxed) {
                    if let Ok(mut buf) = enroll_buf.lock() {
                        buf.extend_from_slice(&samples_i16);
                    }
                }

                // The effects. In Transform they go on the voice that is made.
                let mut detected_snoring = false;
                if matches!(mode, Mode::Passthrough | Mode::Agent) {
                    let mut processed = samples_i16.clone();
                    if let Ok(mut chain) = process_chain.lock() {
                        chain.process_frame(&mut processed, sample_rate);
                        detected_snoring = chain.any_snoring();
                    }
                    if let (Mode::Passthrough, Some(speaker)) = (mode, &mut speaker) {
                        speaker.play_live(&to_f32(&processed));
                    }
                }

                // Accumulate for speaker identification (every ~1 second)
                if is_speech {
                    speaker_buf.extend_from_slice(&samples_i16);
                }
                frame_counter += 1;

                let mut speaker_name = String::new();
                let mut speaker_confidence = 0.0f32;
                let mut diarized_count = 0usize;

                if frame_counter >= 50 && !speaker_buf.is_empty() {
                    if use_diarization {
                        // Diarization: auto-detect distinct speakers
                        if let Ok(mut d) = diarizer.lock() {
                            match d.process(&speaker_buf, sample_rate) {
                                DiarizationResult::Assigned {
                                    label, confidence, ..
                                } => {
                                    speaker_name = label;
                                    speaker_confidence = confidence;
                                }
                                DiarizationResult::NewSpeaker { label, .. } => {
                                    speaker_name = format!("{} (new!)", label);
                                    speaker_confidence = 1.0;
                                }
                                DiarizationResult::Inconclusive => {}
                            }
                            diarized_count = d.speaker_count();
                        }
                    } else {
                        // Identification: match against enrolled profiles
                        if let Ok(mut g) = gate.lock() {
                            match g.identify(&speaker_buf, sample_rate) {
                                SpeakerIdentification::Identified {
                                    name, confidence, ..
                                } => {
                                    speaker_name = name;
                                    speaker_confidence = confidence;
                                }
                                SpeakerIdentification::Unknown { confidence } => {
                                    speaker_name = "Unknown".to_string();
                                    speaker_confidence = confidence;
                                }
                                SpeakerIdentification::NoProfiles => {
                                    speaker_name = "(no profiles enrolled)".to_string();
                                }
                            }
                        }
                    }
                    speaker_buf.clear();
                    frame_counter = 0;
                }

                // ── What is said, and the voice that answers ─────────
                if let (Some((said, voices)), Some(speaker)) = (&talk, &mut speaker) {
                    if !speaker_name.is_empty() {
                        who = speaker_name.clone();
                    }
                    let set = |now| {
                        if let Ok(mut state) = pipeline_state.lock() {
                            *state = now;
                        }
                    };
                    if voice.is_none() {
                        voice = voices.try_recv().ok();
                        (silence_ms, waited_ms) = (0, 0);
                    }
                    let playing = speaker.is_playing();
                    if mode == Mode::Agent && playing {
                        // It would hear itself
                        set(PipelineState::Speaking);
                        speech_buf.clear();
                    } else {
                        if is_speech {
                            silence_ms = 0;
                        } else {
                            silence_ms += 20; // frame duration
                        }
                        waited_ms += 20;
                        // In Transform it is the voice of the one who speaks: no waiting
                        let turn = mode == Mode::Transform
                            || silence_ms >= agent_wait_silence
                            || waited_ms > 15_000;
                        match voice.take() {
                            Some(voice) if turn => speaker.play(&voice.samples, voice.rate),
                            Some(waiting) => {
                                set(PipelineState::WaitingForSilence);
                                voice = Some(waiting);
                            }
                            None => {}
                        }
                        if is_speech && speech_buf.len() < max_speech_samples {
                            speech_buf.extend_from_slice(&samples_i16);
                            silence_frames = 0;
                        } else if !speech_buf.is_empty() {
                            silence_frames += 1;
                        }
                        if !speech_buf.is_empty() && silence_frames >= silence_threshold {
                            silence_frames = 0;
                            let _ = said.send(Said {
                                samples: std::mem::take(&mut speech_buf),
                                rate: sample_rate,
                                speaker: who.clone(),
                            });
                        }
                    }
                }

                // Measure processing latency
                let latency_us = capture_ts
                    .map(|ts| ts.elapsed().as_micros() as u64)
                    .unwrap_or(0);

                if latency_us > 0 {
                    latency_window.push(latency_us);
                    if latency_window.len() > 100 {
                        latency_window.remove(0);
                    }
                }

                let (lat_min, lat_max, lat_avg) = if latency_window.is_empty() {
                    (0, 0, 0)
                } else {
                    let min = *latency_window.iter().min().unwrap_or(&0);
                    let max = *latency_window.iter().max().unwrap_or(&0);
                    let avg = latency_window.iter().sum::<u64>() / latency_window.len() as u64;
                    (min, max, avg)
                };

                // Update shared state
                if let Ok(mut st) = state.lock() {
                    st.rms = rms;
                    st.peak = peak;
                    st.db = db;
                    st.is_speech = is_speech;
                    st.frames_processed += 1;
                    st.latency_us = latency_us;
                    st.latency_min_us = lat_min;
                    st.latency_max_us = lat_max;
                    st.latency_avg_us = lat_avg;
                    st.is_snoring = detected_snoring;
                    if !speaker_name.is_empty() {
                        st.speaker_name = speaker_name;
                        st.speaker_confidence = speaker_confidence;
                    }
                    if diarized_count > 0 {
                        st.diarized_count = diarized_count;
                    }
                }
            }
        });

        self.is_running.store(true, Ordering::Relaxed);
        self._input_stream = input_stream;
        let kind_label = match source.kind {
            DeviceKind::Microphone => "mic",
            DeviceKind::Loopback => "loopback",
        };
        self.status_message = format!(
            "Running: {} [{}] @ {}Hz {}ch",
            input_device.name().unwrap_or_default(),
            kind_label,
            sample_rate,
            channels
        );
    }

    /// The services that write down what is said and say the answer, if the mode needs
    /// them. That one is missing is known before starting, not after speaking to it.
    #[allow(clippy::type_complexity)]
    fn voices(&self) -> Result<Option<(Box<dyn SpeechProvider>, Box<dyn SpeechProvider>)>, String> {
        if !matches!(self.mode, Mode::Agent | Mode::Transform) {
            return Ok(None);
        }
        if self.mode == Mode::Agent && self.agent.assistant.is_none() {
            return Err("initialize the agent first, in the Agent tab".to_string());
        }
        let service = |name: &str| {
            create_speech_provider(name).map_err(|e| format!("{name} cannot be used: {e:#}"))
        };
        let config = &self.agent.config;
        let (stt, tts) = (
            service(&config.stt_provider)?,
            service(&config.tts_provider)?,
        );
        if !stt.supports_stt() {
            return Err(format!("{} does not transcribe", config.stt_provider));
        }
        if !tts.supports_tts() {
            return Err(format!("{} does not speak", config.tts_provider));
        }
        Ok(Some((stt, tts)))
    }

    fn stop_audio(&mut self) {
        self.is_running.store(false, Ordering::Relaxed);
        self._input_stream = None;
        self._output_stream = None;
        // GroupQueue: drop runtime to release resources
        self.group_queue.runtime = None;
        self.group_queue.ptt_held.store(false, Ordering::Relaxed);
        self.group_queue
            .override_held
            .store(false, Ordering::Relaxed);
        self.status_message = "Stopped.".to_string();
        self.save_config();
    }

    /// Dedicated audio pipeline for the GroupQueue mode: mic → VAD → runtime
    /// → mixed output (voice + beacons). Loopback input (if configured) feeds
    /// the decoder for peer detection.
    fn start_audio_group_queue(&mut self) {
        let host = cpal::default_host();

        // Mic input
        let source = match self.input_devices.get(self.selected_input) {
            Some(d) => d.clone(),
            None => {
                self.status_message = "No input device selected".to_string();
                return;
            }
        };
        let input_device = match source.kind {
            DeviceKind::Microphone => host
                .input_devices()
                .ok()
                .and_then(|mut d| d.nth(source.index)),
            DeviceKind::Loopback => host
                .output_devices()
                .ok()
                .and_then(|mut d| d.nth(source.index)),
        };
        let Some(input_device) = input_device else {
            self.status_message = "Input device unavailable".into();
            return;
        };
        let in_cfg = match source.kind {
            DeviceKind::Microphone => input_device.default_input_config(),
            DeviceKind::Loopback => input_device.default_output_config(),
        };
        let Ok(in_cfg) = in_cfg else {
            self.status_message = "No input config".into();
            return;
        };
        let sample_rate = in_cfg.sample_rate().0;
        self.input_rate = sample_rate;
        let channels = in_cfg.channels() as usize;

        // Build runtime
        let runtime_cfg = self.group_queue.build_runtime_config(true, sample_rate);
        let table = self.group_queue.build_table();
        let runtime = Arc::new(Mutex::new(GroupQueueRuntime::new(runtime_cfg, table)));
        self.group_queue.runtime = Some(runtime.clone());

        // Mic ring
        let rb = HeapRb::<f32>::new((sample_rate as usize) * 2);
        let (mut producer, mut consumer) = rb.split();
        let input_stream = input_device
            .build_input_stream(
                &in_cfg.config(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    // Downmix to mono if multi-channel
                    if channels == 1 {
                        for &s in data {
                            let _ = producer.try_push(s);
                        }
                    } else {
                        for frame in data.chunks(channels) {
                            let avg = frame.iter().sum::<f32>() / channels as f32;
                            let _ = producer.try_push(avg);
                        }
                    }
                },
                |err| eprintln!("GroupQueue input error: {}", err),
                None,
            )
            .ok();
        if let Some(ref s) = input_stream {
            let _ = s.play();
        }

        // Output
        let out_device = host
            .output_devices()
            .ok()
            .and_then(|mut d| d.nth(self.selected_output));
        let Some(out_dev) = out_device else {
            self.status_message = "No output device".into();
            return;
        };
        let (output_stream, mut speaker) = match voice_path::open_output(&out_dev, sample_rate) {
            Ok(opened) => opened,
            Err(why) => {
                self.status_message = why;
                return;
            }
        };
        let _ = output_stream.play();

        // Hotkey thread (only starts once; shared flags)
        if !self.group_queue.hotkey_thread_started {
            self.start_hotkey_thread();
            self.group_queue.hotkey_thread_started = true;
        }

        // Processing thread: VAD + runtime tick
        let running = self.is_running.clone();
        let audio_state = self.audio_state.clone();
        let rt = runtime.clone();
        let ptt = self.group_queue.ptt_held.clone();
        let ovr = self.group_queue.override_held.clone();
        let host_client = self.group_queue.host_client.clone();
        let current_slot = SlotId(self.group_queue.effective_slot().min(SlotId::MAX));
        std::thread::spawn(move || {
            let frame_samples = sample_rate as usize / 100; // 10ms
            let tick_samples = sample_rate as usize / 10; // 100ms for tick_output
            let mut vad_buf = Vec::with_capacity(frame_samples);
            let mut tick_out = vec![0.0f32; tick_samples];
            let mut last_tick = std::time::Instant::now();
            let mut last_host_sync = std::time::Instant::now();
            let mut last_known_slot = current_slot;
            while running.load(Ordering::Relaxed) {
                // Poll PTT / Override flags
                {
                    let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
                    g.set_ptt(ptt.load(Ordering::Relaxed));
                    g.set_override(ovr.load(Ordering::Relaxed));
                }

                // Sync priority table from host (every 500ms)
                let now_sync = std::time::Instant::now();
                if let Some(hc) = &host_client {
                    if now_sync.duration_since(last_host_sync)
                        >= std::time::Duration::from_millis(500)
                    {
                        let status = hc.status();
                        if status.connected {
                            if let Some(assigned) = status.my_slot {
                                let new_table = hc.snapshot_table();
                                let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
                                let current_cfg = g.config().clone();
                                // Only reconfigure if slot changed
                                if assigned != last_known_slot {
                                    let mut new_cfg = current_cfg;
                                    new_cfg.my_slot = assigned;
                                    g.reconfigure(new_cfg, new_table);
                                    last_known_slot = assigned;
                                } else {
                                    // Just update the table in place by reconfiguring with same cfg
                                    g.reconfigure(current_cfg, new_table);
                                }
                            }
                        }
                        last_host_sync = now_sync;
                    }
                }

                // Pull mic samples
                while let Some(s) = consumer.try_pop() {
                    vad_buf.push(s);
                    if vad_buf.len() >= frame_samples {
                        // Simple RMS VAD
                        let rms: f32 = (vad_buf.iter().map(|x| x * x).sum::<f32>()
                            / vad_buf.len() as f32)
                            .sqrt();
                        let db = if rms > 1e-6 {
                            20.0 * rms.log10()
                        } else {
                            -80.0
                        };
                        let is_voice = db > -45.0;
                        {
                            let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
                            let now = std::time::Instant::now();
                            if let Some(live) = g.process_mic(&vad_buf, is_voice, now) {
                                // Override-PTT live audio — push directly to output
                                speaker.play_live(&live);
                            }
                        }
                        // Update GUI VU
                        if let Ok(mut st) = audio_state.lock() {
                            st.rms = rms;
                            st.db = db;
                            st.is_speech = is_voice;
                            st.frames_processed += 1;
                        }
                        vad_buf.clear();
                    }
                }

                // Tick output every ~100ms for beacons + player samples
                let now = std::time::Instant::now();
                if now.duration_since(last_tick) >= std::time::Duration::from_millis(100) {
                    {
                        let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
                        g.tick_output(&mut tick_out, now);
                    }
                    speaker.play_live(&tick_out);
                    last_tick = now;
                }

                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });

        self.is_running.store(true, Ordering::Relaxed);
        self._input_stream = input_stream;
        self._output_stream = Some(output_stream);
        self.status_message = format!(
            "GroupQueue running: slot {} · {}Hz (from {} to {})",
            self.group_queue.ui_cfg.my_slot,
            sample_rate,
            input_device.name().unwrap_or_default(),
            out_dev.name().unwrap_or_default()
        );
    }

    /// Spawn a background thread listening for global hotkeys (F9 = PTT,
    /// Shift+F9 = Override PTT). Uses global-hotkey crate which wraps
    /// RegisterHotKey — EAC/BattlEye-safe (no input hooks, no injection).
    fn start_hotkey_thread(&self) {
        let ptt = self.group_queue.ptt_held.clone();
        let ovr = self.group_queue.override_held.clone();
        std::thread::spawn(move || {
            use global_hotkey::{
                hotkey::{Code, HotKey, Modifiers},
                GlobalHotKeyEvent, GlobalHotKeyManager,
            };
            let manager = match GlobalHotKeyManager::new() {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Hotkey manager init failed: {}", e);
                    return;
                }
            };
            let ptt_key = HotKey::new(None, Code::F9);
            let ovr_key = HotKey::new(Some(Modifiers::SHIFT), Code::F9);
            if let Err(e) = manager.register(ptt_key) {
                eprintln!("PTT register failed: {}", e);
            }
            if let Err(e) = manager.register(ovr_key) {
                eprintln!("Override register failed: {}", e);
            }
            let receiver = GlobalHotKeyEvent::receiver();
            loop {
                if let Ok(event) = receiver.recv_timeout(std::time::Duration::from_millis(100)) {
                    let state_pressed = event.state == global_hotkey::HotKeyState::Pressed;
                    if event.id == ptt_key.id() {
                        ptt.store(state_pressed, Ordering::Relaxed);
                    } else if event.id == ovr_key.id() {
                        ovr.store(state_pressed, Ordering::Relaxed);
                    }
                }
            }
        });
    }

    fn refresh_devices(&mut self) {
        let was_probing = self.probes_active;
        self.stop_probes();
        self.input_devices = list_input_devices();
        self.output_devices = list_output_devices();
        if was_probing {
            self.start_probes();
        }
    }

    /// Spawn a small probe stream for every input source so the GUI can show
    /// a live dB meter next to each entry. Uses WASAPI shared mode so it
    /// coexists with the main capture stream.
    fn start_probes(&mut self) {
        self.stop_probes();
        let host = cpal::default_host();
        let levels = self.probe_levels.clone();
        let mut streams = Vec::new();

        for dev in self.input_devices.clone() {
            let key = (dev.kind, dev.index);
            // Open the right host device
            let device = match dev.kind {
                DeviceKind::Microphone => {
                    host.input_devices().ok().and_then(|mut d| d.nth(dev.index))
                }
                DeviceKind::Loopback => host
                    .output_devices()
                    .ok()
                    .and_then(|mut d| d.nth(dev.index)),
            };
            let Some(device) = device else { continue };
            let cfg = match dev.kind {
                DeviceKind::Microphone => device.default_input_config(),
                DeviceKind::Loopback => device.default_output_config(),
            };
            let Ok(cfg) = cfg else { continue };
            let stream_cfg = cfg.config();
            let levels_cb = levels.clone();
            let stream_res = device.build_input_stream(
                &stream_cfg,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if data.is_empty() {
                        return;
                    }
                    // RMS → dB, EMA smoothing
                    let sum_sq: f32 = data.iter().map(|&s| s * s).sum();
                    let rms = (sum_sq / data.len() as f32).sqrt();
                    let db = if rms > 1e-6 {
                        20.0 * rms.log10()
                    } else {
                        -80.0
                    };
                    if let Ok(mut map) = levels_cb.lock() {
                        let entry = map.entry(key).or_insert(-80.0);
                        // Smooth: 70% old, 30% new; peaks snap up quickly
                        *entry = if db > *entry {
                            db
                        } else {
                            *entry * 0.7 + db * 0.3
                        };
                    }
                },
                |_err| {},
                None,
            );
            if let Ok(s) = stream_res {
                let _ = s.play();
                streams.push(s);
            }
        }
        self._probe_streams = streams;
        self.probes_active = true;
    }

    fn stop_probes(&mut self) {
        self._probe_streams.clear();
        self.probes_active = false;
        if let Ok(mut map) = self.probe_levels.lock() {
            map.clear();
        }
    }

    fn start_enrollment(&mut self) {
        if !self.is_running.load(Ordering::Relaxed) {
            self.status_message = "Start audio capture first before enrolling.".to_string();
            return;
        }
        if self.enrollment_name.trim().is_empty() {
            self.status_message = "Enter a name for the speaker first.".to_string();
            return;
        }
        // Clear buffer and start collecting
        if let Ok(mut buf) = self.enrollment_buffer.lock() {
            buf.clear();
        }
        self.is_enrolling.store(true, Ordering::Relaxed);
        self.enrollment_seconds = 0.0;
        self.status_message = format!(
            "Recording voice for '{}'... Speak now!",
            self.enrollment_name
        );

        // Auto-stop after 5 seconds
        let enrolling = self.is_enrolling.clone();
        let enroll_buf = self.enrollment_buffer.clone();
        let gate = self.speaker_gate.clone();
        let name = self.enrollment_name.clone();
        let notice = self.notice.clone();
        let rate = self.input_rate;

        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(5));
            enrolling.store(false, Ordering::Relaxed);

            let samples = if let Ok(buf) = enroll_buf.lock() {
                buf.clone()
            } else {
                Vec::new()
            };

            // A second, at least
            let result = if samples.len() < rate as usize {
                Err("not enough audio captured".to_string())
            } else {
                let mut gate = gate.lock().unwrap_or_else(|e| e.into_inner());
                gate.enroll(&samples, rate, &name, false)
            };
            tell(
                &notice,
                match result {
                    Ok(id) => format!("Enrolled '{name}' (id: {id})"),
                    Err(why) => format!("Enrollment failed: {why}"),
                },
            );
        });
    }

    fn start_model_download(&mut self, model: AudioModelInfo) {
        let model_id = model.id.clone();
        let bytes_downloaded = Arc::new(Mutex::new(0u64));
        let finished = Arc::new(AtomicBool::new(false));
        let notice = self.notice.clone();

        let progress = DownloadProgress {
            model_id: model_id.clone(),
            bytes_downloaded: bytes_downloaded.clone(),
            total_bytes: model.size_bytes,
            finished: finished.clone(),
        };
        self.active_downloads.push(progress);

        let registry_dir = self.model_registry.model_dir().to_string();
        std::thread::spawn(move || {
            let registry = AudioModelRegistry::with_directory(&registry_dir);
            let bd = bytes_downloaded;
            let result = registry.download_model(&model, |downloaded, _total| {
                if let Ok(mut b) = bd.lock() {
                    *b = downloaded;
                }
            });
            tell(
                &notice,
                match result {
                    Ok(path) => format!("{} is in {path}", model.id),
                    Err(why) => format!("{} was not downloaded: {why}", model.id),
                },
            );
            finished.store(true, Ordering::Relaxed);
        });

        self.status_message = format!("Downloading {}...", model_id);
    }

    fn delete_model(&mut self, model: &AudioModelInfo) {
        let path = self.model_registry.model_path(model);
        self.status_message = match std::fs::remove_file(&path) {
            Ok(()) => format!("{} deleted", model.id),
            Err(e) => format!("{} was not deleted: {e}", model.id),
        };
    }

    // ========================================================================
    // UI Panels
    // ========================================================================

    fn render_models_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Audio Models");
        ui.small(format!("Directory: {}", self.model_registry.model_dir()));
        ui.add_space(4.0);

        ui.small("whisper-local reads the model whose path is in WHISPER_MODEL_PATH");
        ui.add_space(4.0);

        // Clean up finished downloads
        self.active_downloads
            .retain(|d| !d.finished.load(Ordering::Relaxed));

        // Model catalog table
        egui::ScrollArea::vertical()
            .max_height(250.0)
            .show(ui, |ui| {
                egui::Grid::new("models_grid")
                    .striped(true)
                    .min_col_width(80.0)
                    .show(ui, |ui| {
                        ui.strong("Status");
                        ui.strong("Name");
                        ui.strong("Category");
                        ui.strong("Size");
                        ui.strong("Action");
                        ui.end_row();

                        // Collect actions to perform after the grid (can't mutate during iteration)
                        let mut to_download: Option<AudioModelInfo> = None;
                        let mut to_delete: Option<AudioModelInfo> = None;

                        for model in self.model_registry.catalog().to_vec() {
                            let status = self.model_registry.model_status(&model);

                            // Check if downloading
                            let downloading = self
                                .active_downloads
                                .iter()
                                .find(|d| d.model_id == model.id);

                            match &status {
                                ModelStatus::Installed { .. } => {
                                    ui.label(
                                        egui::RichText::new("Installed")
                                            .color(egui::Color32::GREEN),
                                    );
                                }
                                ModelStatus::Corrupted { .. } => {
                                    ui.label(
                                        egui::RichText::new("Corrupted!").color(egui::Color32::RED),
                                    );
                                }
                                ModelStatus::NotInstalled => {
                                    if let Some(dl) = downloading {
                                        let bytes =
                                            dl.bytes_downloaded.lock().map(|b| *b).unwrap_or(0);
                                        let pct = if dl.total_bytes > 0 {
                                            (bytes as f32 / dl.total_bytes as f32 * 100.0) as u32
                                        } else {
                                            0
                                        };
                                        ui.label(format!("{}%", pct));
                                    } else {
                                        ui.label("Not installed");
                                    }
                                }
                            }

                            ui.label(&model.name);
                            ui.label(model.category.to_string());
                            ui.label(&model.size_estimate);

                            match &status {
                                ModelStatus::Installed { .. } => {
                                    if ui.small_button("Delete").clicked() {
                                        to_delete = Some(model.clone());
                                    }
                                }
                                ModelStatus::NotInstalled if downloading.is_none() => {
                                    let has_url = !model.url.is_empty();
                                    let btn =
                                        ui.add_enabled(has_url, egui::Button::new("Download"));
                                    if btn.clicked() {
                                        to_download = Some(model.clone());
                                    }
                                    if !has_url {
                                        btn.on_hover_text("No download URL (install manually)");
                                    }
                                }
                                _ => {
                                    ui.label("");
                                }
                            }
                            ui.end_row();
                        }

                        // Apply deferred actions
                        if let Some(m) = to_download {
                            // We'll handle this after the grid
                            self.start_model_download(m);
                        }
                        if let Some(m) = to_delete {
                            self.delete_model(&m);
                        }
                    });
            });
    }

    fn render_speakers_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Speaker Detection");
        ui.add_space(4.0);

        // Mode toggle
        ui.horizontal(|ui| {
            ui.label("Mode:");
            if ui
                .selectable_label(self.use_diarization, "Diarization (auto)")
                .clicked()
            {
                self.use_diarization = true;
            }
            if ui
                .selectable_label(!self.use_diarization, "Identification (enrolled)")
                .clicked()
            {
                self.use_diarization = false;
            }
        });
        ui.small(if self.use_diarization {
            "Auto-detects distinct speakers without enrollment. Labels: Speaker 1, Speaker 2..."
        } else {
            "Identifies speakers by name. Requires enrollment first."
        });
        ui.add_space(4.0);

        if self.use_diarization {
            // Diarization info
            ui.group(|ui| {
                if let Ok(d) = self.diarizer.lock() {
                    ui.label(format!("Distinct speakers detected: {}", d.speaker_count()));
                    if !d.clusters().is_empty() {
                        egui::Grid::new("diarization_grid")
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("Label");
                                ui.strong("Segments");
                                ui.end_row();
                                for cluster in d.clusters() {
                                    ui.label(&cluster.label);
                                    ui.label(format!("{}", cluster.segment_count));
                                    ui.end_row();
                                }
                            });
                    }
                }
                if ui.button("Reset Clusters").clicked() {
                    if let Ok(mut d) = self.diarizer.lock() {
                        d.reset();
                    }
                }
            });

            ui.add_space(8.0);
        }

        if !self.use_diarization {
            // Enrollment section
            ui.group(|ui| {
                ui.label("Enroll New Speaker");
                ui.horizontal(|ui| {
                    ui.label("Name:");
                    ui.text_edit_singleline(&mut self.enrollment_name);
                });

                let is_enrolling = self.is_enrolling.load(Ordering::Relaxed);
                if is_enrolling {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Recording... speak clearly for 5 seconds");
                    });
                } else if ui.button("Record & Enroll (5 seconds)").clicked() {
                    self.start_enrollment();
                }

                ui.small("Speak clearly for 5 seconds. Audio capture must be running.");
            });

            ui.add_space(8.0);

            // Enrolled profiles list
            let mut to_remove: Option<String> = None;
            if let Ok(gate) = self.speaker_gate.lock() {
                let profiles = gate.profiles();
                if profiles.is_empty() {
                    ui.label("No speakers enrolled yet.");
                } else {
                    egui::Grid::new("speakers_grid")
                        .striped(true)
                        .show(ui, |ui| {
                            ui.strong("Name");
                            ui.strong("Owner");
                            ui.strong("Samples");
                            ui.strong("Action");
                            ui.end_row();

                            for profile in profiles {
                                ui.label(&profile.name);
                                ui.label(if profile.is_owner { "Yes" } else { "No" });
                                ui.label(format!("{}", profile.embeddings.len()));
                                if ui.small_button("Remove").clicked() {
                                    to_remove = Some(profile.name.clone());
                                }
                                ui.end_row();
                            }
                        });
                }
            }

            // Deferred remove
            if let Some(name) = to_remove {
                if let Ok(mut gate) = self.speaker_gate.lock() {
                    gate.remove_profile(&name);
                }
            }
        } // end if !self.use_diarization

        ui.add_space(8.0);

        // Live speaker display (both modes)
        ui.separator();
        ui.heading("Live Speaker");
        if let Ok(st) = self.audio_state.lock() {
            if st.speaker_name.is_empty() {
                ui.label("Waiting for speech...");
            } else {
                let color = if st.speaker_name == "Unknown" || st.speaker_name.starts_with('(') {
                    egui::Color32::GRAY
                } else {
                    egui::Color32::from_rgb(100, 255, 100)
                };
                ui.horizontal(|ui| {
                    ui.label("Speaker:");
                    ui.label(
                        egui::RichText::new(&st.speaker_name)
                            .color(color)
                            .size(18.0)
                            .strong(),
                    );
                    if st.speaker_confidence > 0.0 {
                        ui.label(format!("({:.0}%)", st.speaker_confidence * 100.0));
                    }
                });
            }
        }

        // Show known name aliases
        if let Ok(aliases) = self.agent.speaker_aliases.lock() {
            if !aliases.is_empty() {
                ui.add_space(4.0);
                ui.separator();
                ui.label("Known Names:");
                for (label, name) in aliases.iter() {
                    ui.horizontal(|ui| {
                        ui.label(format!("{} = {}", label, name));
                    });
                }
            }
        }
    }

    // ========================================================================
    // Agent Config Panel (bottom tab)
    // ========================================================================

    fn render_group_queue_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Group Queue — Acoustic Priority Protocol");
        ui.small("Coordinate multiple voice clients via inaudible beacons (15.0-16.6 kHz).");
        ui.separator();

        let gq = &mut self.group_queue;

        // Slot + count
        ui.horizontal(|ui| {
            ui.label("Slot count:");
            ui.add(egui::Slider::new(&mut gq.ui_cfg.slot_count, 2..=8));
            ui.label("My slot:");
            egui::ComboBox::from_id_source("gq_my_slot")
                .width(80.0)
                .selected_text(format!("{}", gq.ui_cfg.my_slot))
                .show_ui(ui, |ui| {
                    for s in 0..gq.ui_cfg.slot_count {
                        ui.selectable_value(&mut gq.ui_cfg.my_slot, s, format!("{}", s));
                    }
                });
            if gq.ui_cfg.my_slot >= gq.ui_cfg.slot_count {
                gq.ui_cfg.my_slot = 0;
            }
        });

        // Preset
        ui.horizontal(|ui| {
            ui.label("Preset:");
            egui::ComboBox::from_id_source("gq_preset")
                .width(140.0)
                .selected_text(match gq.ui_cfg.preset {
                    GqPreset::Flat => "Flat",
                    GqPreset::Squad(_) => "Squad",
                    GqPreset::Meeting => "Meeting",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut gq.ui_cfg.preset, GqPreset::Flat, "Flat (all equal)");
                    ui.selectable_value(
                        &mut gq.ui_cfg.preset,
                        GqPreset::Squad(2),
                        "Squad (2 leaders + callouts)",
                    );
                    ui.selectable_value(
                        &mut gq.ui_cfg.preset,
                        GqPreset::Meeting,
                        "Meeting (slot 0 = presenter)",
                    );
                });
            if let GqPreset::Squad(ref mut callouts) = gq.ui_cfg.preset {
                ui.label("callouts:");
                ui.add(egui::Slider::new(callouts, 0..=4));
            }
        });
        // Show my priority + override capability
        let table = gq.build_table();
        let my_slot_id = SlotId(gq.ui_cfg.my_slot.min(SlotId::MAX));
        let my_prio = table.priority_of(my_slot_id);
        let my_override = table.can_override(my_slot_id);
        ui.small(format!(
            "Your priority: P{} {}",
            my_prio.as_u8(),
            if my_override { "· can override" } else { "" }
        ));
        ui.separator();

        // Capture mode
        ui.label("Capture mode:");
        ui.horizontal(|ui| {
            ui.radio_value(&mut gq.ui_cfg.capture_mode, "vad".into(), "VAD")
                .on_hover_text("Auto-record by voice activity; finalize on silence");
            ui.radio_value(&mut gq.ui_cfg.capture_mode, "ptt".into(), "PTT")
                .on_hover_text("Record only while PTT key held (F9)");
            ui.radio_value(
                &mut gq.ui_cfg.capture_mode,
                "override".into(),
                "Override PTT",
            )
            .on_hover_text("Live transmit, bypass queue (requires can_override)");
            ui.radio_value(
                &mut gq.ui_cfg.capture_mode,
                "continuous".into(),
                "Continuous",
            )
            .on_hover_text("Record everything, chunked by max_message_ms");
        });

        // Interrupt policy
        ui.label("When interrupted by higher priority:");
        ui.horizontal(|ui| {
            ui.radio_value(
                &mut gq.ui_cfg.interrupt_policy,
                "hard".into(),
                "Hard (cut now)",
            );
            ui.radio_value(
                &mut gq.ui_cfg.interrupt_policy,
                "soft".into(),
                "Soft (at silence)",
            );
            ui.radio_value(
                &mut gq.ui_cfg.interrupt_policy,
                "finish".into(),
                "Finish (let end)",
            );
        });

        // Resume strategy
        ui.label("Resume interrupted message:");
        ui.horizontal(|ui| {
            ui.radio_value(&mut gq.ui_cfg.resume_strategy, "restart".into(), "Restart");
            ui.radio_value(
                &mut gq.ui_cfg.resume_strategy,
                "continue".into(),
                "Continue",
            );
            ui.radio_value(&mut gq.ui_cfg.resume_strategy, "continue5s".into(), "−5s");
        });

        ui.separator();

        // Timing sliders
        ui.horizontal(|ui| {
            ui.label("Silence timeout:");
            let mut secs = gq.ui_cfg.silence_timeout_ms as f32 / 1000.0;
            if ui
                .add(
                    egui::Slider::new(&mut secs, 0.5..=5.0)
                        .text("s")
                        .fixed_decimals(1),
                )
                .changed()
            {
                gq.ui_cfg.silence_timeout_ms = (secs * 1000.0) as u64;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Max queue size:");
            ui.add(egui::Slider::new(&mut gq.ui_cfg.max_queue, 1..=20));
        });

        ui.separator();

        // Host connection
        ui.heading("Network Host");
        ui.small("Connect to an ai_virtual_mic_host to receive slot assignment + priorities.");
        let gq = &mut self.group_queue;
        ui.horizontal(|ui| {
            ui.label("Host:");
            ui.text_edit_singleline(&mut gq.host_addr_input);
        });
        ui.horizontal(|ui| {
            ui.label("My name:");
            ui.text_edit_singleline(&mut gq.host_display_name);
        });
        let connected = gq
            .host_client
            .as_ref()
            .map(|c| c.status().connected)
            .unwrap_or(false);
        ui.horizontal(|ui| {
            if !connected {
                if ui.button("Connect to host").clicked() {
                    if let Ok(addr) = gq.host_addr_input.parse::<std::net::SocketAddr>() {
                        let client = Arc::new(GroupQueueHostClient::new());
                        client.connect(addr, gq.host_display_name.clone());
                        gq.host_client = Some(client);
                    }
                }
            } else if ui.button("Disconnect").clicked() {
                if let Some(c) = gq.host_client.take() {
                    c.shutdown();
                }
            }
            if let Some(c) = &gq.host_client {
                let status = c.status();
                let label = if status.connected {
                    format!(
                        "✅ slot {} · {}",
                        status.my_slot.map(|s| s.as_u8()).unwrap_or(0),
                        status.preset
                    )
                } else if let Some(err) = &status.error {
                    format!("❌ {}", err)
                } else {
                    "…".into()
                };
                ui.label(label);
            }
        });

        ui.separator();

        // Hotkey info
        ui.small("Hotkeys: F9 = Push-To-Talk, Shift+F9 = Override PTT");
        ui.small("(Uses RegisterHotKey: EAC/BattlEye-safe, no keyboard injection)");

        ui.separator();

        // Status + queue view
        if let Some(rt) = gq.runtime.clone() {
            let rt = rt.lock().unwrap();
            ui.heading("Status");
            ui.label(format!("State: {:?}", rt.status()));
            ui.label(format!("Queue: {} pending", rt.queue_len()));
            ui.separator();
            ui.heading("Peers");
            let peers = rt.peers_snapshot();
            for p in peers {
                let state = if p.transmitting {
                    "transmitting"
                } else if p.connected {
                    "connected"
                } else {
                    "not connected"
                };
                let is_me = p.slot == my_slot_id;
                let me_mark = if is_me { " (YOU)" } else { "" };
                ui.label(format!(
                    "Slot {} · P{} · {}{} · {}",
                    p.slot.as_u8(),
                    p.priority.as_u8(),
                    p.display_name,
                    me_mark,
                    state
                ));
            }
        } else {
            ui.small("(Runtime inactive — switch Mode to 'Group Queue' and Start)");
        }
    }

    fn render_agent_config_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Agent Configuration");

        // Quick presets
        ui.horizontal(|ui| {
            ui.label("Preset:");
            if ui.small_button("Local (Ollama)").clicked() {
                self.agent.config.connection = ConnectionMode::Local;
                self.agent.config.provider = "ollama".to_string();
                self.agent.config.provider_url = "http://localhost:11434".to_string();
                self.agent.config.model = "llama3.2".to_string();
                self.agent.config.stt_provider = "openai".to_string();
                self.agent.config.tts_provider = "piper".to_string();
            }
            if ui.small_button("Cloud (OpenAI)").clicked() {
                self.agent.config.connection = ConnectionMode::DirectProvider;
                self.agent.config.provider = "openai".to_string();
                self.agent.config.model = "gpt-4o-mini".to_string();
                self.agent.config.stt_provider = "openai".to_string();
                self.agent.config.tts_provider = "openai-expressive".to_string();
            }
            if ui.small_button("Remote Node").clicked() {
                self.agent.config.connection = ConnectionMode::RemoteNode;
                self.agent.config.provider_url = "http://localhost:3000".to_string();
                self.agent.config.model = "default".to_string();
            }
        });

        ui.add_space(4.0);

        // Connection mode selector
        ui.horizontal(|ui| {
            ui.label("Connection:");
            for mode in [
                ConnectionMode::Local,
                ConnectionMode::RemoteNode,
                ConnectionMode::DirectProvider,
                ConnectionMode::Custom,
            ] {
                if ui
                    .selectable_label(self.agent.config.connection == mode, mode.label())
                    .clicked()
                {
                    self.agent.config.connection = mode;
                }
            }
        });

        ui.add_space(4.0);

        match self.agent.config.connection {
            ConnectionMode::Local => {
                ui.horizontal(|ui| {
                    ui.label("Provider URL:");
                    ui.text_edit_singleline(&mut self.agent.config.provider_url);
                });
                ui.horizontal(|ui| {
                    ui.label("Model:");
                    ui.text_edit_singleline(&mut self.agent.config.model);
                });
            }
            ConnectionMode::RemoteNode => {
                ui.horizontal(|ui| {
                    ui.label("Node URL:");
                    ui.text_edit_singleline(&mut self.agent.config.provider_url);
                });
                ui.small("Connect to a running ai_assistant_server (OpenAI-compatible API)");
            }
            ConnectionMode::DirectProvider => {
                ui.horizontal(|ui| {
                    ui.label("Provider:");
                    egui::ComboBox::from_id_source("direct_provider")
                        .selected_text(&self.agent.config.provider)
                        .show_ui(ui, |ui| {
                            for p in ["ollama", "openai", "anthropic", "lm-studio", "groq"] {
                                ui.selectable_value(
                                    &mut self.agent.config.provider,
                                    p.to_string(),
                                    p,
                                );
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label("Model:");
                    ui.text_edit_singleline(&mut self.agent.config.model);
                });
                if self.agent.config.provider != "ollama"
                    && self.agent.config.provider != "lm-studio"
                {
                    ui.horizontal(|ui| {
                        ui.label("API Key:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.agent.config.api_key)
                                .password(true),
                        );
                    });
                }
                ui.small("Asks the provider itself, without a node in between");
            }
            ConnectionMode::Custom => {
                ui.horizontal(|ui| {
                    ui.label("URL:");
                    ui.text_edit_singleline(&mut self.agent.config.provider_url);
                });
                ui.horizontal(|ui| {
                    ui.label("API Key:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.agent.config.api_key).password(true),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Model:");
                    ui.text_edit_singleline(&mut self.agent.config.model);
                });
            }
        }

        ui.add_space(4.0);
        ui.separator();

        // STT / TTS / Mood
        ui.horizontal(|ui| {
            ui.label("STT:");
            egui::ComboBox::from_id_source("stt_sel")
                .width(120.0)
                .selected_text(&self.agent.config.stt_provider)
                .show_ui(ui, |ui| {
                    for p in ["openai", "openai+local", "google"] {
                        ui.selectable_value(&mut self.agent.config.stt_provider, p.to_string(), p);
                    }
                    #[cfg(feature = "whisper-local")]
                    ui.selectable_value(
                        &mut self.agent.config.stt_provider,
                        "whisper-local".to_string(),
                        "whisper-local",
                    );
                });

            ui.label("TTS:");
            egui::ComboBox::from_id_source("tts_sel")
                .width(120.0)
                .selected_text(&self.agent.config.tts_provider)
                .show_ui(ui, |ui| {
                    for p in [
                        "piper",
                        "coqui",
                        "openai",
                        "google",
                        "openai-expressive",
                        "elevenlabs",
                    ] {
                        ui.selectable_value(&mut self.agent.config.tts_provider, p.to_string(), p);
                    }
                });

            ui.checkbox(&mut self.agent.config.mood_aware, "Mood-aware")
                .on_hover_text("Tells the model the mood it finds in the words, not in the voice");
        });

        // Agent identity & behavior
        ui.add_space(4.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Agent name:");
            ui.add(
                egui::TextEdit::singleline(&mut self.agent.config.agent_name).desired_width(100.0),
            );
            ui.checkbox(
                &mut self.agent.config.respond_only_when_addressed,
                "Only respond when addressed",
            );
        });
        ui.horizontal(|ui| {
            ui.label("Wait for silence:");
            ui.add(
                egui::Slider::new(&mut self.agent.config.wait_for_silence_ms, 0..=3000)
                    .suffix(" ms"),
            );
            if self.agent.config.wait_for_silence_ms > 0 {
                ui.small("(won't talk over others)");
            }
        });

        // System prompt
        ui.horizontal(|ui| {
            ui.label("System prompt:");
        });
        let name = &self.agent.config.agent_name;
        let default_prompt = format!(
            "You are {}, a voice assistant in a group conversation. \
             Keep responses concise (1-3 sentences) and natural for speech. \
             You can hear who is talking (labeled as Speaker 1, Speaker 2, etc.).",
            if name.is_empty() {
                "a helpful assistant"
            } else {
                name.as_str()
            }
        );
        if self.agent.config.system_prompt.is_empty() {
            self.agent.config.system_prompt = default_prompt;
        }
        ui.add(
            egui::TextEdit::multiline(&mut self.agent.config.system_prompt)
                .desired_rows(2)
                .desired_width(f32::INFINITY),
        );

        ui.add_space(4.0);

        // Initialize / status
        ui.horizontal(|ui| {
            if self.agent.initialized {
                ui.label(egui::RichText::new("Agent initialized").color(egui::Color32::GREEN));
                if ui.button("Reinitialize").clicked() {
                    self.initialize_agent();
                }
            } else if ui
                .button(egui::RichText::new("Initialize Agent").size(16.0))
                .clicked()
            {
                self.initialize_agent();
            }
        });
    }

    // ========================================================================
    // Agent Chat View (central panel when mode==Agent)
    // ========================================================================

    fn render_agent_chat(&mut self, ui: &mut egui::Ui) {
        // Pipeline status bar
        let ps = self
            .agent
            .pipeline_state
            .lock()
            .map(|s| *s)
            .unwrap_or(PipelineState::Idle);

        ui.horizontal(|ui| {
            let steps = [
                ("Listening", PipelineState::Listening),
                ("STT", PipelineState::Transcribing),
                ("LLM", PipelineState::Thinking),
                ("Wait", PipelineState::WaitingForSilence),
                ("TTS", PipelineState::Speaking),
            ];
            for (label, step) in steps {
                let active = ps == step;
                let color = if active {
                    step.color()
                } else {
                    egui::Color32::from_gray(60)
                };
                ui.label(egui::RichText::new(label).color(color).strong());
                if step != PipelineState::Speaking {
                    ui.label(egui::RichText::new("➡").color(egui::Color32::from_gray(80)));
                }
            }
            ui.separator();
            ui.label(egui::RichText::new(ps.label()).color(ps.color()));
        });

        ui.separator();

        if let Ok(problem) = self.problem.lock() {
            if let Some(problem) = problem.as_ref() {
                ui.colored_label(egui::Color32::from_rgb(255, 120, 120), problem);
            }
        }

        // Sync conversation from shared thread state
        if let Ok(conv) = self.agent_conversation_shared.lock() {
            if conv.len() != self.agent.conversation.len() {
                self.agent.conversation = conv.clone();
            }
        }

        // Chat messages
        if self.agent.conversation.is_empty() {
            ui.centered_and_justified(|ui| {
                if !self.agent.initialized {
                    ui.label(
                        egui::RichText::new(
                            "Configure and initialize the agent in the bottom panel",
                        )
                        .color(egui::Color32::GRAY)
                        .size(16.0),
                    );
                } else if !self.is_running.load(Ordering::Relaxed) {
                    ui.label(
                        egui::RichText::new("Agent ready. Click Start to begin listening")
                            .color(egui::Color32::YELLOW)
                            .size(16.0),
                    );
                } else {
                    ui.label(
                        egui::RichText::new("Listening... speak to the agent")
                            .color(egui::Color32::from_rgb(0, 200, 80))
                            .size(16.0),
                    );
                }
            });
        } else {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for msg in &self.agent.conversation {
                        let is_user = msg.role == "user";
                        let bg = if is_user {
                            egui::Color32::from_rgb(40, 50, 70)
                        } else {
                            egui::Color32::from_rgb(30, 45, 30)
                        };

                        egui::Frame::none()
                            .fill(bg)
                            .inner_margin(8.0)
                            .outer_margin(egui::Margin::symmetric(4.0, 2.0))
                            .rounding(6.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    // Speaker / role label
                                    let role_icon = if is_user { "🎤" } else { "💡" };
                                    let speaker_label = if msg.speaker.is_empty() {
                                        if is_user {
                                            "You".to_string()
                                        } else {
                                            "Agent".to_string()
                                        }
                                    } else {
                                        msg.speaker.clone()
                                    };
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} {}",
                                            role_icon, speaker_label
                                        ))
                                        .strong(),
                                    );

                                    // Mood badge
                                    if !msg.mood.is_empty() && msg.mood != "neutral" {
                                        ui.label(
                                            egui::RichText::new(&msg.mood)
                                                .color(msg.mood_color)
                                                .small()
                                                .strong(),
                                        );
                                    }

                                    // Timestamp
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(&msg.timestamp)
                                                    .small()
                                                    .color(egui::Color32::GRAY),
                                            );
                                        },
                                    );
                                });
                                ui.label(&msg.text);
                            });
                    }
                });
        }
    }

    fn config_path(&self) -> String {
        format!(
            "{}/virtual_mic_config.json",
            self.model_registry.model_dir()
        )
    }

    fn save_config(&self) {
        let cfg = serde_json::json!({
            "mode": self.mode,
            "selected_input": self.selected_input,
            "selected_output": self.selected_output,
            "noise_gate_enabled": self.noise_gate_enabled,
            "noise_gate_threshold": self.noise_gate_threshold,
            "agc_enabled": self.agc_enabled,
            "agc_target": self.agc_target,
            "pitch_shift_enabled": self.pitch_shift_enabled,
            "pitch_shift_semitones": self.pitch_shift_semitones,
            "robot_voice_enabled": self.robot_voice_enabled,
            "autotune_enabled": self.autotune_enabled,
            "echo_enabled": self.echo_enabled,
            "megaphone_enabled": self.megaphone_enabled,
            "noise_reducer_enabled": self.noise_reducer_enabled,
            "noise_reducer_ratio": self.noise_reducer_ratio,
            "anonymizer_enabled": self.anonymizer_enabled,
            "anonymizer_preset": self.anonymizer_preset,
            "distorter_enabled": self.distorter_enabled,
            "distorter_preset": self.distorter_preset,
            "snore_detector_enabled": self.snore_detector_enabled,
            "use_diarization": self.use_diarization,
            "agent": self.agent.config,
        });
        let path = self.config_path();
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&cfg) {
            let _ = std::fs::write(&path, json);
        }
    }

    fn load_config(&mut self) {
        let path = self.config_path();
        if let Ok(data) = std::fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&data) {
                if let Some(m) = cfg
                    .get("mode")
                    .and_then(|v| serde_json::from_value::<Mode>(v.clone()).ok())
                {
                    self.mode = m;
                }
                if let Some(v) = cfg.get("selected_input").and_then(|v| v.as_u64()) {
                    self.selected_input = v as usize;
                }
                if let Some(v) = cfg.get("selected_output").and_then(|v| v.as_u64()) {
                    self.selected_output = v as usize;
                }
                if let Some(v) = cfg.get("noise_gate_enabled").and_then(|v| v.as_bool()) {
                    self.noise_gate_enabled = v;
                }
                if let Some(v) = cfg.get("noise_gate_threshold").and_then(|v| v.as_f64()) {
                    self.noise_gate_threshold = v as f32;
                }
                if let Some(v) = cfg.get("agc_enabled").and_then(|v| v.as_bool()) {
                    self.agc_enabled = v;
                }
                if let Some(v) = cfg.get("agc_target").and_then(|v| v.as_f64()) {
                    self.agc_target = v as f32;
                }
                if let Some(v) = cfg.get("pitch_shift_enabled").and_then(|v| v.as_bool()) {
                    self.pitch_shift_enabled = v;
                }
                if let Some(v) = cfg.get("pitch_shift_semitones").and_then(|v| v.as_f64()) {
                    self.pitch_shift_semitones = v as f32;
                }
                if let Some(v) = cfg.get("robot_voice_enabled").and_then(|v| v.as_bool()) {
                    self.robot_voice_enabled = v;
                }
                if let Some(v) = cfg.get("autotune_enabled").and_then(|v| v.as_bool()) {
                    self.autotune_enabled = v;
                }
                if let Some(v) = cfg.get("echo_enabled").and_then(|v| v.as_bool()) {
                    self.echo_enabled = v;
                }
                if let Some(v) = cfg.get("megaphone_enabled").and_then(|v| v.as_bool()) {
                    self.megaphone_enabled = v;
                }
                if let Some(v) = cfg.get("noise_reducer_enabled").and_then(|v| v.as_bool()) {
                    self.noise_reducer_enabled = v;
                }
                if let Some(v) = cfg.get("noise_reducer_ratio").and_then(|v| v.as_f64()) {
                    self.noise_reducer_ratio = v as f32;
                }
                if let Some(v) = cfg.get("anonymizer_enabled").and_then(|v| v.as_bool()) {
                    self.anonymizer_enabled = v;
                }
                if let Some(v) = cfg.get("anonymizer_preset").and_then(|v| v.as_str()) {
                    self.anonymizer_preset = v.to_string();
                }
                if let Some(v) = cfg.get("distorter_enabled").and_then(|v| v.as_bool()) {
                    self.distorter_enabled = v;
                }
                if let Some(v) = cfg.get("distorter_preset").and_then(|v| v.as_str()) {
                    self.distorter_preset = v.to_string();
                }
                if let Some(v) = cfg.get("snore_detector_enabled").and_then(|v| v.as_bool()) {
                    self.snore_detector_enabled = v;
                }
                if let Some(v) = cfg.get("use_diarization").and_then(|v| v.as_bool()) {
                    self.use_diarization = v;
                }
                if let Some(agent_val) = cfg.get("agent") {
                    if let Ok(ac) = serde_json::from_value::<AgentConfig>(agent_val.clone()) {
                        self.agent.config = ac;
                    }
                }
                self.status_message = "Config loaded.".to_string();
            }
        }
    }

    fn initialize_agent(&mut self) {
        let mut assistant = AiAssistant::new();
        let url = self.agent.config.provider_url.clone();

        match self.agent.config.connection {
            ConnectionMode::Local => {
                assistant.config.provider = AiProvider::Ollama;
                assistant.config.ollama_url = url;
                assistant.config.selected_model = self.agent.config.model.clone();
            }
            ConnectionMode::RemoteNode => {
                assistant.config.provider = AiProvider::OpenAICompatible { base_url: url };
                assistant.config.selected_model = self.agent.config.model.clone();
            }
            ConnectionMode::DirectProvider => {
                assistant.config.provider = match self.agent.config.provider.as_str() {
                    "openai" => AiProvider::OpenAI,
                    "anthropic" => AiProvider::Anthropic,
                    "lm-studio" => AiProvider::LMStudio,
                    "groq" => AiProvider::Groq,
                    _ => AiProvider::Ollama,
                };
                assistant.config.selected_model = self.agent.config.model.clone();
                assistant.config.api_key = self.agent.config.api_key.clone();
            }
            ConnectionMode::Custom => {
                assistant.config.provider = AiProvider::OpenAICompatible { base_url: url };
                assistant.config.selected_model = self.agent.config.model.clone();
                assistant.config.api_key = self.agent.config.api_key.clone();
            }
        }

        // Set system prompt
        if !self.agent.config.system_prompt.is_empty() {
            assistant.set_system_prompt(&self.agent.config.system_prompt);
        }

        self.agent.assistant = Some(Arc::new(Mutex::new(assistant)));
        self.agent.initialized = true;
        self.agent.conversation.clear();
        if let Ok(mut conversation) = self.agent_conversation_shared.lock() {
            conversation.clear();
        }
        self.status_message = "Agent initialized. Click Start to begin.".to_string();
        self.save_config();
    }
}

// ============================================================================
// egui rendering
// ============================================================================

impl eframe::App for VirtualMicApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(notice) = self.notice.lock().ok().and_then(|mut n| n.take()) {
            self.status_message = notice;
        }
        if self.is_running.load(Ordering::Relaxed) {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }

        // Top bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("ai_virtual_mic");
                ui.separator();
                ui.label(&self.status_message);
            });
        });

        // Bottom panel — always present so side panel respects its space
        let has_tab = self.bottom_tab.is_some();
        egui::TopBottomPanel::bottom("bottom_panel")
            .resizable(has_tab)
            .min_height(if has_tab { 150.0 } else { 28.0 })
            .default_height(if has_tab { 300.0 } else { 28.0 })
            .show(ctx, |ui| {
                // Tab bar (always visible)
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(self.bottom_tab == Some(BottomTab::Models), "Models")
                        .clicked()
                    {
                        self.bottom_tab = if self.bottom_tab == Some(BottomTab::Models) {
                            None
                        } else {
                            Some(BottomTab::Models)
                        };
                    }
                    if ui
                        .selectable_label(self.bottom_tab == Some(BottomTab::Speakers), "Speakers")
                        .clicked()
                    {
                        self.bottom_tab = if self.bottom_tab == Some(BottomTab::Speakers) {
                            None
                        } else {
                            Some(BottomTab::Speakers)
                        };
                    }
                    if ui
                        .selectable_label(self.bottom_tab == Some(BottomTab::AgentConfig), "Agent")
                        .clicked()
                    {
                        self.bottom_tab = if self.bottom_tab == Some(BottomTab::AgentConfig) {
                            None
                        } else {
                            Some(BottomTab::AgentConfig)
                        };
                    }
                    if ui
                        .selectable_label(
                            self.bottom_tab == Some(BottomTab::GroupQueue),
                            "Group Queue",
                        )
                        .clicked()
                    {
                        self.bottom_tab = if self.bottom_tab == Some(BottomTab::GroupQueue) {
                            None
                        } else {
                            Some(BottomTab::GroupQueue)
                        };
                    }
                    if has_tab {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Close").clicked() {
                                self.bottom_tab = None;
                            }
                        });
                    }
                });

                if has_tab {
                    ui.separator();
                    egui::ScrollArea::vertical().show(ui, |ui| match self.bottom_tab {
                        Some(BottomTab::Models) => self.render_models_panel(ui),
                        Some(BottomTab::Speakers) => self.render_speakers_panel(ui),
                        Some(BottomTab::AgentConfig) => self.render_agent_config_panel(ui),
                        Some(BottomTab::GroupQueue) => self.render_group_queue_panel(ui),
                        None => {}
                    });
                }
            });

        // Left panel — controls
        egui::SidePanel::left("controls")
            .min_width(280.0)
            .show(ctx, |ui| {
                // Longer than the window: without this it is drawn over the panel below
                let controls = egui::ScrollArea::vertical().auto_shrink([false, true]);
                controls.show(ui, |ui| {
                ui.add_space(8.0);

                // Mode selector
                ui.heading("Mode");
                for &mode in Mode::all() {
                    if ui
                        .selectable_label(self.mode == mode, mode.label())
                        .clicked()
                    {
                        self.mode = mode;
                        // Where the services of both are chosen
                        if matches!(mode, Mode::Agent | Mode::Transform) {
                            self.bottom_tab = Some(BottomTab::AgentConfig);
                        }
                    }
                }
                ui.small(self.mode.description());
                ui.add_space(8.0);

                // Preset
                if ui
                    .button("Discord AI Mode")
                    .on_hover_text(
                        "Auto-detect virtual audio devices and configure:\n\
                 - Input: VoiceMeeter Output / VB-Cable Output (captures Discord Web)\n\
                 - Output: VoiceMeeter Aux Input / VB-Cable B Input (AI voice)\n\
                 - Mode: Agent + Diarization\n\n\
                 Requires VoiceMeeter Banana (free) or VB-Cable A+B",
                    )
                    .clicked()
                {
                    self.refresh_devices();
                    self.apply_discord_preset();
                }

                ui.add_space(8.0);
                ui.separator();

                // Devices
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.heading("Input Device");
                    let probe_btn = if self.probes_active {
                        "🔊 Hide levels"
                    } else {
                        "🔊 Show levels"
                    };
                    if ui
                        .small_button(probe_btn)
                        .on_hover_text(
                            "Live dB meter next to each source. Lets you see which \
                         device is receiving the sound you want to hook into.",
                        )
                        .clicked()
                    {
                        if self.probes_active {
                            self.stop_probes();
                        } else {
                            self.start_probes();
                        }
                    }
                });
                // Snapshot levels once per frame for stable rendering
                let levels_snapshot: std::collections::HashMap<(DeviceKind, usize), f32> =
                    if self.probes_active {
                        self.probe_levels
                            .lock()
                            .map(|m| m.clone())
                            .unwrap_or_default()
                    } else {
                        std::collections::HashMap::new()
                    };
                let fmt_level = |dev: &DeviceInfo,
                                 levels: &std::collections::HashMap<(DeviceKind, usize), f32>|
                 -> String {
                    if let Some(&db) = levels.get(&(dev.kind, dev.index)) {
                        // Compact 10-cell bar, -60dB..0dB
                        let n = (((db + 60.0) / 60.0).clamp(0.0, 1.0) * 10.0) as usize;
                        let bar: String = (0..10).map(|i| if i < n { '▪' } else { '▫' }).collect();
                        format!("  {} {:>5.1}dB", bar, db)
                    } else {
                        String::new()
                    }
                };
                egui::ComboBox::from_id_source("input_dev")
                    .width(360.0)
                    .selected_text(
                        self.input_devices
                            .get(self.selected_input)
                            .map(|d| {
                                let icon = if d.kind == DeviceKind::Loopback {
                                    "🔊"
                                } else {
                                    "🎤"
                                };
                                let lvl = fmt_level(d, &levels_snapshot);
                                format!("{} {} ({}){}", icon, d.name, d.config_desc, lvl)
                            })
                            .unwrap_or_else(|| "None".to_string()),
                    )
                    .show_ui(ui, |ui| {
                        // Group: microphones first, then loopback sources with a separator.
                        let mut shown_loopback_header = false;
                        for (i, dev) in self.input_devices.iter().enumerate() {
                            if dev.kind == DeviceKind::Loopback && !shown_loopback_header {
                                ui.separator();
                                ui.small("Capture what plays on a speaker (WASAPI loopback):");
                                shown_loopback_header = true;
                            }
                            let icon = if dev.kind == DeviceKind::Loopback {
                                "🔊"
                            } else {
                                "🎤"
                            };
                            let lvl = fmt_level(dev, &levels_snapshot);
                            ui.selectable_value(
                                &mut self.selected_input,
                                i,
                                format!("{} {} ({}){}", icon, dev.name, dev.config_desc, lvl),
                            );
                        }
                    })
                    .response
                    .on_hover_text(
                        "Microphones capture from a physical input.\n\
                     Loopback (🔊) captures the audio being played on a speaker — useful for \
                     recording system sound, routing a virtual cable, or piping other apps \
                     through the effect chain.",
                    );
                // Repaint fast while probes are active so meters update smoothly
                if self.probes_active {
                    ctx.request_repaint_after(std::time::Duration::from_millis(80));
                }

                ui.add_space(4.0);
                ui.heading("Output Device");
                egui::ComboBox::from_id_source("output_dev")
                    .width(250.0)
                    .selected_text(
                        self.output_devices
                            .get(self.selected_output)
                            .map(|d| format!("{} ({})", d.name, d.config_desc))
                            .unwrap_or_else(|| "None".to_string()),
                    )
                    .show_ui(ui, |ui| {
                        for (i, dev) in self.output_devices.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.selected_output,
                                i,
                                format!("{} ({})", dev.name, dev.config_desc),
                            );
                        }
                    });

                if ui.button("Refresh Devices").clicked() {
                    self.refresh_devices();
                }

                ui.add_space(12.0);
                ui.separator();

                // Start / Stop
                ui.add_space(8.0);
                let running = self.is_running.load(Ordering::Relaxed);
                if running {
                    if ui
                        .button(
                            egui::RichText::new("Stop")
                                .color(egui::Color32::RED)
                                .size(18.0),
                        )
                        .clicked()
                    {
                        self.stop_audio();
                    }
                } else if ui
                    .button(
                        egui::RichText::new("Start")
                            .color(egui::Color32::GREEN)
                            .size(18.0),
                    )
                    .clicked()
                {
                    self.start_audio();
                }

                ui.add_space(12.0);
                ui.separator();

                // Effects
                ui.add_space(8.0);
                ui.heading("Effects Chain");
                ui.checkbox(&mut self.noise_gate_enabled, "Noise Gate");
                if self.noise_gate_enabled {
                    ui.add(
                        egui::Slider::new(&mut self.noise_gate_threshold, -80.0..=-20.0)
                            .text("Threshold dB"),
                    );
                }
                ui.checkbox(&mut self.agc_enabled, "Auto Gain Control");
                if self.agc_enabled {
                    ui.add(egui::Slider::new(&mut self.agc_target, -30.0..=-6.0).text("Target dB"));
                }
                ui.checkbox(&mut self.noise_reducer_enabled, "Industrial Noise Reducer");
                if self.noise_reducer_enabled {
                    ui.add(
                        egui::Slider::new(&mut self.noise_reducer_ratio, 0.3..=0.9)
                            .text("Voice/Noise ratio"),
                    );
                }
                ui.separator();
                ui.small("Creative Effects:");
                ui.checkbox(&mut self.pitch_shift_enabled, "Pitch Shift");
                if self.pitch_shift_enabled {
                    ui.add(
                        egui::Slider::new(&mut self.pitch_shift_semitones, -12.0..=12.0)
                            .text("Semitones"),
                    );
                    ui.horizontal(|ui| {
                        if ui.small_button("Helium").clicked() {
                            self.pitch_shift_semitones = 12.0;
                        }
                        if ui.small_button("Chipmunk").clicked() {
                            self.pitch_shift_semitones = 7.0;
                        }
                        if ui.small_button("Vader").clicked() {
                            self.pitch_shift_semitones = -8.0;
                        }
                        if ui.small_button("Deep").clicked() {
                            self.pitch_shift_semitones = -12.0;
                        }
                    });
                }
                ui.checkbox(&mut self.robot_voice_enabled, "Robot Voice");
                ui.checkbox(&mut self.autotune_enabled, "AutoTune");
                ui.checkbox(&mut self.echo_enabled, "Echo");
                ui.checkbox(&mut self.megaphone_enabled, "Megaphone");
                ui.separator();
                ui.small("Voice Disguise:");
                ui.checkbox(&mut self.anonymizer_enabled, "Voice Anonymizer");
                if self.anonymizer_enabled {
                    ui.horizontal(|ui| {
                        if ui.small_button("Light").clicked() { self.anonymizer_preset = "light".into(); }
                        if ui.small_button("Medium").clicked() { self.anonymizer_preset = "medium".into(); }
                        if ui.small_button("Heavy").clicked() { self.anonymizer_preset = "heavy".into(); }
                    });
                    ui.small(format!("  Preset: {}", self.anonymizer_preset));
                }
                ui.checkbox(&mut self.distorter_enabled, "Voice Distorter");
                if self.distorter_enabled {
                    ui.horizontal(|ui| {
                        if ui.small_button("Radio").clicked() { self.distorter_preset = "radio".into(); }
                        if ui.small_button("Walkie-Talkie").clicked() { self.distorter_preset = "walkie_talkie".into(); }
                        if ui.small_button("Demon").clicked() { self.distorter_preset = "demon".into(); }
                    });
                    ui.small(format!("  Preset: {}", self.distorter_preset));
                }
                ui.separator();
                ui.small("Sleep:");
                ui.checkbox(&mut self.snore_detector_enabled, "Snore Detector (-30dB)")
                    .on_hover_text("Detects periodic low-frequency breathing patterns (snoring)\nand silences them. Perfect for sleeping near an open mic.");
                });
            });

        // Central panel — VU meter + visualization (or Agent chat)
        egui::CentralPanel::default().show(ctx, |ui| {
            let state = self.audio_state.lock().unwrap_or_else(|e| e.into_inner());

            if self.mode == Mode::Agent {
                // Compact VU + speaker on one line
                ui.horizontal(|ui| {
                    let db_n = ((state.db + 60.0) / 60.0).clamp(0.0, 1.0);
                    let color = if state.db > -6.0 {
                        egui::Color32::RED
                    } else if state.db > -20.0 {
                        egui::Color32::YELLOW
                    } else {
                        egui::Color32::from_rgb(0, 200, 80)
                    };
                    let (r, _) =
                        ui.allocate_exact_size(egui::vec2(120.0, 14.0), egui::Sense::hover());
                    ui.painter()
                        .rect_filled(r, 2.0, egui::Color32::from_gray(30));
                    ui.painter().rect_filled(
                        egui::Rect::from_min_size(r.min, egui::vec2(db_n * 120.0, 14.0)),
                        2.0,
                        color,
                    );
                    ui.label(
                        egui::RichText::new(format!("{:.0}dB", state.db))
                            .monospace()
                            .small(),
                    );

                    if state.is_snoring {
                        ui.separator();
                        ui.label(
                            egui::RichText::new("💤 Snoring detected")
                                .color(egui::Color32::from_rgb(150, 120, 255))
                                .small(),
                        );
                    }

                    if !state.speaker_name.is_empty() && !state.speaker_name.starts_with('(') {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(&state.speaker_name)
                                .color(egui::Color32::from_rgb(100, 255, 100))
                                .small(),
                        );
                    }

                    if state.latency_avg_us > 0 {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format_latency(state.latency_avg_us))
                                .monospace()
                                .small(),
                        );
                    }
                });
                ui.separator();

                drop(state); // release lock before rendering chat
                self.render_agent_chat(ui);
                return;
            }

            ui.add_space(16.0);
            ui.heading("Audio Levels");
            ui.add_space(8.0);

            // VU meter bar
            let available_width = ui.available_width() - 20.0;
            let db_normalized = ((state.db + 60.0) / 60.0).clamp(0.0, 1.0);
            let bar_width = db_normalized * available_width;

            let (rect, _) =
                ui.allocate_exact_size(egui::vec2(available_width, 30.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, 4.0, egui::Color32::from_gray(40));

            let color = if state.db > -6.0 {
                egui::Color32::RED
            } else if state.db > -20.0 {
                egui::Color32::YELLOW
            } else {
                egui::Color32::from_rgb(0, 200, 80)
            };
            let bar_rect = egui::Rect::from_min_size(rect.min, egui::vec2(bar_width, 30.0));
            ui.painter().rect_filled(bar_rect, 4.0, color);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!("{:.1} dB", state.db),
                egui::FontId::monospace(16.0),
                egui::Color32::WHITE,
            );

            ui.add_space(12.0);

            let peak_db = if state.peak > 0.0 {
                20.0 * state.peak.log10()
            } else {
                -60.0
            };
            ui.horizontal(|ui| {
                ui.label("RMS:");
                ui.monospace(format!("{:.1} dB", state.db));
                ui.separator();
                ui.label("Peak:");
                ui.monospace(format!("{:.1} dB", peak_db));
                ui.separator();
                ui.label("Frames:");
                ui.monospace(format!("{}", state.frames_processed));
            });

            ui.add_space(8.0);

            // Latency display
            ui.heading("Latency");
            ui.horizontal(|ui| {
                let lat_color = if state.latency_avg_us < 5000 {
                    egui::Color32::from_rgb(0, 200, 80) // green < 5ms
                } else if state.latency_avg_us < 20000 {
                    egui::Color32::YELLOW // yellow < 20ms
                } else {
                    egui::Color32::RED // red >= 20ms
                };

                ui.label("Current:");
                ui.label(
                    egui::RichText::new(format_latency(state.latency_us))
                        .color(lat_color)
                        .monospace(),
                );
                ui.separator();
                ui.label("Avg:");
                ui.label(
                    egui::RichText::new(format_latency(state.latency_avg_us))
                        .color(lat_color)
                        .monospace(),
                );
                ui.separator();
                ui.label("Min:");
                ui.monospace(format_latency(state.latency_min_us));
                ui.separator();
                ui.label("Max:");
                ui.monospace(format_latency(state.latency_max_us));
            });

            // Latency bar (target: 20ms frame budget)
            let budget_ms = 20.0f32;
            let actual_ms = state.latency_avg_us as f32 / 1000.0;
            let bar_pct = (actual_ms / budget_ms).clamp(0.0, 2.0) / 2.0; // 0-100% maps to 0-40ms
            let bar_w = bar_pct * (ui.available_width() - 20.0);

            let (bar_rect, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width() - 20.0, 12.0),
                egui::Sense::hover(),
            );
            ui.painter()
                .rect_filled(bar_rect, 2.0, egui::Color32::from_gray(30));

            // Budget marker at 50% (= 20ms)
            let budget_x = bar_rect.min.x + bar_rect.width() * 0.5;
            ui.painter().line_segment(
                [
                    egui::pos2(budget_x, bar_rect.min.y),
                    egui::pos2(budget_x, bar_rect.max.y),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(120)),
            );

            let lat_bar_color = if actual_ms < budget_ms * 0.5 {
                egui::Color32::from_rgb(0, 200, 80)
            } else if actual_ms < budget_ms {
                egui::Color32::YELLOW
            } else {
                egui::Color32::RED
            };
            let filled = egui::Rect::from_min_size(bar_rect.min, egui::vec2(bar_w, 12.0));
            ui.painter().rect_filled(filled, 2.0, lat_bar_color);

            ui.small(format!(
                "Budget: {:.0}ms per frame | Bar: 0-40ms range",
                budget_ms
            ));

            ui.add_space(8.0);

            // Speech + speaker indicator
            ui.horizontal(|ui| {
                if state.is_speech {
                    ui.label(
                        egui::RichText::new("SPEECH")
                            .color(egui::Color32::GREEN)
                            .size(16.0)
                            .strong(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new("Silence")
                            .color(egui::Color32::GRAY)
                            .size(14.0),
                    );
                }

                if !state.speaker_name.is_empty() && state.speaker_name != "(no profiles enrolled)"
                {
                    ui.separator();
                    let speaker_color = if state.speaker_name == "Unknown" {
                        egui::Color32::YELLOW
                    } else {
                        egui::Color32::from_rgb(100, 255, 100)
                    };
                    ui.label(
                        egui::RichText::new(format!("Speaker: {}", state.speaker_name))
                            .color(speaker_color)
                            .size(16.0)
                            .strong(),
                    );
                    if state.speaker_confidence > 0.0 {
                        ui.label(format!("({:.0}%)", state.speaker_confidence * 100.0));
                    }
                }
            });

            ui.add_space(20.0);
            ui.separator();
            ui.add_space(8.0);

            // Mode info
            ui.heading(format!("Mode: {}", self.mode.label()));
            ui.label(self.mode.description());

            let problem = self.problem.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(problem) = problem.as_ref() {
                ui.add_space(8.0);
                ui.colored_label(egui::Color32::from_rgb(255, 120, 120), problem);
            }
        });
    }
}

// ============================================================================
// Main
// ============================================================================

/// Format microseconds as human-readable latency.
fn format_latency(us: u64) -> String {
    if us == 0 || us == u64::MAX {
        return "--".to_string();
    }
    if us < 1000 {
        format!("{}us", us)
    } else if us < 1_000_000 {
        format!("{:.1}ms", us as f64 / 1000.0)
    } else {
        format!("{:.2}s", us as f64 / 1_000_000.0)
    }
}

/// Generate a 64x64 RGBA icon: gradient circle with a microphone silhouette.
fn generate_app_icon() -> egui::IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];

    let center = size as f32 / 2.0;
    let radius = center - 2.0;

    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = (y * size + x) * 4;

            if dist <= radius {
                // Gradient background: deep blue to purple
                let t = dy / (size as f32); // -0.5 to 0.5
                let r = (40.0 + t * 60.0).clamp(0.0, 255.0) as u8;
                let g = (20.0 + t * 30.0).clamp(0.0, 255.0) as u8;
                let b = (120.0 + t * 80.0).clamp(0.0, 255.0) as u8;

                // Microphone shape: vertical rectangle + rounded top
                let mic_x = (x as f32 - center).abs();
                let mic_y = y as f32 - center;
                let mic_w = 8.0;
                let mic_top = -18.0;
                let mic_bot = 6.0;
                let mic_round_r = 8.0;

                let is_mic_body = mic_x < mic_w && mic_y > mic_top && mic_y < mic_bot;
                let is_mic_top = mic_x < mic_round_r
                    && (mic_x * mic_x + (mic_y - mic_top) * (mic_y - mic_top))
                        < mic_round_r * mic_round_r
                    && mic_y < mic_top;
                // Stand: thin line below mic
                let is_stand = mic_x < 2.0 && mic_y >= mic_bot && mic_y < mic_bot + 10.0;
                // Base: horizontal line
                let is_base = mic_x < 10.0 && mic_y >= mic_bot + 8.0 && mic_y < mic_bot + 11.0;

                if is_mic_body || is_mic_top || is_stand || is_base {
                    // White microphone
                    rgba[idx] = 240;
                    rgba[idx + 1] = 240;
                    rgba[idx + 2] = 250;
                    rgba[idx + 3] = 255;
                } else {
                    rgba[idx] = r;
                    rgba[idx + 1] = g;
                    rgba[idx + 2] = b;
                    // Soft edge
                    let edge = ((radius - dist) * 4.0).clamp(0.0, 255.0) as u8;
                    rgba[idx + 3] = edge;
                }
            }
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

fn main() -> Result<(), eframe::Error> {
    let icon = generate_app_icon();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 650.0])
            .with_min_inner_size([700.0, 450.0])
            .with_title("ai_virtual_mic")
            .with_icon(std::sync::Arc::new(icon)),
        ..Default::default()
    };

    eframe::run_native(
        "ai_virtual_mic",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Box::new(VirtualMicApp::new())
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_intro_multibyte_no_panic() {
        // Regression: `İ` grows a byte under lowercasing, so the offset found in
        // the lowercased copy was too large; slicing the ORIGINAL transcript then
        // landed mid-char and panicked. In "İ my name is é" the old code sliced
        // byte 15, which is inside the trailing `é`.
        let _ = extract_self_introduction("İ my name is é");
        let _ = extract_self_introduction("ﬀ me llamo José");
        let _ = extract_self_introduction("İ call me ñ");
    }
}
