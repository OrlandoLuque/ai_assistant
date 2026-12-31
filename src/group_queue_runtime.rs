//! GroupQueueRuntime — integrated driver for the acoustic priority protocol.
//!
//! Wraps the components from [`crate::audio_priority_protocol`] into a single
//! tickable runtime that fits inside an audio pipeline callback. Callers feed
//! it chunks of:
//!
//! - **Local mic samples** + VAD decision → builds outbound messages.
//! - **Loopback samples** (Discord / voice-chat output) → detects remote beacons.
//!
//! And pulls back:
//!
//! - **Output samples** — mixed player audio + beacon pulses, ready to feed the
//!   virtual mic / speaker output.
//!
//! This keeps the GUI / audio thread code simple: one struct, one tick, done.

use crate::audio_priority_protocol::*;
use std::time::{Duration, Instant};

/// Capture mode — how the user produces messages.
///
/// Defined in [`crate::audio_priority_protocol`], the module this one wraps.
/// It used to be declared here too, with the same four variants — and the
/// `use crate::audio_priority_protocol::*;` above is **how that survived**: the
/// glob brought the protocol's type into scope and this local declaration
/// shadowed it, silently, with no warning from anywhere. The protocol owns the
/// vocabulary; this module owns the runtime that drives it (N133).
pub use crate::audio_priority_protocol::CaptureMode;

/// High-level status exposed to the GUI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeStatus {
    /// Group-queue disabled.
    Disabled,
    /// Enabled, no activity.
    Idle,
    /// Actively recording user voice.
    Recording,
    /// Have queued messages, waiting for the floor to clear.
    Waiting { queued: usize },
    /// Transmitting a queued message.
    Transmitting { queued: usize },
    /// Override PTT active — live transmission bypassing the queue.
    Overriding,
    /// Transmission interrupted by higher-priority speaker.
    Interrupted { queued: usize },
}

/// Runtime configuration — mirrors GUI controls. Safe to snapshot & mutate.
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub enabled: bool,
    pub my_slot: SlotId,
    pub capture_mode: CaptureMode,
    pub interrupt_policy: InterruptPolicy,
    pub resume_strategy: ResumeStrategy,
    pub protocol: ProtocolConfig,
}

with_setters!(RuntimeConfig {
    with_enabled -> enabled: bool,
    with_my_slot -> my_slot: SlotId,
    with_capture_mode -> capture_mode: CaptureMode,
    with_interrupt_policy -> interrupt_policy: InterruptPolicy,
    with_resume_strategy -> resume_strategy: ResumeStrategy,
    with_protocol -> protocol: ProtocolConfig,
});

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            my_slot: SlotId(0),
            capture_mode: CaptureMode::Vad,
            interrupt_policy: InterruptPolicy::Soft,
            resume_strategy: ResumeStrategy::Continue5s,
            protocol: ProtocolConfig::default(),
        }
    }
}

/// Snapshot of peer state for GUI rendering.
#[derive(Clone, Debug)]
pub struct PeerSnapshot {
    pub slot: SlotId,
    pub priority: Priority,
    pub display_name: String,
    pub connected: bool,
    pub transmitting: bool,
}

/// All the runtime state the integrated protocol needs.
pub struct GroupQueueRuntime {
    config: RuntimeConfig,
    table: PriorityTable,
    scheduler: BeaconScheduler,
    encoder: ToneEncoder,
    decoder: ToneDecoder,
    monitor: FloorMonitor,
    recorder: MessageRecorder,
    queue: MessageQueue,
    player: MessagePlayer,

    status: RuntimeStatus,
    ptt_held: bool,
    override_held: bool,
    /// Since when our beacon says that a message is about to start.
    announced: Option<Instant>,
    /// Instant the runtime started, used for startup jitter.
    started_at: Instant,
    /// Our random offset (0..jitter_max_ms) applied before first beacon.
    jitter_offset_ms: u64,
    /// Window of loopback samples being accumulated for the decoder.
    decoder_accum: Vec<f32>,
}

impl GroupQueueRuntime {
    pub fn new(config: RuntimeConfig, table: PriorityTable) -> Self {
        let encoder = ToneEncoder::new(config.protocol.sample_rate);
        let decoder = ToneDecoder::new(&config.protocol);
        let monitor = FloorMonitor::new(config.protocol.clone());
        let scheduler = BeaconScheduler::new(config.protocol.clone(), config.my_slot);
        let recorder = MessageRecorder::new(&config.protocol);
        let queue = MessageQueue::new(config.protocol.max_queue);
        let player = MessagePlayer::new(
            config.interrupt_policy,
            config.resume_strategy,
            &config.protocol,
        );
        // Jitter offset based on slot id (deterministic) so restarts don't
        // keep producing different values, but distinct slots avoid collisions.
        let jitter_offset_ms =
            (config.my_slot.as_u8() as u64 * 137) % config.protocol.jitter_max_ms.max(1);
        Self {
            config,
            table,
            scheduler,
            encoder,
            decoder,
            monitor,
            recorder,
            queue,
            player,
            status: RuntimeStatus::Disabled,
            ptt_held: false,
            override_held: false,
            announced: None,
            started_at: Instant::now(),
            jitter_offset_ms,
            decoder_accum: Vec::new(),
        }
    }

    /// Replace config (slot, mode, policy, etc.). Rebuilds anything affected.
    pub fn reconfigure(&mut self, new_config: RuntimeConfig, table: PriorityTable) {
        let slot_changed = new_config.my_slot != self.config.my_slot;
        let protocol_changed = new_config.protocol.sample_rate != self.config.protocol.sample_rate
            || new_config.protocol.slot_count != self.config.protocol.slot_count
            || new_config.protocol.window_size != self.config.protocol.window_size
            || new_config.protocol.base_freq_hz != self.config.protocol.base_freq_hz;
        if protocol_changed {
            self.decoder = ToneDecoder::new(&new_config.protocol);
            self.monitor = FloorMonitor::new(new_config.protocol.clone());
            self.encoder.reset();
        }
        if slot_changed || protocol_changed {
            self.scheduler = BeaconScheduler::new(new_config.protocol.clone(), new_config.my_slot);
        }
        let silence_changed = new_config.protocol.silence_timeout_ms
            != self.config.protocol.silence_timeout_ms
            || new_config.protocol.min_message_ms != self.config.protocol.min_message_ms
            || new_config.protocol.max_message_ms != self.config.protocol.max_message_ms;
        if silence_changed || protocol_changed {
            self.recorder = MessageRecorder::new(&new_config.protocol);
        }
        let player_changed = new_config.interrupt_policy != self.config.interrupt_policy
            || new_config.resume_strategy != self.config.resume_strategy;
        if player_changed || protocol_changed {
            self.player = MessagePlayer::new(
                new_config.interrupt_policy,
                new_config.resume_strategy,
                &new_config.protocol,
            );
        }
        self.config = new_config;
        self.table = table;
        if !self.config.enabled {
            self.status = RuntimeStatus::Disabled;
        } else if self.status == RuntimeStatus::Disabled {
            self.status = RuntimeStatus::Idle;
        }
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }
    pub fn status(&self) -> &RuntimeStatus {
        &self.status
    }
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// User pressed/released the PTT key.
    pub fn set_ptt(&mut self, held: bool) {
        self.ptt_held = held;
        if self.config.capture_mode == CaptureMode::PushToTalk
            && !held
            && self.recorder.is_recording()
        {
            // Finalize on release
            if let Some(msg) = self.recorder.finalize(Instant::now()) {
                let _ = self.queue.push(msg);
            }
        }
    }

    /// User pressed/released the Override PTT key.
    pub fn set_override(&mut self, held: bool) {
        // Only authorized slots can actually override
        let allowed = self.table.can_override(self.config.my_slot);
        self.override_held = held && allowed;
        self.scheduler.set_override(self.override_held);
        self.withdraw();
        if self.override_held {
            self.status = RuntimeStatus::Overriding;
        } else if self.player.is_playing() {
            // Return to regular state after override released
            self.status = RuntimeStatus::Transmitting {
                queued: self.queue.len(),
            };
        } else {
            self.status = if self.queue.is_empty() {
                RuntimeStatus::Idle
            } else {
                RuntimeStatus::Waiting {
                    queued: self.queue.len(),
                }
            };
        }
    }

    /// Cancel the current message recording in progress.
    pub fn cancel_recording(&mut self) {
        self.recorder.cancel();
    }

    /// Drop the messages that wait, and the one that was cut and waits to go on.
    pub fn clear_queue(&mut self) {
        self.queue.clear();
        self.player.forget_interrupted();
    }

    /// Drop the message currently in playback and return to waiting state.
    pub fn stop_playback(&mut self) {
        self.player.stop();
    }

    /// Snapshot of all peers for GUI display.
    pub fn peers_snapshot(&self) -> Vec<PeerSnapshot> {
        let mut out = Vec::new();
        for slot_u8 in 0..self.config.protocol.slot_count {
            let slot = SlotId(slot_u8);
            let assignment = self.table.get(slot);
            let state = self.monitor.slot_state(slot);
            out.push(PeerSnapshot {
                slot,
                priority: assignment.map(|a| a.priority).unwrap_or(Priority::MIN),
                display_name: assignment
                    .map(|a| a.display_name.clone())
                    .unwrap_or_else(|| format!("Slot {}", slot_u8)),
                connected: state.map(|s| s.currently_connected).unwrap_or(false),
                transmitting: state.map(|s| s.currently_active).unwrap_or(false),
            });
        }
        out
    }

    /// Feed loopback (incoming voice-chat) samples to the decoder. Beacons
    /// from other clients are detected here; our own slot is filtered out.
    pub fn process_loopback(&mut self, samples: &[f32], now: Instant) {
        if !self.config.enabled {
            return;
        }
        let win = self.config.protocol.window_size;
        self.decoder_accum.extend_from_slice(samples);
        while self.decoder_accum.len() >= win {
            let frame: Vec<f32> = self.decoder_accum.drain(..win).collect();
            let mut det = self.decoder.process(&frame);
            // Filter our own slot out of the detection (we hear ourselves via loopback)
            det.active_slots.retain(|s| *s != self.config.my_slot);
            self.monitor.update(&det, now);
        }
    }

    /// Feed mic samples + VAD verdict. Builds messages into the local queue.
    /// Returns a ready-to-play override buffer if we're actively Overriding.
    pub fn process_mic(
        &mut self,
        samples: &[f32],
        is_voice: bool,
        now: Instant,
    ) -> Option<Vec<f32>> {
        if !self.config.enabled {
            return None;
        }

        // Override PTT: bypass queue, return samples directly
        if self.override_held {
            return Some(samples.to_vec());
        }

        let should_record = match self.config.capture_mode {
            CaptureMode::Vad => is_voice,
            CaptureMode::PushToTalk => self.ptt_held,
            CaptureMode::Continuous => true,
            CaptureMode::OverridePtt => false, // handled above
        };

        if let Some(msg) = self.recorder.process(samples, should_record, now) {
            // Enforce rate limit via max_queue; push evicts oldest on full.
            let _ = self.queue.push(msg);
        }
        None
    }

    /// Main pipeline tick. Fills `output` (sample length) with:
    /// - player samples (if transmitting)
    /// - beacon pulses mixed in (IDLE/ACTIVE/END/OVERRIDE as scheduled)
    pub fn tick_output(&mut self, output: &mut [f32], now: Instant) {
        // Respect startup jitter: stay silent until jitter delay elapsed
        let wait = self
            .config
            .protocol
            .jitter_max_ms
            .saturating_sub(self.jitter_offset_ms);
        if now.duration_since(self.started_at) < Duration::from_millis(wait) {
            for s in output.iter_mut() {
                *s = 0.0;
            }
            return;
        }

        if !self.config.enabled {
            for s in output.iter_mut() {
                *s = 0.0;
            }
            return;
        }

        // 1) Handle playback / queue transitions
        self.advance_state(now);

        // 2) Player fills with message samples (or silence)
        for s in output.iter_mut() {
            *s = 0.0;
        }
        if self.player.is_playing() {
            self.player.pull(output);
        }

        // 3) Scheduler emits beacon pulses — mix into output
        let beacons = self.scheduler.tick(now);
        for beacon in beacons {
            let samples_for_pulse = ((beacon.duration_ms as usize)
                * (self.config.protocol.sample_rate as usize))
                / 1000;
            let n = samples_for_pulse.min(output.len());
            if n == 0 {
                continue;
            }
            let mut pulse_buf = vec![0.0f32; n];
            self.encoder
                .mix_pulse(&mut pulse_buf, beacon.frequency_hz, beacon.amplitude);
            for (i, &b) in pulse_buf.iter().enumerate() {
                output[i] += b;
            }
        }
    }

    /// Take back that a message is about to start, if it was said.
    fn withdraw(&mut self) {
        if self.announced.take().is_some() {
            self.scheduler.set_state(NodeState::Idle);
        }
    }

    /// Whether nobody who goes before us is on the floor: more priority, or the
    /// same and a lower slot.
    fn is_our_turn(&self) -> bool {
        let turn = |slot| (self.table.priority_of(slot), std::cmp::Reverse(slot));
        let ours = turn(self.config.my_slot);
        let others = self.monitor.active_slots();
        others.into_iter().all(|slot| turn(slot) < ours)
    }

    /// Whether a message can start now. Our beacon says it first, and
    /// `csma_wait_ms` later it starts, if nobody who goes before us said the same.
    fn takes_the_floor(&mut self, can_speak: bool, now: Instant) -> bool {
        let since = match self.announced {
            Some(since) => since,
            None if can_speak => {
                self.announced = Some(now);
                self.scheduler.set_state(NodeState::Transmitting);
                now
            }
            None => return false,
        };
        if !self.is_our_turn() {
            self.withdraw();
            return false;
        }
        let wait = Duration::from_millis(self.config.protocol.csma_wait_ms);
        if now.saturating_duration_since(since) < wait {
            return false;
        }
        self.announced = None;
        true
    }

    /// Internal state transitions: handle floor changes, interruption, etc.
    fn advance_state(&mut self, now: Instant) {
        if self.override_held {
            return;
        } // status is `Overriding`, nothing else to do

        let my_priority = self.table.priority_of(self.config.my_slot);
        let can = self.monitor.can_speak(my_priority, &self.table);

        // External override blocks everything
        if self.monitor.override_active() && !self.override_held {
            if self.player.is_playing() {
                self.player.request_interrupt();
                self.status = RuntimeStatus::Interrupted {
                    queued: self.queue.len(),
                };
                self.scheduler.set_state(NodeState::Idle);
            }
            self.withdraw();
            return;
        }

        // If one that goes before us is active, interrupt our playback
        if self.player.is_playing() && !self.is_our_turn() {
            self.player.request_interrupt();
            self.status = RuntimeStatus::Interrupted {
                queued: self.queue.len(),
            };
            self.scheduler.set_state(NodeState::Idle);
            return;
        }

        // If player finished, emit END beacon then return to idle
        let on_air = self.scheduler.state() == NodeState::Transmitting;
        let ended = on_air && self.announced.is_none();
        if !self.player.is_playing() && ended {
            self.scheduler.set_state(NodeState::EndingMessage);
        }
        let something = self.player.has_interrupted() || !self.queue.is_empty();
        if !something {
            self.withdraw();
        }

        // If not playing and queue has messages and floor clear, start next
        let waiting = !self.player.is_playing() && something;
        if waiting && self.takes_the_floor(can, now) {
            // First resume interrupted message if any
            if self.player.has_interrupted() {
                self.player.resume_interrupted();
            } else if let Some(msg) = self.queue.pop_next() {
                self.player.start(msg);
            }
            self.scheduler.set_state(NodeState::Transmitting);
            self.status = RuntimeStatus::Transmitting {
                queued: self.queue.len(),
            };
            return;
        }

        // Status updates when idle
        if !self.player.is_playing() {
            self.status = if self.recorder.is_recording() {
                RuntimeStatus::Recording
            } else if something {
                RuntimeStatus::Waiting {
                    queued: self.queue.len(),
                }
            } else {
                RuntimeStatus::Idle
            };
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> RuntimeConfig {
        let mut c = RuntimeConfig::default();
        c.enabled = true;
        c.protocol.slot_count = 4;
        c.protocol.window_size = 512;
        c.protocol.detection_confirm_windows = 1;
        c.protocol.min_message_ms = 50;
        c.protocol.silence_timeout_ms = 200;
        c.protocol.jitter_max_ms = 0; // disable jitter for deterministic tests
        c
    }

    #[test]
    fn runtime_new_starts_disabled_status_after_construction() {
        let cfg = RuntimeConfig::default();
        let rt = GroupQueueRuntime::new(cfg, PriorityTable::flat(8));
        assert_eq!(*rt.status(), RuntimeStatus::Disabled);
    }

    #[test]
    fn runtime_enabled_is_idle_initially() {
        let mut rt = GroupQueueRuntime::new(test_cfg(), PriorityTable::flat(4));
        let mut out = vec![0.0f32; 512];
        rt.tick_output(&mut out, Instant::now());
        assert_eq!(*rt.status(), RuntimeStatus::Idle);
    }

    #[test]
    fn runtime_vad_creates_messages() {
        let mut rt = GroupQueueRuntime::new(test_cfg(), PriorityTable::flat(4));
        let t0 = Instant::now();
        let voice = vec![0.3f32; 4800]; // 100ms @ 48k
                                        // 500ms of voice
        for i in 0..5 {
            let t = t0 + Duration::from_millis(i * 100);
            rt.process_mic(&voice, true, t);
        }
        // 300ms silence triggers finalize (silence_timeout=200ms)
        let silence = vec![0.0f32; 4800];
        for i in 0..3 {
            let t = t0 + Duration::from_millis(500 + i * 100);
            rt.process_mic(&silence, false, t);
        }
        assert!(
            rt.queue_len() >= 1,
            "queue should have a message after VAD finalize"
        );
    }

    #[test]
    fn runtime_ptt_records_while_held() {
        let mut cfg = test_cfg();
        cfg.capture_mode = CaptureMode::PushToTalk;
        let mut rt = GroupQueueRuntime::new(cfg, PriorityTable::flat(4));
        let t0 = Instant::now();
        let voice = vec![0.3f32; 4800];
        // PTT off, voice → no recording
        rt.process_mic(&voice, true, t0);
        assert_eq!(rt.queue_len(), 0);
        // PTT on, record
        rt.set_ptt(true);
        for i in 0..5 {
            rt.process_mic(&voice, true, t0 + Duration::from_millis(i * 100));
        }
        // PTT off, should finalize
        rt.set_ptt(false);
        assert!(rt.queue_len() >= 1);
    }

    #[test]
    fn runtime_override_held_bypasses_queue() {
        let mut cfg = test_cfg();
        cfg.capture_mode = CaptureMode::OverridePtt;
        cfg.my_slot = SlotId(0);
        let rt_cfg_my_slot = cfg.my_slot;
        let mut table = PriorityTable::new();
        table.assign(SlotAssignment {
            slot: rt_cfg_my_slot,
            priority: Priority(10),
            can_override: true,
            display_name: "Leader".into(),
        });
        let mut rt = GroupQueueRuntime::new(cfg, table);
        rt.set_override(true);
        assert_eq!(*rt.status(), RuntimeStatus::Overriding);
        let mic = vec![0.3f32; 100];
        let out = rt.process_mic(&mic, true, Instant::now());
        assert!(out.is_some());
        assert_eq!(out.unwrap().len(), 100);
    }

    #[test]
    fn runtime_override_blocked_for_non_authorized() {
        let mut cfg = test_cfg();
        cfg.my_slot = SlotId(2);
        let table = PriorityTable::flat(4); // all have can_override = false
        let mut rt = GroupQueueRuntime::new(cfg, table);
        rt.set_override(true);
        assert_ne!(*rt.status(), RuntimeStatus::Overriding);
    }

    #[test]
    fn runtime_peers_snapshot_shows_all_slots() {
        let rt = GroupQueueRuntime::new(test_cfg(), PriorityTable::squad(4, 1));
        let peers = rt.peers_snapshot();
        assert_eq!(peers.len(), 4);
        assert_eq!(peers[0].priority, Priority(10));
        assert_eq!(peers[1].priority, Priority(10));
        assert_eq!(peers[2].priority, Priority(7));
        assert_eq!(peers[3].priority, Priority(3));
    }

    #[test]
    fn runtime_reconfigure_applies_new_slot() {
        let mut cfg = test_cfg();
        let mut rt = GroupQueueRuntime::new(cfg.clone(), PriorityTable::flat(4));
        cfg.my_slot = SlotId(2);
        rt.reconfigure(cfg, PriorityTable::flat(4));
        assert_eq!(rt.config().my_slot, SlotId(2));
    }

    #[test]
    fn runtime_emits_beacons_in_tick_output() {
        let mut rt = GroupQueueRuntime::new(test_cfg(), PriorityTable::flat(4));
        let mut out = vec![0.0f32; 4800]; // 100ms
        rt.tick_output(&mut out, Instant::now());
        // Should have emitted an IDLE beacon → some non-zero sample
        let peak = out.iter().cloned().fold(0f32, f32::max);
        assert!(
            peak > 0.0,
            "idle beacon should produce output, peak={}",
            peak
        );
    }

    #[test]
    fn runtime_clear_queue_removes_messages() {
        let mut rt = GroupQueueRuntime::new(test_cfg(), PriorityTable::flat(4));
        let t0 = Instant::now();
        let voice = vec![0.3f32; 4800];
        for i in 0..5 {
            rt.process_mic(&voice, true, t0 + Duration::from_millis(i * 100));
        }
        let silence = vec![0.0f32; 4800];
        for i in 0..3 {
            rt.process_mic(&silence, false, t0 + Duration::from_millis(500 + i * 100));
        }
        let len_before = rt.queue_len();
        rt.clear_queue();
        assert!(len_before > 0);
        assert_eq!(rt.queue_len(), 0);
    }

    #[test]
    fn a_message_is_announced_and_two_at_once_do_not_overlap() {
        let node = |slot: u8| {
            let mut cfg = test_cfg();
            cfg.protocol.csma_wait_ms = 500;
            cfg.my_slot = SlotId(slot);
            let mut rt = GroupQueueRuntime::new(cfg, PriorityTable::flat(4));
            rt.queue
                .push(VoiceMessage {
                    id: 0,
                    samples: vec![0.2; 48_000],
                    sample_rate: 48_000,
                    recorded_at: Instant::now(),
                })
                .expect("there is room");
            rt
        };
        let t0 = Instant::now() + Duration::from_secs(1);
        let at = |ms| t0 + Duration::from_millis(ms);
        let hears = |rt: &mut GroupQueueRuntime, slot: u8, ms| {
            let frame = DetectionFrame {
                active_slots: vec![SlotId(slot)],
                ..Default::default()
            };
            rt.monitor.update(&frame, at(ms));
        };
        let mut out = vec![0.0f32; 480];
        let (mut first, mut second) = (node(1), node(2));
        first.tick_output(&mut out, at(0));
        second.tick_output(&mut out, at(0));
        assert!(out.iter().any(|s| *s != 0.0), "the beacon says it");
        assert!(!first.player.is_playing(), "it waits first");
        hears(&mut first, 2, 100);
        hears(&mut second, 1, 100);
        for ms in [100, 499] {
            first.tick_output(&mut out, at(ms));
            second.tick_output(&mut out, at(ms));
            assert!(!first.player.is_playing(), "{ms}");
        }
        assert_eq!(second.scheduler.state(), NodeState::Idle);
        first.tick_output(&mut out, at(500));
        first.tick_output(&mut out, at(510));
        assert!(first.player.is_playing());
        hears(&mut second, 1, 600);
        second.tick_output(&mut out, at(700));
        assert!(!second.player.is_playing());

        let mut alone = node(3);
        alone.tick_output(&mut out, at(0));
        alone.clear_queue();
        alone.tick_output(&mut out, at(100));
        assert_eq!(alone.scheduler.state(), NodeState::Idle);
    }

    #[test]
    fn a_message_that_was_cut_goes_on_and_one_that_was_stopped_does_not() {
        let mut cfg = test_cfg();
        cfg.protocol.csma_wait_ms = 0;
        cfg.my_slot = SlotId(2);
        cfg.interrupt_policy = InterruptPolicy::Hard;
        let start = || {
            let mut rt = GroupQueueRuntime::new(cfg.clone(), PriorityTable::flat(4));
            let message = VoiceMessage {
                id: 0,
                samples: vec![0.2; 480_000],
                sample_rate: 48_000,
                recorded_at: Instant::now(),
            };
            rt.queue.push(message).expect("there is room");
            rt
        };
        let t0 = Instant::now() + Duration::from_secs(1);
        let at = |ms| t0 + Duration::from_millis(ms);
        let until = |rt: &mut GroupQueueRuntime, from: u64, to: u64| {
            let mut out = vec![0.0f32; 480];
            (from..to).step_by(10).any(|ms| {
                rt.monitor.update(&DetectionFrame::default(), at(ms));
                rt.tick_output(&mut out, at(ms));
                rt.player.is_playing()
            })
        };
        let mut cut = start();
        assert!(until(&mut cut, 0, 100));
        let other = DetectionFrame {
            active_slots: vec![SlotId(1)],
            ..Default::default()
        };
        cut.monitor.update(&other, at(110));
        cut.tick_output(&mut vec![0.0; 480], at(110));
        assert!(!cut.player.is_playing() && cut.queue.is_empty());
        assert!(until(&mut cut, 120, 20_000), "it goes on by itself");

        for stop in [true, false] {
            let mut rt = start();
            assert!(until(&mut rt, 0, 100));
            if stop {
                rt.stop_playback();
            } else {
                rt.monitor.update(&other, at(110));
                rt.tick_output(&mut vec![0.0; 480], at(110));
                rt.clear_queue();
            }
            assert!(!until(&mut rt, 120, 20_000), "{stop}");
        }
    }
}
