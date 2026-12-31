//! How the sound of `ai_virtual_mic` goes out, and how words become sound and back.
//!
//! What does not need a device or a service is here, with its tests.

use ai_assistant::emotion_detection::{EmotionCategory, EmotionDetector, KeywordEmotionDetector};
use ai_assistant::{AiAssistant, AiResponse, AudioFormat, SpeechProvider, SynthesisOptions};
use cpal::traits::DeviceTrait;
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapProd, HeapRb};
use std::time::{Duration, Instant};

/// How much sound can wait for the device: a long answer is given whole.
const MOST_SECONDS_WAITING: usize = 120;

/// How long the model has to answer.
pub const PATIENCE: Duration = Duration::from_secs(60);

/// The rate asked for when the service can choose.
const VOICE_RATE: u32 = 24_000;

/// Changes the rate of a sound that comes in pieces, joining each with the last one.
pub struct Resampler {
    /// How much of the input each sample of the output advances.
    step: f64,
    /// Where the next sample is: 0 is `last` and 1 is the first of the new piece.
    at: f64,
    last: f32,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        Self {
            step: f64::from(from.max(1)) / f64::from(to.max(1)),
            at: 0.0,
            last: 0.0,
        }
    }

    pub fn next(&mut self, piece: &[f32]) -> Vec<f32> {
        let Some(&end) = piece.last() else {
            return Vec::new();
        };
        let sample = |i: usize| if i == 0 { self.last } else { piece[i - 1] };
        let mut out = Vec::with_capacity((piece.len() as f64 / self.step) as usize + 1);
        while self.at < piece.len() as f64 {
            let i = self.at as usize;
            let between = (self.at - i as f64) as f32;
            out.push(sample(i) + (sample(i + 1) - sample(i)) * between);
            self.at += self.step;
        }
        self.at -= piece.len() as f64;
        self.last = end;
        out
    }
}

/// Where the sound goes out. It takes one channel, at the rate of the input, and gives
/// the device all its channels at its own rate.
pub struct Speaker {
    waiting: HeapProd<f32>,
    rate: u32,
    live: Resampler,
}

impl Speaker {
    /// A sound that is already whole, such as a voice that was made.
    pub fn play(&mut self, samples: &[f32], rate: u32) {
        let samples = Resampler::new(rate, self.rate).next(samples);
        self.waiting.push_slice(&samples);
    }

    /// The next piece of what the microphone hears. If the device takes it slower than
    /// it comes, the piece is lost: the delay would only grow.
    pub fn play_live(&mut self, piece: &[f32]) {
        let piece = self.live.next(piece);
        if self.waiting.occupied_len() < self.rate as usize / 4 {
            self.waiting.push_slice(&piece);
        }
    }

    /// Whether there is something left to sound.
    pub fn is_playing(&self) -> bool {
        self.waiting.occupied_len() > 0
    }
}

/// The next samples of `source`, the same in all the channels.
fn fill(data: &mut [f32], channels: usize, source: &mut impl Consumer<Item = f32>) {
    for frame in data.chunks_mut(channels.max(1)) {
        frame.fill(source.try_pop().unwrap_or(0.0));
    }
}

/// Open a device to play what comes at `input_rate`. The stream has to be kept: the
/// sound stops when it is dropped.
pub fn open_output(
    device: &cpal::Device,
    input_rate: u32,
) -> Result<(cpal::Stream, Speaker), String> {
    let config = device
        .default_output_config()
        .map_err(|e| format!("The output device has no configuration: {e}"))?;
    let (rate, channels) = (config.sample_rate().0, config.channels() as usize);
    let (waiting, mut source) = HeapRb::new(rate as usize * MOST_SECONDS_WAITING).split();
    let stream = device
        .build_output_stream(
            &config.config(),
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| fill(data, channels, &mut source),
            |err| eprintln!("Output error: {err}"),
            None,
        )
        .map_err(|e| format!("The output device cannot be opened: {e}"))?;
    let live = Resampler::new(input_rate, rate);
    let speaker = Speaker {
        waiting,
        rate,
        live,
    };
    Ok((stream, speaker))
}

/// What was said, in words.
pub fn heard(stt: &dyn SpeechProvider, samples: &[i16], rate: u32) -> Result<String, String> {
    let wav = wav_of(samples, rate).map_err(|e| format!("The recording failed: {e}"))?;
    match stt.transcribe(&wav, AudioFormat::Wav, None) {
        Ok(result) => Ok(result.text.trim().to_string()),
        Err(e) => Err(format!("{} did not transcribe it: {e:#}", stt.name())),
    }
}

/// `text` said aloud: its samples and their rate.
pub fn spoken(tts: &dyn SpeechProvider, text: &str) -> Result<(Vec<f32>, u32), String> {
    let options = SynthesisOptions::default()
        .with_format(AudioFormat::Pcm)
        .with_sample_rate(Some(VOICE_RATE));
    let voice = tts
        .synthesize(text, &options)
        .map_err(|e| format!("{} did not say it: {e:#}", tts.name()))?;
    // Some give a WAV whatever they are asked for, and it says its own rate.
    if voice.audio.starts_with(b"RIFF") {
        return samples_of(&voice.audio).map_err(|e| format!("{}: {e}", tts.name()));
    }
    if voice.format != AudioFormat::Pcm {
        return Err(format!(
            "{} answered with {:?}, which cannot be played here",
            tts.name(),
            voice.format
        ));
    }
    let (samples, _) = voice.audio.as_chunks::<2>();
    let samples = samples.iter();
    let samples = samples.map(|&sample| f32::from(i16::from_le_bytes(sample)) / 32768.0);
    Ok((samples.collect(), voice.sample_rate))
}

fn wav_of(samples: &[i16], sample_rate: u32) -> Result<Vec<u8>, hound::Error> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = std::io::Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(&mut wav, spec)?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(wav.into_inner())
}

fn samples_of(wav: &[u8]) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::new(wav).map_err(|e| format!("not a WAV: {e}"))?;
    let spec = reader.spec();
    // A WAV that is sent while it is made says a length that it does not have: it is
    // read until it ends.
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map_while(Result::ok).collect(),
        hound::SampleFormat::Int => {
            let most = (1i64 << (spec.bits_per_sample - 1)) as f32;
            let samples = reader.samples::<i32>().map_while(Result::ok);
            samples.map(|sample| sample as f32 / most).collect()
        }
    };
    if samples.is_empty() {
        return Err("a WAV without sound".to_string());
    }
    let channels = spec.channels.max(1) as usize;
    let mono = samples.chunks(channels);
    let mono = mono.map(|frame| frame.iter().sum::<f32>() / frame.len() as f32);
    Ok((mono.collect(), spec.sample_rate))
}

/// The mood in the words, if they have one.
pub fn mood_of(text: &str) -> Option<String> {
    let state = KeywordEmotionDetector::new().detect_from_text(text).ok()?;
    (state.category != EmotionCategory::Neutral).then(|| state.category.to_string())
}

/// What the model is told: who speaks, how they sound if it is known, and what they say.
pub fn turn(speaker: &str, mood: Option<&str>, words: &str) -> String {
    match mood {
        Some(mood) => format!("[{speaker} says, and seems {mood}:] {words}"),
        None => format!("[{speaker} says:] {words}"),
    }
}

/// The whole answer of the model.
pub fn answer(
    assistant: &mut AiAssistant,
    prompt: String,
    patience: Duration,
) -> Result<String, String> {
    assistant.send_message_simple(prompt);
    let start = Instant::now();
    let mut text = String::new();
    loop {
        match assistant.poll_response() {
            Some(AiResponse::Chunk(piece)) => text.push_str(&piece),
            Some(AiResponse::Complete(whole)) => {
                let text = if whole.is_empty() { text } else { whole };
                return match text.trim() {
                    "" => Err("The model answered nothing".to_string()),
                    text => Ok(text.to_string()),
                };
            }
            Some(AiResponse::Error(e)) => return Err(format!("The model failed: {e}")),
            Some(AiResponse::Cancelled(_)) => return Err("The answer was cancelled".to_string()),
            Some(_) => {}
            None if start.elapsed() > patience => {
                assistant.cancel_generation();
                let secs = patience.as_secs();
                return Err(format!("The model did not answer in {secs} s"));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_assistant::{SynthesisResult, TranscriptionResult};

    /// Says what it was built to say, and hears how long a WAV is.
    struct Voice {
        audio: Vec<u8>,
        format: AudioFormat,
    }

    impl SpeechProvider for Voice {
        fn name(&self) -> &str {
            "voice"
        }
        fn supports_stt(&self) -> bool {
            true
        }
        fn supports_tts(&self) -> bool {
            true
        }
        fn tts_voices(&self) -> Vec<String> {
            Vec::new()
        }
        fn transcribe(
            &self,
            audio: &[u8],
            format: AudioFormat,
            _language: Option<&str>,
        ) -> anyhow::Result<TranscriptionResult> {
            anyhow::ensure!(format == AudioFormat::Wav, "not a wav");
            let (samples, rate) = samples_of(audio).map_err(anyhow::Error::msg)?;
            Ok(TranscriptionResult {
                text: format!(" {} at {rate} ", samples.len()),
                language: None,
                duration_secs: 0.0,
                segments: Vec::new(),
                confidence: None,
            })
        }
        fn synthesize(&self, _: &str, _: &SynthesisOptions) -> anyhow::Result<SynthesisResult> {
            anyhow::ensure!(!self.audio.is_empty(), "no server");
            Ok(SynthesisResult {
                audio: self.audio.clone(),
                format: self.format.clone(),
                duration_secs: 0.0,
                sample_rate: 24_000,
            })
        }
    }

    fn voice(audio: Vec<u8>, format: AudioFormat) -> Voice {
        Voice { audio, format }
    }

    #[test]
    fn a_sound_in_pieces_changes_its_rate_as_if_it_were_whole() {
        let sound: Vec<f32> = (0..4_410).map(|i| (i as f32 * 0.05).sin()).collect();
        for (from, to) in [(44_100, 48_000), (48_000, 44_100), (48_000, 48_000)] {
            let whole = Resampler::new(from, to).next(&sound);
            let expected = sound.len() * to as usize / from as usize;
            assert!(whole.len().abs_diff(expected) <= 1, "{from} to {to}");
            let mut resampler = Resampler::new(from, to);
            let pieces: Vec<f32> = sound.chunks(441).flat_map(|p| resampler.next(p)).collect();
            assert!(pieces.len().abs_diff(whole.len()) <= 1);
            for (a, b) in pieces.iter().zip(&whole) {
                assert!((a - b).abs() < 1e-3, "{from} to {to}: {a} and {b}");
            }
        }
    }

    #[test]
    fn every_channel_gets_the_same_and_silence_when_there_is_no_more() {
        let (mut waiting, mut source) = HeapRb::new(8).split();
        waiting.push_slice(&[0.1, 0.2]);
        let mut data = [9.0; 6];
        fill(&mut data, 2, &mut source);
        assert_eq!(data, [0.1, 0.1, 0.2, 0.2, 0.0, 0.0]);
    }

    #[test]
    fn what_comes_faster_than_it_sounds_is_not_kept_waiting() {
        let (waiting, _source) = HeapRb::new(100_000).split();
        let live = Resampler::new(1_000, 1_000);
        let mut speaker = Speaker {
            waiting,
            rate: 1_000,
            live,
        };
        assert!(!speaker.is_playing());
        for _ in 0..100 {
            speaker.play_live(&[0.5; 100]);
        }
        assert_eq!(speaker.waiting.occupied_len(), 300);
        // A voice that was made is given whole
        speaker.play(&[0.5; 5_000], 500);
        assert_eq!(speaker.waiting.occupied_len(), 10_300);
        assert!(speaker.is_playing());
    }

    #[test]
    fn a_recording_is_sent_with_its_rate() {
        let stt = voice(Vec::new(), AudioFormat::Wav);
        assert_eq!(heard(&stt, &[7; 320], 48_000).unwrap(), "320 at 48000");
    }

    #[test]
    fn a_voice_is_read_as_what_it_is() {
        let pcm: Vec<u8> = [16_384i16, -16_384]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let said = spoken(&voice(pcm, AudioFormat::Pcm), "hi").unwrap();
        assert_eq!(said, (vec![0.5, -0.5], 24_000));

        // A WAV under any name, and with a length that it does not have
        let mut wav = wav_of(&[16_384, -16_384], 22_050).unwrap();
        let said = spoken(&voice(wav.clone(), AudioFormat::Pcm), "hi").unwrap();
        assert_eq!(said, (vec![0.5, -0.5], 22_050));
        let size = wav.len() - 8;
        wav[size..size + 4].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes());
        let said = spoken(&voice(wav, AudioFormat::Wav), "hi").unwrap();
        assert_eq!(said.0, [0.5, -0.5]);

        // An MP3 read as samples is noise
        let mp3 = spoken(&voice(b"ID3 and more".to_vec(), AudioFormat::Mp3), "hi");
        assert!(mp3.unwrap_err().contains("Mp3"));
        let none = spoken(&voice(Vec::new(), AudioFormat::Pcm), "hi");
        assert!(none.unwrap_err().contains("no server"));
    }

    #[test]
    fn the_model_is_told_the_mood_only_if_there_is_one() {
        assert_eq!(mood_of("What time is it?"), None);
        let mood = mood_of("This is broken and I am frustrated");
        assert_eq!(mood.as_deref(), Some("frustrated"));
        assert_eq!(
            turn("Ana", mood.as_deref(), "x"),
            "[Ana says, and seems frustrated:] x"
        );
        assert_eq!(turn("Ana", None, "x"), "[Ana says:] x");
    }

    #[test]
    fn a_model_that_fails_is_an_error_and_not_a_silence() {
        let mut assistant = AiAssistant::new();
        assistant.config.provider = ai_assistant::AiProvider::Ollama;
        // Nothing listens there
        assistant.config.ollama_url = "http://127.0.0.1:9".to_string();
        assistant.config.selected_model = "none".to_string();
        let said = answer(&mut assistant, "hi".to_string(), Duration::from_secs(20));
        assert!(said.is_err(), "{said:?}");
    }
}
