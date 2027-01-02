//! Several exchanges with the model at once, over one assistant.
//!
//! The assistant is behind a lock, and until V808 a server held it from the
//! question to the last word: two clients were one after the other even with an
//! engine that could take both. Now the lock is only for what the assistant does
//! itself, which is to prepare the question and to keep each word. Waiting for the
//! model is without it.
//!
//! What belongs to one exchange and not to the assistant is a [`Turn`]. It is put
//! in while the assistant works for that exchange and taken out at once. The
//! conversation that the assistant keeps needs none: it is where its words go, and
//! [`Exchange::in_the_conversation`] lets in only one at a time.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// What one exchange has of its own.
pub(crate) struct Turn {
    conversation: Vec<ChatMessage>,
    config: AiConfig,
    preferences: UserPreferences,
    adaptive_thinking: AdaptiveThinkingConfig,
    compaction_config: CompactionConfig,
    #[cfg(feature = "rag")]
    rag: RagConfig,
    fallback: ProviderFallback,
    engine_want: crate::engines::Want,
    waits_for_engine: Arc<AtomicBool>,
    rx_response: Option<Receiver<AiResponse>>,
    cancel_token: Option<CancellationToken>,
    is_generating: bool,
    current_response: String,
    thinking_parser: Option<ThinkingTagParser>,
    last_thinking_result: Option<ThinkingParseResult>,
    last_thinking_strategy: Option<ThinkingStrategy>,
    pending_cost: Option<messaging::PendingCost>,
    #[cfg(feature = "eval")]
    last_check: answer_check::LastCheck,
}

impl AiAssistant {
    /// An exchange over `history`, with the settings that the assistant has now.
    fn turn(&self, history: Vec<ChatMessage>) -> Turn {
        Turn {
            conversation: history,
            config: self.config.clone(),
            preferences: self.preferences.clone(),
            adaptive_thinking: self.adaptive_thinking.clone(),
            compaction_config: self.compaction_config.clone(),
            #[cfg(feature = "rag")]
            rag: self.rag_config().clone(),
            fallback: self.fallback.apart(),
            engine_want: self.engine_want.clone(),
            waits_for_engine: Arc::default(),
            rx_response: None,
            cancel_token: None,
            is_generating: false,
            current_response: String::new(),
            thinking_parser: None,
            last_thinking_result: None,
            last_thinking_strategy: None,
            pending_cost: None,
            #[cfg(feature = "eval")]
            last_check: Default::default(),
        }
    }

    fn change_places(&mut self, turn: &mut Turn) {
        use std::mem::swap;
        swap(&mut self.conversation, &mut turn.conversation);
        swap(&mut self.config, &mut turn.config);
        swap(&mut self.preferences, &mut turn.preferences);
        swap(&mut self.adaptive_thinking, &mut turn.adaptive_thinking);
        swap(&mut self.compaction_config, &mut turn.compaction_config);
        #[cfg(feature = "rag")]
        swap(self.rag_config_mut(), &mut turn.rag);
        swap(&mut self.fallback, &mut turn.fallback);
        swap(&mut self.engine_want, &mut turn.engine_want);
        swap(&mut self.waits_for_engine, &mut turn.waits_for_engine);
        swap(&mut self.rx_response, &mut turn.rx_response);
        swap(&mut self.cancel_token, &mut turn.cancel_token);
        swap(&mut self.is_generating, &mut turn.is_generating);
        swap(&mut self.current_response, &mut turn.current_response);
        swap(&mut self.thinking_parser, &mut turn.thinking_parser);
        swap(
            &mut self.last_thinking_result,
            &mut turn.last_thinking_result,
        );
        swap(
            &mut self.last_thinking_strategy,
            &mut turn.last_thinking_strategy,
        );
        swap(&mut self.pending_cost, &mut turn.pending_cost);
        #[cfg(feature = "eval")]
        swap(&mut self.last_check, &mut turn.last_check);
    }

    /// Run `ask` with the assistant in `turn`, which keeps what it changes.
    fn within<R>(&mut self, turn: &mut Turn, ask: impl FnOnce(&mut Self) -> R) -> R {
        struct Back<'a>(&'a mut AiAssistant, &'a mut Turn);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                self.0.change_places(self.1);
            }
        }
        self.change_places(turn);
        // Also if `ask` panics: the others would go on in this conversation
        let back = Back(self, turn);
        ask(back.0)
    }

    /// Nobody waits for the answer any more. What it wrote is paid all the same.
    fn leave_the_answer(&mut self) {
        self.cancel_generation();
        let written = std::mem::take(&mut self.current_response);
        self.settle_cost(&written);
        self.is_generating = false;
        self.rx_response = None;
        self.cancel_token = None;
        self.thinking_parser = None;
    }
}

/// An assistant that several use, behind whatever lock.
pub(crate) trait Shared {
    fn with<R>(&self, ask: impl FnOnce(&mut AiAssistant) -> R) -> R;
}

impl Shared for Mutex<AiAssistant> {
    fn with<R>(&self, ask: impl FnOnce(&mut AiAssistant) -> R) -> R {
        ask(&mut self.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Not from a task: it stops the thread.
#[cfg(feature = "server-axum")]
impl Shared for tokio::sync::Mutex<AiAssistant> {
    fn with<R>(&self, ask: impl FnOnce(&mut AiAssistant) -> R) -> R {
        ask(&mut self.blocking_lock())
    }
}

/// Lets in one at a time.
#[derive(Clone, Default)]
pub(crate) struct Turnstile(Arc<(Mutex<bool>, Condvar)>);

struct Inside(Turnstile);

impl Turnstile {
    fn enter(self) -> Inside {
        let (taken, freed) = &*self.0;
        let taken = taken.lock().unwrap_or_else(|e| e.into_inner());
        let wait = freed.wait_while(taken, |taken| *taken);
        *wait.unwrap_or_else(|e| e.into_inner()) = true;
        Inside(self)
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        let (taken, freed) = &*(self.0).0;
        *taken.lock().unwrap_or_else(|e| e.into_inner()) = false;
        freed.notify_one();
    }
}

/// Why there is no next word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Silence {
    /// The model ended without saying how.
    Ended,
    /// It said nothing for [`Exchange::STALL`].
    Stalled,
    /// Whoever asked left.
    Left,
}

impl std::fmt::Display for Silence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let secs = Exchange::<Mutex<AiAssistant>>::STALL.as_secs();
        match self {
            Self::Ended => write!(f, "the model ended without an answer"),
            Self::Stalled => write!(f, "no word from the model in {secs}s"),
            Self::Left => write!(f, "nobody waits for the answer"),
        }
    }
}

/// A question and its answer, leaving the assistant to others between one word and
/// the next. Dropping it before the end stops the model.
pub(crate) struct Exchange<'a, S: Shared> {
    shared: &'a S,
    turn: Option<Turn>,
    _inside: Option<Inside>,
}

impl<'a, S: Shared> Exchange<'a, S> {
    /// Longest silence of the model that is waited through.
    pub(crate) const STALL: Duration = Duration::from_secs(300);

    /// In the conversation that the assistant keeps. It waits for whoever is in it.
    pub(crate) fn in_the_conversation(shared: &'a S) -> Self {
        let inside = shared.with(|ass| ass.talking.clone()).enter();
        Self {
            shared,
            turn: None,
            _inside: Some(inside),
        }
    }

    /// Over the conversation that the request brings. What it changes in the
    /// settings is for itself.
    pub(crate) fn apart(shared: &'a S, history: Vec<ChatMessage>) -> Self {
        Self {
            shared,
            turn: Some(shared.with(|ass| ass.turn(history))),
            _inside: None,
        }
    }

    pub(crate) fn with<R>(&mut self, ask: impl FnOnce(&mut AiAssistant) -> R) -> R {
        let turn = self.turn.as_mut();
        self.shared.with(|ass| match turn {
            Some(turn) => ass.within(turn, ask),
            None => ask(ass),
        })
    }

    /// All of the answer, or why there is none.
    pub(crate) fn whole(&mut self) -> Result<String, String> {
        self.whole_unless(&|| false)
    }

    pub(crate) fn whole_unless(&mut self, left: &dyn Fn() -> bool) -> Result<String, String> {
        loop {
            match self.next_unless(left) {
                Ok(AiResponse::Complete(text) | AiResponse::Cancelled(text)) => return Ok(text),
                Ok(AiResponse::Error(why)) => return Err(why),
                Ok(_) => continue,
                Err(why) => return Err(why.to_string()),
            }
        }
    }

    pub(crate) fn next(&mut self) -> Result<AiResponse, Silence> {
        self.next_unless(&|| false)
    }

    /// The next thing that the model says, while `left` does not say that nobody
    /// waits for it.
    pub(crate) fn next_unless(&mut self, left: &dyn Fn() -> bool) -> Result<AiResponse, Silence> {
        let mut since = Instant::now();
        loop {
            let (said, goes_on, queued) = self.with(|ass| {
                let said = ass.poll_response();
                let queued = ass.waits_for_engine.load(Ordering::Relaxed);
                (said, ass.is_generating, queued)
            });
            if let Some(said) = said {
                return Ok(said);
            }
            if !goes_on {
                return Err(Silence::Ended);
            }
            if left() {
                return Err(Silence::Left);
            }
            if queued {
                // The queue has its own limit
                since = Instant::now();
            } else if since.elapsed() > Self::STALL {
                return Err(Silence::Stalled);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl<S: Shared> Drop for Exchange<'_, S> {
    fn drop(&mut self) {
        self.with(|ass| {
            if ass.is_generating {
                ass.leave_the_answer();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_provider::LlmProvider;
    use std::sync::atomic::AtomicUsize;

    /// Answers with the last thing it was told, after a while.
    #[derive(Default)]
    struct Slow {
        now: AtomicUsize,
        most: AtomicUsize,
    }

    impl LlmProvider for Slow {
        fn generate(&self, conversation: &[ChatMessage], _: &str) -> anyhow::Result<String> {
            let now = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(80));
            self.now.fetch_sub(1, Ordering::SeqCst);
            let said: Vec<&str> = conversation.iter().map(|m| m.content.as_str()).collect();
            Ok(said.join(" / "))
        }

        fn generate_streaming(
            &self,
            conversation: &[ChatMessage],
            system: &str,
            tx: &std::sync::mpsc::Sender<AiResponse>,
        ) -> anyhow::Result<()> {
            let _ = tx.send(AiResponse::Complete(self.generate(conversation, system)?));
            Ok(())
        }

        fn generate_streaming_cancellable(
            &self,
            conversation: &[ChatMessage],
            system: &str,
            tx: &std::sync::mpsc::Sender<AiResponse>,
            _: &CancellationToken,
        ) -> anyhow::Result<()> {
            self.generate_streaming(conversation, system, tx)
        }
    }

    fn shared(model: &Arc<Slow>, at_once: usize) -> Mutex<AiAssistant> {
        let mut ai = AiAssistant::new();
        ai.set_llm_provider(model.clone());
        let engine = crate::EngineConfig::new("one").with_max_at_once(Some(at_once));
        let engines = crate::Engines::new(vec![engine], Default::default(), &ai.config);
        ai.set_engines(engines.unwrap());
        Mutex::new(ai)
    }

    fn said(exchange: &mut Exchange<Mutex<AiAssistant>>, question: &str) -> String {
        exchange.with(|ass| ass.send_message_cancellable(question.to_string(), ""));
        match exchange.next() {
            Ok(AiResponse::Complete(text)) => text,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn those_apart_go_at_once_and_each_in_its_conversation() {
        for (at_once, most) in [(4, 4), (2, 2), (1, 1)] {
            let model = Arc::new(Slow::default());
            let ai = shared(&model, at_once);
            ai.with(|ass| ass.conversation.push(ChatMessage::user("mine")));
            std::thread::scope(|scope| {
                for client in 0..4 {
                    let ai = &ai;
                    scope.spawn(move || {
                        let history = vec![ChatMessage::user(&format!("before {client}"))];
                        let mut exchange = Exchange::apart(ai, history);
                        exchange.with(|ass| ass.config.temperature = client as f32);
                        let text = said(&mut exchange, &format!("now {client}"));
                        assert_eq!(text, format!("before {client} / now {client}"));
                        let own = exchange.with(|ass| ass.config.temperature);
                        assert_eq!(own, client as f32);
                    });
                }
            });
            assert_eq!(model.most.load(Ordering::SeqCst), most);
            let left = ai.with(|ass| (ass.conversation.len(), ass.is_generating));
            assert_eq!(left, (1, false));
        }
    }

    #[test]
    fn the_same_conversation_is_one_at_a_time() {
        let model = Arc::new(Slow::default());
        let ai = shared(&model, 4);
        std::thread::scope(|scope| {
            for client in 0..3 {
                let ai = &ai;
                scope.spawn(move || {
                    said(&mut Exchange::in_the_conversation(ai), &client.to_string())
                });
            }
        });
        assert_eq!(model.most.load(Ordering::SeqCst), 1);
        let who: Vec<String> =
            ai.with(|ass| ass.conversation.iter().map(|m| m.role.clone()).collect());
        assert_eq!(who, ["user", "assistant"].repeat(3));
    }

    #[test]
    fn the_assistant_is_free_while_the_model_thinks() {
        let model = Arc::new(Slow::default());
        let ai = shared(&model, 1);
        let mut one = Exchange::in_the_conversation(&ai);
        one.with(|ass| ass.send_message_cancellable("a".to_string(), ""));
        assert!(ai.try_lock().is_ok());
        // Nobody waits for the second: it leaves the queue and the first goes on
        let mut two = Exchange::apart(&ai, Vec::new());
        two.with(|ass| ass.send_message_cancellable("b".to_string(), ""));
        assert_eq!(two.next_unless(&|| true).unwrap_err(), Silence::Left);
        drop(two);
        assert!(matches!(one.next(), Ok(AiResponse::Complete(text)) if text == "a"));
    }

    #[test]
    fn a_panic_does_not_leave_its_conversation_to_the_others() {
        let ai = Mutex::new(AiAssistant::new());
        ai.with(|ass| ass.conversation.push(ChatMessage::user("mine")));
        let asked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Exchange::apart(&ai, Vec::new()).with(|_| panic!("on purpose"));
        }));
        assert!(asked.is_err());
        assert_eq!(ai.with(|ass| ass.conversation[0].content.clone()), "mine");
    }
}
