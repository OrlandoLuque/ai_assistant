// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! The engines of an assistant: who answers, and how to reach each one.
//!
//! [`EnginePool`] knows who is free. This adds what it takes to ask them: the
//! provider, the address and the key. An assistant with engines, set with
//! [`AiAssistant::set_engines`](crate::AiAssistant::set_engines), takes a place
//! before each answer and gives it back at the end, and if an engine fails it asks
//! another one that has the same model.

use crate::config::{AiConfig, AiProvider};
use crate::conversation_control::CancellationToken;
use crate::engines::{Engine, EngineError, EnginePool, EnginePoolConfig, Lease, Want};
use crate::llm_provider::{listened, ConfigLlmProvider, FallbackLlmProvider, LlmProvider};
use crate::messages::{AiResponse, ChatMessage};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// An engine and how to reach it, as it is written in a configuration file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct EngineConfig {
    pub name: String,
    /// The one of the assistant if it is not said.
    pub provider: Option<AiProvider>,
    /// The one that the assistant has for that provider if it is not said.
    pub url: Option<String>,
    /// The environment variable with its key.
    pub api_key_env: Option<String>,
    /// The ones it has. None said is any.
    pub models: Vec<String>,
    /// How many requests it takes at once. By default, 1 for an engine of one's own
    /// and 8 for a service in the cloud.
    pub max_at_once: Option<usize>,
    /// The kinds of task it is kept for.
    pub tasks: Vec<String>,
    /// Its share when it is the turn of several.
    pub weight: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::new("")
    }
}

impl EngineConfig {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            provider: None,
            url: None,
            api_key_env: None,
            models: Vec::new(),
            max_at_once: None,
            tasks: Vec::new(),
            weight: 1,
        }
    }
}

with_setters!(EngineConfig {
    with_name -> name: String,
    with_provider -> provider: Option<AiProvider>,
    with_url -> url: Option<String>,
    with_api_key_env -> api_key_env: Option<String>,
    with_models -> models: Vec<String>,
    with_max_at_once -> max_at_once: Option<usize>,
    with_tasks -> tasks: Vec<String>,
    with_weight -> weight: u32,
});

struct Reach {
    provider: Option<AiProvider>,
    url: Option<String>,
    api_key: Option<String>,
}

/// An [`EnginePool`] whose engines can be asked. A copy is the same one.
#[derive(Clone)]
pub struct Engines {
    pool: EnginePool,
    reach: Arc<Vec<Reach>>,
}

impl std::fmt::Debug for Engines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.pool.status()).finish()
    }
}

impl Engines {
    /// The engines of a configuration. What they do not say is taken from `base`.
    /// With an empty list there is one: whatever `base` says.
    ///
    /// # Errors
    ///
    /// An engine without a name or with that of another, with no places, with an
    /// address that its provider cannot change, or whose key is not there.
    pub fn new(
        mut engines: Vec<EngineConfig>,
        config: EnginePoolConfig,
        base: &AiConfig,
    ) -> Result<Self, String> {
        if engines.is_empty() {
            engines.push(EngineConfig::new(base.provider.display_name()));
        }
        let mut names = std::collections::HashSet::new();
        let (mut list, mut reach) = (Vec::new(), Vec::new());
        for engine in engines {
            let name = engine.name;
            let wrong = |why: String| format!("engine '{name}': {why}");
            if name.trim().is_empty() {
                return Err("an engine has no name".to_string());
            }
            if !names.insert(name.clone()) {
                return Err(wrong("there are two with that name".to_string()));
            }
            if engine.max_at_once == Some(0) {
                return Err(wrong("`max_at_once` is 0, so it would never answer".into()));
            }
            let mut of_it = base.clone();
            if let Some(provider) = &engine.provider {
                of_it.provider = provider.clone();
            }
            if let Some(url) = &engine.url {
                of_it.set_url(url).map_err(wrong)?;
            }
            let api_key = match &engine.api_key_env {
                Some(variable) => {
                    let key = std::env::var(variable).ok().filter(|key| !key.is_empty());
                    let why = || wrong(format!("the variable {variable} is not there"));
                    Some(key.ok_or_else(why)?)
                }
                None => None,
            };
            let places = if of_it.provider.is_cloud() { 8 } else { 1 };
            list.push(
                Engine::new(name.clone())
                    .with_models(engine.models)
                    .with_max_at_once(engine.max_at_once.unwrap_or(places))
                    .with_tasks(engine.tasks)
                    .with_weight(engine.weight),
            );
            reach.push(Reach {
                provider: engine.provider,
                url: engine.url,
                api_key,
            });
        }
        Ok(Self {
            pool: EnginePool::with_config(list, config),
            reach: Arc::new(reach),
        })
    }

    /// Who is free and who waits.
    pub fn pool(&self) -> &EnginePool {
        &self.pool
    }

    /// The configuration to ask an engine with, by its place in the list.
    pub fn config(&self, index: usize, base: &AiConfig) -> AiConfig {
        let mut config = base.clone();
        let Some(reach) = self.reach.get(index) else {
            return config;
        };
        if let Some(provider) = &reach.provider {
            if *provider != config.provider {
                // That key is of another service
                config.api_key.clear();
            }
            config.provider = provider.clone();
        }
        if let Some(url) = &reach.url {
            // It was tried in `new`, with the same provider or with that of the base
            if let Err(why) = config.set_url(url) {
                log::warn!("the address of an engine is not used: {why}");
            }
        }
        if let Some(key) = &reach.api_key {
            config.api_key.clone_from(key);
        }
        config
    }

    /// Asks for one answer, and calls `begins` when there is a place for it. With a
    /// provider, only the engines that ask that one.
    #[cfg(feature = "eval")]
    pub(crate) fn ask(
        &self,
        base: &AiConfig,
        provider: Option<&AiProvider>,
        prompt: &str,
        begins: &dyn Fn(),
    ) -> Result<String> {
        let mut want = Want::any();
        if let Some(provider) = provider {
            let all = self.pool.status().into_iter().enumerate();
            let of_it = all.filter(|(index, _)| {
                let asked = self.config(*index, base).provider;
                asked.display_name() == provider.display_name()
            });
            want.only = of_it.map(|(_, engine)| engine.name).collect();
            if want.only.is_empty() {
                anyhow::bail!("no engine asks {}", provider.display_name());
            }
        }
        let who = EngineLlmProvider {
            engines: self.clone(),
            base: base.clone(),
            want: want.with_model(Some(base.selected_model.clone()).filter(|m| !m.is_empty())),
            waits: Arc::default(),
            injected: None,
            fallback: None,
            winner: Arc::default(),
        };
        let messages = [ChatMessage::user(prompt)];
        let answer = who.through(NOBODY_STOPS_IT, |provider| {
            begins();
            (provider.generate(&messages, ""), false)
        })?;
        Ok(answer.unwrap_or_default())
    }

    /// The engines that ask `provider`, by name. One without a provider asks the one
    /// of the assistant, whichever it is.
    #[cfg(any(test, feature = "server-axum"))]
    pub(crate) fn of(&self, provider: &AiProvider) -> Vec<String> {
        let status = self.pool.status().into_iter().zip(self.reach.iter());
        let of_it = status.filter(|(_, reach)| {
            let own = reach.provider.as_ref();
            own.is_none_or(|own| own == provider)
        });
        of_it.map(|(engine, _)| engine.name).collect()
    }

    /// Takes a place and says how to ask there.
    pub fn take(&self, base: &AiConfig, want: &Want) -> Result<(Lease, AiConfig), EngineError> {
        let place = self.pool.acquire(want)?;
        let config = self.config(place.index(), base);
        Ok((place, config))
    }

    /// The provider of each engine that could answer: one of them will.
    pub(crate) fn who_could(&self, base: &AiConfig, want: &Want) -> Vec<AiProvider> {
        let able = self.pool.able(want).unwrap_or_default();
        let mut who = Vec::new();
        for index in able {
            let provider = self.config(index, base).provider;
            if !who.contains(&provider) {
                who.push(provider);
            }
        }
        who
    }
}

/// The status that an HTTP server gives when there was no place, if `error` is that.
pub(crate) fn status_without_a_place(error: &str) -> Option<u16> {
    let busy = [
        EngineError::QueueFull.to_string(),
        EngineError::TimedOut.to_string(),
    ];
    if busy.iter().any(|why| error.contains(why)) || error.contains(EngineError::DOWN) {
        return Some(503);
    }
    error.contains(EngineError::NONE).then_some(404)
}

/// Who answers an assistant: whoever was set instead of the library, its engines or
/// the provider of its configuration, and its fallback chain.
#[derive(Clone)]
pub(crate) struct WhoAnswers {
    pub(crate) engines: Option<Engines>,
    pub(crate) want: Want,
    /// True while there is no place for it.
    pub(crate) waits: Arc<AtomicBool>,
    pub(crate) injected: Option<Arc<dyn LlmProvider>>,
    pub(crate) fallback: Vec<(AiProvider, String)>,
    /// Who answered.
    pub(crate) winner: Arc<Mutex<Option<String>>>,
}

impl WhoAnswers {
    pub(crate) fn want_for(&self, base: &AiConfig) -> Want {
        let model = Some(base.selected_model.clone()).filter(|model| !model.is_empty());
        self.want.clone().with_model(model)
    }

    /// The one that answers with the settings of `base`.
    pub(crate) fn provider(&self, base: &AiConfig) -> Arc<dyn LlmProvider> {
        let link = |config: AiConfig| {
            let label = config.provider.display_name().to_string();
            let provider: Arc<dyn LlmProvider> = Arc::new(ConfigLlmProvider::new(config));
            (label, provider)
        };
        let others = self.fallback.iter().map(|(provider, model)| {
            let mut config = base.clone();
            config.provider = provider.clone();
            config.selected_model.clone_from(model);
            link(config)
        });
        let chain = |links| FallbackLlmProvider::new(links).with_winner_sink(self.winner.clone());
        match (&self.engines, &self.injected) {
            (Some(engines), injected) => Arc::new(EngineLlmProvider {
                engines: engines.clone(),
                base: base.clone(),
                want: self.want_for(base),
                waits: self.waits.clone(),
                injected: injected.clone(),
                fallback: (injected.is_none() && !self.fallback.is_empty())
                    .then(|| chain(others.collect())),
                winner: self.winner.clone(),
            }),
            (None, Some(provider)) => provider.clone(),
            (None, None) => Arc::new(chain(
                std::iter::once(link(base.clone())).chain(others).collect(),
            )),
        }
    }

    /// The model of each agent, with the one of `base` for who has none of its own.
    #[cfg(feature = "autonomous")]
    pub(crate) fn generators(
        self,
        base: AiConfig,
    ) -> crate::agent_wiring::ResponseGeneratorFactory {
        use crate::agentic_loop::{LoopMessage, LoopRole};
        use crate::autonomous_loop::SamplingParams;
        Arc::new(move |model| {
            let (who, mut base) = (self.clone(), base.clone());
            if let Some(model) = model {
                base.selected_model = model.to_string();
            }
            Arc::new(move |messages: &[LoopMessage], sampling: &SamplingParams| {
                let mut config = base.clone();
                if let Some(temperature) = sampling.temperature {
                    config.temperature = temperature;
                }
                config.top_p = sampling.top_p.or(config.top_p);
                if let Some(tokens) = sampling.max_tokens {
                    config.max_reply_tokens = u32::try_from(tokens).ok();
                }
                let (mut system, mut conversation) = (Vec::new(), Vec::new());
                for message in messages {
                    let text = message.content.as_str();
                    let said = match message.role {
                        LoopRole::System => {
                            system.push(text);
                            continue;
                        }
                        LoopRole::Assistant => ChatMessage::assistant(text),
                        // What a tool gave says in its text which one it was
                        _ => ChatMessage::user(text),
                    };
                    #[cfg(feature = "vision")]
                    let said = ChatMessage {
                        images: message.images.clone(),
                        ..said
                    };
                    conversation.push(said);
                }
                let provider = who.provider(&config);
                let answer = provider.generate(&conversation, &system.join("\n\n"));
                answer.map_err(|why| format!("{why:#}"))
            })
        })
    }
}

/// Asks the engines, and the fallback chain if none of them answers.
pub(crate) struct EngineLlmProvider {
    pub(crate) engines: Engines,
    pub(crate) base: AiConfig,
    pub(crate) want: Want,
    /// True while there is no place for it.
    pub(crate) waits: Arc<AtomicBool>,
    /// Who asks instead of the library, if somebody set one.
    pub(crate) injected: Option<Arc<dyn LlmProvider>>,
    pub(crate) fallback: Option<FallbackLlmProvider>,
    /// Who answered.
    pub(crate) winner: Arc<Mutex<Option<String>>>,
}

/// Whether the engine said that the request was wrong, which is not failing.
fn blames_the_request(error: &anyhow::Error) -> bool {
    let status = error.chain().find_map(|cause| {
        let status = cause.downcast_ref::<crate::http_client::HttpStatusError>();
        status.map(|error| error.status)
    });
    matches!(status, Some(400 | 404 | 413 | 422))
}

impl EngineLlmProvider {
    /// `ask` gives what it got and whether part of the answer went out already, and
    /// then nobody else can be asked. `None` is that nobody waits for it any more.
    fn through<R>(
        &self,
        stop: &dyn Fn() -> bool,
        ask: impl Fn(&dyn LlmProvider) -> (Result<R>, bool),
    ) -> Result<Option<R>> {
        let mut want = self.want.clone();
        let mut first = None;
        for last in [false, true] {
            self.waits.store(true, Ordering::Relaxed);
            let place = self.engines.pool.acquire_unless(&want, stop);
            self.waits.store(false, Ordering::Relaxed);
            let place = match place {
                Ok(Some(place)) => place,
                Ok(None) => return Ok(None),
                Err(why) => {
                    first.get_or_insert(why.into());
                    break;
                }
            };
            let config = self.engines.config(place.index(), &self.base);
            let label = config.provider.display_name().to_string();
            let (answer, went_out) = match &self.injected {
                Some(provider) => ask(provider.as_ref()),
                None => ask(&ConfigLlmProvider::new(config)),
            };
            let why = match answer {
                Ok(answer) => {
                    place.worked();
                    *self.winner.lock().unwrap_or_else(|e| e.into_inner()) = Some(label);
                    return Ok(Some(answer));
                }
                Err(why) => why,
            };
            log::warn!("engine '{}' did not answer: {why:#}", place.engine());
            want.avoid = Some(place.engine().to_string());
            match blames_the_request(&why) {
                true => drop(place),
                false => place.failed(),
            }
            first.get_or_insert(why);
            if went_out {
                return Err(first.unwrap_or_else(|| anyhow::anyhow!("no engine")));
            }
            let others = self.engines.pool.able(&want).map_or(0, |able| able.len());
            if last || others < 2 {
                break;
            }
        }
        let first = first.unwrap_or_else(|| anyhow::anyhow!("no engine"));
        let Some(fallback) = &self.fallback else {
            *self.winner.lock().unwrap_or_else(|e| e.into_inner()) = None;
            return Err(first);
        };
        if stop() {
            return Ok(None);
        }
        // The first one is what there is to fix
        let answer = ask(fallback).0;
        answer.map(Some).map_err(|_| first)
    }
}

const NOBODY_STOPS_IT: &dyn Fn() -> bool = &|| false;

impl LlmProvider for EngineLlmProvider {
    fn generate(&self, conversation: &[ChatMessage], system_prompt: &str) -> Result<String> {
        let ask = |p: &dyn LlmProvider| (p.generate(conversation, system_prompt), false);
        Ok(self.through(NOBODY_STOPS_IT, ask)?.unwrap_or_default())
    }

    fn generate_with_grammar(
        &self,
        conversation: &[ChatMessage],
        system_prompt: &str,
        grammar: &str,
    ) -> Result<String> {
        let ask = |p: &dyn LlmProvider| {
            let answer = p.generate_with_grammar(conversation, system_prompt, grammar);
            (answer, false)
        };
        Ok(self.through(NOBODY_STOPS_IT, ask)?.unwrap_or_default())
    }

    fn generate_streaming(
        &self,
        conversation: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let ask = |p: &dyn LlmProvider| {
            listened(tx, |tx| {
                p.generate_streaming(conversation, system_prompt, tx)
            })
        };
        self.through(NOBODY_STOPS_IT, ask).map(|_| ())
    }

    fn generate_streaming_cancellable(
        &self,
        conversation: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
        cancel_token: &CancellationToken,
    ) -> Result<()> {
        let ask = |p: &dyn LlmProvider| {
            listened(tx, |tx| {
                p.generate_streaming_cancellable(conversation, system_prompt, tx, cancel_token)
            })
        };
        if self
            .through(&|| cancel_token.is_cancelled(), ask)?
            .is_none()
        {
            let _ = tx.send(AiResponse::Cancelled(String::new()));
        }
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "engines"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::MockHttpServer;

    fn at(name: &str, server: &MockHttpServer) -> EngineConfig {
        EngineConfig::new(name)
            .with_provider(Some(AiProvider::LMStudio))
            .with_url(Some(server.url()))
    }

    fn says(server: &MockHttpServer, text: &str) {
        let answer = serde_json::json!({"choices": [{"message": {"content": text}}]});
        server.enqueue_json(200, answer);
    }

    fn assistant(engines: Vec<EngineConfig>, config: EnginePoolConfig) -> crate::AiAssistant {
        let mut ai = crate::AiAssistant::new();
        ai.config.selected_model = "m".to_string();
        let engines = Engines::new(engines, config, &ai.config);
        ai.set_engines(engines.unwrap());
        ai
    }

    #[test]
    fn each_one_is_asked_where_it_is() {
        let (one, two) = (MockHttpServer::start(), MockHttpServer::start());
        says(&one, "from one");
        says(&two, "from two");
        let engines = vec![at("one", &one), at("two", &two)];
        let mut ai = assistant(engines, EnginePoolConfig::default());
        for answer in ["from one", "from two"] {
            let said = ai.generate_sync("hi".to_string(), "");
            assert_eq!(said.unwrap(), answer);
        }
        let status = ai.engines().unwrap().pool().status();
        assert!(status.iter().all(|e| (e.served, e.in_use) == (1, 0)));
    }

    #[test]
    fn another_answers_for_the_one_that_fails_but_not_for_a_wrong_request() {
        for (status, answer, failed) in [(500, Ok("well"), 1), (400, Ok("well"), 0)] {
            let (one, two) = (MockHttpServer::start(), MockHttpServer::start());
            // Once for each retry of the library
            for _ in 0..8 {
                one.enqueue_text(status, "no");
            }
            says(&two, "well");
            let engines = vec![at("one", &one), at("two", &two)];
            let mut ai = assistant(engines, EnginePoolConfig::default());
            let said = ai.generate_sync("hi".to_string(), "");
            assert_eq!(said.as_deref().map_err(|e| e.to_string()), answer);
            let status = ai.engines().unwrap().pool().status();
            assert_eq!(status[0].failed, failed);
        }
    }

    #[test]
    fn who_could_answer_and_where() {
        let base = AiConfig {
            api_key: "ours".to_string(),
            ..Default::default()
        };
        let list = vec![
            EngineConfig::new("here").with_models(vec!["small".to_string()]),
            EngineConfig::new("cloud").with_provider(Some(AiProvider::Groq)),
        ];
        let engines = Engines::new(list, EnginePoolConfig::default(), &base).unwrap();
        let places = engines.pool().status();
        let places: Vec<usize> = places.iter().map(|e| e.max_at_once).collect();
        assert_eq!(places, [1, 8]);
        // The key of one service is not for another
        assert_eq!(engines.config(0, &base).api_key, "ours");
        assert_eq!(engines.config(1, &base).api_key, "");
        let big = engines.who_could(&base, &Want::model("big"));
        assert_eq!(big, [AiProvider::Groq]);
        // The first goes where the assistant goes, and the request can change that
        assert_eq!(engines.of(&AiProvider::Groq), ["here", "cloud"]);
        assert_eq!(engines.of(&base.provider), ["here"]);
    }

    #[test]
    fn what_cannot_be_is_an_error() {
        let base = AiConfig::default();
        let engine = || EngineConfig::new("a");
        for (list, why) in [
            (vec![EngineConfig::new(" ")], "no name"),
            (vec![engine(), engine()], "two with that name"),
            (
                vec![engine().with_max_at_once(Some(0))],
                "`max_at_once` is 0",
            ),
            (
                vec![engine().with_api_key_env(Some("NOT_SET_ANYWHERE_X".into()))],
                "NOT_SET_ANYWHERE_X is not there",
            ),
        ] {
            let error = Engines::new(list, EnginePoolConfig::default(), &base).unwrap_err();
            assert!(error.contains(why), "{error}");
        }
    }

    #[test]
    fn the_status_says_why_there_was_no_place() {
        for (error, status) in [
            (EngineError::QueueFull, Some(503)),
            (EngineError::TimedOut, Some(503)),
            (EngineError::Down("model m".into()), Some(503)),
            (EngineError::None("model m".into()), Some(404)),
        ] {
            assert_eq!(status_without_a_place(&error.to_string()), status);
        }
        assert_eq!(status_without_a_place("HTTP 500: oh"), None);
    }

    #[cfg(feature = "autonomous")]
    #[test]
    fn the_agents_of_an_assistant_ask_its_engines_as_they_sample() {
        use crate::agent_wiring::chat_to_loop_message as says_it;
        let (one, two) = (MockHttpServer::start(), MockHttpServer::start());
        says(&one, "from one");
        says(&two, "from two");
        let engines = vec![
            at("one", &one).with_models(vec!["m".to_string()]),
            at("two", &two).with_models(vec!["big".to_string()]),
        ];
        let ai = assistant(engines, EnginePoolConfig::default());
        let conversation = [
            says_it("system", "be brief"),
            says_it("user", "hi"),
            says_it("assistant", "[call]"),
            says_it("tool", "[Tool: x] 7"),
            says_it("system", "you know this"),
        ];
        let sampling = crate::autonomous_loop::SamplingParams::new()
            .with_temperature(Some(0.25))
            .with_max_tokens(Some(33));
        let own = ai.agent_generator();
        assert_eq!(own(&conversation, &sampling).unwrap(), "from one");
        let big = ai.agent_generators()(Some("big"));
        assert_eq!(big(&conversation, &sampling).unwrap(), "from two");

        let (_, _, body) = one.last_request().unwrap();
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (&body["temperature"], &body["max_tokens"]),
            (&0.25.into(), &33.into())
        );
        let sent: Vec<_> = body["messages"].as_array().unwrap().iter().collect();
        let sent: Vec<_> = sent.iter().map(|m| (&m["role"], &m["content"])).collect();
        let text = |role: &str, text: &str| (role.into(), text.into());
        let wanted: Vec<(serde_json::Value, serde_json::Value)> = vec![
            text("system", "be brief\n\nyou know this"),
            text("user", "hi"),
            text("assistant", "[call]"),
            text("user", "[Tool: x] 7"),
        ];
        assert_eq!(sent, wanted.iter().map(|(r, c)| (r, c)).collect::<Vec<_>>());

        let none = ai.agent_generators()(Some("other"));
        let error = none(&conversation, &sampling).unwrap_err();
        assert!(error.contains("other"), "{error}");
    }

    #[cfg(feature = "eval")]
    #[test]
    fn the_models_of_an_ensemble_take_their_places() {
        use crate::model_ensemble::{Ensemble, EnsembleBuilder, EnsembleModel};
        let (one, two) = (MockHttpServer::start(), MockHttpServer::start());
        for _ in 0..3 {
            says(&one, "yes");
        }
        let mut cloud = at("two", &two);
        cloud.provider = Some(AiProvider::Groq);
        cloud.url = None;
        let base = AiConfig::default();
        let engines = vec![at("one", &one), cloud];
        let engines = Engines::new(engines, EnginePoolConfig::default(), &base).unwrap();
        let of = |models: &[(&str, &str)]| -> Ensemble {
            let models = models.iter().map(|(id, of)| EnsembleModel::new(*id, *of));
            models
                .fold(EnsembleBuilder::new(), |b, m| b.add_model(m))
                .build()
        };
        let asked = [("a", "lmstudio"), ("b", "lm-studio"), ("c", "LMStudio")];
        let result = of(&asked).execute_with_engines("yes or no?", &engines, &base);
        let errors: Vec<_> = result.model_responses.iter().map(|r| &r.error).collect();
        assert_eq!(result.response, "yes", "{errors:?}");
        assert!(result.model_responses.iter().all(|r| r.success));
        // It has one place, so they went one by one and nobody went to the other
        let status = engines.pool().status();
        assert_eq!((status[0].served, status[1].served), (3, 0));
        let mut models: Vec<String> = one
            .all_requests()
            .iter()
            .map(|(_, _, body)| serde_json::from_str::<serde_json::Value>(body).unwrap())
            .map(|body| body["model"].as_str().unwrap().to_string())
            .collect();
        models.sort();
        assert_eq!(models, ["a", "b", "c"]);

        let result = of(&[("a", "vllm"), ("b", "what")]).execute_with_engines("?", &engines, &base);
        let errors = result
            .model_responses
            .iter()
            .map(|r| r.error.clone().unwrap());
        let errors: Vec<String> = errors.collect();
        assert!(errors[0].contains("no engine asks"), "{errors:?}");
        assert!(errors[1].contains("what"), "{errors:?}");
    }

    #[cfg(feature = "eval")]
    #[test]
    fn a_model_of_an_ensemble_has_its_time_from_when_it_has_a_place() {
        use crate::model_ensemble::{Ensemble, EnsembleConfigBuilder, EnsembleModel};
        use std::time::Duration;
        let server = MockHttpServer::start();
        says(&server, "yes");
        let base = AiConfig::default();
        let engines = vec![at("one", &server)];
        let engines = Engines::new(engines, EnginePoolConfig::default(), &base).unwrap();
        let busy = engines.pool().acquire(&Want::any()).unwrap();
        let mut ensemble = EnsembleConfigBuilder::new().add_model(EnsembleModel::new("a", ""));
        ensemble = ensemble.timeout(Duration::from_millis(400));
        let (engines, ensemble) = (engines.clone(), Ensemble::new(ensemble.build()));
        let asking = std::thread::spawn(move || {
            ensemble.execute_with_engines("?", &engines, &AiConfig::default())
        });
        std::thread::sleep(Duration::from_millis(700));
        drop(busy);
        let result = asking.join().unwrap();
        assert_eq!(result.response, "yes", "{:?}", result.model_responses);
        assert!(result.model_responses[0].duration < Duration::from_millis(400));
    }
}
