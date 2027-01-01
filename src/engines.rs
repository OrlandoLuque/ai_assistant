// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! Several engines, and who answers each request.
//!
//! An engine is whatever runs models and can do so many at once: an Ollama on this
//! machine, another on the one next door, an account in the cloud. An [`EnginePool`]
//! knows which models each one has and how busy it is. Before asking, one takes a
//! place with [`acquire`](EnginePool::acquire); the place goes back when the
//! [`Lease`] is dropped. When they are all busy one waits, in a queue with a limit.
//!
//! ```rust
//! use ai_assistant::engines::{Engine, EnginePool, Want};
//!
//! # fn main() -> Result<(), ai_assistant::engines::EngineError> {
//! let pool = EnginePool::new(vec![
//!     Engine::new("desk").with_max_at_once(2),
//!     Engine::new("laptop").with_models(vec!["llama3.2:3b".into()]),
//! ]);
//! let place = pool.acquire(&Want::model("qwen2.5:14b"))?;
//! assert_eq!(place.engine(), "desk");
//! # Ok(())
//! # }
//! ```
//!
//! It says who, and does not ask anything itself: that is of whoever holds the place.

use crate::priority_queue::Priority;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Something that runs models.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Engine {
    pub name: String,
    /// The ones it has. None said is any.
    pub models: Vec<String>,
    /// How many requests it takes at once.
    pub max_at_once: usize,
    /// The kinds of task it is kept for. With none it takes what has no engine of
    /// its own.
    pub tasks: Vec<String>,
    /// Its share when it is the turn of several.
    pub weight: u32,
}

impl Engine {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            models: Vec::new(),
            max_at_once: 1,
            tasks: Vec::new(),
            weight: 1,
        }
    }
}

with_setters!(Engine {
    with_name -> name: String,
    with_models -> models: Vec<String>,
    with_max_at_once -> max_at_once: usize,
    with_tasks -> tasks: Vec<String>,
    with_weight -> weight: u32,
});

/// Which one, among those that can.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EngineOrder {
    /// The one with the smallest part of its places taken, and in turns when equal.
    #[default]
    Freest,
    /// In turns, each as many as its weight.
    Turns,
    /// The first of the list with a place.
    First,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct EnginePoolConfig {
    pub order: EngineOrder,
    /// Whether a task whose engines are all busy goes to one that is not for it.
    pub overflow_tasks: bool,
    /// How many can wait for a place. One more is an error.
    pub max_waiting: usize,
    /// And how many of them of the same user.
    pub max_waiting_per_user: Option<usize>,
    #[serde(rename = "max_wait_secs", with = "secs")]
    pub max_wait: Duration,
    /// Who waits goes up one priority each time this passes.
    #[serde(rename = "patience_secs", with = "secs")]
    pub patience: Duration,
    /// After this many failures in a row an engine is left alone for `recovery`, if
    /// there is another that can.
    pub max_failures: u32,
    #[serde(rename = "recovery_secs", with = "secs")]
    pub recovery: Duration,
}

/// Times as seconds, which is how one writes them.
mod secs {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    pub fn serialize<S: Serializer>(time: &Duration, to: S) -> Result<S::Ok, S::Error> {
        to.serialize_f64(time.as_secs_f64())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Duration, D::Error> {
        let secs = f64::deserialize(from)?;
        Duration::try_from_secs_f64(secs).map_err(serde::de::Error::custom)
    }
}

impl Default for EnginePoolConfig {
    fn default() -> Self {
        Self {
            order: EngineOrder::Freest,
            overflow_tasks: false,
            max_waiting: 64,
            max_waiting_per_user: None,
            max_wait: Duration::from_secs(300),
            patience: Duration::from_secs(60),
            max_failures: 3,
            recovery: Duration::from_secs(30),
        }
    }
}

with_setters!(EnginePoolConfig {
    with_order -> order: EngineOrder,
    with_overflow_tasks -> overflow_tasks: bool,
    with_max_waiting -> max_waiting: usize,
    with_max_waiting_per_user -> max_waiting_per_user: Option<usize>,
    with_max_wait -> max_wait: Duration,
    with_patience -> patience: Duration,
    with_max_failures -> max_failures: u32,
    with_recovery -> recovery: Duration,
});

/// What a request needs of an engine.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Want {
    pub model: Option<String>,
    pub task: Option<String>,
    pub priority: Priority,
    /// Among equals, the users take turns.
    pub user: Option<String>,
    /// These engines and no others. None said is any.
    pub only: Vec<String>,
    /// Not this one, if there is another.
    pub avoid: Option<String>,
}

impl Want {
    pub fn any() -> Self {
        Self::default()
    }

    pub fn model(model: impl Into<String>) -> Self {
        Self::any().with_model(Some(model.into()))
    }
}

with_setters!(Want {
    with_model -> model: Option<String>,
    with_task -> task: Option<String>,
    with_priority -> priority: Priority,
    with_user -> user: Option<String>,
    with_only -> only: Vec<String>,
    with_avoid -> avoid: Option<String>,
});

/// Why there is no place.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineError {
    /// No engine has that model, or is for that task, or is called that.
    None(String),
    /// The ones that could are down.
    Down(String),
    QueueFull,
    TimedOut,
}

impl EngineError {
    /// How the text of each one begins or ends, for who only has the text.
    pub(crate) const NONE: &'static str = "no engine for";
    pub(crate) const DOWN: &'static str = "do not answer";
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None(what) => write!(f, "{} {what}", Self::NONE),
            Self::Down(what) => write!(f, "the engines for {what} {}", Self::DOWN),
            Self::QueueFull => write!(f, "all the engines are busy and too many wait"),
            Self::TimedOut => write!(f, "all the engines were busy for too long"),
        }
    }
}

impl std::error::Error for EngineError {}

/// How an engine is now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct EngineStatus {
    pub name: String,
    pub in_use: usize,
    pub max_at_once: usize,
    /// Whether requests go to it.
    pub up: bool,
    pub served: u64,
    pub failed: u64,
}

struct Slot {
    engine: Engine,
    in_use: usize,
    healthy: bool,
    /// In a row.
    failures: u32,
    away_until: Option<Instant>,
    /// What its weight has given it and it has not spent yet.
    credit: i64,
    served: u64,
    failed: u64,
}

impl Slot {
    fn new(engine: Engine) -> Self {
        Self {
            engine,
            in_use: 0,
            healthy: true,
            failures: 0,
            away_until: None,
            credit: 0,
            served: 0,
            failed: 0,
        }
    }

    fn up(&self, now: Instant) -> bool {
        self.healthy && self.away_until.is_none_or(|until| until <= now)
    }

    fn places(&self) -> usize {
        self.engine.max_at_once.max(1)
    }
}

type Give = Box<dyn FnOnce(Result<Lease, EngineError>) + Send>;

struct Waiter {
    id: u64,
    want: Want,
    since: Instant,
    give: Give,
}

#[derive(Default)]
struct State {
    slots: Vec<Slot>,
    /// From the first to come to the last.
    waiting: Vec<Waiter>,
    next_id: u64,
    /// When each user got their last place, while somebody waits.
    turns: HashMap<String, u64>,
}

struct Shared {
    config: EnginePoolConfig,
    state: Mutex<State>,
}

/// The engines and who waits for them. A copy is the same pool.
#[derive(Clone)]
pub struct EnginePool {
    shared: Arc<Shared>,
}

/// A place in an engine, until it is dropped.
pub struct Lease {
    pool: EnginePool,
    index: usize,
    name: String,
}

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Lease").field(&self.name).finish()
    }
}

impl Lease {
    pub fn engine(&self) -> &str {
        &self.name
    }

    /// Where it is in the list that the pool was made with.
    pub fn index(&self) -> usize {
        self.index
    }

    /// The engine answered: whatever it failed before is forgotten.
    pub fn worked(self) {
        let mut state = self.pool.state();
        let slot = &mut state.slots[self.index];
        slot.served += 1;
        slot.failures = 0;
        slot.away_until = None;
    }

    /// The engine did not answer. Not for a request that was wrong.
    pub fn failed(self) {
        let config = &self.pool.shared.config;
        let mut state = self.pool.state();
        let slot = &mut state.slots[self.index];
        slot.failed += 1;
        slot.failures += 1;
        if slot.failures >= config.max_failures.max(1) {
            slot.away_until = Some(Instant::now() + config.recovery);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.pool.state();
        let slot = &mut state.slots[self.index];
        slot.in_use = slot.in_use.saturating_sub(1);
        drop(state);
        self.pool.serve();
    }
}

/// A place in the queue. Dropping it is not waiting any more.
#[must_use = "dropping it leaves the queue"]
pub struct Waiting {
    pool: EnginePool,
    id: u64,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut state = self.pool.state();
        let at = state.waiting.iter().position(|w| w.id == self.id);
        let gone = at.map(|at| state.waiting.remove(at));
        // What `give` holds can be a place, and giving it back needs the pool
        drop(state);
        drop(gone);
    }
}

impl EnginePool {
    pub fn new(engines: Vec<Engine>) -> Self {
        Self::with_config(engines, EnginePoolConfig::default())
    }

    pub fn with_config(engines: Vec<Engine>, config: EnginePoolConfig) -> Self {
        let state = State {
            slots: engines.into_iter().map(Slot::new).collect(),
            ..Default::default()
        };
        let shared = Shared {
            config,
            state: Mutex::new(state),
        };
        Self {
            shared: Arc::new(shared),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Takes a place, waiting for it if it has to.
    pub fn acquire(&self, want: &Want) -> Result<Lease, EngineError> {
        // Nobody stops it, so there is always one or an error
        let place = self.acquire_unless(want, &|| false)?;
        place.ok_or(EngineError::TimedOut)
    }

    /// The same, and gives up with `None` when `stop` says so.
    pub fn acquire_unless(
        &self,
        want: &Want,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Lease>, EngineError> {
        let (tx, rx) = mpsc::channel();
        let _waiting = self.acquire_then(want.clone(), move |place| {
            // If nobody listens the place goes back by itself
            let _ = tx.send(place);
        });
        let until = Instant::now() + self.shared.config.max_wait;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            // Nobody tells when an engine that was left alone can be tried again
            match rx.recv_timeout(left.min(Duration::from_millis(100))) {
                Ok(place) => return place.map(Some),
                Err(_) if stop() => return Ok(None),
                Err(_) if left.is_zero() => return Err(EngineError::TimedOut),
                Err(_) => self.serve(),
            }
        }
    }

    /// Calls `give` with the place when there is one, which can be before this
    /// returns. For who cannot stop to wait; how long is up to them, and dropping
    /// what it returns is waiting no more.
    pub fn acquire_then(
        &self,
        want: Want,
        give: impl FnOnce(Result<Lease, EngineError>) + Send + 'static,
    ) -> Waiting {
        let mut state = self.state();
        state.next_id += 1;
        let id = state.next_id;
        state.waiting.push(Waiter {
            id,
            want,
            since: Instant::now(),
            give: Box::new(give),
        });
        drop(state);
        self.serve();
        self.refuse_if_too_many(id);
        Waiting {
            pool: self.clone(),
            id,
        }
    }

    fn refuse_if_too_many(&self, id: u64) {
        let config = &self.shared.config;
        let mut state = self.state();
        let Some(at) = state.waiting.iter().position(|waiter| waiter.id == id) else {
            return;
        };
        let user = &state.waiting[at].want.user;
        let of_the_user = state.waiting.iter().filter(|w| w.want.user == *user);
        let too_many = state.waiting.len() > config.max_waiting
            || user.is_some()
                && config
                    .max_waiting_per_user
                    .is_some_and(|max| of_the_user.count() > max);
        if too_many {
            let waiter = state.waiting.remove(at);
            drop(state);
            (waiter.give)(Err(EngineError::QueueFull));
        }
    }

    /// Gives the free places to who waits for them.
    fn serve(&self) {
        let mut given = Vec::new();
        let mut state = self.state();
        let now = Instant::now();
        let order = self.order_of_the_queue(&state, now);
        for id in order {
            let Some(at) = state.waiting.iter().position(|waiter| waiter.id == id) else {
                continue;
            };
            let want = state.waiting[at].want.clone();
            let place = match self.choose(&mut state, &want, now) {
                Ok(None) => continue,
                Ok(Some(index)) => {
                    let slot = &mut state.slots[index];
                    slot.in_use += 1;
                    Ok(Lease {
                        pool: self.clone(),
                        index,
                        name: slot.engine.name.clone(),
                    })
                }
                Err(why) => Err(why),
            };
            if let Some(user) = want.user.filter(|_| place.is_ok()) {
                let last = state.turns.values().max().copied().unwrap_or(0);
                state.turns.insert(user, last + 1);
            }
            given.push((state.waiting.remove(at).give, place));
        }
        if state.waiting.is_empty() {
            state.turns.clear();
        }
        // Whoever gets it can ask for another from there
        drop(state);
        for (give, place) in given {
            give(place);
        }
    }

    fn order_of_the_queue(&self, state: &State, now: Instant) -> Vec<u64> {
        let patience = self.shared.config.patience.as_millis().max(1);
        let mut order: Vec<_> = state.waiting.iter().collect();
        order.sort_by_key(|waiter| {
            let waited = now.saturating_duration_since(waiter.since).as_millis() / patience;
            let level = i128::from(waiter.want.priority.value()) - waited as i128;
            let user = waiter.want.user.as_ref();
            let turn = user.and_then(|u| state.turns.get(u)).copied().unwrap_or(0);
            (level, turn, waiter.id)
        });
        order.into_iter().map(|waiter| waiter.id).collect()
    }

    /// The engine for a request: none if the ones that can are busy.
    fn choose(
        &self,
        state: &mut State,
        want: &Want,
        now: Instant,
    ) -> Result<Option<usize>, EngineError> {
        let (mut able, mut others) = able(&state.slots, want)?;
        if !self.shared.config.overflow_tasks {
            others.clear();
        }
        // One that has failed is left alone only if there is another: asking it says
        // more than «nobody is up», and it may be back
        let mut all = able.iter().chain(&others);
        let some = all.any(|index| state.slots[*index].up(now));
        let up = |index: &usize| match some {
            true => state.slots[*index].up(now),
            false => state.slots[*index].healthy,
        };
        able.retain(up);
        others.retain(up);
        if able.is_empty() && others.is_empty() {
            return Err(EngineError::Down(what_of(want)));
        }
        for mut group in [able, others] {
            let avoided = |index: &usize| {
                want.avoid.as_deref() == Some(state.slots[*index].engine.name.as_str())
            };
            if !group.iter().all(avoided) {
                group.retain(|index| !avoided(index));
            }
            group.retain(|index| state.slots[*index].in_use < state.slots[*index].places());
            if let Some(index) = self.pick(&mut state.slots, group) {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    fn pick(&self, slots: &mut [Slot], mut group: Vec<usize>) -> Option<usize> {
        if self.shared.config.order == EngineOrder::First {
            return group.first().copied();
        }
        if self.shared.config.order == EngineOrder::Freest {
            let least = group.iter().copied().min_by(|a, b| {
                let (a, b) = (&slots[*a], &slots[*b]);
                (a.in_use * b.places()).cmp(&(b.in_use * a.places()))
            })?;
            let (used, places) = (slots[least].in_use, slots[least].places());
            group.retain(|i| slots[*i].in_use * places == used * slots[*i].places());
        }
        // Each gets its weight, and the one that goes pays for all of them
        let mut all = 0;
        for index in &group {
            let weight = i64::from(slots[*index].engine.weight.max(1));
            slots[*index].credit += weight;
            all += weight;
        }
        let most = group.iter().map(|index| slots[*index].credit).max()?;
        let next = group.into_iter().find(|i| slots[*i].credit == most)?;
        slots[next].credit -= all;
        Some(next)
    }

    pub fn config(&self) -> &EnginePoolConfig {
        &self.shared.config
    }

    /// Says whether an engine answers, for who looks at it from time to time. It
    /// gives what was said before.
    pub fn set_up(&self, index: usize, up: bool) -> bool {
        let mut state = self.state();
        let slot = state.slots.get_mut(index);
        let before = slot.is_some_and(|slot| std::mem::replace(&mut slot.healthy, up));
        drop(state);
        self.serve();
        before
    }

    /// Whether requests go to an engine.
    pub fn is_up(&self, index: usize) -> bool {
        let state = self.state();
        state
            .slots
            .get(index)
            .is_some_and(|slot| slot.up(Instant::now()))
    }

    pub fn set_models(&self, index: usize, models: Vec<String>) {
        if let Some(slot) = self.state().slots.get_mut(index) {
            slot.engine.models = models;
        }
        self.serve();
    }

    /// The engines that could answer, free or not, by their place in the list.
    pub fn able(&self, want: &Want) -> Result<Vec<usize>, EngineError> {
        let state = self.state();
        let (mut able, others) = able(&state.slots, want)?;
        if self.shared.config.overflow_tasks {
            able.extend(others);
        }
        Ok(able)
    }

    /// How many wait for a place.
    pub fn waiting(&self) -> usize {
        self.state().waiting.len()
    }

    pub fn status(&self) -> Vec<EngineStatus> {
        let now = Instant::now();
        let state = self.state();
        let status = state.slots.iter().map(|slot| EngineStatus {
            name: slot.engine.name.clone(),
            in_use: slot.in_use,
            max_at_once: slot.places(),
            up: slot.up(now),
            served: slot.served,
            failed: slot.failed,
        });
        status.collect()
    }

    /// Asks for each part of a job, as many at once as there are places. A part that
    /// fails is tried once more, in another engine if there is one.
    pub fn split<T: Sync, R: Send>(
        &self,
        want: &Want,
        parts: &[T],
        ask: impl Fn(&str, &T) -> Result<R, String> + Sync,
    ) -> Parts<R> {
        let places = match self.able(want) {
            Ok(able) => {
                let state = self.state();
                let places = able.iter().map(|index| state.slots[*index].places());
                places.sum::<usize>()
            }
            Err(why) => {
                let refused = parts.iter().map(|_| Err(why.to_string()));
                return Parts(refused.collect());
            }
        };
        let next = AtomicUsize::new(0);
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|scope| {
            for _ in 0..places.min(parts.len()) {
                let (tx, next, ask) = (tx.clone(), &next, &ask);
                scope.spawn(move || {
                    while let Some((at, part)) = {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        parts.get(at).map(|part| (at, part))
                    } {
                        let _ = tx.send((at, self.ask_twice(want, |engine| ask(engine, part))));
                    }
                });
            }
        });
        drop(tx);
        let mut answers: Vec<_> = parts.iter().map(|_| None).collect();
        for (at, answer) in rx {
            answers[at] = Some(answer);
        }
        let lost = || Err("it was not asked".to_string());
        Parts(
            answers
                .into_iter()
                .map(|a| a.unwrap_or_else(lost))
                .collect(),
        )
    }

    fn ask_twice<R>(
        &self,
        want: &Want,
        ask: impl Fn(&str) -> Result<R, String>,
    ) -> Result<R, String> {
        let (first, engine) = match self.ask_one(want, &ask) {
            (Err(why), engine) => (why, engine),
            (answer, _) => return answer,
        };
        let again = want.clone().with_avoid(engine);
        let (second, _) = self.ask_one(&again, &ask);
        second.map_err(|why| match why == first {
            true => why,
            false => format!("{first}; and then: {why}"),
        })
    }

    fn ask_one<R>(
        &self,
        want: &Want,
        ask: impl Fn(&str) -> Result<R, String>,
    ) -> (Result<R, String>, Option<String>) {
        let place = match self.acquire(want) {
            Ok(place) => place,
            Err(why) => return (Err(why.to_string()), None),
        };
        let engine = place.engine().to_string();
        let answer = ask(&engine);
        match &answer {
            Ok(_) => place.worked(),
            Err(_) => place.failed(),
        }
        (answer, Some(engine))
    }

    /// Asks the same to every engine that can, each with its answer or its error.
    /// It costs as many times as engines there are.
    pub fn ask_all<R: Send>(
        &self,
        want: &Want,
        ask: impl Fn(&str) -> Result<R, String> + Sync,
    ) -> Result<Vec<(String, Result<R, String>)>, EngineError> {
        let names: Vec<String> = {
            let state = self.state();
            let (able, _) = able(&state.slots, want)?;
            let names = able.iter().map(|i| state.slots[*i].engine.name.clone());
            names.collect()
        };
        let answers = std::thread::scope(|scope| {
            let asked: Vec<_> = names
                .iter()
                .map(|name| {
                    let (want, ask) = (want.clone().with_only(vec![name.clone()]), &ask);
                    scope.spawn(move || self.ask_one(&want, ask).0)
                })
                .collect();
            let answers = asked.into_iter().map(|asked| {
                let lost = |_| Err("it ended without an answer".to_string());
                asked.join().unwrap_or_else(lost)
            });
            answers.collect::<Vec<_>>()
        });
        Ok(names.into_iter().zip(answers).collect())
    }
}

fn what_of(want: &Want) -> String {
    let only = Some(want.only.join(" or ")).filter(|names| !names.is_empty());
    let parts = [
        ("model", &want.model),
        ("task", &want.task),
        ("engine", &only),
    ];
    let said = parts
        .iter()
        .filter_map(|(what, value)| value.as_ref().map(|value| format!("{what} {value}")));
    match said.collect::<Vec<_>>().join(", ") {
        nothing if nothing.is_empty() => "any model".to_string(),
        said => said,
    }
}

/// The engines that can, and the ones that only could if a task may go to an engine
/// that is not for it.
fn able(slots: &[Slot], want: &Want) -> Result<(Vec<usize>, Vec<usize>), EngineError> {
    let has = |engine: &Engine| {
        let model = want.model.as_ref();
        model.is_none_or(|m| engine.models.is_empty() || engine.models.contains(m))
            && (want.only.is_empty() || want.only.contains(&engine.name))
    };
    let with_model: Vec<usize> = (0..slots.len())
        .filter(|i| has(&slots[*i].engine))
        .collect();
    let (mut able, mut others): (Vec<usize>, Vec<usize>) =
        with_model.iter().partition(|i| match &want.task {
            Some(task) => slots[**i].engine.tasks.contains(task),
            None => slots[**i].engine.tasks.is_empty(),
        });
    if able.is_empty() {
        // Nobody is for that task: the ones that are for none
        let free = |i: &usize| slots[*i].engine.tasks.is_empty();
        (able, others) = others.into_iter().partition(free);
    }
    if !want.only.is_empty() {
        able.append(&mut others);
    }
    match able.is_empty() && others.is_empty() {
        true => Err(EngineError::None(what_of(want))),
        false => Ok((able, others)),
    }
}

/// The answers to the parts of a job, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts<R>(pub Vec<Result<R, String>>);

impl<R> Parts<R> {
    /// The ones that failed twice, and why.
    pub fn missing(&self) -> Vec<(usize, &str)> {
        let parts = self.0.iter().enumerate();
        parts
            .filter_map(|(at, part)| part.as_ref().err().map(|why| (at, why.as_str())))
            .collect()
    }

    /// All of them, or which ones are missing.
    pub fn whole(self) -> Result<Vec<R>, String> {
        let missing = self.missing();
        if let Some((_, why)) = missing.first() {
            let which: Vec<String> = missing.iter().map(|(at, _)| (at + 1).to_string()).collect();
            let of = self.0.len();
            return Err(format!("parts {} of {of} failed: {why}", which.join(", ")));
        }
        Ok(self.0.into_iter().flatten().collect())
    }
}

/// How many are somewhere at once, in a test.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct AtOnce {
    now: AtomicUsize,
    most: AtomicUsize,
}

#[cfg(test)]
impl AtOnce {
    /// Goes in, waits until there have been `wanted` and goes out.
    pub(crate) fn meet(&self, wanted: usize) {
        let now = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        let begun = Instant::now();
        while self.most() < wanted && begun.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.now.fetch_sub(1, Ordering::SeqCst);
    }

    pub(crate) fn most(&self) -> usize {
        self.most.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(engines: Vec<Engine>) -> EnginePool {
        let quick = EnginePoolConfig::default().with_max_wait(Duration::from_millis(60));
        EnginePool::with_config(engines, quick)
    }

    fn goes_to(pool: &EnginePool, want: &Want) -> String {
        pool.acquire(want)
            .map_or_else(|e| e.to_string(), |p| p.name.clone())
    }

    #[test]
    fn the_freest_one_answers() {
        let small = Engine::new("small").with_max_at_once(2);
        let big = Engine::new("big").with_max_at_once(4);
        let pool = pool(vec![small, big]);
        let places: Vec<Lease> = (0..6)
            .map(|_| pool.acquire(&Want::any()).unwrap())
            .collect();
        let names: Vec<&str> = places.iter().map(Lease::engine).collect();
        assert_eq!(names[..3], ["small", "big", "big"]);
        assert_eq!(
            pool.acquire(&Want::any()).unwrap_err(),
            EngineError::TimedOut
        );
        assert_eq!(pool.waiting(), 0);
        drop(places);
        assert!(pool.status().iter().all(|engine| engine.in_use == 0));
    }

    #[test]
    fn in_turns_when_they_are_equal_and_each_its_weight() {
        let engines = vec![Engine::new("a").with_weight(2), Engine::new("b")];
        for order in [EngineOrder::Freest, EngineOrder::Turns] {
            let config = EnginePoolConfig::default().with_order(order);
            let pool = EnginePool::with_config(engines.clone(), config);
            let went: String = (0..6).map(|_| goes_to(&pool, &Want::any())).collect();
            assert_eq!(went.matches('a').count(), 4, "{went}");
        }
        let first = EnginePoolConfig::default().with_order(EngineOrder::First);
        let pool = EnginePool::with_config(engines, first);
        let went: String = (0..3).map(|_| goes_to(&pool, &Want::any())).collect();
        assert_eq!(went, "aaa");
    }

    #[test]
    fn a_model_goes_where_it_is() {
        let pool = pool(vec![
            Engine::new("any"),
            Engine::new("one").with_models(vec!["m".into()]),
        ]);
        let _busy = pool
            .acquire(&Want::any().with_only(vec!["any".into()]))
            .unwrap();
        assert_eq!(goes_to(&pool, &Want::model("m")), "one");
        let other = pool.acquire(&Want::model("other")).unwrap_err();
        assert_eq!(other, EngineError::TimedOut);
        pool.set_models(0, vec!["x".into()]);
        let other = pool.acquire(&Want::model("other")).unwrap_err();
        assert!(matches!(&other, EngineError::None(what) if what.contains("other")));
    }

    #[test]
    fn a_task_goes_to_its_engines_and_to_others_only_if_allowed() {
        let engines = vec![
            Engine::new("code").with_tasks(vec!["code".into()]),
            Engine::new("rest"),
        ];
        let code = Want::any().with_task(Some("code".into()));
        let strict = pool(engines.clone());
        assert_eq!(goes_to(&strict, &Want::any()), "rest");
        assert_eq!(
            goes_to(&strict, &Want::any().with_task(Some("poem".into()))),
            "rest"
        );
        let _busy = strict.acquire(&code).unwrap();
        assert_eq!(strict.acquire(&code).unwrap_err(), EngineError::TimedOut);

        let config = EnginePoolConfig::default().with_overflow_tasks(true);
        let open = EnginePool::with_config(engines, config);
        let _busy = open.acquire(&code).unwrap();
        assert_eq!(goes_to(&open, &code), "rest");
    }

    #[test]
    fn who_waits_gets_it_by_priority_and_then_by_turns() {
        let config = EnginePoolConfig::default().with_max_waiting(5);
        let pool = EnginePool::with_config(vec![Engine::new("e")], config);
        let busy = pool.acquire(&Want::any()).unwrap();
        let (tx, rx) = mpsc::channel();
        let ask = |who: &str, user: &str, priority| {
            let (tx, who) = (tx.clone(), who.to_string());
            let want = Want::any()
                .with_user(Some(user.into()))
                .with_priority(priority);
            // The place goes back once it is told
            pool.acquire_then(want, move |place| {
                tx.send((who, place.as_ref().err().cloned())).unwrap();
            })
        };
        let _all = [
            ask("ana 1", "ana", Priority::Normal),
            ask("ana 2", "ana", Priority::Normal),
            ask("luis", "luis", Priority::Normal),
            ask("later", "eva", Priority::Low),
            ask("first", "eva", Priority::High),
        ];
        let gone = ask("one too many", "x", Priority::High);
        let refused = rx.try_recv().unwrap();
        assert_eq!(refused.1, Some(EngineError::QueueFull));
        drop(gone);
        drop(busy);
        let order: Vec<String> = (0..5)
            .map(|_| rx.recv_timeout(Duration::from_secs(5)).unwrap().0)
            .collect();
        assert_eq!(order, ["first", "ana 1", "luis", "ana 2", "later"]);
    }

    #[test]
    fn who_has_waited_long_goes_before_a_higher_priority() {
        let config = EnginePoolConfig::default().with_patience(Duration::from_millis(5));
        let pool = EnginePool::with_config(vec![Engine::new("e")], config);
        let busy = pool.acquire(&Want::any()).unwrap();
        let (tx, rx) = mpsc::channel();
        let ask = |who: &'static str, priority| {
            let tx = tx.clone();
            let want = Want::any().with_priority(priority);
            pool.acquire_then(want, move |_| tx.send(who).unwrap())
        };
        let _old = ask("old", Priority::Background);
        std::thread::sleep(Duration::from_millis(60));
        let _new = ask("new", Priority::High);
        drop(busy);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), "old");
    }

    #[test]
    fn who_leaves_the_queue_does_not_take_a_place() {
        let pool = pool(vec![Engine::new("e")]);
        let busy = pool.acquire(&Want::any()).unwrap();
        let (tx, rx) = mpsc::channel();
        drop(pool.acquire_then(Want::any(), move |place| tx.send(place).unwrap()));
        drop(busy);
        assert!(rx.recv().is_err());
        assert_eq!(goes_to(&pool, &Want::any()), "e");
    }

    #[test]
    fn one_that_fails_is_left_alone_for_a_while() {
        let config = EnginePoolConfig::default()
            .with_max_failures(2)
            .with_recovery(Duration::from_millis(80))
            .with_order(EngineOrder::First);
        let pool = EnginePool::with_config(vec![Engine::new("e"), Engine::new("f")], config);
        pool.acquire(&Want::any()).unwrap().failed();
        pool.acquire(&Want::any()).unwrap().worked();
        pool.acquire(&Want::any()).unwrap().failed();
        pool.acquire(&Want::any()).unwrap().failed();
        assert_eq!(goes_to(&pool, &Want::any()), "f");
        // With nobody else it is asked all the same
        pool.set_up(1, false);
        assert!(!pool.status()[0].up);
        assert_eq!(goes_to(&pool, &Want::any()), "e");
        pool.set_up(1, true);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(goes_to(&pool, &Want::any()), "e");
        pool.set_up(0, false);
        pool.set_up(1, false);
        let down = pool.acquire(&Want::any()).unwrap_err();
        assert!(matches!(down, EngineError::Down(_)));
    }

    #[test]
    fn a_job_in_parts_says_which_are_missing() {
        let engines = vec![Engine::new("good").with_max_at_once(2), Engine::new("bad")];
        let config = EnginePoolConfig::default().with_max_failures(100);
        let pool = EnginePool::with_config(engines, config);
        let most = AtomicUsize::new(0);
        let now = AtomicUsize::new(0);
        let parts: Vec<u32> = (0..12).collect();
        let answers = pool.split(&Want::any(), &parts, |engine, part| {
            let at_once = now.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(at_once, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(15));
            now.fetch_sub(1, Ordering::SeqCst);
            match (engine, part) {
                ("bad", _) => Err("bad".to_string()),
                (_, 7) => Err("seven".to_string()),
                _ => Ok(part * 2),
            }
        });
        assert_eq!(most.load(Ordering::SeqCst), 3);
        assert_eq!(answers.0[3], Ok(6));
        let missing: Vec<usize> = answers.missing().iter().map(|(at, _)| *at).collect();
        assert_eq!(missing, [7]);
        let why = answers.whole().unwrap_err();
        assert!(why.contains("parts 8 of 12"), "{why}");

        let nobody = pool.split(&Want::any().with_only(vec!["x".into()]), &[1], |_, _| Ok(1));
        assert_eq!(nobody.missing().len(), 1);
    }

    #[test]
    fn the_same_to_all() {
        let pool = pool(vec![Engine::new("a"), Engine::new("b")]);
        let answers = pool
            .ask_all(&Want::any(), |engine| match engine {
                "a" => Ok("yes"),
                _ => Err("no".to_string()),
            })
            .unwrap();
        let expected = [
            ("a".to_string(), Ok("yes")),
            ("b".to_string(), Err("no".to_string())),
        ];
        assert_eq!(answers, expected);
    }
}
