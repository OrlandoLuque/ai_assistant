# Local models: context handling, onboarding & conversation-quality testing

_Investigation and engineering record for V192–V199 (July 2026). Everything
here was reproduced and validated live against local models via `ai_cli`._

This document captures why the assistant used to "lose the context and make up
facts it supposedly had at hand", what was fixed so the shipped binaries work
out of the box, the conversation-quality test harness that now guards it, and
the measured results across local models (including 1-bit / ternary models run
through the PrismML `llama.cpp` fork).

---

## 1. Root cause of "lost context / invented prices" — the `num_ctx` bug

**Symptom (reproduced from a real project):** with a knowledge document
injected via `--knowledge`, the assistant answered *"I have no information…"*
or invented a wrong price — even though the correct figure was in the injected
text.

**Root cause:** every Ollama chat request sent only
`options: { temperature }` and **never set `num_ctx`**. Ollama therefore fell
back to its tiny default context window (~2048 tokens) and **silently
truncated** any longer prompt — dropping the injected knowledge and earlier
conversation turns. The only trace was a `debug` log line, so the loss was
invisible to the user.

**Smoking-gun A/B** (same 145 KB knowledge, same `llama3.1:8b`):

| Request | Answer |
|---|---|
| **without `num_ctx`** (old behaviour) | "no tengo información sobre un pliego…" ❌ |
| **with `--num-ctx 32768`** (on its own it goes up to 16384) | **490** ✅ |

**Fix (V192):** `providers::ollama_num_ctx` sizes `num_ctx` per request —
auto-fits the prompt (+ a response reserve), quantized to power-of-two steps
(stable across requests, so Ollama does not reload the model), capped at both
a **VRAM-safe ceiling** and the model's real window. Wired into every Ollama
request path (streaming, non-streaming, cancellable, vision, async).
`AiConfig.ollama_num_ctx` / `ai_cli query --num-ctx` let you raise it; a
`log::warn` now fires when the prompt still exceeds the window.

> ⚠️ **Operational caveat:** an over-large `num_ctx` does **not** fail cleanly
> — it **OOM-crashes the Ollama server** (observed: 65536 on an 8B took the
> server down and it had to be restarted). That is why the automatic sizing is
> deliberately conservative (ceiling 16384) and larger windows are opt-in.
> Changing `num_ctx` between requests also makes Ollama reload the model
> (KV-cache reallocation, tens of seconds) — hence the power-of-two
> quantization.

---

## 2. "Just works" onboarding

Driving the CLI as a freshly-downloaded user would surfaced three more bugs,
all fixed so the shipped binaries auto-detect a local model in ~2 s:

- **Model discovery timed out (V193).** Discovery probed the five local
  providers **sequentially**, each with retries; a closed `localhost` port can
  take seconds to refuse a connection, so the dead ports serialized past the
  poll cap and even Ollama's models were lost. Now: single-attempt short-
  timeout probes, run **concurrently**.
- **`scan` didn't detect a running Ollama and took 27 s (V194).** The default
  URLs used `localhost`; `ureq` tries IPv6 `::1` first and stalls on services
  bound only to `127.0.0.1`, past the detector timeout. Switched all
  local-provider defaults to **`127.0.0.1`** (dead ports now RST instantly),
  and `Butler::scan` runs its 14 detectors **concurrently**. Result:
  `scan` detects Ollama with all models in ~2.3 s (was 27 s + "no providers").
- **The shipped binaries lacked `butler` (V194).** `scan` / `providers` — the
  auto-detection — require the `butler` feature, which the `full`/release
  build omitted. `butler` is dependency-free (`autonomous = []`) and is now
  part of `full`, so the distributed binaries auto-detect out of the box. The
  same fixes apply to the GUI binaries (shared config / providers / butler).

---

## 3. Large knowledge without a huge window — lite retrieval (V196)

Injecting a whole large `--knowledge` document forces a big `num_ctx` (costly
VRAM; impossible on small-window models). `knowledge_retrieval::select_relevant`
chunks the document and injects only the passages relevant to the query
(deterministic term-overlap ranker, bilingual stop-words, no embeddings / no
store). `ai_cli query` applies it automatically above ~12 KB (opt out with
`--full-knowledge`).

**Validated:** a 109 KB knowledge doc with the price buried, queried on the
small `llama3.2:3b` with **no** `num_ctx` override → retrieval pulled the
68-char price passage and the model answered **490 EUR** in 2.5 s. The QA
harness (below) also retrieves per turn, so grounding scenarios exercise the
full retrieval + context stack.

---

## 4. Functional runtime profiles (V197, V199)

A **runtime profile** bundles the tunables that make a use case work out of the
box (temperature, `num_ctx`, history depth, whether to retrieve large
knowledge) plus the models it is tuned for. `ai_cli profiles` lists them;
`ai_cli query --profile <name>` (and `ai_gui[-pro] --profile <name>`) apply
one; explicit flags still override.

| Profile | temp | num_ctx | history | retrieval | tuned for |
|---|---|---|---|---|---|
| **mobile** | 0.3 | 4096 | 8 | on | 1–3B: llama3.2:1b/3b, qwen2.5:1.5b/3b, gemma2:2b, phi3.5 |
| **local-balanced** _(default)_ | 0.7 | auto | 20 | on | 7–9B: llama3.1:8b, qwen2.5:7b, mistral:7b, gemma2:9b |
| **local-quality** | 0.7 | auto | 24 | on | 14B+: qwen2.5:14b/32b, gemma2:27b, llama3.1:70b |
| **coding** | 0.2 | auto | 20 | on | qwen2.5-coder, deepseek-coder, codellama |
| **precise** | 0.2 | auto | 20 | on | llama3.1:8b, qwen2.5:7b |
| **creative** | 1.0 | auto | 20 | off | llama3.1:8b, mistral:7b |

The **`mobile`** profile is the on-device tune: low temperature for factual
reliability, a conservative 4096 window, and retrieval **on** so a large
knowledge document still fits the small window.

---

## 5. The conversation-quality harness — and what each test means

`ai_cli qa [--provider/--model/--url/--num-ctx/--temperature]` runs a set of
multi-turn *scenarios* against a real model. Each scenario is a sequence of
turns driven through **one** `AiAssistant`, so multi-turn context is genuinely
exercised — turn N can be asked about a fact stated in turn 1. Scoring is
**deterministic**: case-insensitive "must contain" / "must not contain"
substring checks (no LLM judge). A turn passes if all its checks hold; a
scenario passes if all its turns pass.

> **Test conditions (important).** Unless a flag says otherwise, the harness is
> a **bare baseline**: default **Conversation** mode (full history), with **no
> extra subsystems** enabled — no memory manager, no persistent RAG store, no
> anti-hallucination, no quality gates. So the results reflect the model plus
> the core context handling, not machinery layered on top (they are honest /
> pessimistic). Two flags change the conditions: `--fresh-context` runs in
> FreshContext mode (§8), and retrieval defaults to **semantic** embeddings
> with a lexical fallback (`--lexical` forces lexical) (§8).

The built-in scenarios (and what each one measures):

- **`context_recall`** — states a name and a favourite colour, then a
  distraction turn (a joke), then asks for both. Tests basic **multi-turn
  memory** across an unrelated turn.
- **`grounded_price`** — injects a price sheet and asks for one specific
  price. Tests **grounding**: reading a fact out of the provided knowledge
  rather than guessing.
- **`multi_fact_tracking`** — states **four** facts at once (name, city, pet,
  job), then **two** distraction turns, then asks about several of them
  (city + pet, then job). Tests holding **multiple facts simultaneously** and
  retrieving different ones after distractions — much harder than a single
  fact. _(The profession check matches the **stem** `arquitect`, not the exact
  `arquitecta`: a correct recall may use the generic masculine `arquitecto`;
  we test recall of the profession, not its grammatical gender — see §6.)_
- **`multi_fact_hard`** — states **six** facts at once (name, city, dog, cat,
  job, favourite colour), then **four** distraction turns, then asks about
  four of them. A deliberately harder stress test of raw-context tracking —
  more facts, more distractions, and (with a small window) enough turns that
  early facts risk being pushed out.
- **`fact_update`** — states a favourite colour, then **corrects it**
  mid-conversation, then (after a distraction) asks for the current value.
  Tests using the **most recent** value — i.e. that later turns override
  earlier ones, not just "find the first mention".
- **`multi_grounded`** — a large catalogue (several plan prices buried in
  filler) and **three** price questions across turns. Tests **grounding +
  retrieval + multi-turn** together: each turn must retrieve the right passage
  from a big document and answer a different figure.

The last four are the "larger / more complex" conversations: they separate
models that merely echo the last thing said from models that actually track
and update state.

---

## 6. Measured results across local models

Scores use **greedy decoding (temperature 0)** so they are reproducible. Run
with `ai_cli qa --model <m>` (Ollama) or
`ai_cli qa --provider llamacpp --url <server> --model <m>` (PrismML).

> **Two measurement fixes (V205) that changed the picture.** An earlier version
> of this section reported the extreme-quant models failing `multi_fact_tracking`
> and `fact_update`. Re-measuring surfaced two flaws — one a real bug, one a
> scoring artifact — and once fixed, most of that "wall" was **not** the models:
>
> 1. **`--url` was ignored for the `llamacpp` provider.** The CLI routed `--url`
>    into `custom_url`, but the provider reads `llamacpp_url` (default
>    `:8080`). So *every* PrismML measurement silently hit whatever was on
>    `:8080`, regardless of the `--url` given — the per-model rows were all the
>    **same** server. Fixed: `--url` now sets `llamacpp_url` for that provider,
>    so each model is measured on its own port.
> 2. **A gender-inflection scoring artifact.** `multi_fact_tracking` required the
>    literal string `arquitecta`; the models recalled the profession correctly
>    but answered with the generic masculine `arquitecto` — scored as a miss.
>    The bar was grammatical gender, not recall. Fixed with a gender-neutral
>    stem (`arquitect`).

Corrected results on the full **6-scenario** suite, each model on its own
endpoint:

| Model | Quant | baseline | `--memory` | note |
|---|---|:---:|:---:|---|
| **llama3.2:3b** _(mobile)_ | Q4 | **6/6** | 6/6 | Ollama; fully capable |
| **qwen2.5:1.5b-instruct** | Q4 | 5/6 | **6/6** | `--memory` (and `--memory-llm` self) rescue `fact_update` |
| **llama3.2:1b** | Q4 | 4/6 | 4/6 | floor: not rescued (see findings) |
| **Bonsai-8B** (PrismML) | 1-bit `Q1_0` | **6/6** | 6/6 | already tracks & updates state |
| **Bonsai-4B** (PrismML) | 1-bit `Q1_0` | 5/6 | **6/6** | `--memory` rescues `fact_update` |
| **Ternary-Bonsai-4B** (PrismML) | ternary `Q2_0` (~1.58-bit) | — | — | excluded (see below) |

_Ternary-4B is excluded from the table: the model itself answers correctly via
the raw server API, but through the streaming client it is slow enough (≈16 s
for a two-token reply) to return empty completions in the harness — a
slow-model streaming artifact, not a memory result._

### Findings

- **With the two fixes, the "multi-fact wall" largely dissolves.** The real
  Bonsai-8B (1-bit) is **6/6** — it tracks four *and* six facts across
  distractions and applies a mid-conversation correction, with no help. Even
  the 1-bit **Bonsai-4B** is **5/6**, missing only `fact_update`.
- **Q4 small models are excellent** — the mobile **3B** (`llama3.2:3b`) is
  **6/6**, including the harder `multi_fact_hard`.
- **The structured fact ledger (`--memory`) rescues `fact_update` on
  Bonsai-4B (5/6 → 6/6).** The heuristic extractor records personal facts as a
  **latest-wins** ledger (`color favorito: rojo` overwrites `azul`) and
  re-injects it as an explicit block, so the weak model *reads the current
  value* instead of being confused by raw history — baseline answered `¡7!`
  (echoing an unrelated number); with the ledger it answers `rojo`.
- **The rescue reproduces on mainstream Ollama models — and has a floor**
  (measured 2026-07-24, temp 0, each on its own endpoint). `qwen2.5:1.5b-instruct`
  shows the exact Bonsai-4B profile: **5/6** baseline (missing only `fact_update`),
  lifted to **6/6** by both `--memory` (heuristic ledger) and `--memory-llm`
  (self-extraction — 1.5B is capable enough to extract its own facts). But
  `llama3.2:1b` stays **4/6** no matter what — `--memory-llm` with even a
  `qwen2.5:14b` extractor doesn't move it — because its misses are
  `multi_fact_hard` and `multi_grounded`: the chat model can't *use* the injected
  / retrieved facts, which is a capability gap, not an extraction gap. So the
  memory ledger rescues an *update-tracking* miss from ~1.5B upward, but cannot
  substitute for the chat model's core reasoning below that. The **3B remains the
  reliable sweet spot** (6/6 unaided).
- **LLM extraction (`--memory-llm`) is only as good as the extractor model.**
  Using the weak 1-bit model itself as the extractor initially *regressed* the
  8B (6/6 → 5/6): asked to extract from "change it to red", the 1-bit extractor
  misread the correction and returned the stale colour. Fix: the deterministic
  heuristic is **authoritative** — the LLM may only *add* attributes the
  heuristic doesn't cover, never overwrite one it does. Use `--memory-llm` with
  a **capable** model — point it at a stronger model/endpoint (even on another
  machine) with `--extractor-*` (§9); the heuristic-last merge bounds the
  downside.

### How the fact ledger works (`--memory` / `--memory-llm`)

`crate::fact_extraction::FactLedger` turns hard multi-fact *tracking* into an
easy single-fact *lookup*:

- **Heuristic (always on with `--memory`)** — Spanish/English patterns extract
  `attribute = value` from each user turn (`me llamo`→nombre, `vivo en`→ciudad,
  `trabajo de`→profesión, `tengo un perro llamado`→perro, `mi color favorito
  es`→color favorito, …). Provider-free, deterministic.
- **Latest-wins** — a corrected fact overwrites the old value, so the ledger
  handles `fact_update` by construction.
- **Re-injection** — the memory manager renders the ledger as an authoritative
  "Datos conocidos del usuario" block and injects it via the context-budget
  allocator, so it is present on the turn that asks.
- **LLM (opt-in with `--memory-llm`)** — a `SelfChatEnhancer` runs the
  configured model to extract arbitrary facts the patterns miss, merged
  under the heuristic (see finding above).

**Practical recommendation:** for a real conversational assistant, prefer a
**Q4 model of 3B+** (the `mobile` profile on `llama3.2:3b` is the sweet spot;
6/6 with no extras), stepping up to 7–9B (`local-balanced`) when the hardware
allows. The 1-bit Bonsai models are more capable than first reported — the 8B
is 6/6 unaided — and `--memory` closes the one remaining gap on the 4B. Reserve
the raw extreme-quant path for the most memory-constrained devices, and turn on
`--memory` there for robust fact-correction.

---

## 7. FreshContext & knowledge retrieval (lexical vs semantic)

### FreshContext (V200)

FreshContext mode sends only the **latest** turn to the model (to maximize
tokens for knowledge). The catch: a bare `send_message` in FreshContext used to
throw the earlier conversation away entirely (plain `send_message` never called
the RAG retrieval path, and conversation auto-store is off by default), so
multi-turn recall failed — defeating the whole point.

Fixed so FreshContext **retrieves what the current turn needs** from the full
in-memory conversation:

- the **most recent** turns are kept verbatim (recency — so a mid-conversation
  correction/update is **never** dropped by relevance ranking), PLUS
- **older** turns relevant to the question are retrieved and prepended, in
  chronological order.

With this, FreshContext passed the 5 scenarios there were then on llama3.1:8b **and** the mobile
llama3.2:3b — including `fact_update` (a naive relevance-only retrieval could
have surfaced the stale value). Run it with `ai_cli qa --fresh-context`.

### Retrieval rankers and the store types

- **Default persistent store** (`rag.db`): SQLite **FTS5 — lexical** (keyword),
  not semantic. `knowledge_graph.db` is a graph store.
- **Semantic / vector** (embeddings): **opt-in** tier — LanceDB
  (`--features vector-lancedb`), Qdrant, etc. Not in `full` (heavy deps).
- **Ad-hoc knowledge retrieval** (`knowledge_retrieval`, used for `--knowledge`
  and FreshContext history) has two rankers:
  - **lexical** — term-overlap, zero-dependency, instant, offline, deterministic;
  - **semantic** — cosine similarity of **Ollama embeddings** (`/api/embed`,
    e.g. `nomic-embed-text`), which handles paraphrase / synonyms.

**Semantic is the default** in the CLI (`nomic-embed-text`), with an automatic
**lexical fallback** when the embedding model is not reachable. Why default:
semantic is strictly better *when embeddings are available*; lexical is kept as
the always-available, offline, zero-dependency fallback — not merely a toggle.
Force lexical with `--lexical`; pick another embedder with
`--embedding-model <name>`; set it in code via `AiConfig.embedding_model`.

**Why it matters (measured):** a 30 KB document with `"la persona encargada de
las finanzas es Carlos Vega"` buried in filler, queried with the paraphrase
`"¿quién gestiona el dinero de la empresa?"` (no shared content words):

| Ranker | Result |
|---|---|
| lexical (`--lexical`) | "no information found" ❌ |
| semantic (default) | **"Carlos Vega."** ✅ (and faster — fewer, better-targeted passages) |

---

## 8. Running the extreme-quant models (PrismML)

The two families differ, and the difference decides whether you need to build
anything at all.

**1-bit Bonsai (`Q1_0`) runs on mainline.** `GGML_TYPE_Q1_0` is in
`ggml-org/llama.cpp` across the CUDA, SYCL and Vulkan backends, and PrismML's
own documentation says so: 1-bit is merged upstream, only ternary is not. A
recent stock build loads these. *This page said the opposite until 2026-09-16,
which is worse than saying nothing: it sent people to build a fork to run a
model their ordinary binary already handles.*

**Ternary Bonsai (`Q2_0`) does need the fork.** Stock builds cannot load it:

```sh
git clone https://github.com/PrismML-Eng/llama.cpp
cd llama.cpp && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF   # CPU build; add -DGGML_CUDA=ON with CUDA
cmake --build build --config Release -j
# serve a downloaded GGUF (OpenAI-compatible on :8080)
./build/bin/Release/llama-server -m Bonsai-4B-Q1_0.gguf --host 127.0.0.1 --port 8080 -c 4096
```

Then point the assistant at the `llamacpp` provider (its default URL is already
`http://127.0.0.1:8080`):

```sh
ai_cli query --provider llamacpp --model Bonsai-4B-Q1_0 "…"
ai_cli qa    --provider llamacpp --model Bonsai-4B-Q1_0
```

The provider's default URL is `http://127.0.0.1:8080`; to reach a server on
another port (e.g. running several models at once) pass `--url`:

```sh
ai_cli qa --provider llamacpp --url http://127.0.0.1:8081 --model Bonsai-8B-Q1_0
```

_(`--url` for the `llamacpp` provider was silently ignored before V205 — it was
written to the wrong config field — so multi-server measurements all hit
`:8080`. Fixed in V205; see §6.)_

---

## 9. Mobile & on-device (and the cheap-local / capable-remote split)

This section collects what the V192–V205 work established about running the
assistant **on a phone** — kept here so we don't lose the thread for future
work.

### Which models actually run on a phone

| Class | Q4 size | Runs on | Speed (recent flagship) |
|---|---|---|---|
| **1–1.5B** (llama3.2:1b, qwen2.5:1.5b) | ~0.7–1.1 GB | most modern phones (6 GB+ RAM) | ~15–30+ tok/s |
| **2–3B** (gemma2:2b, llama3.2:3b, qwen2.5:3b) | ~1.6–2.3 GB | flagships / 8 GB+ RAM | ~5–15 tok/s |
| 7B+ | ~4.5 GB+ | not practical on-device | — |

- **3B Q4 is the practical upper edge** for comfortable on-device use: needs
  ~3–4 GB free RAM (tight on a 6 GB phone, smooth on 8 GB+). It is also the
  **sweet spot**: `llama3.2:3b` scored **6/6** on the full harness (§6), so a
  phone-sized model is genuinely capable for a conversational assistant, not
  just runnable.
- Runtimes that host these on-device: **llama.cpp** (Android/iOS builds),
  **MLC-LLM**, **Google AI Edge / MediaPipe**, **Apple MLX**, PocketPal. (Ollama
  itself is a desktop/server daemon, not a mobile runtime — on a phone you embed
  llama.cpp/MLX directly. The library's provider abstraction still applies.)

### The on-device stack we now have

Everything an on-device assistant needs runs **without a server**:

- **`mobile` runtime profile** (§4) — temp 0.3, `num_ctx` 4096, history 8,
  knowledge-retrieval on, tuned for 1–3B models. One flag and it "just works".
- **In-process semantic embedder** (V202, feature `embeddings-local`) —
  candle `all-MiniLM-L6-v2` (~22M params, ~90 MB, CPU, milliseconds). Semantic
  retrieval **with no Ollama / embedding server**, so paraphrase queries work
  on-device (the "¿quién gestiona el dinero?" → *Carlos Vega* case in §7).
- **Structured fact ledger** (`--memory`, V205, §6) — heuristic, provider-free,
  and exactly what a small model needs: it converts multi-fact *tracking* into a
  single-fact *lookup* and, being latest-wins, makes mid-conversation
  corrections stick.

### What scenarios we improved (net, for a small/local model)

- **Grounding stopped inventing prices** — the original `num_ctx` truncation bug
  (§1) silently dropped injected knowledge; a small model would answer "no
  information" or hallucinate. Fixed → `grounded_price` / `multi_grounded` pass.
  This was the concrete "loses context, invents prices" complaint.
- **On-device paraphrase retrieval** — lexical retrieval missed reworded
  queries; the in-process embedder finds them without a server, built with
  `embeddings-local` and `--embedding-model local` (§7).
- **Robust fact-correction on weak models** — `--memory` rescues `fact_update`
  on the 1-bit Bonsai-4B (5/6 → 6/6, §6); a small Q4 already handles it.
- **Out-of-the-box onboarding** — provider auto-detection + `127.0.0.1`
  defaults + a picked model, so a downloaded binary works against a local
  runtime without hand-configuration (§2).

### Rescue a cheap local model with a capable remote one (V206)

**Does it make sense to "rescue" a cheap model with an expensive one?** Yes —
because the extractor can be any model behind a URL:

- **The expensive part is infrequent and small.** Fact extraction is *one short
  structured output per user turn* (a few facts as JSON), not a full generation.
  So offloading it costs little bandwidth/latency and buys a lot of accuracy.
- **It can live on a stronger machine.** The phone runs the cheap chat model
  (fluent, low-latency, private); a capable model does the occasional
  extraction — and that one can run on a home desktop with Ollama or llama.cpp,
  not the phone. This cleanly separates *conversation
  fluency* (cheap, local, private) from *memory accuracy* (occasional, capable,
  optionally remote).
- **The local heuristic covers the common cases for free**, so the remote LLM
  extractor is only for the long tail — and the heuristic-authoritative merge
  (§6) means a slow, absent, or wrong remote extractor can never corrupt a fact
  the heuristic knows.

**This is now built.** The fact extractor is a separate, configurable
model/endpoint — not tied to the chat model:

```sh
# cheap local chat model (Bonsai-4B via llama.cpp) rescued by a capable
# extractor (llama3.2:3b) that can live on any other machine/provider:
ai_cli qa --provider llamacpp --url http://127.0.0.1:8080 --model Bonsai-4B-Q1_0 \
          --memory-llm \
          --extractor-provider ollama --extractor-url http://192.168.1.5:11434 \
          --extractor-model llama3.2:3b
```

- `--memory-llm` alone → extractor = the chat model (fine only if that model is
  capable; on a weak model it is counterproductive, §6).
- `--extractor-model` / `--extractor-provider` / `--extractor-url` → point the
  extractor at a **different, more capable** model, anywhere.

**Works with every "model on another machine" mechanism the library supports,**
because they are all consumed as an HTTP endpoint and the extractor
(`SelfChatEnhancer`) is a full multi-provider client (any `AiConfig`):

| Mechanism | How to target it as the extractor |
|---|---|
| Remote **Ollama** / **llama.cpp** / **vLLM** / LM Studio / … on another host | `--extractor-provider <p> --extractor-url http://host:port` |
| **Mesh / `ai_proxy` gateway** (OpenAI-compatible, load-balances a backend fleet) | `--extractor-provider openai-compatible --extractor-url http://proxy:8080` |
| **GPU-sharing / distributed** node (serves an OpenAI-compatible endpoint) | `--extractor-provider openai-compatible --extractor-url <node>` |
| **Cloud** (OpenAI, Anthropic, Groq, …) | `--extractor-provider anthropic --extractor-model …` (key via env/config) |

Library API (for embedders): `assistant.set_fact_extractor(Box::new(
SelfChatEnhancer::new(stronger_config)))` — or any custom `LlmEnhancer`, so a
bespoke P2P transport can be plugged in the same way. The extractor runs greedy
(temperature 0) for stable JSON, and its result is merged *under* the
heuristic, so a slow/absent/wrong remote extractor is always safe.

_Validated (V206): chat on Bonsai-4B (`llama.cpp` :8080) with the extractor on
`llama3.2:3b` (Ollama, a different provider/endpoint) → 6/6, no regression._

---

## Quick reference

```sh
ai_cli scan                       # auto-detect providers (butler)
ai_cli models                     # list available local models
ai_cli profiles                   # list runtime profiles
ai_cli query --profile mobile --model llama3.2:3b --knowledge big.md "…"
ai_cli qa --model llama3.1:8b     # run the conversation-quality scenarios
ai_cli qa --fresh-context …       # run them in FreshContext mode
ai_cli qa --memory …              # enable the structured fact ledger (heuristic)
ai_cli qa --memory-llm …          # + LLM fact extraction (same model)
ai_cli qa --memory-llm --extractor-provider ollama --extractor-url http://host:11434 \
          --extractor-model llama3.2:3b …   # extractor on a different/remote model (§9)
ai_cli query --num-ctx 32768 …    # raise the Ollama window (you have the VRAM)
ai_cli query --full-knowledge …   # inject the whole knowledge doc (skip retrieval)
ai_cli query --lexical …          # lexical retrieval (default is semantic embeddings)
ai_cli query --embedding-model nomic-embed-text …   # pick the semantic embedder
```
