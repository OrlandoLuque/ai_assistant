# Model Benchmarks — Execution-Verified Live-Model Log

A running **lab notebook** for the `ai_test_harness` live-model benchmarks. Unlike
the [CHANGELOG](../CHANGELOG.md) — which records *code changes* — and
[BENCHMARKS.md](BENCHMARKS.md) — which covers *performance/footprint* vs other
frameworks — this file records **model-quality results over time**: which models
pass which tasks, how the curves move as tasks / models / harness evolve, and what
we learned.

> **How to keep this file:** append a **new dated entry at the top of the Log**
> each time you run a meaningful sweep. Don't edit old entries (they record what
> was true then); if a number was wrong, correct it in a new entry. Use the
> template at the bottom.

## What's measured

Seven harness categories, all **execution-verified** (the code the model produces
is actually run against `assert` checkers — a PASS means the artifact *works*, not
that it "looks right"). The backend is configurable via env
(`AI_BENCH_PROVIDER` / `AI_BENCH_MODEL` / `AI_BENCH_URL` — see
`src/bin/ai_test_harness/bench_util.rs`), so the same tasks target Ollama,
llama.cpp, LM Studio, vLLM, … or a cloud provider.

For the concepts these measurements rest on — quantization and its naming, third-party
quantizers, the KV cache as the real VRAM constraint, context compression and hardware
number formats — see [LOCAL_MODELS.md](LOCAL_MODELS.md).

Sampling is pinned with `AI_BENCH_TEMP` (default **0.5**) and `AI_BENCH_SEED`
(default **42**, or `none` to randomise). Do **not** set the temperature to 0 to
chase determinism: the seed is what buys reproducibility, and near-greedy sampling
crashes the llama.cpp runner outright — see the 2026-07-31 (2nd) entry.

**All seven are repeated and scored as a pass rate** (`AI_BENCH_REPEATS`, default 3) since
V272 — a single live-model run is one sample, not a measurement.

| Category | What it measures | Tasks |
|---|---|---|
| `code_gen_bench` | pass@1 on standalone functions: spec → code → run against checker. | 11 |
| `agentic_code` | a live model drives the built-in `AutonomousAgent` over workspace tools (`write_file`, `read_file`, `run_python`, `list_dir`, `run_command`) to build & fix code in a temp workspace. | 5 single-step |
| `agentic_multi` | multi-step iterative coding (build → extend → fix) on **one persistent workspace** (the agent's conversation carries across steps). | 10 (3–5 steps each) |
| `agentic_rust` | same agentic loop, but in **Rust**: a throwaway cargo crate per task, verified with `cargo test` so the type/borrow checkers gate every answer. | 12 single-step |
| `agentic_rust_multi` | multi-step Rust on one persistent crate. Six **additive** tasks (each step adds to the last) plus four where a late step **invalidates** an earlier one — a rename whose callers must be re-pointed, an enum variant that breaks an existing match, an infallible API that becomes fallible. | 10 (3–5 steps each) |
| `agentic_edit` | the model gets an EXISTING crate (four modules plus a passing test suite) and a change request that states the symptom, never the file. Two gates, scored apart: the seeded tests must still pass, and the requested change must be there. | 10 |
| `agentic_test_gen` | **inverted**: the model gets a *correct* implementation and must write the test suite. Scored by mutation — its tests must accept the reference **and** kill every planted bug. | 12 |

## How to run

```powershell
# one category, one model
$env:AI_BENCH_MODEL = "qwen2.5-coder:7b-instruct"
.\target\debug\ai_test_harness.exe --category=agentic_multi

# a different backend (same tasks)
$env:AI_BENCH_PROVIDER = "llamacpp"; $env:AI_BENCH_URL = "http://127.0.0.1:8080"

# per-step debug for the agentic categories (dumps each step's model reply + artifact)
$env:AGENTIC_DEBUG = "1"
```

A **sweep** is just a loop over `AI_BENCH_MODEL`. Build the harness with
`cargo build --bin ai_test_harness --features "full,browser"` first.

These categories are **excluded from `--all`** (which is the regression gate and must
not go red just because the configured model is weak). Run them deliberately:

```powershell
.\target\debug\ai_test_harness.exe --benchmarks   # every model-measuring category
.\target\debug\ai_test_harness.exe --list         # marks which categories are benchmarks
```

Scaffolding knobs, all off by default so plain runs stay comparable:
`AI_BENCH_SCAFFOLD=n` (verify→retry rounds), `AI_BENCH_SAMPLES=n` + `AI_BENCH_TEMP`
(best-of-N), `AI_BENCH_KNOWLEDGE=1` (idiom injection), `AI_BENCH_CRITIC=1`
(multi-agent reviewer).

Two knobs that are *not* scaffolding and belong in every entry's header, because a
result means nothing without them: `AI_BENCH_REPEATS=n` (runs per task, default **3**,
scored as a pass rate — the categories that use it are noted in the table above) and
`AI_BENCH_NUM_CTX=n` (context window; shrinking it is what decides whether a big model
fits entirely in VRAM — see [LOCAL_MODELS.md](LOCAL_MODELS.md)). Both appear in the
`backend=` label the harness prints, so they end up in the log automatically.
A third one since V514: `AI_BENCH_REPAIR_UNCLOSED=0` stops the agent from closing a tool call
the model left one `}` or `"` short (on by default, like the library); the label says
`repair_unclosed=on` or `off`, and a `REPAIRED` line counts the calls it closed. Turn it off to
measure the model's own reliability; entries before 2026-12-09 were all measured with it off.
And a fourth since V806: `AI_BENCH_TEXT_TOOLS=1` makes the agent of `agentic_code` ask for its
calls in text (`Thought:` / `Action:` / `Action Input:`) and not in JSON. Measured on 2027-01-01,
Ollama, temperature 0.5, three runs per task, out of five:

| | JSON | text |
|---|---|---|
| `llama3.2:3b` | 2.00 | 2.00 |
| `gemma2:2b` | 2.00 | 1.67 |
| `mistral:7b-instruct` | 4.00 | 3.33 |
| `qwen2.5-coder:7b-instruct` | 5.00 | 4.67 |
| `llama3.1:8b` | 4.00 | 4.33 |
| `codellama:13b` | 4.00 | 0.33 |

With five tasks, a third of a task is one run, so the first five rows are a tie. The last one is
not: read with `AGENTIC_TRACE=full`, in text `codellama:13b` explains the task, says it has done
it and calls nothing. JSON stays as the default.

Y **un techo que no es un knob**, porque hasta V488 no se podía tocar: la biblioteca corta una
petición de generación no-*streaming* a los **120 s** (180 s si lleva imágenes). Una ejecución
cortada ahí **sale del denominador**, así que una categoría cuyo agente entra en bucle pierde
ejecuciones sin que la tasa de acierto lo diga — y el error que imprime es el mismo
`BACKEND CRASH` que una caída real del backend. `AI_GENERATE_TIMEOUT_SECS=n` lo sube para la
pasada, y conviene decirlo en la cabecera de la entrada cuando se use, porque cambia qué
ejecuciones cuentan.

**Desde V507 (2026-12-08) las dos causas salen separadas**: `BACKEND TIMEOUT` cuando el
cliente agotó su techo y `BACKEND CRASH` cuando el backend cortó, y la línea `LOST` dice
cuántas de cada una. Las dos siguen saliendo del denominador. No se podía antes porque la
biblioteca perdía la causa en tres capas camino del que llama —la conversión a `AiError`, el
error de la cadena de proveedores y el historial de reintentos guardaban solo el contexto
más externo, `Failed to send request to Ollama`—; medido contra un backend falso que acepta
y no contesta (sale `timeout: global` a los 3,0 s con el techo a 3) y otro que corta
(`io: Peer disconnected`).

**Y desde V509 un *timeout* se reintenta**, como `RetryableError::Timeout` siempre dijo que haría:
antes no podía coincidir, porque la palabra estaba en la causa y el reintento solo miraba el
contexto externo. Medido con el mismo backend falso y el techo a 3 s: **3,9 s → 14,7 s** por
ejecución perdida (cuatro intentos). Con el techo por defecto, una ejecución que se pierde por
tiempo cuesta del orden de **8 minutos** de pared, y un barrido con un agente que entra en bucle
tarda mucho más que antes aunque su tasa no cambie.


## How to read / caveats

- **Execution-verified**: PASS = the generated code ran and passed its checker.
- **Check the model is fully on GPU before trusting a sweep.** `ollama ps` shows a
  `PROCESSOR` column: anything other than ~100% GPU means layers were offloaded to
  CPU because VRAM was busy (desktop apps count!). That inflates times ~10× *and*
  flips results via request timeouts — silently. `nvidia-smi` shows who is holding
  the VRAM. **Freeing VRAM is not enough**: the split is decided when the model
  loads, so run `ollama stop <model>` to force a reload once the GPU is free
  (measured: 166 s → 21.9 s on the same task).
- **Temperature 0**, but Ollama is not perfectly deterministic — expect ±1
  run-to-run noise on borderline tasks. Re-run 3× before trusting a single number.
- **Confounds to avoid when authoring tasks:** a solution whose *code* contains a
  `"` character is hard for a model to emit through the JSON tool-call protocol
  (it must escape `\"` and local models often break the JSON) — that measures
  escaping, not coding. Prefer quote-free / single-quote solutions. Phrase agentic
  tasks as "create/write the file" (reliably triggers the tool) rather than
  "implement this stub" (models tend to answer in prose).

## Safety and threat model

**This harness compiles and executes code written by a language model**, plus
allowlisted commands, on the machine that runs it. Be clear-eyed about what that
does and does not protect:

- **The command allowlists stop accidents, not attacks.** `run_command` is limited
  to `python` / `python3` / `pytest` (Python tasks) and `cargo build|test|check`
  (Rust tasks), and commands are executed directly — no shell — so there is no `;`,
  `&&` or pipe injection. But `python -c "..."` is arbitrary code execution by
  definition, and `cargo build` runs a `build.rs` **that the model itself can
  write**. Arguments after the subcommand are not validated either.
- **`safe_join` is containment, not a boundary.** It rejects traversal (`..`) and
  anything absolute — including the Windows drive-letter escape fixed in V250,
  where `Path::join` silently replaced the workspace for a path like
  `C:/Windows/x.txt`. That keeps *well-behaved* code inside its workspace; it does
  nothing against code that simply opens whatever path it likes.
- **Therefore the assumed threat model is: a non-adversarial local model, run by
  the author, on the author's own machine.** Under that assumption the design is
  fine, and the value is reproducibility rather than isolation.
- **If you ever point this at an untrusted, remote or prompt-injected model, run
  the tasks in a container** (the crate has a `containers` feature). Nothing in the
  current path would stop hostile generated code from touching the rest of the
  filesystem.

Housekeeping: each task removes its temp workspace when it finishes, but a run
killed mid-flight leaves the directory behind (six were found during this review).
The shared cargo target dir stays small (~9 MB — the task crates have no
dependencies), so disk growth is not a concern in normal use.

---

## Log (newest first)

### 2026-12-22 — una batería más difícil y con diez rondas: la ternaria 1.7B no contesta mejor que la Bonsai 1.7B, y el salto de calidad está en la 4B

Pedido por el autor, que preguntaba si el «12/12 frente a 11/12» de la entrada del 12 (ternaria
1.7B contra Bonsai 1.7B en `ai_cli qa --lexical`) era más calidad, y si había otra opción con esa
calidad y una velocidad parecida. Una pregunta de diferencia en doce no lo puede decir, así que se
midió con un instrumento más grande.

**El instrumento:**
- 44 preguntas propias, sin material de terceros, con comprobación programática de la respuesta:
  - cálculo, 12;
  - razonamiento, 7;
  - lectura de un texto dado, 8, una de ellas para abstenerse;
  - formato, 8;
  - código Python que se ejecuta contra aserciones, 6;
  - conversación de varios turnos con datos que cambian, 3.
- **Diez rondas por modelo**: 440 intentos, temperatura 0,7 y semilla distinta en cada ronda.
- Sin «pensar» (`enable_thinking=false`).
- `llama-server` del motor Vulkan del kit (fork de diciembre), `-c 8192`.
- Intervalos de Wilson por modelo, y bootstrap **pareado por pregunta** para las diferencias.
- La batería no está en el repositorio.

**Antes, un fallo del instrumento.** La primera tanda pedía terminar «con una línea de la forma
'Respuesta: ...'».
- **Qué pasó:** los modelos pequeños acertaban y luego copiaban `Respuesta: ...` **tal cual**. Se
  contaron como fallos 71 de 270 respuestas en la ternaria 1.7B, 43 en la Bonsai 1.7B y 32 en la
  8B; ninguna en las 4B.
- **Por qué importa:** medía obediencia a la plantilla, no conocimiento, y caía justo sobre los dos
  modelos que se comparaban.
- **Arreglo:** con la instrucción descrita en palabras, 0 copias en 2.640 intentos.
- **Antes de fiarse del resultado:** se revisaron a mano las preguntas que separan mucho a los
  modelos. Por ejemplo, los 0/10 de las 4B en tres de formato son fallos reales: «fuego» cuando se
  piden tres palabras, o «hola» en cuatro líneas cuando se piden separadas por espacios.

**Resultado** (aciertos sobre 440, en tarjeta):

| | total (IC 95 %) | cálculo | código | conversación | formato | lectura | razonamiento | tok/s |
|---|---|---|---|---|---|---|---|---|
| Bonsai 1.7B `Q1_0` | 53,9 % (49,2-58,5) | 34/120 | **31/60** | 27/30 | 51/80 | 65/80 | 29/70 | 521 |
| Ternary 1.7B `PQ2_0` | 54,8 % (50,1-59,4) | 40/120 | 17/60 | 24/30 | **64/80** | 69/80 | 27/70 | 488 |
| Ternary 1.7B `Q2_0_g64` | 56,8 % (52,2-61,4) | 45/120 | 19/60 | 27/30 | 62/80 | 70/80 | 27/70 | 488 |
| Bonsai 4B `Q1_0` | 68,4 % (63,9-72,6) | 94/120 | 38/60 | 29/30 | 31/80 | 78/80 | 31/70 | 348 |
| Ternary 4B `Q2_0_g64` | 74,3 % (70,0-78,2) | 97/120 | 50/60 | 28/30 | 41/80 | 80/80 | 31/70 | 304 |
| Bonsai 8B `Q1_0` | **80,5 %** (76,5-83,9) | 102/120 | 55/60 | 29/30 | 58/80 | 78/80 | 32/70 | 251 |

**Diferencias**, en puntos, con su IC del 95 % pareado por pregunta:

| | diferencia | IC 95 % |
|---|---|---|
| Ternary 1.7B g64 − Bonsai 1.7B | +3,0 | −6,4 .. +12,3 |
| Ternary 1.7B `PQ2_0` − Bonsai 1.7B | +0,9 | −8,6 .. +10,7 |
| `PQ2_0` − g64 (**control**: mismos pesos) | −2,0 | −4,5 .. +0,2 |
| Bonsai 4B − Bonsai 1.7B | **+14,5** | **+3,0 .. +26,1** |
| Ternary 4B − Bonsai 4B | +5,9 | −1,8 .. +13,4 |
| Bonsai 8B − Ternary 4B | +6,1 | −3,2 .. +16,1 |

**Qué dice:**
- **El 12/12 frente a 11/12 era ruido.** La ternaria 1.7B y la Bonsai 1.7B empatan. Lo que cambia
  es el perfil:
  - la ternaria sigue mejor el formato;
  - la Bonsai escribe mucho mejor código.
- **El control se comporta como debe.** Los dos empaquetados de la ternaria tienen los mismos
  pesos y quedan a 2 puntos, con un intervalo que llega al cero. Así que la batería separa lo que
  es distinto y junta lo que no.
- **El salto de calidad real es pasar a 4B:** +14,5 puntos sobre la Bonsai 1.7B, y no es ruido.
  En el procesador de suelo la Bonsai 4B escribe a 16 tok/s (entrada del 21), frente a ~35 la
  Bonsai 1.7B (entrada del 13) y 41 la ternaria `PQ2_0` (entrada del 21).
- **Ternary 4B frente a sus vecinas no se decide con esto.** Ni contra la Bonsai 4B, que ocupa la
  mitad, ni contra la Bonsai 8B, que ocupa lo mismo.

**Lo que NO es:**
- No es una medida de capacidad general: son 44 preguntas en español escritas para separar modelos
  pequeños.
- No cambia el catálogo.
- No vuelve a medir velocidades: las de la tabla son las de la tarjeta en esta misma tanda, con
  respuestas de longitud distinta.

### 2026-12-21 — los motores del kit, ya compilados del fork de diciembre: el viejo contra el nuevo, por el servidor

Al mover el motor del kit al fork de PrismML de diciembre (`751851bfd`, kit N213; decidido por el
autor el 2026-12-20). Cada motor con las opciones de `scripts/build-engine.ps1` del kit, el viejo
de septiembre (`5d80cff0b`, el de N212) contra el nuevo, **alternando** en dos rondas. **Otro
instrumento que la entrada del 19** (que usó `llama-bench`): aquí se arranca `llama-server` como lo
arranca el kit, se pide una `/completion` de 64 tokens a temperatura 0,7 y se leen sus `timings`.
Las cifras de la tabla son las de la segunda ronda (la primera dio lo mismo en procesador).

**Escribiendo / leyendo** (tok/s), viejo → nuevo:

| | `cpu-ssse3` | `cpu` (suelo) | `cpu-avx2` | `vulkan` |
|---|---|---|---|---|
| Ternary 1.7B `PQ2_0` | 7,8 → **41,5** / 11 → 80 | 7,8 → **41,3** / 11 → 79 | 8,7 → **89,5** / 12 → 195 | 6,0 → **503** / 12 → 3.386 |
| Ternary 1.7B `Q2_0_g64` | 7,7 → 7,7 | 7,7 → 7,7 | 8,7 → **83,1** / 12 → 130 | 495 → 506 |
| Bonsai 4B `Q1_0` | 15,9 → 16,2 | 16,2 → 16,0 | 49,6 → 53,6 / 68 → 103 | 354 → 363 |

- **En el suelo** solo cambia `PQ2_0`: cinco veces más rápida, y por encima de lo que la Bonsai 4B
  hace ahí. La g64 sigue sin núcleo para procesadores sin AVX2.
- **Con AVX2 cambia también la g64, que es la que lleva hoy el catálogo**: de 8,7 a 83. Basta con
  el motor nuevo; el fichero es el mismo.
- **En tarjeta**, el motor viejo con `PQ2_0` no tiene núcleo Vulkan (6 tok/s, vuelve a la CPU). Un
  pendrive con el motor viejo y un fichero `PQ2_0` sería el peor caso: por eso cambiar el catálogo a
  `PQ2_0` necesita que el kit distinga la versión del motor, y es una decisión aparte.
- **Una anomalía sin explicar, y no reproducida:** en la primera ronda, el motor Vulkan nuevo dio
  188, 301 y 197 tok/s escribiendo (y 44-68 leyendo) en los tres modelos. Después, seis arranques más
  —tres con un modelo que el motor nuevo no había corrido nunca (Bonsai 8B) y tres con una copia del ejecutable
  en otra ruta, que el driver trata como programa nuevo— dieron todos lo normal (245-515). No era la
  caché de shaders; fue algo pasajero de la máquina en ese momento.

Sin medir: Bonsai 1.7B y Qwen2.5 1.5B, que ya no están en disco (no se descargaron para esto), y la
4B y la 8B en `PQ2_0`.

### 2026-12-19 — con el fork de PrismML de diciembre, `PQ2_0` deja de ser el formato lento y gana en el procesador de suelo

Pedido por el autor al decidir si avisar al fork de que `PQ2_0` daba en Vulkan un texto distinto
que en CPU (entrada del 12). Antes de contestar se miró si la condición seguía: el fork
(`origin/prism`, `751851bfd`, 2026-12-14) **ya tiene núcleos Vulkan para `PQ2_0`** (y una variante
`PQ2_0M`); el del kit (`5d80cff0b`, septiembre) no los tenía.

Compilado aparte (otra copia de trabajo, sin tocar el motor del kit), con las opciones de
`scripts/build-engine.ps1` del kit para `cpu` y `cpu-avx2`, y una compilación Vulkan.
`llama-bench`, `pp512` / `tg64`, tres repeticiones, dos rondas que dieron lo mismo, 8 hilos (lo que
elige `llama-bench`). **Otro instrumento que las entradas anteriores** (que medían a través del
servidor), así que las cifras de esas entradas no se comparan una a una con estas.

**¿Hay un fallo que avisar? No.** Perplejidad sobre texto propio del proyecto (README del kit y
dos documentos de `docs/`, 30 trozos de 512):

| | CPU | Vulkan | diferencia |
|---|---|---|---|
| Ternary 1.7B `PQ2_0` | 31,267 | 31,301 | 0,034 |
| Ternary 1.7B `Q2_0_g64` | 31,283 | 31,315 | 0,033 |

La diferencia entre CPU y tarjeta es la misma en los dos formatos: redondeo, no un fallo. Lo que
el 12 se vio en el motor viejo no se puede juzgar ya (allí `PQ2_0` en tarjeta volvía a la CPU para
las multiplicaciones), y en el nuevo no pasa.

**Velocidad al escribir / al leer** (tok/s):

| | `cpu` (suelo) | `cpu-avx2` | `vulkan` |
|---|---|---|---|
| Ternary 1.7B `PQ2_0` (436 MiB) | **50,0** / 76 | 89,5 / 184 | **498** / 18.100 |
| Ternary 1.7B `Q2_0_g64` (462 MiB) | 7,9 / 10,9 | 85 / 131 | 409 ± 67 / 18.900 |
| Bonsai 1.7B `Q1_0` (248 MB) | 41,0 / 60 | **114** / 257 | --- |

- En el **procesador de suelo**, `PQ2_0` escribe 6 veces más rápido que g64 y algo más que la
  Bonsai 1.7B, con la misma calidad que g64 (mismos pesos, perplejidad igual).
- Con **AVX2**, g64 ya no es lento en este fork (85 frente a 8,4 en el del kit): los dos formatos
  ternarios empatan y la Bonsai sigue siendo la más rápida.
- En **tarjeta** `PQ2_0` es algo más rápida que g64; las dos sobran para leer.

**Error mío por el camino:** la primera cifra de CPU con AVX2 (`PQ2_0` 80 contra g64 17) salió de
la compilación Vulkan, que no lleva FMA/F16C/BMI2 como la del kit. Con las opciones del kit
empatan. Una compilación con otras opciones contesta a otra pregunta.

**Lo que esto cambia:** la conclusión del 15 («las ternarias no ganan en ningún escenario medido»)
vale para el motor que lleva el kit, **no para el fork de diciembre**: con él, la ternaria 1.7B en
`PQ2_0` sería la más rápida en el procesador de suelo. Usarla obliga a cambiar el motor del kit
(tres meses de cambios del fork), y eso es una decisión aparte. Sin medir: la 4B y la 8B en
`PQ2_0`, y la calidad en `ai_cli qa` (no debería cambiar: son los mismos pesos).

**Y un hallazgo sobre el suelo, del que depende la prueba en el Q6600:** el motor `cpu` del kit
compila ggml con `/arch:SSE4.2` (es lo que `GGML_SSE42=ON` hace con MSVC, comprobado en
`ggml-cpu.vcxproj`), y su binario contiene instrucciones SSE4.1/4.2 (`pmulld`, `pmovsx*`,
`ptest`, `pcmpestri`). O sea que su suelo es **SSE4.2** (Intel 2008, AMD 2011), no «cualquier
x86-64» como dicen el kit y su script. Un Core 2 como el Q6600 está por debajo. Windows 11 24H2
ya exige SSE4.2, así que solo afecta a equipos con Windows 10.

### 2026-12-15 — con el motor de suelo arreglado, la Bonsai de 1 bit gana en procesador a todos los tamaños, y la ternaria 4B no tiene nicho en tarjeta

Pedido por el autor («¿esos bonsais entonces no nos valen en ningún caso?»), sobre las ternarias.
Misma máquina, el motor del kit reconstruido en N207, sin descargar nada: la Bonsai 4B y 8B ya
estaban en disco desde julio.

**Velocidad en procesador** (`n_predict` 64, temperatura 0, las dos compilaciones alternadas, dos
rondas que dieron lo mismo; escribir / leer, tok/s):

| modelo | tamaño | `cpu` (suelo) | `cpu-avx2` |
|---|---|---|---|
| Bonsai 1.7B `Q1_0` | 248 MB | 33,0 / 59 | 95 / 163 |
| Bonsai 4B `Q1_0` | 572 MB | 15,3 / 24 | 44 / 63 |
| Bonsai 8B `Q1_0` | 1,16 GB | **9,2** / 12,7 | 27,5 / 35 |
| Ternary 4B `Q2_0_g64` | 1,14 GB | 3,3 / 4,2 | 3,7 / 4,5 |

En el motor de suelo hasta la Bonsai 8B escribe más rápido que el Qwen2.5 1.5B `Q4_K_M` y la
ternaria 1.7B (7,8 los dos, entrada del 13). La constante del kit para `Q1_0` (8,6 GB·tok/s)
acierta en la 1.7B y la 4B (8,2 y 8,8) y se queda corta en la 8B (10,6): la subestima, que es el
lado seguro.

**Calidad en la tarjeta, a igual memoria** (`ai_cli qa --lexical` a temperatura 0,7, tres tandas;
`code_gen_bench` 11 tareas × 3; escribir, medido en los registros del servidor durante esas
mismas pruebas):

| | Ternary 4B g64 (1,14 GB) | Bonsai 8B (1,16 GB) | Bonsai 4B (0,57 GB) |
|---|---|---|---|
| `ai_cli qa`, tres tandas | 16/18 | **18/18** | 15/18 |
| `code_gen_bench` pass@1 | 11,00 | 11,00 | 10,67 |
| escribir en `vulkan`, tok/s | 303 | 255 | 350 |

Todos los fallos son el mismo escenario, `multi_fact_hard`. La ternaria 4B es un 19 % más rápida
en tarjeta que la Bonsai 8B del mismo tamaño y no contesta mejor; en procesador va tres veces más
lenta que ella.

**Lo que esto dice de las ternarias:** ningún escenario medido en el que ganen. En procesador
pierden siempre (no tienen núcleo x86); en tarjeta empatan o ganan algo de velocidad a costa de
calidad, y a esas velocidades (250-300 tok/s) la diferencia no se nota al leer. Lo que **no** se ha
medido: la ternaria 8B, ni con preguntas más difíciles que estas seis, que con todos los modelos de
1 GB acertando casi todo apenas separan.

### 2026-12-13 — el motor «para cualquier procesador» se compilaba sin sus núcleos SSSE3, y eso era todo lo que hundía a los modelos de 1 bit

Lo vio la revisión de afirmaciones externas del día, leyendo el código del fork en el commit del
motor del kit (`5d80cff0b`): `ggml-cpu-impl.h` define `__SSE3__`/`__SSSE3__` en MSVC **solo si hay
AVX**, y la compilación de suelo del kit es `/arch:SSE4.2` sin AVX. Así que **ningún núcleo SSSE3**
de ggml entraba en ella: el de `Q1_0` (`arch/x86/quants.c:733`) y al menos otros dos. Todo
procesador con SSE4.2 tiene SSSE3.

Medido el mismo día, mismo código fuente, las dos compilaciones alternadas, tres rondas, en la
máquina de siempre y con una copia de seguridad de disco corriendo de fondo (por eso solo cuentan
las proporciones dentro de la tanda):

| modelo | `cpu` (escribir / leer) | `cpu` con SSSE3 | |
|---|---|---|---|
| Bonsai 1.7B `Q1_0` | 2,07 / 4,1 | **34,8 / 63** | 17 veces |
| Ternary 1.7B `Q2_0_g64` | 7,84 / 11,0 | 7,84 / 11,2 | igual |
| Qwen2.5 1.5B `Q4_K_M` | 7,78 / 11,7 | 7,76 / 11,8 | igual |

El texto generado es el mismo en las dos. Y el motor reconstruido con el script ya arreglado dio
lo mismo (2,07 → 35,1).

**Lo que esto deshace:**

- La conclusión de N167–N172 en el kit y de la entrada de ayer: «los modelos de 1 bit se hunden
  sin AVX2». Era la compilación, no el procesador ni el formato.
- La premisa de «ternaria en máquinas viejas» (decisión del autor del 2026-12-12): con el motor
  arreglado, la Bonsai 1.7B escribe cuatro veces y media más que la ternaria y ocupa la mitad. El
  kit vuelve a elegir la Bonsai ahí (su N208), avisando al autor.
- La frase de requisitos de las ternarias en el catálogo, que les daba ese nicho (V530).

**Lo que no se ha medido:** la Bonsai 4B y 8B con el motor arreglado (la constante del kit asume
que escalan con el tamaño, como las ternarias), y la mejora en procesadores reales sin AVX2: aquí se
ejecutó la compilación de suelo en una máquina que sí tiene AVX2.

### 2026-12-12 — las ternarias pequeñas: en un procesador sin AVX2 son las más rápidas del catálogo, y en uno con AVX2 las más lentas

Pedido por el autor al decidir qué hacer con las tres entradas `TernaryBonsai-*.gguf` del
catálogo, cuyos nombres nunca existieron en Hugging Face (V526). Misma máquina, el motor que
lleva el kit (fork de PrismML en `5d80cff0b`) en sus tres compilaciones, alternadas, dos rondas,
`n_predict` 64, temperatura 0. Script en el scratchpad de la sesión, no en el repositorio.

**Qué carga.** El repositorio de cada tamaño publica tres empaquetados de los mismos pesos:

| fichero | tipo | ¿carga? |
|---|---|---|
| `-Q2_0.gguf` | el de abril: grupo 128 con el id de tipo 42 | **no, en ninguna compilación**: el 42 es hoy el `Q2_0` de grupo 64 de upstream, y el propio motor lo dice al negarse |
| `-PQ2_0.gguf` | privado de Prism (id 142), grupo 128 | sí, pero **no tiene núcleo Vulkan** (0 referencias en `ggml-vulkan.cpp`): 2,6 tok/s en tarjeta, y su texto difiere del de CPU |
| `-Q2_0_g64.gguf` | `GGML_TYPE_Q2_0 = 42`, definido en `ggml-org/llama.cpp` | sí, en las tres |

**Velocidad al escribir** (tok/s, la tanda en que la máquina iba a su velocidad normal; en otra
tanda, más lenta en todo, las proporciones fueron las mismas):

| | `cpu` (sin AVX2) | `cpu-avx2` | `vulkan` |
|---|---|---|---|
| Ternary 1.7B g64 | **7,5** | 8,4 | 473 |
| Ternary 4B g64 | 3,3 | 3,6 | 302 |
| Bonsai 1.7B `Q1_0` | 2,0 | **95** | 479 |
| Qwen2.5 1.5B `Q4_K_M`, medido el 2026-12-11 en el mismo estado | 7,6 | 50 | --- |

La ternaria va igual en `cpu` que en `cpu-avx2`: no tiene núcleo SIMD para x86, así que su
código genérico ni gana con AVX2 ni pierde sin él. La de 1 bit sí lo tiene, y por eso se hunde en
el motor de suelo. Al leer la pregunta la ternaria va a 7 tok/s también con AVX2, frente a 115 de
la Bonsai: una conversación de 500 tokens tarda más de un minuto en empezar.

**Calidad**, en la tarjeta (el motor no cambia la respuesta salvo con `PQ2_0`):

| | Ternary 1.7B g64 | Bonsai 1.7B `Q1_0` | Qwen2.5 1.5B `Q4_K_M` |
|---|---|---|---|
| `code_gen_bench` pass@1 (11 tareas × 3) | 9,00 | 8,00 | **10,33** |
| `ai_cli qa --lexical`, temperatura 0,7, dos tandas | **12/12** | 11/12 | 11/12 |
| `ai_cli qa --lexical`, temperatura 0 | 3/6 | 4/6 | **6/6** |

A temperatura 0 las dos de la familia Qwen3 entran en bucles de repetición en conversaciones
largas: con 8K de contexto lo desbordan y con 32K agotan los 120 s por turno. Con una pregunta
corta contestan y paran (sin «pensar»), y a 0,7 no pasó. El kit conversa a 0,7, pero **ni la
librería ni el kit ponen tope a lo que genera una respuesta**: queda apuntado.

**Lo que decidió el autor con esto:** g64 para las tres, y en el motor lento «Fast» toma la
ternaria 1.7B en vez del Qwen (misma velocidad, la mitad de memoria).

### 2026-12-09 — P3′ medido limpio: preguntar rescata una ejecución, reparar tres; y el seed 1234 no tiene nada de especial

Todo con `qwen2.5-coder:14b` **100 % en GPU** (`ollama ps`), temp=0.5, 3 repeticiones, las cuatro
tareas de `agentic_test_gen` de la entrada del 2026-11-22 (2.º). La medición de la tarde anterior
se tiró: el modelo estaba 36 % en CPU porque un juego ocupaba la GPU, y cada timeout reintentado
costaba ~8 min.

**Antes y después de V511**, seed 42. «Antes» es el harness de V510 compilado aparte en un
worktree; «preguntar» es el comportamiento por defecto de V511; «reparar» es la opción apagada,
encendida con `AI_BENCH_REPAIR_UNCLOSED=1` (V513), medida dos veces:

| tarea | antes (V510) | preguntar | reparar, 1.ª | reparar, 2.ª |
|---|---|---|---|---|
| `divide returning Option` | 0,33 | 0,67 (1 re-pedida) | 0,67 | 0,67 (1 reparada) |
| `explicit lifetimes` | 0,33 | 0,33 (2) | 0,67 | 0,33 (1) |
| `enum + match evaluator` | 0,33 | 0,33 (2) | 0,67 | 0,67 (1) |
| `implement the Iterator trait` | 0,67 | 0,67 (5) | 0,67 | 0,67 (1) |
| **total** | **1,67** | **2,00** | **2,67** | **2,33** |

Lo que dice, y lo que no:

- **Preguntar rescata una ejecución de cuatro.** En las otras tres el 14B **repite el mismo cierre
  olvidado después de que se le diga cuál es**: 2, 2 y 5 veces (en `Iterator`, hasta agotar las
  iteraciones). Para este modelo, el aviso no basta.
- **Reparar cambia el TIPO de fallo, en las dos pasadas**: ya no queda ningún «produced no tests»;
  lo que falla es el modelo de verdad («rejected valid code», «too weak to catch the bug»).
- **Las cifras de puntuación están dentro del ruido.** Las dos pasadas de «reparar», idénticas en
  todo, difieren en una ejecución (2,67 y 2,33): llama.cpp no es determinista ni con seed fija. Y
  el barrido de abajo mide ±1 de 3 por tarea solo por cambiar de seed. «Reparar recupera más» está
  apoyado por el tipo de fallo; «recupera 1,0 sobre 4» no lo está.
- La decisión era del autor, y la tomó con estas cifras el mismo día: **desde V514 (0.2.481)
  reparar es el comportamiento por defecto**, en la biblioteca y en el harness. Para medir la
  fiabilidad del modelo a solas, `AI_BENCH_REPAIR_UNCLOSED=0`. La etiqueta `backend=` lo dice
  siempre (`repair_unclosed=on` u `off`); una etiqueta **sin** ese sufijo es anterior a V514 y
  significa «apagado».

**El barrido de seeds que V492 dejó pendiente.** Diez seeds base (1, 7, 42, 99, 314, 777, 1234,
2025, 4242, 9001), 3 repeticiones cada una, harness de V511:

| tarea | seeds con 0,67 | seeds con 0,33 | media |
|---|---|---|---|
| `enum + match evaluator` | 314, 777, **1234**, 2025, 4242 | 1, 7, **42**, 99, 9001 | 0,50 |
| `ledger` (`agentic_rust_multi`) | 1, 7, 99, 314, **1234**, 9001 | **42**, 777, 2025, 4242 | 0,53 |

- **1234 no discrimina nada**: en `enum` la mitad de las seeds se comportan como ella. Lo de
  «1234 otra vez» eran dos puntos del mismo lado, como la propia entrada de V492 sospechaba.
- **Reproduce V492**: 42 y 7 dan 0,33 en `enum`; 1234 da 0,67.
- **Una seed fija vale ±1 de 3 por tarea.** Comparar dos versiones con una sola seed solo dice algo
  por encima de ese margen.
- En `enum`, las seeds donde hubo que re-pedir la llamada (1, 7, 42, 99) son exactamente cuatro de
  las cinco que dan 0,33: el cierre olvidado aparece con unas seeds y no con otras.

### 2026-11-22 (2.º) — la proporción de las dos causas: la entrega malformada domina, con tres formas distintas, y el seed 1234 vuelve a ser el que discrimina

V487 demostró que «produced no tests» esconde **dos** causas midiendo **una** tarea, donde salió
una de cada. Esta entrada mide **tres tareas más** de las ocho intermitentes y cuenta las pasadas
fallidas por causa, que es lo que decide si merece la pena arreglar el harness.

Mismo 14B, `temp=0.5`, `seed=42`, 3 repeticiones, `AGENTIC_DEBUG=1`. **Las tres reprodujeron su
score del barrido**, lo cual ya vale algo por sí mismo.

| tarea | score | fallos | causa leída del rastro |
|---|---|---|---|
| `divide returning Option` (V487) | 0,33 | 2 | 1 entrega (falta una llave), 1 **error real del modelo** |
| `explicit lifetimes` | **0,00** | 3 | **las tres** `serde rejects it: invalid escape` |
| `enum + match evaluator` | 0,33 | 2 | ≥1 `control character (\u0000-\u001F)` |
| `implement the Iterator trait` | 0,67 | 1 | 1 `control character` |

**De 8 pasadas fallidas, al menos 6 son fallos de entrega**, y con **tres malformaciones
distintas** del JSON de la llamada de herramienta:

1. una **llave de cierre que falta** (V487, medido: descuadre de +1 en 842 caracteres),
2. **escapes inválidos**,
3. **caracteres de control** sin escapar — y el log de `explicit lifetimes` trae **10 bytes NUL
   literales**.

#### `explicit lifetimes` es el caso limpio, y la causa está en el enunciado

0 de 3, y las tres por `invalid escape`. No es casualidad que sea **esta** tarea: la sintaxis de
lifetimes de Rust lleva apóstrofos (`&'a str`), y el modelo tiene que meterlos dentro de una
cadena JSON. El harness lo reporta como «the model never produced a test file with any
`#[test]`», que se lee como incapacidad —y lo que falla es el **transporte del contenido**, no el
contenido—. En dos de las tres pasadas el fichero **sí** acabó escrito (580 y 455 bytes) desde una
iteración anterior, y aun así la tarea cuenta como que nunca produjo tests.

#### El confundido que encontré, y que no debe pasarse por alto

`enum` e `Iterator` fallaron **las dos en la pasada 3**, con el **mismo error y en la misma
posición** (`line 5 column 0`). Con el seed fijado, eso huele a artefacto. Comprobado cambiándolo,
que es lo único que lo decide:

| base del seed | pasada 3 | resultado |
|---|---|---|
| 42 | `control character ... line 5 column 0` | FAIL 1/3 |
| **7** | **el mismo error, la misma posición** | FAIL 1/3 |
| 1234 | escribe 786 bytes | **PASS 2/3** |

No es un artefacto puro —sobrevive a cambiar 42 por 7— pero **sí es sensible al seed**. Y el
estriado no es `+1`: `effective_seed()` suma la constante de la razón dorada por índice de
repetición, así que los seeds de la pasada 3 con base 42 y con base 7 difieren en 35 sobre un
espacio de 64 bits y **aun así fallan igual**, mientras el de base 1234 pasa.

**Lo que hace esto interesante es que ya estaba escrito en el código.** El rustdoc de
`effective_seed` dice que el estriado dorado es «insurance rather than a demonstrated fix», y
cita: *seeds 42, 43 y 44 fallaron `ledger` mientras 1234 lo pasó 3/3, y tres muestras no pueden
demostrar que seeds adyacentes estén correlacionados*. Esta medición es **una segunda instancia de
la misma forma, en otra tarea**.

**Y el límite honesto de lo que demuestra:** el valor que discrimina es **1234 otra vez**, el
mismo de la medición anterior. Así que lo medido es «1234 pasa donde 42 y su vecindario fallan»,
en dos tareas distintas — **no** una ley sobre la distancia entre seeds. Para eso haría falta un
barrido de seeds, y dos puntos no son una curva.

#### Lo que esto decide, y lo que no

- **Decide que el arreglo del harness merece la pena.** Si 6 de 8 fallos son de entrega, una
  reparación o un reintento del array de llamadas recuperaría la mayor parte del déficit de esta
  categoría. Lo que **no** decide es si hacerlo: cambiaría las cifras históricas de varias
  categorías, y eso es una decisión del autor.
- **No decide la proporción exacta.** Son 4 tareas de 8 y 8 pasadas fallidas, con un confundido de
  seed medido y nombrado. «La entrega domina» está bien apoyado; «es el 75 %» no.
- Un detalle que **no** se debe leer como resultado: con seeds 42 y 7, la pasada 2 de `enum`
  produjo **exactamente 1614 bytes** las dos veces. El seed sí llega a la petición
  (`providers.rs` lo mete en las opciones) y sí se estría, así que lo más probable es que el modelo
  converja en la misma respuesta para una tarea simple. Pero es una coincidencia que conviene
  tener vista.

### 2026-11-22 — cerrada la pregunta de V484: una ejecución se pierde por UNA llave de cierre, y la de al lado por tests de funciones que no existen

La entrada del día 21 (4.ª) dejó una hipótesis: las ocho tareas que el 14B deja intermitentes en
`agentic_test_gen` tienen «produced no tests» como último fallo, y eso parecía ser el **extractor**
del harness y no el modelo. Lo que la cierra es leer una respuesta cruda, que es lo que esa entrada
decía que faltaba.

**Tarea elegida y por qué.** `test-gen: divide returning Option`, score 0,333 en el barrido — falla
2 de 3 — y de las más simples de las doce. Un fallo en una tarea simple argumenta contra la
incapacidad. Repetida con `--filter=divide`, `AGENTIC_DEBUG=1`, tres repeticiones, el mismo 14B,
`temp=0.5 seed=42`.

**Reprodujo exacto: 0,333, y el mismo modo de fallo** (`1 produced no tests`). Eso ya vale algo por
sí mismo: `sum_even` dio 1/3 en el barrido y 2/2 aislada, dentro del ruido; esta da lo mismo en los
dos sitios.

**Y las tres pasadas fallaron de tres maneras distintas.**

| pasada | resultado | causa, leída del rastro |
|---|---|---|
| 1 | **pasa** | once tests correctos para `divide` |
| 2 | **falla** | el modelo escribe tests para `add` y `multiply`, **que no existen en el crate** |
| 3 | **falla** | los tests son correctos y completos, y el JSON de la llamada **no parsea** |

#### La pasada 3, que es el hallazgo

El modelo emitió un array con una sola llamada `write_file` y el contenido entero del fichero de
tests, correcto. El rastro dice:

```
[dbg] serde rejects it: expected `,` or `}` at line 5 column 1
[dbg] around col 1: "]"
[dbg] no tests/model_tests.rs (os error 2)
[dbg] tests/ holds:
```

Medido sobre la respuesta reconstruida del log, no leído a ojo: **842 caracteres** —los que el
propio rastro declara—, **9 llaves de apertura y 8 de cierre**, descuadre de **+1**, y
**añadiendo una sola llave de cierre parsea**. El `json` de Python falla en la misma posición que
serde (`line 5 column 1`, char 841).

O sea: **la ejecución entera se pierde por un carácter.** Y el extractor no tiene culpa — ese JSON
está genuinamente malformado y rechazarlo es lo correcto. Lo que no hay es ninguna reparación ni
reintento para un array de llamadas desbalanceado, así que un desliz de un carácter cuesta una
pasada completa y sale etiquetado «produced no tests», que se lee como «el modelo no supo».

#### La pasada 2, que es lo contrario

Aquí el JSON **sí** era válido (`[dbg] the array IS valid JSON`, tres llamadas) y el fallo es del
modelo de verdad: escribió una batería para `add`, `multiply` y `divide` cuando el crate solo tiene
`divide`, y `cargo test` contestó `error[E0425]: cannot find function add`. Luego **repitió el mismo
error cinco veces** hasta agotar iteraciones (`iters=0 tools=[<err: Max iterations reached>]`), sin
leer el mensaje del compilador que tenía delante.

#### Lo que esto decide, y lo que no

- **La hipótesis de V484 era medio cierta.** «Produced no tests» no es un modo de fallo, son al
  menos **dos**: entrega malformada y error de capacidad. En esta tarea salieron **una de cada**.
- **No es el extractor.** Era la lectura cómoda y es falsa: el parser hace lo correcto.
- **Lo que esto NO dice**: una tarea no es una medición. No se ha medido la proporción de las dos
  causas en las ocho intermitentes, solo que ambas existen y conviven bajo la misma etiqueta. Y la
  proyección de reintento a ciegas (0,70 en k=3 para esta tarea) sigue siendo la barra que cualquier
  reparación guiada tendría que batir.

### 2026-11-21 (5.º) — cerrada: el «backend crash» era el techo de 120 s del cliente, y mi retractación de la entrada anterior estaba mal

La entrada (3.ª) retiró la explicación de timeout con este razonamiento: *«el 14B hizo las tres
categorías con cero backend crash, y si fueran timeouts por lentitud el modelo más lento debería
tener más»*. **Ese razonamiento es malo y la retractación sobraba.**

**Lo que cierra la pregunta.** Se repitió **una sola tarea** de las ocho intermitentes
(`sum_even`, con `--filter`) con `AGENTIC_DEBUG=1`, tres repeticiones, el mismo 14B. Una de las
tres falló, y esta vez el log del servidor estaba fresco:

```
[GIN] 2026/11/21 - 04:12:05 | 500 |          2m0s |       127.0.0.1 | POST "/api/chat"
```

**HTTP 500 a los 2m0s exactos.** Y alrededor: 21,2 s la petición anterior, 0,45 s y 3,7 s las
siguientes. El servidor estuvo **sano todo el tiempo**, y en 6.463 líneas de log hay **cero**
asserts, abortos o errores.

Los 2m0s no son casualidad: `src/providers.rs` pone `.timeout(Duration::from_secs(120))` en las
líneas 587, 669 y 981. **Es el techo del cliente, cumpliéndose.** La generación tardó más de dos
minutos, el cliente cortó, y Ollama registró la petición abortada como 500.

#### Por qué el argumento de la entrada anterior era malo

Comparaba **velocidades medias** cuando lo que importa es la **cola**. Un modelo más lento de
media no tiene por qué tener más generaciones que pasen de 120 s; lo que las produce es una
generación concreta que se alarga. El rastro de depuración muestra el mecanismo: la ejecución que
falló iba por `iters=5` con la tripleta `read_file,write_file,run_command` **repetida cuatro
veces** — el agente estaba dando vueltas, y así es como una generación se hace larga. Las tres
categorías del 14B simplemente no toparon con una; una tarea aislada topó a la primera.

#### Y el texto del error también engaña

El mensaje es `All providers failed. Primary error: Failed to send request to Ollama`. **No fue un
fallo de envío**: fue una respuesta que no llegó a tiempo. La explicación de que «el runner muere,
muere el socket, y el cliente ve un fallo de envío» es correcta para el **otro** caso, el del
abort del sampler. La misma cadena cubre las dos cosas, y eso es lo que hace que se confundan.

#### La regla que queda, y es corta

**«backend crash» + log del servidor limpio + un 500 a 2m0s exactos = timeout del cliente, no
caída del backend.** Si hay `Assertion failed ... llama-sampling.cpp` en el log, entonces sí es
el abort del runner. Son dos cosas con la misma etiqueta y el mismo texto de error, y se
distinguen en una línea del log.

Lo que esto deja para decidir, y es código: o se sube ese techo para las pasadas de benchmark, o
el harness distingue timeout de caída en lo que informa. Hoy un timeout se cuenta como
infraestructura y **sale del denominador**, que es defendible — pero entonces una categoría cuyo
agente entra en bucle pierde ejecuciones sin que la cifra lo diga.

#### Lo que esto NO dice

- **No invalida ninguna cifra de las entradas anteriores.** Las ejecuciones perdidas salían ya
  del denominador, que es el tratamiento correcto para las dos causas.
- Y una curiosidad que **no** se debe leer como resultado: en esta pasada aislada `sum_even` dio
  2/2, donde en el barrido completo había dado 1/3. Entra dentro del ±1 tarea de ruido ya
  documentado para una sola pasada, y una tarea no es una medición.

### 2026-11-21 (4.º) — leída tarea por tarea, la cifra idéntica dice que el 14B SÍ es mejor

La entrada anterior dejó dos cosas en el aire: por qué `agentic_test_gen` da 7,00/12 con los dos
modelos, y si «8 no produjo tests» era el modelo o la extracción. El informe JSON del propio
barrido las contesta, y no hizo falta medir nada nuevo — solo leer lo que ya estaba.

| | 7B | 14B |
|---|---|---|
| siempre pasa (3/3) | 4 | 3 |
| **intermitente** (1 o 2 de 3) | 5 | **8** |
| nunca pasa (0/3) | **3** | **1** |

**La cifra plana esconde una mejora real de capacidad.** El 14B pasó de **3 tareas imposibles a
1**. Lo que le impide subir el total es que convirtió esas imposibles en **intermitentes**, no en
resueltas: 8 de 12 tareas pasan unas veces y otras no.

Y la única que nunca pasa tiene un mensaje de verdad, el único de los doce:
`dedup preserving first-appearance order`, con *«the model's tests are too weak: they caught only
0/2 known bugs»*. Las otras once no fallan por flojera.

**Eso decide la hipótesis de la entrada anterior.** Las ocho intermitentes son exactamente las
ocho cuyo último fallo fue «no produjo tests». Una incapacidad no es intermitente; un formato que
el extractor no sabe recortar sí. Así que **el déficit del 14B es un suelo de capacidad de UNA
tarea más ocho fallos de entrega**, y la pass rate los suma como si fueran lo mismo.

**Y un detalle de lectura que conviene no volver a confundir:** los modos de fallo se cuentan
**por última causa de cada tarea que falló alguna vez**, no por tareas suspendidas. Es
deliberado y está escrito en la fuente —una tarea resuelta 2 de 3 veces falló una, y cómo falló
es la misma evidencia—, pero hace que «8 no produjo tests» y «5 tareas suspendidas» convivan sin
contradecirse. Leerlo como «8 tareas suspendidas por no entregar» es el error fácil, y yo lo
cometí al escribir la entrada anterior.

#### Lo que esto NO dice

- **No he mirado una respuesta cruda todavía.** La hipótesis de extracción está mucho mejor
  apoyada —intermitencia más proyección de reintento de 9,67 en k=3— pero sigue siendo una
  hipótesis. Lo que la cerraría es leer la salida del modelo en una de las ocho.
- Nada cambia en `agentic_edit` ni en `agentic_rust_multi`: sus cifras y su lectura siguen como
  en la entrada anterior.

### 2026-11-21 (3.º) — el 14B contesta la pregunta de la entrada anterior, y `agentic_test_gen` da la MISMA cifra por una causa distinta

**La pregunta** la dejó escrita la entrada de arriba: si un modelo mayor cierra el hueco, o si
`agentic_edit` mide algo que estos modelos no hacen. Mismo montaje, mismas repeticiones, misma
temperatura y semilla; lo único que cambia es el modelo.

| Categoría | `qwen2.5-coder:7b` | `qwen2.5-coder:14b` | Δ |
|---|---|---|---|
| `agentic_rust_multi` | 6,33/10 | **8,00/10** | +1,67 |
| `agentic_test_gen` | 7,00/12 | **7,00/12** | **0,00** |
| `agentic_edit` | 0,00/10 | **4,67/10** | **+4,67** |

#### `agentic_edit` no era un suelo: es el mejor discriminador de la suite

0,00 → 4,67 entre un 7B y un 14B de la misma familia. La respuesta a la pregunta de la entrada
anterior es **«el 7B era pequeño»**, no «la categoría mide algo imposible». Y el reparto de cómo
falla se mueve en la dirección que tiene sentido: **«rompió código que no había que tocar» baja
de 5 a 2**, mientras «no hizo el cambio» se queda en 5. El modelo mayor no es que acierte más a
ciegas: **estropea menos**.

Con el acantilado medido por los dos lados, el orden de utilidad de la suite queda claro:
`agentic_edit` primero, `agentic_rust_multi` después, y las dos de un solo paso no informan de
nada por encima de un 7B de código.

#### Y el hallazgo que un total habría escondido

`agentic_test_gen` da **7,00/12 con los dos modelos**. Idéntico. Si solo se mirara el total, la
conclusión sería «el tamaño no importa aquí». Los modos de fallo dicen otra cosa:

| modo de fallo | 7B | 14B |
|---|---|---|
| rechazó código válido | **6** | **0** |
| demasiado flojo para pillar el bug | 0 | 1 |
| **no produjo tests** | 1 | **8** |

**La misma cifra por una causa completamente distinta.** El 14B dejó de escribir suites
sobreajustadas —de 6 a 0— y empezó a no entregar suite en absoluto —de 1 a 8—. Un agregado
plano sobre una composición invertida.

**Y «8 no produjo tests» merece una hipótesis, no una conclusión.** Puede ser el modelo, o puede
ser **extracción**: un 14B que escribe los tests en un formato que el harness no sabe recortar
se ve exactamente igual que uno que no los escribe. Dos indicios a favor de la segunda: la
proyección de reintento sube a 8,78 en k=2 y **9,67 en k=3** —algo que falla por formato de
forma intermitente se arregla reintentando, y una incapacidad real no—, y la varianza pasa de
«siempre 4, a veces 5» a «siempre 3, a veces 8», o sea muchas más tareas inestables. **Queda sin
resolver y es la medición siguiente**: mirar la respuesta cruda de una de esas ocho.

#### Las cinco «backend crash» de la entrada anterior: la explicación de timeout se debilita

El 14B hizo las tres categorías con **cero** «backend crash», contra cinco del 7B. Si fueran
timeouts por lentitud, el modelo **más** lento debería tener **más**, no ninguno. Así que:

- No eran abortos del runner —el log del servidor no tenía ni un assert—.
- Y tampoco «el modelo es lento», porque el lento no las tuvo.

Lo que queda en pie es **dependiente del input**: generaciones concretas que no volvieron, que
es la forma que la memoria del fallo del sampler ya describía, pero sin el assert que la
acompañaba. **No lo cierro**: lo honesto es decir que hay dos causas candidatas y evidencia
contra que cualquiera de las dos lo explique entero. El experimento que lo cerraría es repetir
`agentic_rust_multi` con el 7B leyendo el log del servidor en el momento.

#### Lo que esto NO dice

- **Dos modelos de la misma familia.** No dice nada de otras familias ni de modelos mayores.
- `agentic_rust_multi` sube a 8,00 con «siempre 8, a veces 0, nunca 2»: **cero tareas
  intermedias**. Las dos que fallan lo hacen siempre, y las ocho que pasan siempre pasan. Eso
  es un conjunto que empieza a saturarse por arriba.
- Tres repeticiones. Con la nota ya conocida de que una categoría de una sola pasada lleva
  ±1 tarea de ruido.

### 2026-11-21 (2.º) — la suite no está gastada: tiene un acantilado, y el 7B lo cae de 12/12 a 0/10

**La pregunta** salió de un accidente útil. Al pedir «repetir las categorías con más modelos», el
primer modelo —`qwen2.5-coder:7b-instruct`, el coder más pequeño que hay en la máquina— saturó
las dos categorías de un solo paso. Barrer cinco modelos sobre algo saturado no mide nada, así
que la pregunta pasó a ser: **¿queda algo en la suite que discrimine?**

**Montaje.** `ai_test_harness` con el perfil `release-fast` (el único con `panic = "unwind"`,
que es lo que necesita su `catch_unwind`), features `full,browser`. Ollama con CUDA sobre la
RTX 4080 SUPER, 13,1 GiB libres. `AI_BENCH_REPEATS=3`, `temp=0.5`, `seed=42`. Un solo modelo en
los cinco: lo que varía es la categoría.

| Categoría | Resultado | Varianza |
|---|---|---|
| `code_gen_bench` | **11,00/11** | sd 0,00 — saturada |
| `agentic_rust` | **12,00/12** | sd 0,00 — saturada |
| `agentic_rust_multi` | **6,33/10** | sd 0,41 — discrimina |
| `agentic_test_gen` | **7,00/12** | sd 0,39 — discrimina |
| `agentic_edit` | **0,00/10** | sd 0,00 — **suelo** |

**El veredicto de agosto —«half the suite is saturated»— ahora tiene nombre:** la mitad saturada
es la de **un solo paso**, y la otra mitad va del 63 % al **cero**. No hay que subir el listón de
la suite: el listón alto ya estaba dentro y nadie lo había medido con un modelo pequeño.

#### `agentic_edit`: un cero con varianza cero

«Siempre 0, a veces 0, nunca 10». No es mala suerte ni un umbral mal puesto: el modelo **no
puede** con la tarea. Y el reparto de cómo falla es un 50/50 limpio: **5 rompieron código que no
había que tocar** y **5 no hicieron el cambio pedido**. Esa categoría le da al modelo un crate
existente con su suite pasando y un cambio descrito **por el síntoma, sin decir el fichero**, y
puntua las dos cosas por separado. Es la única de las cinco que mide trabajar sobre código
ajeno, que es el caso de uso real.

#### `agentic_test_gen`: falla por exigente, no por flojo

De 12 suites: **6 rechazaron código válido**, 1 no produjo tests, y **0 fueron demasiado flojas
para pillar el bug plantado**. Esa asimetría es el hallazgo. La categoría está construida al
revés a propósito —le das la implementación correcta y tiene que escribir la suite, puntuada
por mutación: debe aceptar la referencia **y** matar todos los bugs— y lo que se rompe no es la
capacidad de detectar, es la de no inventarse requisitos. Tests sobreajustados, no débiles.

#### Y una etiqueta que apunta a la causa equivocada

Cinco ejecuciones salieron marcadas **«backend crash»** (3 en `rust_multi`, 1 en `test_gen`, 1 en
`agentic_rust`). El mensaje del harness dice: *«en Ollama esto es el runner de llama.cpp
abortando en la ruta de muestreo casi-greedy; busca `Assertion failed: found ...
llama-sampling.cpp` en el log del servidor».*

**Medido: en el log de Ollama de esta noche hay CERO errores y CERO asserts.** Y la detección
real, leída en la fuente, es más ancha que el mensaje: `hit_backend_failure` solo comprueba que
algún mensaje de la conversación empiece por `[BACKEND-FAILURE]`, y ese marcador se pone ante
**cualquier `Err` de `generate_sync`** (`agentic_code.rs:439`) —timeout, conexión, HTTP—, no solo
un abort. La tarea cuyo tiempo se puede leer tardó **415.129 ms**, casi siete minutos, y salió
marcada SLOW. O sea que lo de esta noche fueron **generaciones que no volvieron a tiempo**, y el
mensaje envía al lector a buscar un assert que no existe.

Lo que el mecanismo SÍ hace bien: esas ejecuciones **salen del denominador**, no cuentan como
fallo del modelo. Varias tareas aparecen como `2/2 runs (score=1.00) [1 run lost to backend
crashes]`, que es exactamente lo correcto.

#### Lo que esto NO dice

- **Un solo modelo.** Las cifras son de `qwen2.5-coder:7b-instruct` y de nadie más. Lo que se
  afirma aquí es la **forma** de la suite, no el sitio de ese modelo en una tabla.
- **Tres repeticiones**, con las desviaciones de la tabla al lado. El 6,33 y el 7,00 son medias
  de tasa de acierto, no conteos.
- **Nada sobre si un modelo mayor cierra el hueco.** Es la medición siguiente y es la que vale:
  si un 14B o un 30B tampoco pasa de 0 en `agentic_edit`, el hallazgo es de otra clase.

### 2026-11-21 — `Q1_0` contra `PTQ1_0` en una Ada: gana `Q1_0` en los dos ejes, y mi pronóstico de kernels falló

**La pregunta** es la que esta misma sección dejó escrita el 2026-09-20: *«Y lo que nadie ha
publicado: `Q1_0` contra `PTQ1_0` en una Ada. Las cifras de terceros son de `PTQ1_0` a solas.
Esa comparación en la 4080 sigue siendo el dato que falta».* Ya no falta.

**Montaje.** RTX 4080 SUPER (Ada Lovelace, compute 8.9, 16.375 MiB). Toolkit CUDA 13.5
instalado esa noche; el fork construido con `-DGGML_CUDA=ON` y
**`-DCMAKE_CUDA_ARCHITECTURES=89`**, generador Visual Studio 2022, build `5d80cff0b`. El mismo
`llama-bench` para los dos modelos, `-p 64 -n 16`. Ambos reportan **26,90 B de parámetros**,
que es la comprobación de que el tamaño no varía.

**La comprobación previa, hecha ANTES de instalar nada**, porque la trampa de septiembre fue
medir un formato sin kernel: contados con *lookbehind* negativo —`grep -i q1_0` cuenta también
`ptq1_0`, y `q1_0` tampoco sirve porque `_` es carácter de palabra— **los dos formatos
tienen kernels CUDA**: `Q1_0` en 21 ficheros de `ggml-cuda/`, `PTQ1_0` en 13, con su propia
instancia `mmq-instance-ptq1_0.cu`. Y los dos están en `mmq-config-ampere.cuh`, que es la
config que usa Ada (`mmq.cuh` cae en `ggml_cuda_mmq_get_config_ampere`). `GGML_CUDA_HOPPER_Q1`
se dejó en **OFF**: es una ruta sm_90a, de Hopper, que Ada no puede usar.

#### CUDA, 5 repeticiones, `-ngl 99`

| Modelo | Cuantización | Tamaño | `pp64` (leer) | `tg16` (escribir) |
|---|---|---|---|---|
| Bonsai-27B | `Q1_0` (1,125 bpw) | **3,53 GiB** | **1600,01** ± 209,83 | **99,41** ± 2,18 |
| Ternary-Bonsai-2-27B | `PTQ1_0` (1,75 bpw ternario, grupo 128) | 5,53 GiB | 895,25 ± 54,05 | 70,31 ± 0,98 |

**`Q1_0` gana en los dos ejes: 1,79× leyendo y 1,41× escribiendo, siendo además un 57 % más
pequeño.** Para una tarjeta Ada, la respuesta operativa es la misma que para la integrada.

#### Y mi pronóstico falló, que es la parte informativa

De la comprobación previa dedujo uno que ganaría `PTQ1_0`: tiene **11 apariciones en la config
MMQ de Ampere** —la que usa Ada— y una instancia de plantilla propia, mientras `Q1_0` no tiene
config por arquitectura en ningún sitio y va por la ruta genérica. **Un kernel afinado perdiendo
contra uno genérico por 1,41× no se explica con el recuento de ficheros**, y el recuento es lo
único que yo había medido. Lo que queda es una hipótesis sin comprobar: a 1,125 bpw contra 1,75
el cuello puede ser el ancho de banda y no el kernel, y 3,53 GiB mueven menos bytes por token
que 5,53. Queda por medir, y hasta entonces es una conjetura.

#### CPU pura (`-ngl 0`), 3 repeticiones — el 16× se reproduce en otra CPU

| Modelo | `pp64` | `tg16` |
|---|---|---|
| Bonsai-27B `Q1_0` | 214,11 ± 25,85 | **3,69** ± 1,15 |
| Ternary-Bonsai-2-27B `PTQ1_0` | 75,61 ± 49,51 | **0,23** ± 0,02 |

**3,69 contra 0,23 es 16,0×.** El 2026-09-20, en un i7-1165G7, fue 0,81 contra 0,05: **16,2×**.
Dos CPU distintas, dos órdenes de magnitud distintos en lo absoluto, y **el mismo factor**. Eso
confirma el diagnóstico de aquella corrección en hardware independiente: `ptq1_0` no aparece
ni una vez en `ggml-cpu/arch/x86/quants.c` —re-comprobado hoy, 0 contra 6 de `q1_0`— y las PR
que lo añaden siguen abiertas.

Y la forma de los dos números dice de dónde viene cada cosa: **16× sin GPU y 1,41× con ella** es
exactamente la firma de «tiene kernel CUDA, le falta el de x86». Si faltaran los dos, la
distancia no se cerraría al encender la tarjeta.

#### Qué sobrevive de septiembre y qué no

- **La conclusión retirada resulta ser cierta aquí, y la retirada seguía estando bien.** El
  2026-09-20 se retiró «peor en los dos ejes» como afirmación *sobre el formato*, porque la
  medida era de una Iris Xe con un kernel ausente. En Ada también es peor en los dos ejes —pero
  por 1,41× y no por 8,4×, y con los dos kernels presentes. Retirar una afirmación mal
  fundamentada es correcto aunque luego otra medición la respalde: lo que se retiró fue el
  fundamento.
- **El tamaño sigue siendo intrínseco.** 5,53 GiB contra 3,53 para el mismo modelo no depende
  de la máquina.

#### Lo que esto NO dice

- **Nada sobre calidad.** Mide velocidad y tamaño. Ninguna de las dos cifras dice si el modelo
  responde mejor.
- **El `pp` es ruidoso**: ±209,83 sobre 1600 es un 13 %. Con `-r 2` dio 1486,63 ± 243,21, dentro
  del error. El eje fiable aquí es `tg`, con ±2,18 sobre 99,41.
- **Una máquina, un build, una noche.** Y nada sobre Hopper ni Blackwell.
- **No refuta la recomendación de PrismML.** Lo que documentan es cuál de **sus dos** formatos
  ternarios conviene por arquitectura (`PTQ1_0` en Ada, `PQ2_0` en H100/A100/Blackwell). Esta
  comparación es contra `Q1_0`, que es el formato anterior de 1,125 bpw, y esa no está en su
  documentación. Son dos preguntas distintas.
- Las cifras de terceros para `PTQ1_0` eran ~96,7 t/s en una 4090. Aquí `PTQ1_0` da 70,31 en una
  4080, que es coherente con la tarjeta más pequeña; lo que añade esta medida es que **`Q1_0` en
  la 4080 da 99,41**, por encima de la cifra publicada de `PTQ1_0` en una tarjeta mayor. Dos
  montajes distintos, así que es un indicio, no una comparación.

Modelos en caché **fuera del árbol** (`~/.cache/prismml_models/`), con su licencia Apache-2.0
anotada al lado, descargados con autorización expresa del autor.

### 2026-09-20 — `Q1_0` contra `PTQ1_0` a tamaño constante: el formato nuevo pierde en los dos ejes

**La pregunta.** V329 midió el Ternary Bonsai 2 de 27B en `PTQ1_0` a 0,22 tok/s y quedó la
duda de si eso era **el formato o el tamaño**. No se podía separar: «Ternary Bonsai 2» solo
existe en 27B — comprobada la lista completa de `prism-ml`, no hay versión pequeña.

La comparación que **sí** aísla la variable es la otra: el mismo tamaño en los dos formatos.

**Montaje.** `llama-bench` del fork **actual**, build con Vulkan, el mismo binario para los
dos. Portátil i7-1165G7 con Intel Iris Xe integrada. `-p 64 -n 16 -r 2`. Ambos modelos
reportan **26,90 B de parámetros**, que es la comprobación de que el tamaño no varía.

| Modelo | Cuantización | Tamaño | `pp` (leer) | `tg` (escribir) |
|---|---|---|---|---|
| Bonsai-27B | `Q1_0` (1,125 bpw) | **3,53 GiB** | **5,97** ± 0,01 | **1,94** ± 0,04 |
| Ternary-Bonsai-2-27B | `PTQ1_0` (1,75 bpw ternario) | 5,53 GiB | 3,88 ± 0,51 | **0,23** ± 0,01 |

**El formato de septiembre es 57 % más grande y 8,4× más lento generando.** Peor en ambos
ejes, sin compensación. El 0,23 reproduce el 0,22 de V329, así que la medida vieja era
buena; lo que faltaba era el término de comparación.

**Y el hallazgo que no se buscaba:** un modelo de **27B en 3,5 GB a ~2 tok/s sobre una
gráfica integrada**. Descartar el 27B por la medida de V329 habría sido descartar el
tamaño por culpa del formato. La conclusión correcta no es «el 27B no vale para el kit»
sino «el 27B vale, en `Q1_0`».

**Lo que esto NO dice.** Nada sobre una tarjeta dedicada. La cobertura de kernels por
backend es distinta y el orden podría —en principio— invertirse en CUDA. Pendiente de
repetir en la 4080; hasta entonces, transferible es el orden en esta clase de máquina, no
los valores.

#### Corrección del mismo día: no era el formato, era su kernel

Contrastado con fuentes externas esa misma noche, y **la conclusión de arriba estaba mal
encuadrada**. Dos hechos que la cambian:

1. **El fork no tiene kernel x86 SIMD para `PTQ1_0`.** Comprobado en el clon (PR #198) y en
   `origin/prism`: cero apariciones de `ptq1_0` en `ggml/src/ggml-cpu/arch/x86/quants.c`.
   Las PR que lo añaden (**#181** AVX-VNNI, **#206** AVX2 + GEMM en bloques) están
   **abiertas, sin fusionar**. Es exactamente la trampa que V331 documentó para `Q1_0` en
   las bindings de Rust — y caí en ella otra vez, con el otro formato.
2. **En una tarjeta dedicada las cifras publicadas son las contrarias:** ~96,7 tok/s en una
   RTX 4090 y ~142 en una 5090. PrismML documenta además que `PTQ1_0` gana en Ada y `PQ2_0`
   en H100/A100/Blackwell, o sea que ni entre sus dos formatos hay un ganador único.

**La prueba que lo confirma aquí.** Repetido el mismo test con CPU pura (`-ngl 0`):

| | `pp` | `tg` |
|---|---|---|
| Bonsai-27B `Q1_0` | 3,70 ± 0,15 | **0,81** ± 0,04 |
| Ternary-Bonsai-2-27B `PTQ1_0` | 2,43 ± 0,22 | **0,05** ± 0,00 |

Sin GPU la distancia se abre de 8,4× a **16×**, que es la firma de un kernel ausente y no la
de un formato peor. Vulkan —que sí tiene shaders para el tipo— lo rescata a medias.

**Lo que sobrevive de la conclusión original:** el tamaño. 5,53 GiB contra 3,53 para el
mismo modelo es intrínseco del empaquetado, no depende de la máquina. Y la recomendación
operativa para el kit en gama baja también: hoy, en integrada o CPU, `Q1_0`.

**Lo que se retira:** «peor en los dos ejes» como afirmación sobre el formato. Era una
afirmación sobre un fork del 17 de septiembre en una Iris Xe.

**Y lo que nadie ha publicado:** `Q1_0` contra `PTQ1_0` en una Ada. Las cifras de terceros
son de `PTQ1_0` a solas. Esa comparación en la 4080 sigue siendo el dato que falta, y ahora
con más motivo.

### 2026-09-19 — inferencia en proceso: dos defectos nuestros que parecían del modelo

**Qué:** primera medida de la ruta **en proceso** (V330 la hizo pedible:
`LocalInferenceProvider` presenta un `Backend` como `LlmProvider`). Hasta ahora todo lo
medido en este fichero salía por un servidor o por `llama-cli`.

**Montaje.** Bonsai-4B `Q1_0`, `ctx_size` 2048, `max_tokens` 48, temp 0,5, top_p 0,9,
stop `<|im_end|>`. Prompt: «What is 17 times 3? Answer with just the number.» Portátil sin
tarjeta dedicada, 4 núcleos físicos / 8 lógicos. Respuesta correcta («51») en **todas** las
ejecuciones de abajo — lo que se mueve es el reloj, no la calidad.

| configuración | generación |
|---|---|
| `llama-cpp-2` 0.1.146, 4 hilos | 108,4 · 108,8 s |
| `llama-cpp-2` 0.1.156, 4 hilos | 2,97 · 3,34 · 3,56 · 3,02 · 3,46 s |
| `llama-cpp-2` 0.1.156, 8 hilos | 16,77 · 16,91 · 16,18 s |
| 0.1.156, hilos automáticos (físicos) | 3,48 · 3,42 · 3,45 s |

**Lo aprendido, que no es sobre el modelo:**

1. **Las bindings vendorizan su propio llama.cpp, y puede no traer tu kernel.** En 0.1.146,
   `ggml_vec_dot_q1_0_q8_0` solo existe para ARM; en x86 `arch-fallback.h` la manda al
   escalar genérico. 0.1.156 sí trae `arch/x86/quants.c:555`. Treinta y dos veces, por una
   línea de versión en el `Cargo.lock`. Para cualquier decisión sobre embarcar un motor:
   **la vía en proceso te ata a la versión que vendoricen, no a la que tú clonaste.**
2. **«Usa todos los núcleos» es cinco veces peor.** Llenar los hermanos SMT hundió la
   generación. Físicos, acotado a `[1, lógicos]`, que es lo que hace el CLI de llama.cpp.

**Lo que NO se afirma:** ningún tok/s. El modelo casi seguro paró al emitir `<|im_end|>`
mucho antes de los 48 tokens, así que dividir 48 entre el tiempo daría una cifra inventada.
`GenStats` devuelve `generated_tokens` y `tokens_per_sec` y la ruta del proveedor no los
expone — pendiente. Lo comparable aquí es reloj de pared sobre trabajo idéntico, y eso es
lo que está en la tabla.

**Comparación con lo de arriba:** la entrada del 2026-09-18 midió 5,13 tok/s en CPU con
`llama-cli` y upstream para este mismo modelo y esta misma máquina. Esa cifra sigue siendo
válida y fue la que delató el problema: la ruta en proceso *debería* haberse parecido y no
se parecía.


### 2026-09-18 (2nd) — PrismML's formats are split across three engine generations, and no single build runs all of them

Measured while answering "can the kit carry Bonsai?". The answer is yes, for exactly one of
the three families, and the reason matters more than the numbers.

| Weights | Loads on upstream `b11026`? | Loads on the **July** fork? | Loads on the **current** fork? |
|---|---|---|---|
| **Bonsai `Q1_0`** (1-bit, Feb) | **Yes** | Yes | Yes |
| **Ternary `Q2_0`** (Apr) | No | **Yes** | **No** |
| **`PTQ1_0` / `PQ2_0`** (Sep) | No | No | **Yes** |

The middle row is the problem: PrismML broke compatibility **with their own earlier format**.
A kit that ships one engine cannot offer all three families, and which one it can offer
changes with every fork update.

Their history was also rewritten between July and September — a clone from July cannot be
pulled forward (`refusing to merge unrelated histories`, 10 687 commits apart) and has to be
re-cloned. That is a maintenance cost, not a one-off.

### And the speeds say the small 1-bit model is the only practical one here

All on the same laptop (i7-1165G7, Iris Xe, no discrete card):

| Model | Engine | Prompt | Generation |
|---|---|---|---|
| Bonsai-4B `Q1_0` (540 MiB) | upstream, Vulkan | **15.19** | **6.80** |
| Bonsai-4B `Q1_0` | upstream, CPU | 6.39 | 5.13 |
| Ternary-Bonsai-1.7B `Q2_0` (436 MiB) | July fork, CPU | 2.01 | 1.56 |
| Ternary-Bonsai-2-27B `PTQ1_0` (5.53 GiB) | current fork, Vulkan | 0.95 | **0.22** |

Two things worth saying plainly:

**Ternary is slower than 1-bit here, on a smaller model.** A 1.7 B at `Q2_0` manages 1.56
tokens/second where a 4 B at `Q1_0` manages 5.13 — three times the parameters, three times
the speed. Compression ratio is not speed; kernel maturity on the hardware in front of you is.

**The 27B is not usable on this class of machine.** 0.22 tokens/second is four and a half
seconds per token. "A 27B with reasoning, coding and vision in 6 GB" is true as a statement
about file size and false as a statement about a thin laptop. It needs a real GPU, and on a
real GPU the whole calculus changes anyway.

### What this means for the stick

The shippable combination today is **Bonsai `Q1_0` on stock llama.cpp** — it is Apache-2.0,
it runs without carrying anybody's fork, it runs at about reading speed, and it was the one
that scored 5/5 on `agentic_code` at 8B. Everything else on the PrismML shelf either needs a
specific fork generation or needs hardware the target machine does not have.


### 2026-09-18 — Vulkan on an integrated GPU: 2.4× reading the question, and not much writing the answer

The laptop has no discrete card, only an Intel Iris Xe — which is the machine the portable
kit is aimed at, and the one the library could not see at all until V327. Same llama.cpp
build (upstream `b11026`) both times, so this compares backends and not versions.

| Bonsai-4B-Q1_0 | CPU (4 threads) | Vulkan (Iris Xe) | |
|---|---|---|---|
| Prompt processing (`pp128`) | 6.39 ± 0.31 | **15.19 ± 3.82** | **2.4×** |
| Generation (`tg64`, 6 repeats) | 5.13 ± 0.67 | **6.80 ± 1.90** | ~1.3× |

**The split is the finding.** Prompt processing is compute-bound and the GPU helps a lot;
generation is memory-bandwidth-bound and an integrated GPU borrows the same system RAM the
CPU was already using, so there is little left to win. For a chat this means Vulkan pays off
when somebody **pastes a document**, and barely changes how fast the answer types itself out.

### Two repeats is not a measurement

The first pass used `-r 2` and gave `tg64` as 3.21 (CPU) against 3.64 ± **3.15** (Vulkan) —
an error bar wider than the number. At six repeats the CPU figure moved from **3.21 to
5.13**. The two-repeat run was wrong about the CPU, not just imprecise about the GPU, and a
comparison built on it would have been wrong in a direction nobody would have questioned.

### `Q1_0` on upstream, settled by running it

V324 corrected the catalogue's claim that 1-bit Bonsai needs PrismML's fork, on the strength
of PrismML's own documentation and of `GGML_TYPE_Q1_0` appearing in `ggml-org/llama.cpp`.
Now it is settled properly: the **official** Windows build loads
`Bonsai-4B-Q1_0.gguf` and reports it as `qwen3 4B Q1_0`, 540 MiB.

### And the new 27B needs the fork after all — a different fork

`Ternary-Bonsai-2-27B-PTQ1_0.gguf` (released 2026-09-17, 5.95 GB, plus a 0.63 GB `mmproj`
for vision) loads on **neither** upstream **nor** the fork checked out here in July. The
reason is in the new fork's own header:

```c
GGML_TYPE_PTQ1_0 = 143, // Prism-private ternary, group 128
```

**Prism-private.** It will not arrive upstream, and the July clone predates it by 10 687
commits — PrismML also rewrote their history in between, so the old clone cannot even be
pulled forward. A kit that wants the 27B has to carry *their current* fork, which is a
different commitment from carrying llama.cpp.


### 2026-09-16/17 — PrismML Bonsai 1-bit: the 8B is a real model, and the stale requirement was ours

Asked for by the author. First measurement of 1-bit weights here, and the first on a
**CPU-only** machine — this is the laptop (i7-1165G7, Iris Xe, 34 GB), not the desktop with
the 4080, so every figure below is CPU inference at **2.8–4.9 tokens/second**.

Backend: PrismML's llama.cpp fork, `llama-server` on `:8081`, `temp=0.5 seed=42x3
num_ctx=4096`. Transport sanity-checked first («capital of France?» → «Paris») before
trusting any score, per the rule that has saved this page before.

| Model | `agentic_code` | mean rate | shape | runs used |
|---|---|---|---|---|
| **Bonsai-4B-Q1_0** (~600 MB) | 3.67/5 | 0.73 (sd 0.39) | always 3, sometimes 1, never 1 | 15/15 |
| **Bonsai-8B-Q1_0** (1.16 GB) | **5.00/5** | **1.00 (sd 0.00)** | always 5 | 12/15 |

**The 8B solved every task, every time it got to finish.** For an 8B-class model at 1.125
bits per weight, in a gigabyte, that is the interesting result: this is the size that fits on
a stick with room to spare, and it is not a toy. The 4B is visibly weaker — one task it never
solved («fix binary_search off-by-one»), one it solved sometimes.

**Read the 8B's denominator before quoting it.** The harness says so itself: *LOST 3 of 15
runs never completed and left the denominator, across 2 of 5 tasks.* Those runs are excluded
rather than counted as failures, so the rate is not inflated — but it rests on 12 draws, not
15, and the two affected tasks each lost one or two.

### The «backend crash» that was not one

Those lost runs were reported as `BACKEND CRASH — the generation never returned; check the
backend log`. **The backend log shows no crash**: `llama-server` reached task 34025 and
finished idle, and its only errors are prompt-cache misses (`failed to load prompt from
cache`), which are not failures at all.

At 2.8–4.9 tok/s a long generation simply exceeds the harness's patience. `agentic_code.rs`
turns *any* error from `generate_sync` into that one verdict, so a timeout — the most likely
failure on the most likely slow backend — sends the operator to read a log that has nothing
in it. Filed as its own task; the detection was added because a **real** crash once
masquerraded as a model failure (temperature ≤0.3 aborting the llama.cpp sampler), and it now
over-fires in the other direction.

### And a requirement that had stopped being true

The curated catalogue said the 1-bit Bonsai models need PrismML's fork of llama.cpp. They do
not: `GGML_TYPE_Q1_0` is in `ggml-org/llama.cpp` across the CUDA, SYCL and Vulkan backends,
and PrismML's own documentation says 1-bit is merged upstream and only **ternary** (`Q2_0`)
still needs the fork. A test was pinning the false sentence rather than checking the fact.
Fixed in V324/V326.

`TernaryBonsai-*` could not be measured at all: on 2026-09-16 the Hugging Face API answered
**401** for `prism-ml/TernaryBonsai-8B` and `-8B-gguf`, so the weights are not publicly
readable.

### What this does not say

One category, on one machine, with no comparison against a 4-bit model of similar size on the
same hardware. The question that matters for the stick — *is a 1-bit 8B better than a 4-bit
3B of the same file size?* — is not answered here and needs the two run side by side.
`agentic_multi` and `agentic_rust` were attempted on the 4B and are not reportable: the first
lost most of its runs to the same timeout problem, and the second scored 1/12, which on CPU
with an unmeasured timeout budget says more about the clock than the model.


### 2026-08-04 (5th) — RETRACTION: "never solves it" was one unlucky seed, and repeats never varied the seed

**Every "never" in the four entries below is unsafe, and two specific claims are wrong.**

The trigger was a reader's instinct — *the 14B failing all three runs sounds like a bug* —
so `ledger: an infallible API becomes fallible` was re-run at other seeds. qwen2.5-coder:14b,
`num_ctx` 4096, three repeats per seed:

| seed | result |
|---|---|
| 42 (the published sweep) | **0/3** |
| 7 | 1/3 |
| 1234 | **3/3** |

Pooled, p ≈ **0.44**. Not a capability boundary — an ordinary flaky task, drawn three times
from the one seed where it happened to lose.

**Two independent mistakes met to produce that verdict:**

1. **0 of 3 was read as p = 0.** At p ≈ 0.44 a run of three failures comes up about 17 % of
   the time, and after 0/3 the 97.5 % upper bound on p is ~0.6 (rule of three). Three
   samples cannot separate "never" from "sometimes"; the distribution line said `never 2`
   and it was believed.
2. **The repeats never sampled the seed.** Interleaving decorrelates KV-cache state — real
   variance, and worth catching — but the seed stayed frozen at 42 for every repeat. It
   turned out to dominate everything the interleaving was catching: *within* seed 1234 the
   task is 3/3, *within* seed 42 it is 0/3.

**What this retracts, precisely:**

- *"`state machine` and `ledger` are a capability boundary for the 14B, not a flaky band"* —
  **wrong for `ledger`** (p ≈ 0.44), and unverified for `state machine`, which was measured
  the same way.
- *"blind retry buys nothing on those tasks"* — **wrong**. It was computed from p̂ = 0, and
  at p ≈ 0.44 retrying recovers the task about 82 % of the time at k = 3.
- *"the 7B beats the 14B on `ledger`"* — the direction may hold, but both sides were single
  seeds, so the effect size means nothing yet.

**What survives:** the saturation results (11/11 and 12/12 with sd 0.00 are not going to be
overturned by a seed change), the aggregate ordering 7B < 14B < 30B, and every finding about
the harness itself. What needs re-measuring is anything resting on a *specific task* being
at 0 or 1.

**The fix (V275):** each repeat now strides the base seed, so three repeats are three
seeds. The sweep stays exactly reproducible — the sequence is deterministic given the base —
while the repeats finally vary the dimension that mattered most. Labels read `seed=42x3`
rather than `seed=42`, because "seed=42" had become a half-truth. The stride is the
golden-ratio constant rather than `+1`: seeds 42, 43 and 44 all failed `ledger` while 1234
passed it 3/3, and although three samples cannot show that adjacent seeds are correlated,
repeats landing in one neighbourhood is the exact failure this change exists to remove.

**And a limit worth stating, since it bit once already:** re-run at the strided seeds,
`ledger` came out **0/3 again**. Pooling every observation to date (12 runs) puts p nearer
**0.33**, with a wide per-seed spread. Varying the seed makes the samples independent; it
does not make three of them enough to characterise a single task. Read a per-task 0/3 as
"probably low", never as "never" — the aggregate over ten tasks is what three repeats are
actually sized for.

**The lesson, in one line:** *reproducible* and *independent* are different properties, and
pinning a seed buys the first by destroying the second.

### 2026-08-04 (4th) — re-baseline at 3 repeats: half the suite is saturated, and rank is not a total order

V272 moved four categories onto rate scoring but their published numbers were still
single-run. Re-measured properly (qwen2.5-coder:14b, `num_ctx` 4096, `AI_BENCH_REPEATS=3`),
plus a 7B floor on the widened multi-step set:

| category | 14B @ 3 repeats | shape |
|---|---|---|
| `code_gen_bench` | **11.00/11** | always 11, sd 0.00 — **saturated** |
| `agentic_rust` | **12.00/12** | always 12, sd 0.00 — **saturated** |
| `agentic_multi` | 9.50/10 | always 9, sometimes 1 (5 of 30 runs lost to the backend) |
| `agentic_code` | 4.00/5 | always 4, **never 1** |
| `agentic_rust_multi` | 7.67/10 | always 7, sometimes 1, never 2 |

**Two of six categories no longer say anything about a capable model.** Single-function
generation and single-step Rust are both perfect with zero variance, so against anything
≥14B they cost wall clock and return no information. Run them to place small models; skip
them when comparing serious ones. The signal lives in the multi-step categories, in the one
`agentic_code` task the 14B never solves, and in `agentic_test_gen`.

#### The floor, and a result that breaks the ordering

`agentic_rust_multi` (widened, 10 tasks) across three models, same tasks and verifier:

| model | score | shape | runs lost | blind-retry k=3 |
|---|---|---|---|---|
| `qwen2.5-coder:7b-instruct` | 6.67/10 (mean 0.67, sd 0.39) | always 5, **sometimes 3**, never 2 | 5/30 | **7.71** |
| `qwen2.5-coder:14b` | 7.67/10 (mean 0.77, sd 0.40) | always 7, sometimes 1, never 2 | 0/30 | 7.96 |
| `qwen3-coder:30b` | 9.50/10 (mean 0.95, sd 0.15) | always 9, sometimes 1, **never 0** | 3/30 | 9.88 |

The aggregate ordering is clean, and **the per-task ordering is not**: the 7B solves
`ledger: an infallible API becomes fallible` **3/3**, a task the 14B fails **0/3**. The 14B's
failure there is not reasoning — it emits `Ok(()`, an unclosed delimiter, and never repairs
it across four steps of running `cargo test`. A bigger model losing a task to an emission
quirk is exactly what a single aggregate number hides, and it is why "just pick the bigger
model" is advice, not a law. Check the per-task lines before believing a ranking.

Note also what the projections are for. The 7B has **three tasks in the middle band**, so
blind retry would take it from 6.67 to ~7.71 — a whole task recovered. The 14B gains 0.29
and the 30B 0.38. **Retrying pays for a model at its limit and is close to free money
wasted on a capable one**, which is the sharp form of the settled result that scaffolding
does not create capability.

#### The backend died mid-sweep, and the harness said "ALL 0 TESTS PASSED"

Ollama degraded through the sweep (5 of 30 `agentic_multi` runs ended in `BACKEND CRASH`,
across 4 tasks) and then the daemon **died outright**. The next category found it
unreachable, printed `SKIP`, and the run exited 0 with `ALL 0 TESTS PASSED [1 skipped]`.

Every piece is individually right — skipping when there is no backend is what lets the
battery run on a machine with no GPU — but **the combination lies**: a sweep of N
categories whose daemon dies in the second produces N-1 silent skips and a green summary.
Queued as a fix: if the backend WAS reachable at the start, a later "unreachable" skip is
not a skip, it is an invalid sweep, and it must exit non-zero with a banner.

### 2026-08-04 (3rd) — the multi-step set discriminates again: four tasks that INVALIDATE earlier work

The entry below closed with "the set is spent": the 14B scored 6.00/6, sd 0.00, on the six
multi-step Rust tasks, so the category could no longer rank anything. The diagnosis was
that all six are **additive** — every step adds to what the last one built, so a model
that can write each piece in isolation passes without ever revisiting a decision.

Four tasks were added where a late step **invalidates** an earlier one:

| task | what the late step breaks |
|---|---|
| counter: rename a method and re-point its callers | `add` becomes `bump` and starts returning a value; every call site must change |
| state machine: a new variant breaks the old match | a third enum variant makes an existing match non-exhaustive and changes the cycle |
| ledger: an infallible API becomes fallible | `push` starts returning `Result`; `apply` must stop at the first failure |
| scores: concrete function becomes generic over a late trait | a concrete `best(&[Player])` must become `best<T: Scored>` |

Their oracles were **audited before any model saw them** (12 mutants, reference must pass
and every mutant must fail — the `checker_adequacy` category). The audit paid for itself
immediately: `count_running` counting *everything that is not Idle* passed the first
version of its checker, because the test slice happened to contain no `Paused`. The
separating case was missing — the same shape as every weak oracle found in V256 and V264.

**Result — qwen2.5-coder:14b, num_ctx 4096, 3 repeats over the widened 10-task set: 7.67/10,
mean 0.77, sd 0.40 — always 7, sometimes 1, never 2.** The category ranks again. The two it
never solves (0/3 each, consistent across every run) are both invalidation tasks, and the
debug dumps say why:

- **state machine** — by step 4 it had **dropped the `#[derive(...)]` the first step asked
  for**, so the crate does not even compile (`==` on an enum with no `PartialEq`). Losing
  an instruction from step 1 by step 4 is exactly the capability the category exists to
  measure.
- **ledger** — the logic is **right** (negatives rejected, `apply` stops at the first one,
  `sum` goes through `entries`), and it fails on `Ok(()` — an unclosed delimiter, written
  twice and never repaired despite four steps of being told to run `cargo test`.

Neither is a broken task: both were reproduced against a reference implementation that
passes. Note also what the projection says — with both tasks at p = 0, blind retry projects
only 7.89 at k=2 and 7.96 at k=3, i.e. it recovers a third of one task and nothing else.
This is a capability boundary, not a flaky band.

**And a caveat on the entry below.** In this sweep one of the SIX ORIGINAL tasks —
`errors: Option then custom error type` — came out 2/3, where the previous sweep had it at
3/3 with the whole set at sd 0.00. Three repeats is enough to stop single runs lying; it is
not enough to make a sweep exactly reproducible. Read "6.00/6, sd 0.00" as "at the ceiling
within measurement noise", not as a constant — the same reason a one-task gap between two
models could not be trusted in the first place.

**One confound was removed before publishing this number.** The new prompts said "a public
function `next(s: State) -> State`" where the older tasks say "a public **free** function",
and the model put everything inside an `impl` block. The wording was aligned and the
sweep re-run, so the figure above is measured against the wording now in the tree.

#### And the 30B, on the same widened set: 9.50/10 — it solves BOTH tasks the 14B never does

| model | score | distribution | runs scored | wall clock |
|---|---|---|---|---|
| `qwen2.5-coder:14b` (num_ctx 4096) | 7.67/10 (mean 0.77, sd 0.40) | always 7, sometimes 1, **never 2** | 30/30 | 938 s |
| `qwen3-coder:30b` (num_ctx 2048) | **9.50/10** (mean 0.95, sd 0.15) | always 9, sometimes 1, **never 0** | 27/30 | 2 758 s |

`state machine` and `ledger` — the two the 14B fails 0/3 — the 30B solves **3/3 each**. That
is a capability difference held across three runs on both sides, not a one-task gap between
two single runs, and it is exactly what the additive six could not show: on those, the two
models were indistinguishable at the ceiling.

So the earlier verdict stands but sharpens. **The 14B is the fast pick** — 2.9× quicker
here, fully resident, no runs lost — and it is enough for work that only ever *adds*. **The
30B is the one to reach for when an edit invalidates earlier code**, which is what real
refactoring is. Its own weak spot in this sweep was the late-generic task at 1/2, and it
again lost runs to the runner aborting (3 of 30, across 3 tasks).

Note the projections: 9.75/9.88 for the 30B (one flaky task, so retrying recovers a little)
against 7.89/7.96 for the 14B (two tasks at p = 0, which no amount of retrying moves).

### 2026-08-04 (2nd) — 14B vs 30B, settled with repeats: both at ceiling, and the set is spent

The previous entry left a one-task gap (14B 5/6, 30B 6/6) and said explicitly that one
task in six, from single runs, is the ±1 noise band — not a result. `agentic_rust_multi`
now scores a pass rate over interleaved repeats (V271), so the question is answerable.
Same binary, same session, `AI_BENCH_REPEATS=3`, `ollama stop` between models:

| Model | `num_ctx` | Placement | Score | Runs scored | Wall clock (3 passes) |
|---|---|---|---|---|---|
| `qwen2.5-coder:14b` | 4096 | 5 % / 95 % CPU/GPU, 13 GB | **6.00/6** (mean 1.00, sd 0.00) | 18/18 | **636 s** |
| `qwen3-coder:30b` (MoE) | 2048 | 33 % / 67 % CPU/GPU, 19 GB | **6.00/6** (mean 1.00, sd 0.00) | 14/18 | 2 113 s |

**The gap was noise.** The 14B solved every task in all three passes, including
`errors: Option then custom error type`, the one it "failed" last night. The 30B was not
better; it was luckier once, and it is **3.3× slower** on the same six tasks.

**The 30B lost 4 of its 18 runs to backend crashes** (2 on `stack: concrete then generic`,
1 each on `errors` and `builder`), which is why its score rests on 14 runs. This is the
first time the crash accounting mattered on a real sweep: had those four counted as
failures, the 30B would have "scored" 4.33/6 and the entry would have recorded a
capability difference that does not exist. The `LOST` line exists because `1/1` and `3/3`
both print `score=1.00`.

**Practical verdict for multi-step Rust on a 16 GB card:** `qwen2.5-coder:14b` at
`num_ctx` 4096. Fully-enough resident, three times faster, zero runs lost. The 30B keeps
its edge in `agentic_test_gen` (11.00/12 vs 9.67), which is a harder category — that is
where the two models still separate.

**And the set is spent.** A category where the mid-size model is right *every single time*
(sd 0.00, no task in the middle band) cannot rank models any more, and its blind-retry
projection equals its score, so there is nothing to recover either. Harder multi-step
tasks are queued: more steps, and refactors that invalidate an earlier decision rather
than extend it.

**Two smaller notes.** The 14B loaded at 5 % CPU tonight, not the 100 % GPU recorded
earlier at the same `num_ctx` — the split depends on what else holds VRAM *at load time*,
so treat "100 % GPU at 4096" as "fits when the desktop is quiet", not as a constant. And
the 30B ran at 33 % CPU vs 27 % before, for the same reason.

### 2026-08-04 — the 14B is not "dominated": that verdict rested on a premise `num_ctx` removed

An earlier entry concluded `qwen2.5-coder:14b` was **dominated** by the 30B MoE, on the
argument that both loaded at ~18 GB and spilled to CPU, so the MoE was strictly better
at the same footprint. **That premise is gone.** At `num_ctx` 4096 the 14B loads at
13 GB, **100 % on GPU** — the KV cache, not the weights, was what pushed it over
(V269 / LOCAL_MODELS §3). So the comparison had to be re-run with both models measured
the same way, on the same six tasks, rather than inherited from a 3-task set.

| model | `agentic_rust_multi` | wall clock | GPU |
|---|---|---|---|
| qwen2.5-coder:14b, `num_ctx` 4096 | 5 / 6 | **235 s** | **100 %** |
| qwen3-coder:30b, `num_ctx` 2048 | **6 / 6** | 554 s | 73 % (27 % on CPU) |

The 30B solves exactly the task the 14B fails (`errors: Option then custom error type`,
where the 14B lost state across edits — the multi-step failure mode). It is also
**2.4× slower**.

**What this does and does not establish.** One task in six is precisely the ±1 noise
band measured for this kind of pass/fail scoring, and these are single runs with no
repeats. So the defensible statement is *"the 30B is at least as good"*, not *"the 30B
is better"* — a rank ordering on a one-task gap from one run each is exactly the
over-reading this notebook exists to prevent.

What is solid: **"dominated" is wrong now.** The 14B is the fast, fully-resident option;
the 30B is the quality pick when the extra 2.4× is affordable. Settling the capability
question properly needs repeats on both — queued rather than guessed.

### 2026-08-03 (2nd) — the Python oracles were never audited, and four of eleven were incompetent (harness @ V264 / 0.2.216)

`checker_adequacy` (V256) mutation-tested the **Rust** checkers and found two of twelve
unable to reject a plausible wrong answer. The **Python** checkers are older and had
never been audited at all. `python_adequacy` applies the same test, deliberately using
the *same checker text and the same runner* the benchmark uses — re-implementing either
would audit a copy rather than the thing.

**5 of 33 checks failed, across four tasks.** Each accepted an implementation a model
would plausibly write:

| task | what slipped through |
|---|---|
| `has_close_elements` | **both** mutants: no input sat exactly *on* the threshold, so `<=` passed a strictly-less-than spec; and every close pair was adjacent, so comparing only neighbours passed |
| `reverse_words` | every string had single spaces, so `s.split(' ')` — which differs from `s.split()` only on runs of whitespace — went unnoticed |
| `is_prime` | 0 and 1 were covered but nothing negative, so guarding only `n in (0, 1)` reported −7 as prime |
| `longest_common_subsequence` | LCS length coincidentally equalled the shared-character count in every case, so an implementation **ignoring order entirely** passed. `'ab'` vs `'ba'` separates them: LCS 1, shared characters 2 |

The pattern is the same every time: **a missing separating case**. The inputs never
distinguished right from almost-right.

All four are fixed and the audit passes 33/33. It runs inside `--all` (now 692 tests),
so they cannot rot again.

**Two consequences.**

1. **`code_gen_bench` scores from before V264 are not comparable.** A model could score
   a task with a wrong answer, so those numbers contained noise of unknown size.
2. **Python came out worse than Rust (4/11 vs 2/12), and that is not an accident.** Rust
   tasks are gated by a compiler and `cargo test`, which reject whole classes of
   wrongness for free; a Python assert list catches only what someone thought to write
   down. Expect the weakest oracles wherever the language does least for you.

#### Re-measured with the fixed oracles — and the old conclusion survives

| model | `code_gen_bench` pass@1, post-V264 |
|---|---|
| qwen2.5-coder:14b | **11/11** |
| qwen2.5-coder:7b-instruct | **11/11** |
| llama3.2:3b | **11/11** |

So the weakness was **latent**: the oracles could have been satisfied by a wrong answer,
but these models were not writing wrong answers — they wrote correct implementations and
would have passed either way. The earlier finding that **`code_gen_bench` saturates from
~3B upward** stands, and is now resting on checkers that have been shown to reject the
obvious wrong answers rather than merely assumed to.

Worth stating plainly, because it is the good outcome and the less memorable one: **a
repaired instrument that changes none of the numbers has still earned its keep.** It
converts "we believe this" into "we checked this", and it means the *next* model — the
one that does write `s.split(' ')` — will be caught.

#### Operational note: Ollama does not survive a suspend

A scheduled sleep leaves the Ollama server down, and it does not come back on wake. The
harness then reports `SKIP … backend not reachable` and the category passes as **0/0** —
green, and measuring nothing. An unattended overnight sweep can therefore "succeed"
having run zero tasks. Check `curl -s localhost:11434/api/tags` (or that the summary line
shows a task count at all) before trusting an overnight result.

### 2026-08-03 — reading the shape instead of the total, and the bar a repair loop must clear (harness @ V263 / 0.2.215)

Three lines were added to the `agentic_test_gen` summary. All are computed from
data the repeats already produce, so they cost nothing and apply retroactively to
any future sweep.

**Distribution.** A total hides the shape: 6/12 can mean six tasks solved reliably
and six never, or twelve solved half the time — different models to work with. On
qwen2.5-coder:7b:

```
mean rate 0.44 (sd 0.44) — always 4, sometimes 3, never 5
```

The standard deviation equalling the mean is the signature of a **bimodal** model,
and the always/sometimes/never split says it outright.

**The blind-retry projection — the important one.**

```
blind-retry projection: 6.00 at k=2, 6.37 at k=3 (of 12)
```

Attempts are independent, so a task solved with probability `p` succeeds at least
once in `k` tries with probability `1-(1-p)^k`. That is what **simply buying more
lottery tickets** would score. It is therefore the bar any feedback-driven repair
has to clear to have earned its complexity: **a repair loop that merely matches
this number has proved the compiler output added nothing.**

It also bounds the ceiling. A task at `p = 0` stays at 0 for every `k`, so retrying
recovers the *inconsistent band* and nothing else. That is the sharp, quantified
form of the earlier settled result that scaffolding does not create capability —
and it retro-explains it: the identical "+1" that four separate levers produced on
the 3B was almost certainly one flaky task getting a second chance, not a new
capability.

Measured here: **5.33 → ~6.4**, with five tasks no amount of retrying can move.

**Failure modes.** Which way the suites are wrong is more actionable than how many:

```
4 rejected valid code, 1 too weak to catch the bug, 1 produced no tests, 2 backend crash
```

Counted across every task with at least one failing run, not only the tasks that
failed outright — a task solved 2 times in 3 still failed once, and how it failed
is the same evidence.

#### Three models, and what the distribution says that a total does not

| model | score | always / sometimes / never | mean (sd) | blind-retry k=3 | GPU |
|---|---|---|---|---|---|
| qwen2.5-coder:7b-instruct | 5.33–7.33 / 12 | 4 / 3 / 5 | 0.44 (0.44) | ~6.4 | 100 % |
| qwen2.5-coder:14b | 9.67 / 12 | 10 / 1 / 1 | — | — | 100 % (`num_ctx` 4096) |
| **qwen3-coder:30b** (MoE) | **11.00 / 12** | **11 / 0 / 1** | **0.92 (0.28)** | 11.00 | 73 % (27 % on CPU) |

> The 30B row was re-measured at **3 repeats** to match the others (it was 2, which the
> first version of this entry flagged as its weakest point). The score moved
> 11.50 → 11.00 — inside the ±1 band — because `enum + match evaluator` went from 1/2 to
> **0/3**: at two samples it looked borderline, at three it is a consistent failure.
>
> **Its blind-retry projection is 11.00 at k=2 *and* k=3 — identical to the score.**
> That is the sharpest thing this metric can say: with no task in the middle band, every
> task is either always solved or never solved, so **retrying buys literally nothing on
> this model**. Do not build a retry loop for it; there is nothing there to recover.

**The category discriminates cleanly across all three**, and the gaps are far outside
the ±1 noise band.

**Capability and consistency arrive together — now confirmed three times.** The 7B is
smeared across 0/3, 1/3, 2/3 and 3/3; the 14B is nearly decisive; the 30B has
**no task at `p = 0` at all**. Its blind-retry projection is 11.88, which is the
clearest possible statement of where retry helps: there is almost nothing left for
it to recover, because there is no band of incompetence — only one task on the edge.

The 30B also solves **both tasks that defeated the other two** (`explicit lifetimes`
and `dedup preserving first-appearance order`, 2/2 each), and it did so while a
quarter of it ran on CPU, with **zero runs lost**.

One caveat remains on this row: **the first sweep's timings were contaminated** —
this session was compiling during part of it. No run was excluded and nothing timed
out, so the scores stood; the `SLOW` tags did not. The 3-repeat re-run above was done
with nothing else building, so its timings are usable (and show the cost of offload:
53–112 s per task, against ~40 s for the fully-resident 14B).

This strengthens the earlier finding from the Rust categories: **on a 16 GB card the
30B MoE beats the dense 14B even while partly on CPU.** A mixture-of-experts activates
only a few experts per token, so offload costs it far less than it would a dense model.

#### A measurement hygiene note, learned the hard way again

While a `qwen3-coder:30b` sweep was running, this session kept compiling and
running the test suite. With **25 % of that model on CPU**, compilation steals the
very cores its inference needs, inflating latencies and risking the client's 120 s
ceiling — which would surface as excluded runs and a meaningless score. This is
the CPU-offload trap from the 2026-07 entries, entered from the other side: not a
badly loaded model, but a well-loaded model with a busy machine. **Do not build
while measuring.**

### 2026-08-01 — test generation: the corpus completed, and repeats that actually sample the noise (harness @ V259 / 0.2.211)

**What this category asks.** Every other category hands the model a spec and judges the
implementation with *our* tests. This one inverts it: the model receives a **correct**
implementation and must write the test suite, judged exactly the way we judge our own
oracles — its suite must **accept the reference** *and* **kill every planted mutant**.
Both halves matter. A suite that only checks the obvious case passes on broken code; a
suite that invents requirements rejects correct code. Both are worthless, and a naive
"did it write tests?" check would call both a success.

This is the capability that decides whether an agent's self-verification means
anything: an agent that writes weak tests runs them, sees green, and reports success on
broken work.

**Corpus completed** to all 12 `ADEQUACY` tasks (was `.take(8)`, a leftover cap).
`borrow checker: dedup in place` was renamed to **`dedup preserving first-appearance
order`** — it exercises no borrow-checker skill; what it tests is knowing that
`Vec::dedup` only removes *consecutive* duplicates and that first-appearance order must
survive. Entries above this date use the old name.

#### The methodology fix, including the one I got wrong first

A single run is not a measurement — the previous entry quantified ~±1 task of noise.
So each task now runs `AI_BENCH_REPEATS` times (default 3) and scores `passes/repeats`,
with inconsistent tasks listed under a `FLAKY` line.

**The first attempt was wrong in a way that looked like success.** Running the three
repeats back to back reported **zero flaky tasks** — every task scored exactly 1.00 or
0.00, which reads as "the noise is gone". It wasn't: consecutive repeats of one task hit
the backend with near-identical KV-cache state, so they are *correlated samples*. They
agree with each other and hide precisely the variance being measured. Two separate
invocations still disagreed (6.00 vs 5.67).

Interleaving the repeats — pass 1 of every task, then pass 2 — puts eleven other tasks
through the server between one task's samples. Same 36 runs, same cost, and the noise
becomes visible:

| repeat layout | flaky tasks surfaced |
|---|---|
| back to back | **0** |
| interleaved | **4** and **6** (two measurements) |

**Why not just make it deterministic?** Partly because we can't from the client side
(the seed is spent; what remains is llama.cpp's floating-point non-associativity under
varying cache reuse and batch splits). But mostly because we shouldn't: some of the
flapping is the model sitting *at its limit* on that task. A deterministic backend would
freeze the coin on one face — the task would look solid while the model actually solves
it half the time. The rate is the more truthful number. Backend levers exist if true
determinism is ever needed (`OLLAMA_NUM_PARALLEL=1`, or llama.cpp's server with
`cache_prompt: false` and `-np 1`, which the harness already supports via
`AI_BENCH_PROVIDER=llamacpp`), at the cost of re-evaluating every prompt in full.

#### A harness defect found while measuring, which invalidated the first numbers

Both models failed `explicit lifetimes` with "never produced a test file", which is a
suspicious way for a 14B to fail a trivial task. It was ours, not theirs.

The model's reply was a complete, well-formed tool call **except** that it wrote
Rust's escape syntax inside a JSON string: `\u{0}` where JSON demands exactly four hex
digits after `\u`. `serde_json` rejects the whole array, `parse_tool_calls` returns
empty, and the agent loop treats an empty parse as "no tool calls — this is the final
answer". So the call was dropped with **no error anywhere**: nothing was ever
recognised as a call, so nothing could fail. From the outside it looks exactly like a
model that did not try.

Fixed in the library (V260): the response is repaired before parsing —
`\u{XXXX}` transliterated to `\uXXXX`, stray control characters dropped, and
backslashes introducing no valid escape dropped. Escaped backslashes (`C:\\tmp`) and
valid `\uXXXX` survive untouched.

Two things worth recording about the diagnosis, both mistakes:

* The debug print truncated the reply at 500 characters while reporting its *full*
  length, so a complete reply looked like a backend truncating mid-generation. It now
  prints in full.
* The first repair attempt dropped the control character but kept its backslash,
  which orphaned it against the next quote (`\"` → `\\"`) and closed the string
  early — one parse error traded for another. And a debug line measuring
  `ai_assistant::parse_tool_calls` was measuring the **wrong parser**: that name is
  re-exported from `unified_tools`, not from the agent loop.

**The transliteration is deliberately not a favour to the model.** `\u{0}` means code
point zero, so the repaired call writes a NUL where the model plainly meant `""` — and
its own test then fails on correct code. That is a real model error and it is now
scored as one. Deleting the escape instead would have quietly fixed the model's bug
and flattered the result.

**Numbers measured before V260 are not comparable**: any task where a model happened to
emit `\u{…}` was recorded as "never produced a file", i.e. a harness defect counted as
model incompetence. The pre-fix 7B measurements (7.00/12 and 6.00/12) and the pre-fix
14B measurement (10.00/12) are superseded by the re-runs below.

#### A second scoring defect, found the same way

One 7B task had no result line at all. It had hit the **llama.cpp runner crash** — at
temperature 0.5, which settles a question left open in the previous entry: 0.5 avoids
the crash on the input that first exposed it, but is **not immunity**.

Worse, the harness labelled such a run "excluded from the score" while still counting
it as a failed attempt in the pass rate. A crashing runner therefore penalised
whichever model happened to be loaded — the exact confusion the label exists to
prevent. Crashed runs now leave the denominator (`passes/attempts`, not
`passes/repeats`) and are reported separately as runs lost.

#### Results

All at temperature 0.5, seed 42, `num_ctx` 4096, 3 interleaved repeats, both models
fully on GPU.

| model | score | inconsistent tasks | runs lost to crashes |
|---|---|---|---|
| qwen2.5-coder:7b-instruct | **6.67 / 12** (7.33 on the preceding run) | 2–5 | 2 |
| qwen2.5-coder:14b | **9.67 / 12** | 1 | 0 |

The ~3-task gap is far outside the ±1 noise band, so this category **discriminates**.

**Capability and consistency arrive together.** The 14B is decisive: ten tasks at 3/3,
two at 0/3, one at 2/3. The 7B is smeared across 0/3, 1/3, 2/3 and 3/3 — which is what
"at the limit of its competence" looks like when you measure it as a rate instead of
flipping a coin once. That is the strongest argument yet for not chasing a deterministic
backend: determinism would have frozen each of those coins on one face and reported the
7B as reliable at tasks it solves a third of the time.

**Failure modes, in order of frequency.** The dominant one is **inventing requirements**
— asserting behaviour the implementation was never given, producing a suite that fails
on correct code. Second is a suite too weak to kill its mutant (`assert!(true)` in
spirit). Both models fail `dedup preserving first-appearance order` this second way:
neither writes a case with *non-consecutive* duplicates, so both approve a `Vec::dedup`
implementation that is wrong.

Neither failure is visible to a "did it produce tests?" check, which is the whole point
of scoring by mutation.

### 2026-07-31 (2nd) — a "model failure" that was the backend crashing: temperature 0 aborts the llama.cpp runner

**One of the two test-generation suites qwen2.5-coder:7b "failed" was not a model
result at all.** `test-gen: count occurrences` failed 3/3 with the generation never
returning. Once the crash is avoided the same model passes it **in 10.8 s**. The
score was measuring our infrastructure.

**The chain of refutations** (each hypothesis was tested and killed, in order):

| Hypothesis | Test | Verdict |
|---|---|---|
| Backend is dead | `/api/chat`, short message | answers in **0.4 s** — alive |
| Model loops forever | direct probe of the same prompt shape | **3 s**, 20 tokens, `done_reason: stop` |
| Model is just slow (>120 s) | re-issue with a **600 s** ceiling | never returned, and the **GPU sat at 7 %** — nothing was generating |
| `num_ctx` change forces a reload | recomputed both iterations | 8192 in both — no reload |
| Aborted requests leak runner slots | `ollama stop`, fresh runner | crashes identically |

**Root cause, from the Ollama server log** (`%LOCALAPPDATA%\Ollama\server.log`):

```
Assertion failed: found, file llama-sampling.cpp, line 660
post predict ... wsarecv: forced interruption of an existing connection
```

The llama.cpp runner **aborts mid-request**. The socket dies with it, so the client
reports a *send* failure (`Failed to send request to Ollama`) rather than a timeout —
which is why this reads like a dead backend from the harness side.

**The trigger is near-greedy sampling, and it is input-dependent.** Same body, same
model, only `temperature` varied:

| temperature | result |
|---|---|
| 0.0 / 0.1 / 0.2 / 0.3 | **runner crash** |
| 0.5 / 0.7 | answers in 4–7 s |

Sampler knobs do **not** avoid it: `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`, and
all three together were each measured — every one still crashed. Only temperature
matters.

**Why this is awkward: our benchmarks run at temperature 0 *for* determinism**, which
is exactly the crashing path. Raising the temperature alone buys stability at the cost
of the property we wanted — measured, the same 8-suite category at 0.7 returned a
*different* failing set than the run before it (`trait with two impls` passed,
`count occurrences` and `explicit lifetimes` failed).

**The fix that keeps both: a fixed `seed`.** At `temperature 0.5, seed 42` the output
was **byte-identical across three runs** (1085 tokens, same hash). Blocker:
`ollama_chat_options()` in `src/providers.rs` sends only `temperature` and `num_ctx`,
never `seed` — the library cannot currently express reproducible sampling. Recorded as
an API gap, not yet implemented.

**Harness change.** This class of event is now reported as `BACKEND CRASH, not a model
failure (excluded from the score)`, pointing at the server-log assertion. The previous
wording claimed the ceiling meant "either a dead backend or a model that never
terminated" — both refuted above, so it was wrong.

**Lesson for the notebook:** when a local-model run fails with a request that never
came back, read the backend's own log **before** recording it as a model result. A
crash and an incompetent model are indistinguishable from the client side.

**The fix, and what it did and did not buy.** `AiConfig::seed` now exists and is sent
on every Ollama request path; the benchmark defaults changed from `temperature 0.0,
no seed` to **`temperature 0.5, seed 42`** (`AI_BENCH_TEMP` / `AI_BENCH_SEED`, the
latter accepts `none` to randomise). Report headers now carry both, because a logged
result without its sampling settings cannot be reproduced. Verified with a new
`AGENTIC_TRACE=1` mode that fingerprints every prompt and reply:

* **Per task, it is now exactly reproducible.** Two runs of the same task produced
  byte-identical prompts *and* replies at every turn.
* **Across a multi-task run, it is not.** Two full runs of the 8-suite category still
  diverged — starting at the very first generation, where an *identical* prompt
  returned a different reply. Normalising the runner first (`ollama stop`) did not
  close it either: **2 of 8 verdicts flipped** (`count occurrences` and `trait with two
  impls` swapped), though the total held at 4/8 both times.

The seed removes the *client-side* randomness, which is all it can do. What remains is
llama.cpp's own numerical non-determinism: KV-cache prefix reuse and batch splitting
differ with server state, the reduction order changes, and occasionally a logit
tie flips. **So a single-run category score carries roughly ±1 task of noise**, and
that applies retroactively to every single-run number in this notebook. Treat a
one-task difference between two models as *no* difference.

### 2026-07-31 — trustworthy oracles, unfinished-work detection, and repair that actually works (harness @ V256–V257 / 0.2.209)

**The oracles were audited first, and two were not competent.** Every Rust task is
scored by appending an assert suite and running `cargo test`, which makes that suite
an oracle — yet it had only ever been checked in one direction (a correct
implementation passes). The new `checker_adequacy` category adds the direction that
matters: each task also gets hand-written **mutants that must FAIL**.

Two of the twelve were caught accepting knowingly-wrong code:

| Oracle | Accepted | Why |
|---|---|---|
| `trait with two impls` | a circle computing `PI * r` | the only radius tested was **1.0**, where the bug equals the correct answer |
| `explicit lifetimes` | `longest` that always returns its first argument | **both** cases had the answer in first position |

Both fixed (radius 2; a case with the longer string second, comparing values not
lengths). Adequacy then extended to the six multi-step oracles, which proved sound
first time. **Total: 50/50.** llama3.1:8b still scores 10/12 under the stricter
oracles, so its published number was not inflated.

**Unfinished ≠ wrong.** `todo!()` type-checks, so a crate full of placeholders BUILDS
and an agent that trusts the compiler declares victory — precisely what happened under
pre-chewing. The harness now detects placeholders, re-queues the agent with a specific
instruction, and reports the two outcomes distinctly instead of blaming the compiler
for code that compiled perfectly and was merely half written. It turned an invisible
failure into a measured one: **with pre-chewing, llama3.2:3b leaves placeholders in 8
of 12 tasks.**

**`AI_BENCH_AUTOFIX=1` — compiler-guided repair.** Applies rustc's
`suggested_replacement` spans speculatively and keeps them only if the crate compiles
**and the checker passes**. Verified on the two failures dissected in V255:

- `dedup in place` — **FAIL → PASS**, applying `return` + `;`, both `MaybeIncorrect`,
  which `cargo fix` refuses to apply at all.
- `generic largest<T>` — **correctly rejected**. And this is the important one:
  rustc marks that `+ std::cmp::Ord` suggestion **MachineApplicable**, so `cargo fix`
  *would* have applied it, producing code that compiles and silently breaks the task's
  f64 case. **Verifying by compilation is not merely insufficient, it is unsafe.**
  Only running the tests caught it — which is exactly why the oracle audit had to
  come first.

**Net effect, stated plainly:** on llama3.2:3b across all 12 tasks the repair changes
nothing (1/12 either way) — its failures are not the kind rustc can suggest a usable
fix for. The 8B's full-set net effect could **not** be measured cleanly: it needs
~11 GB resident and only 9.9 GB can be freed without killing system processes, so
every full run carried a CPU-offload warning and was discarded. The mechanism claims
above hold regardless, since they do not depend on generation speed.

The knob stays **off by default**: with it on, a score measures "this model plus a
repair tool", not the model. Accepted repairs are logged so a repaired pass is never
mistaken for the model's own work.

**Commits:** V256–V257 (0.2.208 → 0.2.209).

### 2026-07-29 — what the failures ACTUALLY are, and what "pre-chewing" should mean (harness @ V255 / 0.2.207)

Instead of aggregate scores, this entry dissects the two tasks `llama3.1:8b` fails in
`agentic_rust` (it scores 10/12). Both had been filed under "capability wall". Only
one of them is.

**Case 1 — `borrow checker: dedup in place`.** The model writes:

```rust
v.retain(|x| { if !seen.contains(x) { seen.insert(*x); true } false });
```

The **algorithm is correct** — `retain` + `HashSet` is the idiomatic answer, and is
what the reference implementation uses. There is **no borrow-checker error at all**
(the task name is misleading and should change). It fails on `error[E0308]`: an `if`
without `else` used as an expression. rustc even prints the fix
(`help: … return true;`). The agent had six iterations, could run `cargo test`, and
never applied it.

**Case 2 — `generic largest<T> with trait bounds`.** The model writes
`list.iter().max().unwrap()` against a `T: PartialOrd + Copy` signature. That is a
genuine Rust knowledge gap: `.max()` requires `Ord`, and the task deliberately tests
`f64`, which is **not** `Ord` — with only `PartialOrd` you must fold by hand.

**Why this matters for automated repair.** rustc's own suggestion for case 2 is
"add `+ Ord` to the bound". Applying it was tested: the crate then fails to compile
the float case (`the trait bound f64: Ord is not satisfied`). So **compiling is not
a sufficient acceptance criterion** — a compiler suggestion can look like a fix and
break the requirement. Case 1's suggestion, applied verbatim, compiles *and passes
the checker* (tested).

Note `cargo fix` helps with neither: both suggestions carry
`applicability = MaybeIncorrect`, and `cargo fix` only applies `MachineApplicable`
ones (verified via `--message-format=json`).

**Measured dead end: skeleton pre-chewing.** `AI_BENCH_PRECHEW=1` seeds the exact
signature with `todo!()` bodies so the model supplies only the algorithm. Result:
**10/12 → 9/12** — worse. It fixed neither failure and broke a task that previously
passed (`implement the Iterator trait`). The cause was confirmed by dumping the final
artifact: **two `todo!()` left untouched**. `todo!()` compiles, so `cargo build` told
the agent everything was fine and it stopped. Handing a model a hole to fill also
takes it off the pattern it is best at — writing a complete idiomatic file.

**The mechanism worth building instead** (queued, not implemented): parse
`cargo build --message-format=json`, apply the `suggested_replacement` spans
**speculatively — including `MaybeIncorrect` ones** — and keep the result only if it
compiles **and the tests pass**. It asks the model nothing; it is deterministic
search over rustc's own suggestions with execution as the judge. Expected coverage,
stated honestly: syntactic slips yes (case 1), conceptual gaps no (case 2) — and
case 2 *should* keep failing, because that is a real capability difference the
benchmark exists to measure.

**Commits:** V255 (0.2.207).

### 2026-07-29 — fourth lever (multi-agent critic): the hypothesis is settled (harness @ V250 / 0.2.202)

**Setup:** `agentic_rust` (12 tasks), Ollama, temperature 0, **every run reporting
zero CPU-offload warnings** (the V249 guard), and the 8B baseline reproducing its
known 10/12 — two independent signs the conditions are clean.

`AI_BENCH_CRITIC=1` adds the BACKLOG's multi-agent lever: on failure a SECOND agent
in a reviewer role reads the specification and the produced code and reports
concrete defects, and that critique — not the compiler output — drives the revision
round. Same trigger and round count as `AI_BENCH_SCAFFOLD`, so only the
*information* differs.

| Lever | kind | llama3.2:3b | llama3.1:8b |
|---|---|---|---|
| baseline (single shot) | — | 1/12 | 10/12 |
| `AI_BENCH_SCAFFOLD` (verify→retry) | more attempts | 2/12 | 10/12 |
| `AI_BENCH_SAMPLES` (best-of-N @temp 0.7) | more attempts | 2/12 | — |
| `AI_BENCH_KNOWLEDGE` (idiom injection) | more information | 2/12 | — |
| `AI_BENCH_CRITIC` (multi-agent reviewer) | different reasoner | 2/12 | 10/12 |

**Finding — the BACKLOG's central bet is refuted on this task set.** Four
qualitatively different scaffolding strategies — retry with compiler feedback,
independent resampling, injected reference knowledge, and a separate reviewing
agent — produce the *identical* +1 of 12 on the weak model and *no change at all*
on the stronger one. Scaffolding raises the odds of a model finding an answer it
was already capable of producing; it does not manufacture capability that is
absent, and it does not repair a model that is simply past its depth.

That the four agree so exactly is what makes this conclusive rather than
suggestive: "we picked the wrong scaffolding" is no longer available as an
explanation.

**What this means for the project's differentiator.** The viable version is not
*"scaffolding lets a small local model match a big one"* — that is now measured and
false. It is *"pick a model that is already in the capable band for the task (here
the 30B MoE, or 7–8B for simpler work) and use the scaffolding to make it
reliable and autonomous."* The value of the agentic machinery is **autonomy and
verification**, not capability amplification.

**Caveat, stated so it is not overclaimed:** one benchmark, one language, twelve
small tasks, two models. It says nothing about scaffolding on long-horizon,
multi-file work where planning and memory dominate — which is precisely where the
`agentic_multi` numbers suggest the real differences live.

**Commits:** V249–V250 (0.2.201 → 0.2.202).

### 2026-07-27 (5th) — third lever (information), same +1: the plateau is capability (harness @ V246 / 0.2.198)

**Setup:** `agentic_rust` (12 tasks), llama3.2:3b, 100% GPU. `AI_BENCH_KNOWLEDGE=1`
attaches a `RustIdiomProvider` through the library's own
`AutonomousAgent::with_knowledge_provider` hook: before every iteration it injects
worked examples of the Rust patterns the task needs (generics with bounds, trait +
`dyn` dispatch, explicit lifetimes, implementing `Iterator`, `Option`/`Result`,
`HashMap` entry API, in-place `retain`, enum + match, builder, struct with methods).
The snippets are **generic patterns, never solutions** — handing over the answer
would measure nothing.

| Lever (llama3.2:3b, 12 Rust tasks) | Kind | Result |
|---|---|---|
| baseline, single shot @temp0 | — | 1/12 |
| `AI_BENCH_SCAFFOLD=3` (verify→retry) | more attempts | 2/12 |
| `AI_BENCH_SAMPLES=3` @temp0.7 (best-of-N) | more attempts | 2/12 |
| **`AI_BENCH_KNOWLEDGE=1` (idiom injection)** | **more information** | **2/12** |

**Finding: three qualitatively different levers, the identical +1.** Adding
information does no better than adding attempts. Every strategy plateaus at 2/12,
which is the strongest evidence yet that the limit is the model's **capability** on
these tasks, not what it is told or how many tries it gets.

**A trap worth recording (it invalidated the first run of this experiment).** The
`KnowledgeProvider` contract is `enrich(&self, query: &str)`, and the agent passes
**the last user/tool message** as `query`. Inside an agentic loop that message is
almost always *tool output* — `"[Tool: write_file] wrote 143 bytes to src/lib.rs"` —
not the task. Keyed on that, the provider matched **0 snippets** on the real task
prompt and the experiment silently measured nothing. It fails *quietly*: no error,
just no useful context, and you walk away believing "RAG doesn't help" when it never
ran. Fixed by having the provider carry the task text and match on task + query;
verified by instrumenting the match count before trusting the numbers.
**Consequence for wiring real RAG over the codebase: index by the task, not by the
last message.**

**Commits:** V246 (0.2.198).

**Next:** the levers left are ones that change *who* is reasoning, not what they are
told — multi-agent review with a critic, Chain-of-Verification. Also worth testing
whether knowledge injection helps a model that is already near the boundary (the 8B
at 10/12) rather than one that is far from it.

### 2026-07-27 (4th) — second scaffolding lever, same answer: sampling doesn't rescue either (harness @ V244 / 0.2.196)

**Setup:** `agentic_rust` (12 tasks), llama3.2:3b, 100% GPU. New knob
`AI_BENCH_SAMPLES=n` runs *n* **independent** attempts (fresh crate, fresh agent, no
memory of the failure) and passes if any succeeds — best-of-N — with
`AI_BENCH_TEMP` raised so the samples actually differ. This is a *different* lever
from the previous entry's verify→retry: "more shots at the target" instead of
"here is your error, try again".

| Strategy (llama3.2:3b, 12 Rust tasks) | Result | Compute |
|---|---|---|
| single attempt, temp 0 (baseline) | 1/12 | ×1 |
| verify→retry ×3 (previous entry) | 2/12 | ×3 |
| **best-of-3 @ temp 0.7** | **2/12** | ×3 |

**Finding — two independent scaffolding strategies produce the identical marginal
gain.** Both move the 3B from 1/12 to 2/12 for 3× the compute. That the two agree so
exactly is the useful part: it rules out "we picked the wrong kind of scaffolding" as
the explanation. **The 3B's failures are capability failures** — it cannot express
these programs in Rust at all, so neither showing it the compiler error nor giving it
more attempts helps. Scaffolding multiplies a model's chances of *finding* an answer
it could produce; it does not create competence that isn't there.

**Consequence for the BACKLOG's strategy.** The bet that "agentic scaffolding
compensates for a weaker local model, at the cost of time" now has two failed tests
behind it. The workable version of the differentiator looks different: **pick a model
that is already capable** (on this box the 30B MoE — see the entry below) and use
scaffolding to raise *its* reliability, rather than hoping scaffolding lifts a small
model into the capable band.

Still untested, and the only honest remaining route to the original claim: levers that
add **information** rather than attempts — RAG over the codebase, multi-agent review
with a critic, Chain-of-Verification.

**Commits:** V244 (0.2.196).

### 2026-07-27 (3rd) — Rust multi-step doubled (3 → 6 tasks): the MoE separates cleanly (harness @ V243 / 0.2.195)

**Setup:** `agentic_rust_multi` grown from 3 to 6 tasks (added: builder pattern with
validation, matrix ops accumulating over 3 steps, and trait-then-generic-over-it).
All three checkers validated against reference implementations first. Ollama,
temperature 0, GPU state checked.

| Model | Rust multi (3 tasks, previous entry) | **Rust multi (6 tasks)** |
|---|---|---|
| qwen2.5-coder:7b | 2/3 | **3/6** |
| qwen3-coder:30b (MoE) | 3/3 | **6/6** |

**Findings:**
- **Doubling the task count confirmed what 3 tasks only hinted at.** The MoE is
  perfect (6/6) while the 7B drops to half (3/6) — a far more decisive gap than
  3/3 vs 2/3, which was within noise. This is the third time in this notebook that
  a larger task set changed the reading; treat small-N rankings as provisional.
- **For iterative Rust work on this box, `qwen3-coder:30b` is the model to use**,
  despite not fitting in 16 GB — the MoE's ~3B active parameters make the CPU spill
  affordable in a way a dense model of that size never would be.

**Commits:** V243 (0.2.195).

**Next:** the untested scaffolding levers (RAG over the codebase, multi-agent review,
self-consistency) after the verify→retry negative result below; Claude ceiling
still deferred (no API credits).

### 2026-07-27 (2nd) — **negative result**: verify→retry scaffolding does not rescue weaker models (harness @ V242 / 0.2.194)

**Setup:** `agentic_rust` (12 tasks), Ollama, temperature 0, 100% GPU. New knob
`AI_BENCH_SCAFFOLD=n` gives the agent *n* verify→feedback→retry rounds: after each
attempt the crate is compiled and tested, and on failure the model receives the real
cargo output (never the checker source) and is asked to fix `src/lib.rs`.

| Model | scaffold=1 (single shot) | scaffold=3 |
|---|---|---|
| llama3.2:3b | 1/12 | 2/12 |
| llama3.1:8b | 10/12 | 10/12 |

**Finding — the BACKLOG's central hypothesis is NOT supported here.** The bet was
that *"el andamiaje agéntico compensa un modelo local más flojo, a costa de tiempo"*.
On this task set it does neither: it does not rescue the incapable model (+1 task out
of 12, at 3× the time) and does not close the last gap for the model that is already
close (no change at all).

**Most likely why:** the agent *already* self-corrects inside its 6 loop iterations —
it can run `cargo test` and read the compiler's errors unaided — so an extra outer
round carries no new information. What remains are **capability** limits, not slips
that feedback can fix. Retry helps when a model *knows* the answer and slipped; it
does not teach a 3B model to write Rust it never could.

**Scope of the claim (important):** this tests ONE form of scaffolding
(verify→retry) on ONE task set. The other levers the backlog names — RAG over the
codebase, multi-agent roles, Chain-of-Verification, quality gates, self-consistency —
are untested and may behave differently. The honest conclusion is narrow: *execution
feedback alone is not the lever that closes the gap to big models.*

**Commits:** V242 (0.2.194).

**Next:** test a *different* scaffolding lever (multi-agent review, or self-consistency
over N samples) before accepting or rejecting the broader hypothesis.

### 2026-07-27 — Rust enters the benchmark + model shootout (harness @ V241 / 0.2.193)

**Setup:** Ollama, temperature 0, every model checked with `ollama ps`. New
categories `agentic_rust` (12 single-step tasks) and `agentic_rust_multi` (3 tasks ×
3 steps), verified by **`cargo test`** — the compiler is part of the verifier, so the
model must satisfy the type and borrow checkers before an assertion ever runs. All
12 checkers were validated against reference implementations first, and `cargo test`
was confirmed to actually run them (a silent "running 0 tests" would have turned
every task into a false PASS).

Also finished the enlarged Python multi-step set (10 tasks).

| Model | Py multi (10) | Rust single (12) | Rust multi (3) | GPU split |
|---|---|---|---|---|
| llama3.2:3b | 1/6* | 1/12 | — | 100% GPU |
| llama3.1:8b | 6/10 | 10/12 | — | 100% GPU |
| qwen2.5-coder:7b | **8/10** | 12/12 | 2/3 | 100% GPU |
| qwen2.5-coder:14b | — | 12/12 | 2/3 | 20%/80% CPU/GPU |
| qwen3-coder:30b (MoE) | — | 12/12 | **3/3** | 32%/68% CPU/GPU |

\* from the previous 6-task set.

**Findings:**
- **Rust discriminates far harder at the low end than Python.** llama3.2:3b scores
  **1/12** on single-step Rust versus 2/5 on the equivalent Python set. The compiler
  rejects what a Python interpreter would happily run.
- **…but ≥7B still saturates single-step Rust** (12/12 for all three coder models),
  so — exactly as with Python — **multi-step is what separates the top**. Only the
  30B MoE solved all three multi-step Rust tasks, including the one that forces
  rewriting earlier code (turn a concrete `Stack` into `Stack<T>`).
- **Bigger task sets flip conclusions.** On 6 Python multi-step tasks llama3.1:8b
  (6/6) looked better than qwen2.5-coder:7b (5/6); at 10 tasks the coder wins
  decisively, **8/10 vs 6/10**. Treat any ranking drawn from <10 tasks as noise.
- **MoE beats a dense model of half the size, on the same VRAM.** `qwen2.5-coder:14b`
  and `qwen3-coder:30b` both occupy ~18 GB loaded (note: the 9 GB on-disk figure is
  misleading), so both spill onto CPU on a 16 GB card. Despite spilling *more*
  (32% vs 20% CPU), the MoE was both **faster** (470 s vs 586 s on the same 3 tasks)
  and **better** (3/3 vs 2/3) — only ~3B parameters are active per token.
- **Practical recommendation for this box (RTX 4080 SUPER, 16 GB):**
  `qwen2.5-coder:7b` for fast iteration (fits entirely in VRAM, 56 s for the same 3
  tasks, 12/12 single-step); `qwen3-coder:30b` when quality matters most.
  `qwen2.5-coder:14b` is dominated — same footprint as the MoE, slower and weaker.

**Commits:** V239–V241 (0.2.191 → 0.2.193).

**Next:** more Rust multi-step tasks (3 is too few to rank the top models); the
backlog's untested hypothesis that agentic scaffolding rescues a weaker model;
Claude ceiling (still no API credits).

### 2026-07-26 (4th) — **clean full sweep**, 6 models × 3 categories (harness @ V240 / 0.2.192)

**Setup:** Ollama, temperature 0, **all models verified 100% GPU** (`ollama ps`)
after freeing VRAM — see the gotcha below. Tasks: code_gen 11, agentic_code 5,
agentic_multi 6. This entry supersedes the invalidated run below.

| Model | code_gen (11) | agentic single (5) | agentic multi (6) |
|---|---|---|---|
| llama3.2:1b | 9/11 | 1/5 | 0/6 |
| qwen2.5:1.5b-instruct | 10/11 | 2/5 | 1/6 |
| gemma2:2b | 10/11 | 1/5 | 1/6 |
| llama3.2:3b | 11/11 | 2/5 | 1/6 |
| qwen2.5-coder:7b-instruct | 11/11 | 5/5 | 5/6 |
| llama3.1:8b | 11/11 | 4/5 | **6/6** |

**Findings:**
- **The three categories form a clean difficulty ladder.** `code_gen` saturates
  from 3B up (11/11 for everyone ≥3B — useless for ranking capable models);
  `agentic_code` splits small vs. large; `agentic_multi` splits hardest.
- **Multi-step is where the tier boundary lives, and it is sharp.** Everything
  ≤3B lands at 0–1 of 6 — i.e. essentially *cannot* sustain iterative development —
  while 7–8B lands at 5–6 of 6. There is no middle tier in this model set.
- **llama3.1:8b is the only 6/6**, edging qwen2.5-coder:7b (5/6) on multi-step even
  though the coder model wins single-step (5/5 vs 4/5). With 5–6 tasks a one-task
  gap is within noise; the honest statement is *both 7–8B models are usable, the
  ≤3B ones are not*.
- **Now with 6 multi-step tasks the numbers are far less noisy** than the 2–3 task
  sets of earlier entries, which is what made the earlier "llama3.2:3b = 1/2"
  reading unstable.

**Gotcha discovered (worth its own line):** freeing VRAM is *not enough*. Ollama
decides CPU/GPU layer split **at load time**, so a model loaded while VRAM was
scarce stays partly on CPU even after the memory frees up. `ollama stop <model>`
to force a reload. Measured on the same task: **166 s → 21.9 s (7.6×)** purely from
reloading into a free GPU.

**Commits:** measurement only (harness unchanged since V240 / 0.2.192).

**Next:** more multi-step tasks to resolve the 7B-vs-8B gap; SWE-bench-style repo
bugfixes; Claude ceiling (still deferred — no API credits).

### 2026-07-26 (3rd) — 6 multi-step tasks + extraction fix; **run invalidated by VRAM starvation** (harness @ V240 / 0.2.192)

**Setup:** Ollama, qwen2.5-coder:7b-instruct. `agentic_multi` grew from 3 to 6
tasks (added: todo list class, matrix utils, and *word counter*, whose 3rd step must
**modify** earlier behaviour — make counting case-insensitive — rather than append).

**No sweep numbers published from this run.** Mid-run the box was VRAM-starved:
`nvidia-smi` showed **13.6 of 16 GB taken by desktop apps** (browser, editors, chat
apps, Steam), so `ollama ps` reported the 7B running **55%/45% CPU/GPU**. Effects:
per-task times went from ~14 s to 170–600 s, and one step died on
`Failed to send request to Ollama` (timeout). Passes observed are still valid
(execution-verified), but the one failure is confounded, so the set is not
comparable to earlier entries.

> **Lesson for this notebook: check `ollama ps` shows 100% GPU before trusting a
> sweep.** A partially CPU-offloaded model changes both timings and pass/fail
> (timeouts), silently.

**Findings (harness, not models):**
- **Extraction was brittle.** Instrumenting the debug dump with *reply length* +
  *balanced-array status* (rather than eyeballing truncated text) showed
  `first_json_array` locking onto the **first** `[` in a reply: when a model emitted
  a malformed array and *then* a well-formed one, the good call was discarded and
  the step silently became a no-op. Fixed by trying every `[` and requiring the
  candidate to actually **parse** (serde_json) and contain a `name` field. Verified:
  a step that yielded `tools=[]` now yields `tools=[write_file,write_file,run_python]`.
- **Deliberately not repairing malformed JSON**: a model that can't emit a valid
  tool call has genuinely failed the protocol; patching it would inflate scores.
  Small models *do* drop closing braces/brackets on longer payloads — that is a real,
  measurable limitation.

**Commits:** V240 (0.2.192).

**Next:** re-run the full sweep (3 categories × models) on a **clean GPU state**;
Claude ceiling still deferred (no API credits).

### 2026-07-26 (later) — richer tools + a 4-step chain (harness @ V239 / 0.2.191)

**Setup:** Ollama, temperature 0. Agents gained two tools (`list_dir`,
`run_command` — whitelisted python/python3/pytest, no shell). `agentic_multi` grew
a third task: **stats module**, a *4-step* build (mean → +median → +mode → +stdev),
longer than the existing 3-step chains.

| Model | agentic multi (3) |
|---|---|
| gemma2:2b | 0/3 |
| llama3.2:3b | 0/3 |
| qwen2.5-coder:7b-instruct | 3/3 |
| llama3.1:8b | 3/3 |

**Findings:**
- **The cut at ~7B is binary on this set**: small models solve *none*, 7–8B solve
  *all three* — including the 4-step chain, so length alone doesn't break the 7–8B
  models here.
- **Correction to the previous entry's reading**: llama3.2:3b went 1/2 → 0/3. With
  samples this small, its earlier 1/2 was borderline rather than a real
  "half-capable" tier. Robust statement: **3B does not reliably sustain multi-step**.
  More tasks per category are needed before per-model numbers deserve trust.

**Commits:** V239 (0.2.191).

**Next:** Claude ceiling still pending — **no `ANTHROPIC_API_KEY` in the
environment**, so the cloud comparison could not run. Also: more multi-step tasks
(to firm up the numbers), and SWE-bench-style repo bugfixes.

### 2026-07-26 — first full sweep (harness @ V238 / 0.2.190)

**Setup:** Ollama, 6 local models, temperature 0. Tasks as of V238
(code_gen 11, agentic_code 5, agentic_multi 2).

| Model | code_gen (11) | agentic single (5) | agentic multi (2) |
|---|---|---|---|
| llama3.2:1b | 9/11 | 1/5 | 0/2 |
| qwen2.5:1.5b-instruct | 10/11 | 2/5 | 0/2 |
| gemma2:2b | 10/11 | 3/5 | 0/2 |
| llama3.2:3b | 11/11 | 2/5 | 1/2 |
| qwen2.5-coder:7b-instruct | 11/11 | 5/5 | 2/2 |
| llama3.1:8b | 11/11 | 5/5 | 2/2 |

**Findings:**
- **Single-function code-gen saturates at 3B** — everyone ≥3B is 11/11; it does
  not discriminate capable models.
- **The agentic loop discriminates; multi-step most of all.** Iterative
  build→extend→fix separates cleanly: nothing ≤2B sustains it (0/2), llama3.2:3b
  manages half (1/2), only 7–8B do both. Notably qwen2.5:1.5b does some single-step
  (2/5) but 0/2 multi-step.
- **Usable-as-a-coding-agent threshold (local, these tasks): ~7B coder / 8B.**
- Two **harness bugs** fixed this session (not model faults): the model
  hallucinating the rest of the transcript after its tool-call array (→ keep only
  the first balanced JSON array, `first_json_array`), and the JSON-quote confound
  above (→ replaced a CSV-split task with run-length-encode).

**Commits:** V234–V238 (0.2.186 → 0.2.190).

**Next:** richer tools (`run_command`, `list_dir`); longer multi-step chains; a
**Claude ceiling** (same tasks via the Anthropic provider); harder tasks
(SWE-bench-style repo bugfixes).

<!--
### YYYY-MM-DD — <what changed> (harness @ VNNN / 0.2.x)

**Setup:** <backend, models, temperature, task counts>

| Model | code_gen (N) | agentic single (N) | agentic multi (N) |
|---|---|---|---|
| … | … | … | … |

**Findings:** …

**Commits:** …

**Next:** …
-->
