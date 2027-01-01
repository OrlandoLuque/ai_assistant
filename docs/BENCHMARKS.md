# Measuring the Library

This page used to give sizes, memory, start times and requests per second of
`ai_assistant` next to those of LangChain, Spring and others. Nobody had measured them,
of this project or of the others, so they are gone. What is left is how to measure on
your machine.

For how well models answer, which is another matter and is measured, see
[MODEL_BENCHMARKS.md](MODEL_BENCHMARKS.md).

## One machine, one day

`ai_assistant_standalone` 0.2.764, built as in "Size of a binary" below, on Windows 11
(2027-01-01), with no model, no documents and no request in progress:

| | |
|---|---|
| Size of the binary | 7.8 MiB |
| From starting it to its first answer on `/health` | 29 to 45 ms, ten starts |
| Memory (working set), idle | 7.7 MiB |
| Memory, at most, in 3,000 requests to `/health` | 8.0 MiB |
| One request to `/health`, one after another | 0.37 ms, each with its own connection |

The last one includes the client, which was a Python script: it is not the most the
server can do. A conversation, an index or a model in the process take memory of their
own, which is not here.

## Micro-benchmarks

Criterion, in `benches/`:

```bash
cargo bench --features full --bench core_benchmarks
```

CI runs them on each push. The ones with a ceiling in `bench_budget.toml` fail the job
when they go over it.

## Size of a binary

```bash
cargo build --release --features "full,server-axum" --bin ai_assistant_standalone
ls -l target/release/ai_assistant_standalone*
```

It depends mostly on the features you choose, so measure with yours.

## The HTTP server

With `wrk` or `hey`, against a route that asks no model: with a model, what you measure
is the model.

```bash
cargo run --release --features "full,server-axum" --bin ai_assistant_standalone -- --port 8090 &
wrk -t4 -c100 -d30s http://localhost:8090/health
```

## Memory

On Linux:

```bash
/usr/bin/time -v ./target/release/ai_assistant_standalone --port 8090
```

"Maximum resident set size" is the figure, in KB, when it ends.
