# Measuring the Library

This page used to give sizes, memory, start times and requests per second of
`ai_assistant` next to those of LangChain, Spring and others. Nobody had measured them,
of this project or of the others, so they are gone. What is left is how to measure on
your machine.

For how well models answer, which is another matter and is measured, see
[MODEL_BENCHMARKS.md](MODEL_BENCHMARKS.md).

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
