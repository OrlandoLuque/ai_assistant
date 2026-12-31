# Multi-stage Dockerfile for ai_assistant. It needs BuildKit, the default builder
# since Docker 23: the dependencies are cached with `--mount=type=cache`.
FROM rust:1.98.0-slim-bookworm AS builder

# Configurable feature set
ARG FEATURES="full,server-axum,diagnostic-logging"
# Which binary to build (ai_assistant_server, ai_assistant_standalone, ai_cluster_node, ai_proxy)
ARG BINARY="ai_assistant_server"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# rust-toolchain.toml also asks for rustfmt and clippy, which nothing needs here:
# the compiler is the one of the image, and the version above is the same.
COPY Cargo.toml Cargo.lock build.rs cbindgen.toml LICENSE ./
COPY src/ src/
COPY errors/ errors/
COPY include/ include/
# Cargo wants the files of every target of the manifest, built or not.
COPY benches/ benches/
COPY examples/ examples/

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked --features "${FEATURES}" --bin "${BINARY}" \
    && cp "target/release/${BINARY}" /app/server

# Runtime stage: minimal image
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r aiassistant && useradd -r -g aiassistant -d /app -s /sbin/nologin aiassistant

WORKDIR /app

COPY --from=builder /app/server /app/server

# Create config and data directories
# A new volume takes the owner that its folder has here.
RUN mkdir -p /app/config /app/data/node /app/data/ca && chown -R aiassistant:aiassistant /app

USER aiassistant

# Default server port
EXPOSE 8090

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://localhost:8090/health || exit 1

ENV RUST_LOG=info

ENTRYPOINT ["/app/server"]
# Inside a container, 127.0.0.1 is the container's own: from outside nobody would
# get in. Arguments given to `docker run` replace this one, so give it too.
CMD ["--host", "0.0.0.0"]
