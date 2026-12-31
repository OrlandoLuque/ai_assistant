# `ai_virtual_cam` — Webcam preview with 19 video effects

| Field | Value |
|---|---|
| Group | Media |
| Binary path | `src/bin/ai_virtual_cam.rs` |
| `required-features` | `video-io` |

## Purpose

Shows your webcam (or a test pattern) with up to 19 effects in a chain (blur, edge detect, sepia, cartoon, chromatic aberration, …). It is a preview window: it does not create a virtual camera device yet, so Teams, Zoom or OBS cannot pick it as a camera.

## Build

```bash
cargo build --release --bin ai_virtual_cam --features video-io
```

## Usage

```bash
ai_virtual_cam
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
