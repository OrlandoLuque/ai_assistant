# Runbook: `llama-server` is down

**Severity**: P1 if it serves traffic; P2 if it is for development.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

`llama-server` is a program of the llama.cpp project. This crate talks to it over
HTTP (`AiProvider::LlamaCpp`, `AiConfig::llamacpp_url`, by default
`http://127.0.0.1:8080`): it does not start it, and nothing here restarts it.

## 1. Symptoms

* Every request with that provider fails with a connection error. A retry policy
  repeats it; it does not hide it.
* The embedded server answers `/chat` with a 5xx while its own `/health` still
  answers 200: that one says that *this* program is up.
* `ai_server_requests_by_status{status="5xx"}` in `/metrics` goes up.

## 2. Likely causes

It ran out of VRAM or RAM; the model file was moved or is damaged; the GPU driver
hung; something else has the port; or the binary is older than the model's
architecture.

## 3. Diagnose

```bash
curl -sS http://127.0.0.1:8080/health       # llama-server's own
ai_cli providers                            # what this crate can see

ps -ef | grep '[l]lama-server'                                   # Linux
Get-Process llama-server -ErrorAction SilentlyContinue           # Windows PowerShell
ss -tlnp | grep 8080                                             # Linux
netstat -ano | findstr :8080                                     # Windows

nvidia-smi
dmesg | grep -i 'killed process'                                 # Linux, out of memory
```

And its own output, wherever you send it: a model that does not fit or a file that
cannot be read is said there and nowhere else.

## 4. Mitigate

* **Memory**: start it with a smaller context (`-c`) or fewer layers on the GPU
  (`-ngl`).
* **Model file**: compare its SHA-256 with the one published, and download it again.
* **Port**: free it, or start on another one and change `llamacpp_url`.
* **Architecture not known**: a newer llama.cpp.
* Meanwhile, another provider: change `provider` in the configuration. **It does
  not happen by itself** unless the assistant has a fallback (`enable_fallback`) or several engines, or the requests
  go through `ai_proxy` with more than one backend.

## 5. Resolve

Run it under something that restarts it (systemd, a Windows service), with a limit
on restarts so that a crash loop is seen. Watch its `/health`, not ours.

## 6. Postmortem

When it was noticed and by whom, how long it took, the last lines it wrote, and the
model and version that were running.
