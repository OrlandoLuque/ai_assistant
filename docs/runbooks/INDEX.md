# Operational Runbooks

Each runbook is a short, opinionated playbook for a specific
production failure. They are written for an on-call operator at
2 a.m., not for a leisurely architectural read. Format is fixed:

1. **Symptoms** — what the operator actually sees first.
2. **Likely causes** — what has been seen or follows from how it works.
3. **Diagnose** — concrete commands. No "look around" steps.
4. **Mitigate** — get traffic moving again. Acceptable to be ugly.
5. **Resolve** — proper fix. Schedule, do not rush.
6. **Postmortem** — what to record and what to change.

If you change a runbook, update the *Last reviewed* date so the
next operator can tell whether the playbook is fresh. It means that somebody ran
the commands or read the code they talk about, not that they read the page: until
V637 these pages had commands, metrics and messages that no program here has, under
a date that said they had been reviewed.

## Runbooks

| Slug | Symptom in one line |
|---|---|
| [llama-server-down](llama-server-down.md) | Requests with that provider fail to connect |
| [vector-db-corruption](vector-db-corruption.md) | The SQLite index does not open or a search fails |
| [scheduler-missed-job](scheduler-missed-job.md) | A job of `ai_jobs` did not run |
| [rbac-token-expired](rbac-token-expired.md) | The embedded server refuses requests that worked |
| [backup-verify-failed](backup-verify-failed.md) | `ai_backup verify` returns non-zero |
| [rag-empty-results](rag-empty-results.md) | RAG retrieves zero chunks for queries that should hit |
| [rustsec-handling](rustsec-handling.md) | `cargo audit`/`cargo deny` red, or monthly review issue open |

## When in doubt

* **Don't** delete state without a copy of it. Move it aside.
* **Don't** silence alerts to "make it green." File the postmortem.
* **Do** keep the output of the program before you start changing things: most
  failures get harder to diagnose once you have changed three.

## Related docs

* `docs/DEPLOYMENT.md` — provisioning, capacity planning, env vars.
* `docs/BINARIES.md` — what each `ai_*` CLI does.
* `docs/FEATURE_LIFECYCLE.md` — feature flag policy.
* `docs/DPIA_TEMPLATE.md` — GDPR / data-subject erasure flow.

*Last reviewed: 2026-12-31 (V637).*
