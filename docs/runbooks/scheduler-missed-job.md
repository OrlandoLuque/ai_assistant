# Runbook: the scheduler missed a job

**Severity**: P2, depending on what the job does.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

`ai_jobs run <file>` reads a JSON file of jobs once, when it starts, and looks every
few seconds whether one is due. Three things follow, and they are behind almost
every missed job:

* **Jobs run one after another.** While one runs, nothing else fires, and the
  minutes that go by meanwhile are lost.
* **What was due while it was not running is not run later.** It keeps no record
  between runs.
* **The times are UTC**, always.

## 1. Symptoms

Something that should be there is not. The program writes `firing '<id>'` and then
`'<id>' ok:` or `'<id>' error:` to its error output: the job that is missing has no
`firing` line, or it has it and an `error`.

## 2. Likely causes

`ai_jobs` is not running; the hour was written in local time; a long job was in the
way; the entry was refused at start (`[skip] '<id>': ...`); or the job ran and
failed.

## 3. Diagnose

```bash
ai_jobs validate <jobs.json>
ai_jobs list <jobs.json>
ai_jobs dry-run <jobs.json> --minutes 1440      # what fires in the next day, in UTC
date -u

ps -ef | grep '[a]i_jobs'                                   # Linux
Get-Process ai_jobs -ErrorAction SilentlyContinue           # Windows PowerShell
```

And its output. If you do not keep it, that is the first thing to fix: there is no
history anywhere else.

## 4. Mitigate

* Run the job's command by hand, once you know that it may run twice. There is no
  command to fire one job.
* Restart `ai_jobs` if it stopped, or if you changed the file.
* A long job in the way: stop it, and start `ai_jobs` again.

## 5. Resolve

* Run it under something that restarts it and keeps its output (systemd, a Windows
  service).
* `timeout_secs` in every job, so that one does not hold the rest.
* Long jobs in another file, with their own `ai_jobs`.
* A job that touches a file every few minutes, and an alert if the file gets old.

## 6. Postmortem

Which job, which runs are missing, which of the three rules above it was, and what
was done by hand.
