# Runbook: `ai_backup verify` failed

**Severity**: P1 if this is your last good backup; P2 otherwise.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

`ai_backup verify` checks four things in this order and stops at the first that
fails: the `.sha256` file beside the archive, the Ed25519 signature (only with
`--verify-key`), the decryption, and the size and SHA-256 of each file against the
manifest inside. It exits 1 with one line, `ai_backup: verify_backup: ...`.

## 1. Symptoms: what the line says

| Message | What failed |
|---|---|
| `verification failed: SHA-256 sidecar mismatch` | The archive is not the one the sidecar was written for |
| `verification failed: verify_key supplied but signature file missing` | There is no `.sig` beside it: it was not signed, or the file was not copied |
| `verification failed: Ed25519 verify failed` | It was signed with another key, or it was changed |
| `verification failed: archive is encrypted but no key supplied` | `--passphrase-env` is missing |
| `crypto error: AES-GCM decrypt` | Wrong passphrase, or changed bytes: the two look the same |
| `verification failed: SHA-256 mismatch for <file>` | One file is not what the manifest says |
| `archive format error`, `ZIP error`, `manifest error` | Truncated, or not an `ai_backup` archive |

A missing `.sha256` is **not** an error: that check is skipped. Look for the file
yourself before you trust an `OK`.

## 2. Likely causes

Wrong passphrase or the wrong variable; a key that was rotated after signing; an
upload or download that was cut; damaged storage; and somebody having changed it.

## 3. Diagnose

```bash
ls -l <base>.zip.enc <base>.zip.enc.sha256 <base>.zip.enc.sig
sha256sum <base>.zip.enc                              # Linux
Get-FileHash -Algorithm SHA256 <base>.zip.enc         # Windows PowerShell
cat <base>.zip.enc.sha256

# The passphrase goes in a variable, and the option takes the variable's NAME.
ai_backup verify --input <base>.zip.enc --passphrase-env AI_BACKUP_PASS
ai_backup verify --input <base>.zip.enc --passphrase-env AI_BACKUP_PASS --verify-key <key.pub>
```

## 4. Mitigate

* **Passphrase**: try the one that was in use when the archive was made. AES-GCM
  cannot tell a wrong one from damage; if the SHA-256 matches the sidecar, it is
  the passphrase.
* **Signature**: use the public key of that date. A signature that fails with the
  right key while the SHA-256 matches means that somebody who can write the
  sidecar changed the archive. Keep the bytes and treat it as an incident.
* **Truncated or damaged**: copy it again from where it came. If that one is bad
  too, go to the previous archive.

## 5. Resolve

* Verify on a schedule: a `shell` job of `ai_jobs` that runs `ai_backup verify`.
* Restore for real now and then, to an empty directory:
  `ai_backup restore --input <base>.zip.enc --output <new_dir> --passphrase-env AI_BACKUP_PASS`.
* Sign (`--sign-key`), and keep the sidecars where whoever writes the archives
  cannot write.

## 6. Postmortem

Which archive, which of the messages above, the cause, what was restored and what
was lost.
