# Runbook: the knowledge index is damaged

**Severity**: P1: what depends on it fails or answers wrong.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

This is about the SQLite file of `RagDb`, which is what the crate itself writes. For
Qdrant, Weaviate, Elasticsearch or pgvector, that program's own tools; for LanceDB,
its directory is versioned by the LanceDB library.

## 1. Symptoms

* Opening or searching fails with SQLite's own words: `database disk image is
  malformed`, `file is not a database`, `disk I/O error`.
* The figure of `RagDb::get_knowledge_stats()` fell on its own.

If it opens and finds nothing, it is
[`rag-empty-results`](rag-empty-results.md).

## 2. Likely causes

The disk filled up; the file was copied while it was in use, without its `-wal`; a
network drive or a synchronised folder; or the disk itself.

## 3. Diagnose

Stop every program that has it open first, and work on a copy.

```bash
ls -l <rag.db>*                       # the file, and -wal and -shm if there are any
df -h <data_dir>
cp <rag.db>* <another_dir>/
sqlite3 <another_dir>/<rag.db> 'PRAGMA integrity_check;'
```

## 4. Mitigate

**A. There is a backup.** To a new directory, and then change one for the other:

```bash
ai_backup verify  --input <base>.zip.enc --passphrase-env AI_BACKUP_PASS
ai_backup restore --input <base>.zip.enc --output <new_dir> --passphrase-env AI_BACKUP_PASS
mv <data_dir> <data_dir>.broken && mv <new_dir> <data_dir>
```

What was indexed after the backup has to be indexed again.

**B. The documents are still there.** Move the damaged file away and index them
again with your program. The index can always be made again; the documents cannot.

**C. Neither.** `sqlite3 <copy> .recover | sqlite3 recovered.db` gets out what can
be read. Compare the number of rows before you use it.

Do not delete the damaged file until the other one has been checked.

## 5. Resolve

* Back up the index and, before that, the documents.
* Copy it with the program stopped, or with `sqlite3 <rag.db> ".backup <file>"`.
* Not on a network drive.
* An alert on free disk.

## 6. Postmortem

What was lost, the cause, which of the three it was and how long it took.
