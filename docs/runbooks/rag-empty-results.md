# Runbook: RAG returns empty results

**Severity**: P2: the answers get worse and nothing fails.
**Last reviewed**: 2026-12-31 (V628). Every command and message below was checked against
the source of that day.

The index opens (if it does not, it is
[`vector-db-corruption`](vector-db-corruption.md)) but a search that should find
something finds nothing, and the model answers without what you indexed.

There is no program here that opens your index from the command line: the checks
are calls to the library, or `sqlite3` on the file that `RagDb` uses.

## 1. Symptoms

* The answers do not mention what the documents say.
* `RagDb::search_knowledge` returns an empty list for a phrase that is, word for
  word, in a document.

## 2. Likely causes

* **The index is empty, or it is another file.** The most common: the path is
  relative and the program was started from another directory.
* **The search is by words** (SQLite FTS5) and the question uses others.
* **The user does not match**: a filter by user or by source leaves everything out.
* With vectors: **the embedding model is not the one that built the index**. If the
  dimensions differ the search is an error; if they are the same it is not, and the
  similarities mean nothing.
* Token budget: something was found and did not fit.

## 3. Diagnose

```bash
sqlite3 <rag.db> 'SELECT count(*) FROM knowledge_chunks;'
sqlite3 <rag.db> 'SELECT source, count(*) FROM knowledge_chunks GROUP BY source;'
sqlite3 <rag.db> "SELECT count(*) FROM knowledge_fts WHERE knowledge_fts MATCH 'word';"
```

`RagDb::get_knowledge_stats()` gives the first figure from the program itself,
which also says whether it opens the file you think.

## 4. Mitigate

* **Empty**: index again, and look at the number `index_document` returns.
* **Other words**: `search_knowledge_hybrid` with an embedding service.
* **Another embedding model**: go back to the one that built the index, or build it
  again with the new one. There is no conversion.
* **Filter**: repeat the search without it. If it finds, that was it.

## 5. Resolve

* An absolute path for the index.
* Write down with the index which embedding model made it: `RagDb` does not.
* When starting, search for a phrase you know is there, and do not serve if it is
  not found. `ai_cli retrieval run <dir>` measures a whole set of questions.

## 6. Postmortem

The cause, since when, how it was noticed, and which answers went out without
context.
