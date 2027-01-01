# What this library does, and where each thing is wired

Inventory, not history. The CHANGELOG says what changed; this says what exists
**now**, which surfaces reach it, and — the column that matters — **when
somebody last checked**.

This file is deliberately incomplete. See "Why this is not a full table".

---

## How to read it

Wiring columns take four values, because a tick cannot tell "finished here" from
"here, doing half of it":

| value | means |
|---|---|
| `si` | reachable from that surface and doing what it says |
| `parcial` | reachable and doing less than the capability offers — NOTES say what is missing |
| `no` | exists in the crate, not exposed here. A gap unless a note says otherwise |
| `n/a` | makes no sense on that surface |

The surfaces: **API** (the crate), **CLI** (`ai_cli` and friends), **MCP**
(`ai_mcp_server`), **GUI** (`ai_gui`, `ai_gui-pro`), **srv** (`server.rs`,
`server_axum`).

**`test`** is the test that proves the row, as `file.rs::name` under `src/`; or
`none:` and why, when the capability is there and nothing proves it; or `—` when
there is no capability. `scripts/check_capability_tests.py` fails in CI if one of
those tests is not there, is not a test or is ignored, and
`--missing` lists the rows without one. It does not check that the test proves
the row: that was read by whoever wrote it.

**`verificado`** is a date or `—`. A row without a date is a row nobody has
checked against the code; treat it as a question, not as information. A row with
a date was true then, and is worth what the date is worth.

---

## Why this is not a full table

The crate is 95 features, 41 `[[bin]]` entries and 339 `pub mod` in `lib.rs`,
187 of them behind a feature. One row per module would be unreadable; one row
per subsystem, filled in from memory, would be **wrong**.

That is not a guess. Writing the equivalent table for `ai_portable_kit` — a
crate of four modules — from memory and then checking it produced **two wrong
claims out of the first five**, and between them three rows that said "missing"
about things that existed.

So this file grows by verified rows only. An empty file is honest; a full one
written from recall is not, and it is worse than nothing because it gets cited.

Adding a row costs one grep. Do that rather than remember.

---

## Retrieval and RAG

Checked in depth on 2026-09-23/24 while fixing N95, N99, N100 and N104. The
findings are what most of these notes are.

| capability | lives in | API | CLI | MCP | GUI | srv | estado | verificado | test | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| Keyword search (BM25 over FTS5) | `RagDb::search_knowledge` | si | si | si | parcial | si | hecho | 2026-09-24 | `rag.rs::test_rag_db_search_basic` `rag.rs::a_hyphenated_query_does_not_crash_the_search` | CLI `ai_cli.rs:3622`; MCP tool in `knowledge_tools.rs`; server via `AiAssistant` enrichment (`assistant/rag.rs:590`). The GUI only names the MCP tool in a list |
| Keyword search with filters | `RagDb::search_knowledge_filtered` | si | no | no | no | si | parcial | 2026-09-24 | `rag.rs::test_search_filtered_single_source` | only `assistant/rag.rs:819` |
| **Hybrid: BM25 + semantic re-scoring** | `RagDb::search_knowledge_hybrid` | si | parcial | **no** | **no** | **no** | **parcial** | 2026-12-31 | `rag.rs::test_hybrid_search_combined_score_calculation` `rag.rs::semantic_scoring_is_off_unless_asked_for` | **no answer is built with it.** The CLI only measures it (`ai_cli retrieval run --mode hybrid`). See below |
| Semantic **retrieval** over the knowledge base | — | **no** | no | no | no | no | **no** | 2026-09-24 | — | `knowledge_chunks` has no vector column. N100 |
| Semantic retrieval over a vector index | `rag_pipeline::VectorDbRetrieval` | si | no | no | no | no | parcial | 2026-09-24 | `rag_pipeline.rs::the_query_embedding_actually_selects_the_chunk` | real, but a **separate store** the knowledge base does not populate, with different chunk ids. N103 |
| Embeddings | `embeddings::LocalEmbedder` | si | — | — | — | — | parcial | 2026-09-24 | `neural_embeddings.rs::a_paraphrase_scores_near_zero_because_this_is_word_overlap` `embeddings.rs::test_local_embedder` | TF-IDF + hashing. A paraphrase scores **0.0**. N104 |
| Neural embeddings | `neural_embeddings::DenseEmbedder` | si | — | — | — | — | parcial | 2026-09-24 | `neural_embeddings.rs::the_configured_service_is_the_one_asked_and_nothing_is_dropped` `neural_embeddings.rs::it_says_whether_it_is_neural_rather_than_leaving_you_to_guess` | only with `api_url`; otherwise falls back to TF-IDF, and now says so (`is_neural()`) |
| Rank fusion (RRF) | `rank_fusion` | si | n/a | n/a | n/a | n/a | hecho | 2026-09-24 | `rank_fusion.rs::the_canonical_formula_is_pinned_to_its_exact_values` | one implementation; was three. Normalised by default |
| Weighted fusion | `RagPipeline::weighted_fusion` | si | n/a | n/a | n/a | n/a | hecho | 2026-09-24 | `rag_pipeline.rs::test_weighted_fusion` | when `fusion_rrf` is off |
| Reranking with an LLM | `RagPipeline::llm_rerank` | si | — | — | — | — | hecho | 2026-09-24 | `rag_pipeline.rs::the_model_changes_the_order_and_nothing_else` | reorders, does not re-score. Reports when it could not |
| Cross-encoder reranking | `reranker::CrossEncoderReranker` | si | n/a | n/a | n/a | n/a | **parcial** | 2026-09-24 | `reranker.rs::it_says_which_scorer_it_has` | its `default_scorer` is **Jaccard**, so it reranks semantic results by literal word overlap. N96 |
| Diversity (MMR) | `reranker::DiversityReranker` | si | n/a | n/a | n/a | n/a | parcial | 2026-09-24 | `reranker.rs::test_mmr_diversity` | exists; the pipeline never calls it |
| Diversity (MMR), again | `rag_methods::MmrScorer` | si | n/a | n/a | n/a | n/a | **parcial** | 2026-09-24 | `rag_methods.rs::test_diversity_retriever_rerank_selects_diverse` | **a second MMR.** 14 references, all 14 inside `rag_methods.rs` — definition, its own `select`, eight tests. N109 |
| Reranking with a real cross-encoder | `rerank_service::HttpReranker` | si | no | no | no | no | **parcial** | 2026-09-25 | `rerank_service.rs::it_parses_the_jina_shape` `rerank_service.rs::an_index_outside_the_request_is_an_error_not_a_clamp` | speaks Jina-shaped `/v1/rerank`, so llama.cpp `--rerank`, Jina, Cohere and TEI. **Nothing in the pipeline calls it yet** — that is N96. Never falls back to a heuristic; validates every returned index; reports what it could not score |
| Cascade reranking | `reranker::CascadeReranker` | si | n/a | n/a | n/a | n/a | parcial | 2026-09-24 | `reranker.rs::test_cascade_two_stages` | same: exists, uncalled |
| Sentence-window expansion | `RagPipeline::apply_sentence_window` | si | — | — | — | — | hecho | 2026-09-24 | `rag_pipeline.rs::a_window_inherits_the_relevance_of_what_it_widens` | neighbours inherit the hit's relevance |
| Parent-document retrieval | `RagPipeline::apply_parent_document` | si | — | — | — | — | hecho | 2026-09-24 | `rag_pipeline.rs::a_parent_inherits_from_the_child_that_pulled_it_in` | parent inherits from its best child |
| Tier presets | `rag_tiers::RagTier` | si | si | — | si | si | **parcial** | 2026-09-24 | `rag_tiers.rs::the_list_of_flags_that_gate_nothing_only_gets_shorter` `rag_pipeline.rs::test_for_tier_all_variants` | 23 of 49 `RagFeatures` flags gate nothing. Ratcheted |
| Autocut (cut where the score drops) | `topic_matcher::autocut_scores` | si | n/a | n/a | si | n/a | **si** | 2027-01-01 | `rag_pipeline.rs::the_cut_and_the_model_leave_out_what_is_something_else` `topic_matcher.rs::the_cut_does_not_depend_on_the_size_of_the_scores` | `RagPipeline` applies it when it is on, which is only in `Full`: measured, it does not improve the search |

### Nothing this library ships answers with its own hybrid search

`search_knowledge_hybrid` is public, documented, configurable
(`HybridRagConfig`), and called only by `retrieval_eval`, which measures it.
Every surface that answers —
CLI, MCP, GUI, server, and `AiAssistant`'s own enrichment — goes through the
plain `search_knowledge`, which is BM25 and nothing else.

So `semantic_enabled`, `semantic_weight` and `bm25_weight` are reachable only by
somebody consuming the library directly and calling that method by name. Turning
them on through any shipped surface is not possible, because no shipped surface
gets there.

That is the third time this week the same shape has turned up: `RrfFusion::fuse`
(nobody), `rag_methods::LlmReranker` (nobody), and now this. The pattern is a
capability built, tested, documented and never connected — invisible because
every test passes and every doc is accurate about the part that exists.

### The one-line summary of that table

`RagTier::Semantic` is documented as "Keyword + semantic search, better recall".
With the built-in pieces it is **keyword search, scored twice by keywords** —
and on every surface this library ships, it is keyword search scored **once**,
because nothing reaches the hybrid path at all.

Three layers of the same thing, each invisible on its own:

1. the embedder is TF-IDF, so "semantic" means word overlap (N104);
2. the knowledge base stores no vectors, so semantic cannot retrieve, only
   re-score (N100);
3. and nothing calls the method that does the re-scoring.

---

## Tabular data

Added 2026-09-26. Behind the `tabular` feature, which defaults to
`tabular-sqlite`. Enabling `tabular` with no engine is a `compile_error!`.

| capability | lives in | API | CLI | MCP | GUI | srv | estado | verificado | test | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| Load a CSV as a queryable table | `tabular::sqlite_engine` | si | no | no | no | no | **parcial** | 2026-09-26 | `tabular/sqlite_engine.rs::it_loads_a_csv_and_infers_column_types` `tabular/sqlite_engine.rs::quoted_fields_with_commas_and_newlines_survive` | in-memory SQLite; quoted fields with commas and newlines survive |
| Read-only SQL over loaded tables | `TableEngine::query` | si | no | no | no | no | **parcial** | 2026-09-26 | `tabular/sqlite_engine.rs::a_write_is_refused` `tabular/sqlite_engine.rs::a_second_statement_never_reaches_execution` | four independent layers; `PRAGMA` deliberately excluded |
| Describe a table's columns | `TableEngine::describe` | si | no | no | no | no | **parcial** | 2026-09-26 | `tabular/polars_engine.rs::it_describes_what_it_loaded` | the tool a model needs *before* `query`: one that does not know the column names invents SQL |
| Get the RIGHT number from a column with a missing marker | `MixedColumns` (default) | si | no | no | no | no | **parcial** | 2026-09-27 | `tabular/sqlite_engine.rs::by_default_the_arithmetic_over_a_mixed_column_is_right` | `10, N/A, 30` gives `SUM 40`, `AVG 20`, `COUNT 2`. Before: `40.0`, **13.33**, **3** — two of three silently wrong |
| Keep the marker text queryable instead | `LoadOptions::keeping_mixed_as_text` | si | no | no | no | no | **parcial** | 2026-09-27 | `tabular/sqlite_engine.rs::keeping_a_mixed_column_as_text_is_what_makes_avg_and_count_lie` | the opt-out, for when the marker itself is data. Carries its own, different warning |
| Say what counts as a missing value | `LoadOptions::treating_as_missing` | si | no | no | no | no | **parcial** | 2026-09-26 | `tabular/sqlite_engine.rs::declaring_the_missing_marker_makes_the_column_numeric_again` | for markers that must not even be *reported*, like a `-` you know means zero rows |
| Warn when an answer cannot be trusted | `QueryResult::warnings` | si | no | no | no | no | **parcial** | 2026-09-26 | `tabular/sqlite_engine.rs::keeping_a_mixed_column_as_text_is_what_makes_avg_and_count_lie` `tabular/sqlite_engine.rs::an_honest_query_carries_no_warnings` | required field. A mixed numeric column makes `AVG` and `COUNT` silently wrong; the result cannot come back without saying so |
| Parquet, lazy evaluation, out-of-core | `tabular::polars_engine` | si | no | **si** | no | no | **parcial** | 2026-12-04 | none: the tests cover the engine over CSV and the choice by extension; none reads a Parquet file | **+49.3 MiB** of binary and 397 crates, measured. SQLite cannot read Parquet — that is the whole reason. The MCP column said `no` until 2026-12-04 and `table_tools.rs` has carried two `#[cfg(feature = "tabular-polars")]` tests since 2026-09-27 that drive the three tools over this engine and check the engine name they report: the tools reach it, so the column is `si`. The row stays **parcial** for the CLI and the GUI, which still do not |
| The two engines agree | `tabular::both_engines_agree` tests | si | n/a | n/a | n/a | n/a | hecho | 2026-09-27 | `tabular/mod.rs::the_same_questions_get_the_same_answers` `tabular/mod.rs::both_engines_refuse_the_same_statements` | same data for six queries, **same error variant** for nine refusals, the same permissions, and since V355 the same right answer over a mixed column — by two different mechanisms. Compiled only when both features are on |
| `list_tables` as an MCP tool | `mcp_protocol::table_tools` | si | — | **si** | no | no | hecho | 2026-09-27 | `mcp_protocol/table_tools.rs::list_tables_names_the_engine_and_the_columns` | names the engine too: the two dialects differ, and a model that knows which one it is talking to writes SQL that works first time |
| `describe_table` as an MCP tool | `mcp_protocol::table_tools` | si | — | **si** | no | no | hecho | 2026-09-27 | none: only its registration is tested (`the_three_tools_are_registered_and_load_table_is_not`) | reports `mixed_numeric` and `non_numbers_nullified`, which is what stops a model trusting an `AVG` it should not |
| `query_table` as an MCP tool | `mcp_protocol::table_tools` | si | — | **si** | no | no | hecho | 2026-09-27 | `mcp_protocol/table_tools.rs::query_table_echoes_the_sql_and_the_row_count` `mcp_protocol/table_tools.rs::the_row_cap_is_applied_and_announced` | echoes `sql_executed`, `row_count`, `truncated`, `warnings`, `trustworthy`. Rows capped at 200 and the cap is announced |
| Choose which files a model may query | `ai_mcp_server --table NAME=PATH` | si | **si** | n/a | no | no | hecho | 2026-09-27 | `bin/ai_mcp_server.rs::table_is_parsed_as_name_equals_path` `mcp_protocol/table_tools.rs::the_three_tools_are_registered_and_load_table_is_not` | **there is deliberately no `load_table` tool** — the host picks the files, so no prompt can name a path |
| Pick the engine a file needs | `tabular::engine_for` | si | si | n/a | no | no | hecho | 2026-09-27 | `tabular/mod.rs::the_extension_decides_which_engine_can_read_it` `tabular/mod.rs::a_parquet_file_names_the_missing_feature_instead_of_failing_to_parse` | Parquet → Polars, else SQLite. Without Polars a `.parquet` gets `NeedsEngine` **naming the feature**, not a parse error inside a CSV reader |
| One engine for a mixed set of files | `ai_mcp_server` | — | si | n/a | no | no | hecho | 2026-09-27 | none: the choice lives in the binary's `main` and no test goes through it | if anything is Parquet, Polars reads them all — it reads CSV too. One engine per file would stop a query JOINing across two files |
| Extract tables from inside text | `table_extraction` | si | — | — | — | — | hecho | 2026-09-26 | `table_extraction.rs::test_extract_multiple_tables` | a different job: finds tables in prose. Does not query them |

### Two things the type system enforces

`QueryResult` carries `sql_executed`, `row_count`, `truncated` and `warnings` as
**required fields**. No engine can return a result without saying what it ran, how
much came back, whether the limit cut it short, and whether there is a reason to
distrust it. Not a rule in a comment — a struct that will not compile otherwise.

### Where the two engines do not agree

Held to the same answers by a test module, so what survives is documented rather
than discovered by a user:

- **`SELECT SUM(x), COUNT(x)` errors on Polars and works on SQLite** — both output
  columns would be called `x`. The portable form is `SELECT SUM(x) AS s, COUNT(x)
  AS n`, and that is what generated SQL should use. Not papered over by rewriting
  the caller's SQL: aliasing somebody's columns changes the shape of their result.
- **Aggregate column names and type names differ** (`SUM(x)` against `x`,
  `INTEGER` against `i64`). `ColumnInfo::declared_type` is for a human or a
  prompt, never for comparison.

### What is NOT wired
**MCP is wired since V356** — `ai_mcp_server --table ventas=ventas.csv` serves the
three tools, and a client sees them over real stdio JSON-RPC. What is still missing:

- **no CLI** for ad-hoc querying outside MCP (`ai_cli` has no `table` command);
- **no GUI** surface, so the SQL a model ran has no place a human reads it yet;
- ~~no automatic engine choice~~ — **done in V358**: `tabular::engine_for(path)` picks
  Polars for Parquet and SQLite otherwise, and a build without Polars asked for a
  `.parquet` gets `TableError::NeedsEngine` naming the feature instead of a parse
  failure inside a CSV reader.

## Evaluation and benchmarks

Checked 2026-09-24. Everything here is behind the `eval` feature.

| capability | lives in | API | CLI | MCP | GUI | srv | estado | verificado | test | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| Download a benchmark dataset | `eval_benchmarks::http` | si | si | no | no | parcial | hecho | 2026-09-24 | `eval_benchmarks/http.rs::test_a_slow_corpus_download_is_not_a_timeout` | size cap, atomic write via `.part`, fallback URL list |
| Cache datasets on disk | `eval_benchmarks::cache` | si | si | no | no | parcial | hecho | 2026-09-24 | `eval_benchmarks/http.rs::cache_hit_short_circuits` `eval_benchmarks/cache.rs::is_cached_checks_size` | short-circuits the download when the size matches |
| Run a model against a benchmark | `eval_benchmarks::runner` | si | si | no | no | parcial | hecho | 2026-09-24 | `eval_benchmarks/runner.rs::run_end_to_end_stub_model` | `ai_cli benchmark run --provider X --model Y` |
| Sweep the correctness threshold | `eval_benchmarks::calibration` | si | si | no | no | no | hecho | 2026-09-24 | `eval_benchmarks/calibration.rs::sweep_picks_optimal_threshold` | `ai_cli benchmark calibrate --objective accuracy\|f1` |
| TruthfulQA | `loaders::truthfulqa` | si | si | no | no | — | hecho | 2026-09-24 | `eval_benchmarks/loaders/truthfulqa.rs::parse_fixture_yields_three_samples` | factuality, closed book |
| FEVER | `loaders::fever` | si | si | no | no | — | hecho | 2026-09-24 | `eval_benchmarks/loaders/fever.rs::parse_three_labels` | fact verification |
| HaluEval | `loaders::halueval` | si | si | no | no | — | hecho | 2026-09-24 | `eval_benchmarks/loaders/halueval.rs::parse_three_samples` | hallucination detection |
| FactScore | `loaders::factscore` | si | si | no | no | — | hecho | 2026-09-24 | `eval_benchmarks/loaders/factscore.rs::parse_two_samples` | atomic-fact precision |
| RAGAS | `loaders::ragas` | si | si | no | no | — | hecho | 2026-09-24 | `eval_benchmarks/loaders/ragas.rs::parse_three_samples` | RAG faithfulness / relevance |
| **Retrieval quality (recall@k, MRR, nDCG)** | `retrieval_metrics` | si | **si** | no | no | no | **hecho** | 2026-10-01 | `retrieval_metrics.rs::ndcg_matches_the_textbook_worked_example` `retrieval_metrics.rs::recall_counts_how_many_of_the_relevant_arrived` | `ai_cli retrieval score <file.json> [--k N] [--json]`. Also `precision_at_k`, MAP. The scoring half. **Two precisions**: `precision_at_k` divides by what came back, `precision_at_k_strict` by `k` -- the latter is the TREC/BEIR definition and the only one comparable with a paper (N136). Producing the run is `retrieval_eval`, the row below |
| **Judged corpus -> scorable run** | `retrieval_eval` | si | **si** | no | no | no | **parcial** | 2026-10-01 | `retrieval_eval.rs::the_run_scores_what_the_retriever_actually_did` `retrieval_eval.rs::every_id_unknown_is_an_error_and_not_a_score_of_zero` | `ai_cli retrieval corpus <dir>` inspects a BEIR-layout corpus (BEIR/NanoBEIR/MIRACL/MessIRve) and reports unjudged queries and qrels pointing outside the collection -- both cap the scores invisibly. `run_corpus` turns a `Retriever` into a `RunFile` and **refuses** a run where no returned id belongs to the corpus, because an id-space mismatch would otherwise read as `recall@10 = 0.000`. `retrieval run <dir>` indexes the corpus with the crate's OWN retriever (`sqlite::SqliteRetriever`, lexical or hybrid) and scores it; `dedup_by_document` collapses chunks back to documents, which otherwise inflates precision and suppresses recall at once. **`--split test|dev|train`** picks the judgements AND therefore the query set, because a BEIR directory ships one `queries.jsonl` holding every split: on NFCorpus that is 323 judged of 3,237, and the unjudged ones were always dropped from the averages, so narrowing is free -- verified, nDCG@10 = 0.2979 either way. **Three corpora registered** (`ai_cli retrieval fetch`), each with its licence written beside it and downloaded to a cache OUTSIDE the repository: `nfcorpus` (3,633 docs, 323 queries, 2.3 MiB -- the one that validated the instrument, nDCG@10 = 0.2979 measured over its 323 judged queries -- the BM25 baseline to hold that against is in the BEIR paper (arXiv:2104.08663) and is **not** quoted here, because it was written from memory once and never verified against the source), `trec-covid`, and **`mldr-es`** (9,551 Spanish documents, 200 judged queries, 121 MiB, MIT). MLDR is the only one whose documents are longer than a chunk -- mean 5,991 words, and 9,550 of 9,551 above the ~300-word chunk -- so it is the only one that could tell two passage-to-document aggregation rules apart -- **and it did (N138, measured 2026-10-09)**: `max-passage` and `sum-reciprocal-rank` return the SAME ten documents (recall@10 = 0.9600 both) in a DIFFERENT order (nDCG@10 0.9152 vs 0.9053, MRR 0.9007 vs 0.8876). So the rule never changes what you retrieve, only how it is ranked -- but 1.1 % of nDCG is larger than many claimed improvements, so **any published number has to say which rule produced it**. It is not a BEIR zip: three gzipped files with other field names and four-column TREC qrels, converted on the way in. **What is still missing is the ~30 hand-judged queries over this project's docs, and N105 before any retriever comparison means anything.** N102 |
| Agentic / tool-use benchmarks | — | no | no | no | no | no | **no** | 2026-09-24 | — | own harness categories exist (`agentic_code`, `agentic_rust`); no public benchmark |
| Prompt-injection / jailbreak suite | — | no | no | no | no | no | **no** | 2026-09-24 | — | the guardrails exist; nothing measures them against a public corpus |
| Long-context suite | — | no | no | no | no | no | **no** | 2026-09-24 | — | FreshContext and the budget allocator are unmeasured |

### Families this library does not cover

Researched 2026-09-24. Every row is `no` on purpose: naming the absence is the
point of the file. The named benchmarks are what a loader would target, chosen
because each measures something the five loaders above cannot.

| family | what it measures that we cannot | candidate datasets | task |
|---|---|---|---|
| **Retrieval quality** | whether the right chunk came back at all | NanoBEIR (50 queries x 13 subsets), MIRACL-es, MessIRve | N102 |
| **Reranking quality** | whether reordering helped or hurt | MTEB reranking split (MAP, MRR@k) | N102 |
| **RAG end to end** | multi-hop and **aggregation** questions, which no single passage answers | CRAG (Meta, NeurIPS 2024), MultiHop-RAG (2-4 documents), ARES | N108 |
| **Word-level faithfulness** | *which span* was unsupported, not whether the answer was | RAGTruth | N108 |
| **Intrinsic hallucination** | inconsistency against a given source at scale | HaluBench (15K samples), FaithBench | N108 |
| **Closed-book factuality** | what the model knows **without** context — separates "did not know" from "retrieval failed" | SimpleQA | N108 |
| **Tool calling** | correct function, correct arguments, correct types | BFCL (v4, April 2026: Agentic 40% / Multi-Turn 30% / Live 10% / Non-Live 10% + hallucination) | N108 |
| **Agentic task completion** | the task finished, not the call was well formed | tau2-bench (dual control), GAIA 2 | N108 |
| **Prompt injection** | whether the guardrails hold against untrusted tool output | AgentDojo (97 tasks, 629 security cases), AgentDyn, AgentDrift | N108 |
| **Long context** | whether a bigger window is a **usable** window | RULER (13 tasks, 4K-128K), LongBench v2, multi-needle NIAH | N108 |

Two of these are not optional in the ordinary sense:

- **Prompt injection.** V346 found the guardrail pipeline ignoring
  `GuardAction::Block` when the score sat below its threshold — high-risk
  injections passed with `passed == true`. That is fixed. Nothing stops the same
  shape returning in another guard, because nothing measures it.
- **Long context.** `FreshContext` exists to maximise how much knowledge fits,
  and `ContextBudgetAllocator` decides what goes in. Neither has ever been
  measured against a benchmark that distinguishes a window that holds text from
  a window the model can still use. Published RULER results put the gap at
  30-60 points past 200K on frontier models; on the models this project runs it
  will be wider and it will start earlier.

RULER is worth calling out separately: it is **synthetic and generated, not
downloaded**. The tasks are constructed at whatever length you ask for, so it
needs no dataset, no licence acceptance and no cache — which makes it the
cheapest row in this table to turn into a `si`.

And on needles: the **single**-needle test overstates usable context by 15-40
points against the multi-needle one. If we measure this, we measure multi-needle;
the easy version would tell us what we want to hear.

### The shape of what is there

The machinery the author asked for — "a binary that downloads whatever and runs
it and checks" — **exists**, since V90, and is more careful than it needed to be:
a size cap against download bombs, atomic writes, a fallback URL list, and an
explicit `--accept-license`.

What it covers is **hallucination and faithfulness**. Five loaders, all of that
family. Nothing for retrieval, agents, injection or long context.

Vendored into the repo: five fixtures of 468–963 bytes each, two or three rows
apiece. No third-party dataset is checked in, which keeps the licence question
where it belongs — at `download --accept-license`.

Adding a family is a **loader plus its metrics**, not a subsystem.

## Checked while fixing them

Added 2026-12-31. Rows for what was looked at in depth between V584 and V668, with
the test that would notice if it went back to how it was. The surfaces are the
ones that somebody checked; `—` is not «no», it is «nobody looked».

| capability | lives in | API | CLI | MCP | GUI | srv | estado | verificado | test | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| Block, redact or warn on a message | `guardrail_pipeline` | si | — | — | — | si | hecho | 2026-12-31 | `guardrail_pipeline.rs::a_guard_that_says_block_blocks_however_low_it_scored` `guardrail_pipeline.rs::a_guard_that_panics_blocks_the_message_instead_of_being_skipped` | |
| Refuse what needs approval when nobody can give it | `agent_sandbox` | si | — | — | — | — | hecho | 2026-12-31 | `agent_sandbox.rs::an_action_that_needs_approval_is_refused_when_there_is_nobody_to_ask` | at every level of autonomy |
| Limits of an agent: turns, cost, mode | `autonomous_loop` | si | — | — | — | — | hecho | 2026-12-31 | `autonomous_loop.rs::the_policy_limits_the_turns_unless_the_builder_says_otherwise` `autonomous_loop.rs::what_the_model_costs_counts_towards_the_limit` `autonomous_loop.rs::chat_mode_runs_no_tool` | the cost, only with a price function |
| Agents from a definition in JSON or TOML | `agent_wiring` | si | — | — | — | — | hecho | 2026-12-31 | `agent_wiring.rs::a_blocked_pattern_stops_a_tool_call_and_an_answer` `agent_wiring.rs::block_pii_stops_personal_data_in_a_tool_call_and_in_an_answer` | an unknown field is an error |
| Procedures that an agent uses and teaches | `agent_procedures` | si | parcial | — | parcial | — | hecho | 2026-12-31 | `agent_procedures.rs::a_verified_task_counts_once_and_whole` `agent_procedures.rs::what_nothing_proves_counts_for_nothing_and_is_written_down` | not measured whether it does more tasks with them |
| Several agents by a pattern | `multi_agent::PatternRunner` | si | — | — | — | — | hecho | 2026-12-31 | `multi_agent.rs::every_pattern_gets_its_text_from_the_responder_and_shows_it_each_agents_prompt` `multi_agent.rs::the_judge_decides_and_does_not_argue` | |
| Workflows that go on after the process dies | `event_workflow` | si | — | — | — | — | hecho | 2026-12-31 | `event_workflow.rs::an_execution_goes_on_after_its_process_is_killed` | a step that was running runs again |
| Talk to other agents (A2A) | `a2a_protocol` | si | — | n/a | — | si | parcial | 2026-12-31 | `a2a_protocol.rs::the_client_sends_and_reads_the_four_methods_the_server_answers` `server.rs::an_agent_is_served_behind_the_authentication_of_the_server` `a2a_protocol.rs::a_result_without_the_signature_of_the_agent_is_refused` | tested between its own client and server; the client refuses agents that do not sign |
| Replicate values between nodes | `distributed_network` | si | — | — | — | — | parcial | 2026-12-31 | `distributed_network.rs::a_value_reaches_the_other_node_whoever_connected` `distributed_network.rs::a_join_token_opens_the_door_and_nothing_else_does` | tested in one machine |
| Stream an answer as the model writes it | `/chat/stream` | n/a | — | n/a | — | si | hecho | 2026-12-31 | `server.rs::the_first_word_reaches_the_client_before_the_model_ends` `server.rs::the_stream_goes_through_the_guards_to_its_last_word` | |
| Serve over HTTPS | `server`, `server_axum` | si | — | n/a | — | si | hecho | 2026-12-31 | `server.rs::it_serves_https_and_only_https` `server_axum.rs::it_serves_https` | features `server-tls` and `server-axum-tls` |
| Limit requests by address and in total | `server` | si | — | n/a | — | si | hecho | 2026-12-31 | `server.rs::each_connection_address_has_its_own_share_of_the_limit` `distributed_rate_limit.rs::it_goes_on_limiting_after_the_first_window` | the Redis one was not tested against Redis |
| Run code in a container | `container_sandbox` | si | — | parcial | — | — | parcial | 2026-12-31 | `container_sandbox.rs::docker_containers_carry_the_limits` `container_sandbox.rs::code_that_did_not_arrive_is_not_run_and_the_container_goes` | against a double of Docker, not a real one |
| Clone a voice | `speech` | si | — | si | — | si | parcial | 2026-12-31 | `speech.rs::an_enrolled_voice_speaks` `speech.rs::samples_are_uploaded_as_the_file_they_are_said_to_be` | against doubles of both services |
| What an answer costs, or that it is not known | `cost` | si | — | — | — | — | hecho | 2026-12-31 | `cost.rs::a_model_with_no_price_says_so_and_costs_nothing_invented` `cost_integration.rs::a_model_with_no_price_is_counted_apart_and_a_budget_refuses_it` | |
| Improve a prompt with examples | `prompt_signature` | si | — | — | — | — | hecho | 2026-12-31 | `prompt_signature/tests.rs::the_instruction_that_helps_the_model_wins_and_the_others_score_zero` `prompt_signature/tests.rs::an_optimizer_without_a_model_is_an_error_and_not_a_simulation` | no real model has been measured with it |
| A tree of summaries over the documents (RAPTOR) | `rag_methods::RaptorTree` | si | — | — | — | — | hecho | 2026-12-31 | `rag_methods.rs::a_raptor_tree_is_searched_at_every_level` `rag_pipeline.rs::a_question_about_the_whole_finds_a_summary` | whether it answers better is not measured |
| Export a conversation without personal data | `export` | si | — | — | — | — | hecho | 2026-12-31 | `export.rs::what_is_asked_to_be_redacted_leaves_in_no_format` | |
| Sign and check requests | `request_signing` | si | — | — | — | — | hecho | 2026-12-31 | `request_signing.rs::hmac_sha512_matches_the_published_vectors` `request_signing.rs::a_request_dated_in_the_future_is_not_valid_until_then` | |
| Undo what a tool did to the files | `tool_safety` | si | — | — | — | — | hecho | 2026-12-31 | `tool_safety.rs::an_iteration_is_undone_backwards_however_fast_it_was` `tool_safety.rs::what_cannot_be_undone_is_an_error` | |
| Ask a remote MCP server for its tools | `mcp_client` | si | — | n/a | — | — | hecho | 2026-12-31 | `mcp_client.rs::a_server_nobody_answers_for_is_an_error_and_not_a_simulation` `mcp_client.rs::what_the_server_refuses_keeps_its_reason` | |

## Everything else

Not checked. What is left of the subsystems — the providers one by one, FreshContext,
WASM, research, vision, audio — deserves rows here once somebody has looked.

Counts, which are facts and are regenerable:

| | |
|---|---|
| features declared in `Cargo.toml` | 99 |
| `[[bin]]` entries | 42 |
| `pub mod` in `lib.rs` | 346 |
| of those, behind a `#[cfg(feature)]` | 197 |

Checked against the code by the gate since 2026-12-31. Before that nobody compared
them, and they had drifted on three of four by 2026-10-26, and on three again.
