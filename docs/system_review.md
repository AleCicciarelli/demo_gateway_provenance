# System review — 2026-11-16

This review covers gateway execution and its recent updates: SQL service
execution, RAG batching, natural-language input, semantic mappings, browser
comparison, source restrictions, Compose wiring, and documentation links.
It is a repository review, not a live deployment or model-quality evaluation.
The [execution contract](guides/pipeline_behavior.md) defines current behavior.

## Findings and fixes

| Finding | Resolution |
| --- | --- |
| SQLite leaf evaluator duplicated filtering already performed by AP. | Removed the module and import. SQL leaves stage all cached rows, required query columns and original IDs with `pushdown: false`. AP executes the complete run SQL. |
| Compose still mounted the removed SQL module. | Removed the stale mount. |
| CSV export stripped whitespace from validated strings, changing SQL comparison values relative to original source CSVs. | Preserve original strings during export; added a regression for whitespace-sensitive source values. Removed the now-unused normalization helper. |
| `_raw_model_leaf_output` had no callers in repository Python code. | Removed the unused helper. Compatibility pipeline aliases and explicit correlated-row opt-in remain supported and were retained. |
| Semantic AP handoff tests lacked `time` in their extracted gateway-function namespaces. | Added the dependency to both fixtures; the production gateway already imports it. |
| Default Compose startup mounted a deleted Mathe SQL dump into an unrelated legacy database. | Put that database behind `legacy-mathe`; accept an external `MATHE_SQL_DUMP` and reject a missing bind source rather than creating a directory. AP's dedicated database remains in default startup. |
| Compose hardcoded the inference provider while documentation described configuration. | Allow `PLANNER_LLM_PROVIDER` through `.env`, retaining the remote-provider default. |
| README described two services, linked moved guides, and implied all first requests build indexes. | Rewrote setup and architecture, repaired links to `docs/guides`, and described retrieval-only lazy indexing. |
| Documentation described uncertain mappings as exported at 0.3 and omissions as rejection. | Updated current contract and main document: only accepted matches are exported at 0.9; uncertain/unmatch remain audit-only, omissions are unassessed, and left-row assessment coverage is required. |
| Documentation applied exhaustive pair bookkeeping and obsolete output estimates to the direct multi-join block path. | Distinguished contextual sparse blocks from one-join/legacy paths and documented automatic context/output allocation. |
| Recent UI/input changes were missing from the main document. | Added SQL/NL resolution, demo/technical views, source restrictions, SQL reference comparison, service-only SQL and active RAG batching; rebuilt the PDF. |

`src/gateway_provenance/retrieval/rag_batching.py` has active runtime callers for context sizing, token counting,
retrieval budgets and model-call partitioning. It is not dead code. Its output
size estimate is diagnostic; input size plans batches and explicit output
exhaustion triggers target-row splitting in the gateway.

## Consequences and retained limits

SQL leaves no longer filter records before semantic matching or sequential leaf
context construction. These stages can therefore receive more source rows.
Leaf `question_sql` is metadata; the final run SQL is the query executed by AP.
RAG pushdown still performs heuristic model-side selection, and ordinary/iterative
RAG still depends on retrieval recall and validated model extraction.

Browser execution always finalizes through AP after evidence staging; chat
`rag` and `rag-pushdown` return extraction traces without AP. Generated internal
records and semantic probabilities are estimates, not verified facts. Reference
comparison uses full typed values and multiplicities; ordering is ignored.

The bucket lock serializes work within one gateway process. It does not provide
cross-process isolation for multiple workers or replicas. Historical guides and
experiments retain their original results and are not evidence of live service
behavior. Tests and internal guides were ignored at the time of this review; the
repository reorganization now tracks them under `tests/` and `docs/guides/`.

## Verification

- `.venv/bin/python -m unittest discover -s tests -t .`: 273 tests passed.
  Service handoff tests confirm original rows and query SQL reach the AP client,
  with predicate columns and provenance IDs preserved.
- `docker compose config --quiet`: passed, without starting or recreating services.
- `make -C docs`: rebuilt the main PDF successfully.
- Local Markdown file links in README and `docs/guides` checked for existing
  destinations. Function-reference inspection found the unused helper above;
  it is not a proof that every possible dynamic entry point is exercised.

Python tests use mocks/local fixtures. SQLite remains only in semantic rewrite
test fixtures, not production query execution. No live model/AP smoke test or
browser JavaScript execution was performed in this review.
