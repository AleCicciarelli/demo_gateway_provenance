# UI, gateway and explanation architecture

See [Current pipeline behavior](pipeline_behavior.md) for the execution contract
and differences between browser and chat API routes.

## Browser flow

The browser calls `/ui/plan`, then `/ui/run/stream` for progress (or `/ui/run`
for a non-streaming response). It selects RAG, LLM internal, or SQL table per
leaf. RAG offers pushdown or iterative options; selecting iterative on any leaf
currently runs the entire query through iterative RAG.

Every normal browser run exports leaf evidence to CSV and calls AP for final
SQL and provenance. Explanation is not a separate browser leaf toggle.

```text
Browser: resolve SQL/NL input, review plan and select pipelines
  → AP: execute permitted-source SQL reference
  → gateway: collect source or generated rows
  → src/gateway_provenance/explanation/json_to_csv.py: materialize evidence tables
  → optional semantic mappings for supported generated joins
  → src/gateway_provenance/explanation/explanation_client.py: submit AP and poll task
  → AP: execute SQL, compute provenance and optional probability/explanation
  → gateway: return answer, sources, annotations and progress
```

## Chat API

`POST /v1/chat/completions` with `model: rag` returns extraction output only.
Use `rag-explanation` for ordinary RAG plus AP, or `rag-iterative` for
join-guided RAG plus AP. Legacy `planner-only-explanation` and
`iterative-join-aware` aliases remain accepted. Chat `llm-internal` generates
and assesses answers directly; it is distinct from browser internal leaves.

## Components and shared storage

`src/gateway_provenance/api/app.py` orchestrates extraction, semantic rewriting and answer annotations.
`src/gateway_provenance/explanation/explanation_pipeline.py` exports ordinary RAG evidence and renders API output;
semantic browser paths use gateway helpers around the same CSV/client contract.
`src/gateway_provenance/explanation/explanation_client.py` builds the AP payload using `src/gateway_provenance/explanation/create_ap_template.py`,
submits `POST /api/v1/aps/explanation?probability=...`, and polls
`GET /api/v1/aps/explanation/{task_id}` when a task ID is returned.

The shared bind mount is `./artifacts/bucket`: `/shared_bucket` in the gateway and
`/mnt/s3` in AP. Payloads refer to CSVs as `s3:/<filename>`. A gateway lock
serializes explanation work within the process because this bucket is shared.

## Compose deployment

| Service | Current role/configuration |
| --- | --- |
| `gateway` | Host 9006, container 9000; AP URL `http://explanation_app:5000`. |
| `explanation_app` | Official `ghcr.io/datagems-eosc/datagems-eosc/ap-explanation:v1.1.1`; host 5002, container 5000. |
| `explanation-postgres` | Dedicated AP database, `ghcr.io/datagems-eosc/postgres-provsql:17-v1.12.0`; database `mathe`. |
| `postgres-provsql` | Optional `legacy-mathe` profile; requires an external dump; not AP's database. |
| `redis` | Celery broker/result backend. |
| `ollama` | Local gateway model provider/fallback. |

Gateway defaults include `EXPLANATION_ENDPOINT=/api/v1/aps/explanation`,
`EXPLANATION_CSV_DELIMITER=,`, `EXPLANATION_KEEP_ROWNUM=true` and
`EXPLANATION_REQUEST_TIMEOUT=300`. Compose sets
`EXPLANATION_BUCKET_DIR=/shared_bucket`. AP uses
`POSTGRES_HOST=explanation-postgres` and Redis database 0. Its model endpoint
and credentials come from deployment environment variables; natural-language
explanation availability must be checked separately from structured provenance.

Probability estimates, unknown-input handling and historical service diagnosis
are documented in [Explanation probabilities](explanation_probability.md).
Historical results against older images are not verification of v1.1.1.

## Comparative demo views

The demo and technical workspace include **Execution** and **Compare evidence**
tabs alongside Answer and Provenance. The unrestricted reference stages the
complete dataset CSVs and submits the original query to AP; selected pipelines
submit their materialized evidence to the same AP service, with semantic SQL
rewriting when required. Source restrictions still exclude blocked tables and
make a reference requiring them unavailable.

Execution records separate wall-clock totals for the reference and selected run.
The selected timer starts after the reference finishes. Evidence collection,
semantic matching, AP submission/polling, and remaining finalization are shown
as stacked bars. AP timing includes processing and polling, not database-only
execution. Table counts and selected materialized row counts are also shown.
Unavailable counts and timings remain unavailable; model calls, retries and
provider token usage are not inferred. Lock waiting and CSV staging are included
in the appropriate outer interval.

Completed runs are retained in memory for the lifetime of the browser page.
Charts compare only runs with identical query text and dataset selection. The
reference is executed afresh for each run; there is no cross-run dataset-version
cache. Keep the dataset unchanged when comparing saved runs. Refreshing clears
the history.

Compare evidence pairs equal answer occurrences, preserving duplicate counts,
and also includes missing and extra answers. Selecting an answer shows aligned
reference/selected evidence graphs and their AP probabilities. Graph edges show
contribution membership, not AND/OR logic: the exact AP provenance is available
under each graph. Shared evidence requires the same table and source row ID;
generated rows and semantic mappings are never classified as shared source
records based on matching values. Node tooltips show available probability input
origins; expandable details retain the probability assessments and raw service
provenance. Missing probabilities or unresolved row identities remain explicit.
Computed probabilities are input-based estimates, separate from reference
agreement.

Offline verification:

```sh
gjs tests/ui/ui_execution_comparison.js
gjs tests/ui/ui_provenance_rendering.js
.venv/bin/python -m unittest tests.test_source_restrictions tests.test_result_comparison tests.test_probability_integration tests.test_explanation_client
```

These checks do not validate a running AP deployment or browser layout.
