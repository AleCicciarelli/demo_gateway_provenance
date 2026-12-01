# Demo Provenance LLM Gateway

The gateway answers queries over CSV datasets using a choice of source-backed RAG,
direct source tables, and LLM-generated records. The browser shows the query plan,
per-table pipeline choices, answers, provenance, source tuples, and confidence.

SQL execution belongs to the external AP Explanation service, backed by
PostgreSQL/ProvSQL. The gateway plans queries and prepares evidence; it does not
run SQL through SQLite. Current behavior is documented in
[the execution contract](docs/int_docs/pipeline_behavior.md).

## Start the system

Install Docker Compose, Git, and Git LFS. From a checkout:

```bash
git lfs pull
cp .env.example .env
# Edit .env with your model endpoint, key, and model name.
docker compose up -d --build
docker compose ps
```

Compose starts the gateway, Ollama, a one-shot model initializer, AP Explanation,
its dedicated PostgreSQL/ProvSQL database, and Redis. The default gateway provider
is an OpenAI-compatible endpoint; set `PLANNER_LLM_PROVIDER=ollama` in `.env` to
use local inference. Ollama is also the configured remote-provider fallback.
The initializer pulls the base model and creates the fine-tuned model tags from
`models/`; those model files require Git LFS. Building the gateway caches embedding
models and can require network access and substantial disk space.

Open [the demo](http://127.0.0.1:9006/ui/demo) or
[the technical workspace](http://127.0.0.1:9006/ui/technical).
`/ui` opens the technical workspace. Both use the same backend; the demo hides
technical details rather than enforcing different permissions.

The gateway listens on `127.0.0.1:9006`; AP uses host port `5002`. Ollama,
PostgreSQL, and Redis communicate on the Compose network. Inspect progress with:

```bash
docker compose logs -f gateway explanation_app
curl http://127.0.0.1:9006/v1/models
```

The optional legacy Mathe database is outside the default startup. Its dump is
not supplied in this checkout; see [Mathe preparation](docs/int_docs/mathe.md).
The AP database receives data through CSVs and does not require that dump.

## Components and Docker Compose wiring

[`docker-compose.yml`](docker-compose.yml) defines these services. Service names
are DNS names inside the Compose network; `localhost` inside a container refers
to that container, not to the host or another service.

| Service | Role and image | Address / storage |
| --- | --- | --- |
| `gateway` | Python FastAPI application, served by Uvicorn; built from the local `Dockerfile` or supplied as `ghcr.io/alecicciarelli/demo_gateway_provenance:latest` | Host `127.0.0.1:9006` → container port `9000`; source/UI bind mounts, dataset/index directories, `./logs`, and `./bucket` |
| `ollama` | Local model server and gateway fallback, `ollama/ollama` | Internal `http://ollama:11434`; model cache in `ollama_data` |
| `ollama-init` | One-shot initializer using the Ollama image; pulls `llama3:8b` and creates the NL/SQL fine-tuned tags from `models/` | Shares `ollama_data` and the `./models` mount; successful exit is expected |
| `explanation_app` | External AP Explanation service, `ghcr.io/datagems-eosc/datagems-eosc/ap-explanation:v1.1.1`; executes SQL and computes provenance/probability outputs | Gateway uses `http://explanation_app:5000`; host port `5002` maps to `5000`; `./bucket` is mounted at `/mnt/s3` |
| `explanation-postgres` | AP's dedicated PostgreSQL 17 / ProvSQL 1.12.0 database, `ghcr.io/datagems-eosc/postgres-provsql:17-v1.12.0` | Internal port `5432`; database `mathe`; persistent volume `explanation_postgres_1_12_data`; default memory limit `2g` |
| `redis` | AP's Celery broker and result backend, `redis:7-alpine` | Internal `redis://redis:6379/0`; no persistent volume configured |
| `postgres-provsql` | Optional legacy Mathe database, `inriavalda/provsql:1.12.0`; enabled only with profile `legacy-mathe` | Separate volume `wp4_poc_postgres_data`; requires an external `MATHE_SQL_DUMP` |

The gateway waits for Ollama to start, `ollama-init` to finish successfully, and
AP to start. AP waits for healthy PostgreSQL and Redis. Its own readiness is not
health-checked by Compose: a started container alone does not establish that an
end-to-end query will succeed. `start.sh` also checks Ollama's `/api/tags` before
launching `uvicorn gateway:app --host 0.0.0.0 --port 9000`.

The gateway writes evidence to `/shared_bucket`, which is the same host
`./bucket` that AP sees at `/mnt/s3`. AP payloads identify these files with
`s3:/<filename>` URLs; this deployment uses the shared directory, not an AWS S3
upload. Both services must see the same files. Evidence is replaced between
runs; named database/model volumes persist across ordinary container restarts.

Useful operations from the repository root:

```bash
docker compose ps -a
docker compose logs --tail=100 gateway ollama-init explanation_app explanation-postgres redis
docker compose up -d --no-deps gateway  # When dependencies are already running.
docker compose restart gateway        # Reload changes to bind-mounted Python files.
docker compose up -d --build gateway  # Rebuild after Dockerfile/dependency changes.
docker compose stop                  # Stop services while retaining their data.
```

The default startup uses CPU inference; GPU reservations are commented out.
Embedding models are downloaded during the gateway build and loaded offline at
runtime. Python dependencies are listed in [`requirements.txt`](requirements.txt):
FastAPI/Pydantic/Uvicorn handle HTTP and validation, `requests` handles outgoing
HTTP calls, SQLGlot parses and rewrites SQL, and FAISS plus embedding libraries
provide retrieval. CSV files and schema profiles supply the source data; Redis
and AP's database do not replace the gateway's dataset files.

## FastAPI application and request lifecycle

The application is `app = FastAPI()` in [`gateway.py`](gateway.py). The same
process serves the HTML/JavaScript UI and JSON APIs. Pydantic request models
(`UiPlanRequest`, `UiRunRequest`, `ChatCompletionRequest`, and
`ProvenanceExplainRequest`) describe incoming bodies. Inspect the running
application's [Swagger UI](http://127.0.0.1:9006/docs),
[ReDoc](http://127.0.0.1:9006/redoc), or
[OpenAPI schema](http://127.0.0.1:9006/openapi.json) for generated field schemas.

Routes use synchronous Python handlers and blocking `requests` calls. FastAPI
runs ordinary synchronous handlers in its thread pool; browser streaming uses
worker threads and queues to forward progress while model/service calls block.
The startup command runs one Uvicorn process. The shared-bucket lock is local to
that process, so multiple workers/replicas sharing a bucket are not isolated.

A browser request follows this sequence:

1. `/ui/plan` resolves SQL or translates natural language, builds table tasks,
   and returns pipeline recommendations. It does not execute the query.
2. The client sends the returned SQL and plan to `/ui/run` or `/ui/run/stream`,
   with its per-table choices and source restrictions.
3. The gateway executes a SQL reference through AP, then acquires the selected
   evidence using source rows, RAG, or generation.
4. It exports evidence and any semantic mapping CSVs to the shared bucket,
   submits an analytical-pattern JSON request to AP, and polls for completion.
5. It returns answers, provenance/source annotations, comparison, timing,
   per-leaf diagnostics, and any errors.

No gateway authentication or authorization middleware is configured. The optional
`Authorization` header accepted by the chat/provenance routes is not validated
or forwarded as the model credential. Outgoing model authentication uses
`LLM_API_KEY`. The gateway is bound to host loopback, whereas AP's `5002` mapping
does not specify a loopback address. Demo and technical views share access to the
same backend; source-availability controls apply only to the current run.

## Run a query in the browser

1. Select a dataset and enter SQL or a natural-language question. Automatic
   detection is available; choose the input format explicitly when needed.
2. Prepare the plan. Natural language is translated using the dataset schema
   and configured gateway model. Inspect the resulting SQL before execution.
3. Review the recommended pipeline on each table card, change any choice if
   needed, and run the selection.
4. Compare the selected answer with the SQL reference, inspect provenance, and
   follow source links to the contributing tuples. The technical view also
   exposes prompts, retrieval context, matching assessments, and execution traces.

Each table card includes a recommendation and its reason. The gateway recommends
SQL when the source CSV is readable and has the required columns and row
identifiers; it recommends LLM internal when source data is missing, incomplete,
unreadable, or marked unavailable for the run. These checks establish source
structure, not factual completeness. Header-only tables and queries with no
matching rows remain SQL cases. RAG stays available as a manual selection;
automatic document routing, uploads, and web search are deferred.

The UI preselects recommendations and lets users restore them after an override.
Temporarily blocking a source selects LLM internal; restoring access restores the
previous choice. `/ui/plan` includes `pipeline_recommendation` on each table task.
Both execution endpoints preserve explicit choices and use current recommendations
for omitted choices. Completed run plans retain recommendations alongside the
executed pipeline choices.

The SQL reference runs first over permitted original source CSVs through AP,
without RAG or semantic rewriting. Selected evidence is then staged separately
and executed through AP. Comparison checks complete typed values and duplicate
counts, ignoring row order and provenance IDs. An unavailable/failed reference
or selected execution is not reported as a successful comparison. A LIMIT without
unique ordering can produce different valid subsets.

## What each pipeline does

| Pipeline | Evidence prepared by the gateway | SQL filtering and execution |
| --- | --- | --- |
| SQL table | Every cached source row, with required columns and stable identities | AP evaluates the complete query; no local SQL predicate evaluator or pushdown. |
| RAG | FAISS retrieval followed by validated model copying of source rows | Ordinary extraction leaves predicates to AP. |
| RAG with pushdown | Predicates guide retrieval and model selection | Model selection is heuristic; AP still executes the complete query. |
| Iterative RAG | Join-guided retrieval and extraction with inherited bindings | Predicates guide prompts; AP executes the final query. |
| LLM internal | Generated records with per-row confidence assessment | Browser leaves become CSV evidence for AP; they are not verified source facts. |

Enabling iterative RAG on any browser leaf switches the entire query to iterative
RAG, overriding other pipeline choices. Each table is visited once. Other mixed
runs can pass records from completed, directly joined leaves to later leaves.
There is no automatic lookup of extra source facts to enrich generated records.

SQL leaves export unfiltered rows with `pushdown: false`. Consequently semantic
matching can see more candidates than a locally filtered implementation. Planner
columns include predicate and join columns so AP can evaluate the final query.
An explicit leaf SQL string is descriptive metadata; only the complete run SQL
is executed by AP.

Joins involving generated tables automatically use semantic relationship mappings
when original identifiers cannot be trusted. Trusted source-backed equality joins
are retained. The default sparse block matcher records explicit assessments;
only accepted `match` relationships enter mapping CSVs with weight 0.9.
`uncertain` and `unmatch` remain audit-only. These weights and model self-assessments
are estimates, not calibrated factual probabilities. Unsupported rewrites fail
explicitly; see [semantic matching](docs/int_docs/semantic_matching.md).

## Retrieval and batching

RAG searches the shared FAISS index progressively, starting at
`RETRIEVER_CANDIDATE_K` (Compose default 10) and doubling top-k. It accumulates
qualifying deduplicated source rows before calling the model. Search stops on
exhaustion, no new documents/rows, a below-threshold score, the discovery budget,
or the round cap. The minimum relevance is `RETRIEVER_MIN_SIMILARITY` (0.3).
Normal and iterative RAG do not expand linked-row metadata into source context.
An index is loaded or built lazily when retrieval first needs it; SQL-table runs
do not build a FAISS index.

`rag_batching.py` remains active: it measures prompt size, reserves output space,
and splits evidence across model calls without discarding target/support pairs.
Returned rows are validated, deduplicated, and merged in source order. Exact
source values and identifiers are required. This validates copying, not retrieval
completeness. Aggregates over incomplete RAG evidence can be wrong.

| Setting | Purpose / default |
| --- | --- |
| `OLLAMA_NUM_CTX` | Ollama context window, 8192 |
| `RAG_CONTEXT_TOKENS` | Remote RAG window; falls back to `MATCH_CONTEXT_TOKENS`, then Ollama window |
| `MATCH_CONTEXT_TOKENS` | Remote semantic matching window; falls back to Ollama window |
| `LLM_MAX_TOKENS` | Output ceiling, 8192; RAG and automatic matching reserve at most a quarter of the context |
| `RAG_PROMPT_RESERVE_TOKENS` | Prompt wrapping/retry reserve, 1024 |
| `RAG_TOKENIZER_PATH` | Optional local tokenizer; otherwise UTF-8 byte estimates |
| `RETRIEVER_CONTEXT_WINDOWS` | Discovery budget multiplier, 1 |
| `RETRIEVER_NO_NEW_ROWS_PATIENCE` | Search rounds without new usable rows, 2 |
| `RETRIEVER_MAX_ROUNDS` | Search round cap, 10 |
| `MATCH_MODE`, `MATCH_BLOCK_ROWS` | Matching mode `block`, at most 8 rows per side before splitting |

Use context sizes supported by the deployed server. Explicit output exhaustion
splits RAG batches; a single row that still cannot fit fails. Matching also splits
on actual output exhaustion. Increasing a model window does not establish accuracy.

## Source availability and provenance

Mark **Source data unavailable** on a table card to block stored evidence for
that run. The UI selects LLM internal; the backend rejects SQL/RAG for that table
and excludes it from other leaves' retrieval. The reference reports unavailable
if the query needs a blocked source. Iterative RAG cannot be combined with these
restrictions. A new plan resets the setting. API callers use `unavailable_tables`
on `/ui/run` or `/ui/run/stream`.

Restrictions govern run evidence, not chat or standalone source-browser access.
Source files remain unchanged. See the [Monaco scenario](demos/scenarios/README.md).

Source IDs survive staging and connect result derivations with source/generated
rows. SQL inputs have probability 1; RAG uses valid relevance scores; generated
rows use individual high/medium/low assessments (defaults 0.9/0.6/0.3). Unknown
input probabilities disable request-wide probability computation. AP combines
provenance derivations and returns result probabilities; the gateway does not
calculate them itself. Generated provenance identifies generated records, not
external factual citations. The shared bucket is overwritten between runs and
serialized by a process-wide lock; copy artifacts out for permanent storage.

## API behavior

Use `Content-Type: application/json` for POST bodies and pass `dataset`
explicitly for reproducible requests; otherwise the configured default is used
(`tpch` by code default).

| Method and route | Request / response |
| --- | --- |
| `GET /v1/models` | Available model/pipeline IDs in an OpenAI-style `data` list; a discovery check, not a model/AP health check |
| `POST /ui/plan` | SQL or question → resolved SQL, `query_resolution`, and table-task `plan` |
| `POST /ui/run` | Prepared SQL/plan plus execution choices → one JSON result |
| `POST /ui/run/stream` | Same body as `/ui/run` → newline-delimited JSON progress and final result |
| `POST /v1/chat/completions` | Model ID and messages → OpenAI-style completion, with mode-specific behavior below |
| `POST /v1/provenance/explain` | Question and JSON-encoded answer/provenance → resolved original rows, formulae, validation diagnostics, and optional model explanation |
| `GET /ui/data/source-table` | Query parameters `dataset`, `table`, optional `row_id` and zero-based `page`; returns `rows`, `total`, `page`, and `page_size` (100) |
| `GET /ui/csv` | HTML inspection of the current shared bucket |
| `GET /debug/ui` | HTML inspection of the last stored chat/provenance debug state; not a per-user run archive |

### Plan and execute a query

`POST /ui/plan` accepts `question`, optional explicit `sql`, `dataset`, and
`input_type` (`auto`, `sql`, or `nl`). A nonempty explicit SQL value takes
precedence. The response includes `sql`, `plan`, and `query_resolution`.
Execution endpoints use that SQL and do not translate it again. Generated queries
are validated as one flat SELECT over known dataset tables and columns; CTEs,
subqueries, set operations, and self joins are unsupported by the translator.

For example, prepare a source-only query without invoking NL-to-SQL:

```bash
curl --fail-with-body http://127.0.0.1:9006/ui/plan \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"tpch","input_type":"sql",
       "sql":"SELECT n.n_name FROM nation n ORDER BY n.n_name LIMIT 5"}'
```

For natural-language input, send `question` and `input_type: "nl"`, for example
`{"dataset":"relf1","question":"Show me five driver surnames","input_type":"nl"}`.
Review the resolved SQL before execution.

`UiRunRequest` has these fields:

| Field | Required / default | Meaning |
| --- | --- | --- |
| `question` | Required string | Original question; also the fallback SQL text when `sql` is empty |
| `sql` | Required string | Prepared query; execution does not translate it again |
| `plan` | Required object | Returned plan, including `leaf_tasks`; prepare again after changing the query |
| `dataset` | Optional | Use the same dataset as planning |
| `leaf_pipeline_choices` | `{}` | Table name → pipeline ID, e.g. `{"nation":"sql-table"}`; omitted choices use current recommendations |
| `leaf_pipeline_options` | `{}` | Table name → `{"pushdown":false,"iterative":false}`; these flags specialize a `rag` choice |
| `unavailable_tables` | `[]` | Source tables blocked for this execution; their selected pipeline must be `llm-internal` |
| `semantic_matching` | `false` | Explicit semantic matching request; joins involving generated tables can activate matching automatically |
| `temperature` | `0.0` | Generation temperature; does not change deterministic source-table execution |

The following Python `requests` example plans and executes the same query. Run
it with project dependencies installed and the services running. The saved
request can also be used with the streaming endpoint.

```python
import json
from pathlib import Path
import requests

base = "http://127.0.0.1:9006"
sql = "SELECT n.n_name FROM nation n ORDER BY n.n_name LIMIT 5"
response = requests.post(
    f"{base}/ui/plan",
    json={"dataset": "tpch", "sql": sql, "input_type": "sql"},
    timeout=(10, 300),
)
response.raise_for_status()
prepared = response.json()
payload = {
    "question": sql,
    "sql": prepared["sql"],
    "dataset": prepared["dataset"],
    "plan": prepared["plan"],
    "leaf_pipeline_choices": {"nation": "sql-table"},
}
Path("run_request.json").write_text(json.dumps(payload), encoding="utf-8")
response = requests.post(f"{base}/ui/run", json=payload, timeout=(10, 900))
response.raise_for_status()
result = response.json()
if result.get("errors"):
    raise RuntimeError(result["errors"])
print(json.dumps({key: result[key] for key in ("answer", "comparison", "execution_metrics")}, indent=2))
```

The example's timeout tuples are client-side connect/read limits, not whole-query
deadlines. A successful response includes `answer`, `plan`, `leaf_outputs`,
`rows_by_id`, `pipeline_choices`, `annotations`, `explanations`,
`semantic_matching`, `comparison`, `execution_metrics`, and `errors`.
`comparison.status` is `complete` or `unavailable`; inspect its `reference`
status/error as well as `answers_equal`, shared/missing/extra counts when present.
Selected execution timings exclude the preceding SQL reference execution.

### Browser progress streaming

As an alternative to the synchronous execution above, submit its saved body to:

```bash
curl --no-buffer --fail-with-body http://127.0.0.1:9006/ui/run/stream \
  -H 'Content-Type: application/json' \
  --data-binary @run_request.json
```

This starts a new execution. The response is `application/x-ndjson`, with one JSON
object per line, not SSE. Events have a `type` and event-specific fields:
`start`, `reference_start`, `reference_done`, `leaf_start`, `leaf_context`,
`leaf_done`, model/matching progress, `csv_done`, `ap_explanation_done`,
`answer_done`, and finally `complete` with a `result` object. An `error` event
can be followed by `complete` containing diagnostics; `fatal_error` terminates
the run without a successful final result. Iterative execution can emit
`heartbeat` events during long stages. Read incrementally and check both error
events and `complete.result.errors`; HTTP 200 alone does not establish success.

### OpenAI-compatible chat and provenance explanation

Chat accepts the same input-format selector, but finalization depends on the mode:

| `/v1/chat/completions` model | Result |
| --- | --- |
| `rag`, `rag-pushdown` | Extraction trace, without final AP execution |
| `rag-explanation`, `rag-iterative` | Extraction followed by AP execution |
| `sql-table` | Source CSVs executed through AP |
| `llm-internal` | Direct generated answer and assessment |
| Base/fine-tuned model IDs | Direct model baseline |

`planner-only` and `planner-first` remain aliases for `rag`;
`iterative-join-aware` aliases `rag-iterative`. Derived modes may be accepted
without appearing in `/v1/models`.

Chat requires `model` and `messages` (objects with string `role` and `content`),
and accepts `dataset`, `input_type`, `temperature`, and `stream`. The last user
message supplies the query. The current handler returns one JSON completion
even when `stream: true` is supplied; use `/ui/run/stream` for browser progress.
Extra compatibility fields are accepted but are not generally implemented.
The response contains `choices[0].message.content`, `query_resolution`, and
placeholder zero-valued token `usage`, not measured token accounting.

```bash
curl http://127.0.0.1:9006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sql-table","dataset":"tpch","input_type":"sql",
       "messages":[{"role":"user","content":"SELECT n.n_name FROM nation n"}]}'
```

See [NL-to-SQL examples](docs/int_docs/nl_to_sql.md) for natural-language requests.

`POST /v1/provenance/explain` requires `question` and `answer_json`; the latter
is a **JSON string**, not an array-valued body field. Its decoded value must be
an array of objects with exactly `result` and `provenance`, for example
`[{"result":{"name":"example"},"provenance":[["source-row-id"]]}]`.
Each inner list is a witness containing string row IDs. Optional fields are
`dataset`, `model`, and `temperature`. This route resolves original dataset IDs;
it is separate from AP execution and does not resolve a generated run snapshot.
Inspect `missing_ids` and `validation_errors` even on HTTP 200. Its optional
natural-language explanation uses Ollama directly, with `OLLAMA_MODEL_EXPLAIN`
(code default `deepseek-r1:70b`), which `ollama-init` does not install.

## Outgoing APIs and AP Explanation requests

| Caller → service | HTTP request and configuration |
| --- | --- |
| Gateway → OpenAI-compatible model | `POST ${LLM_API_BASE}/chat/completions`; JSON `model`, `messages`, `temperature` where supported, `max_tokens`, and `stream`; optional Bearer header from `LLM_API_KEY` |
| Gateway → Ollama | `POST ${OLLAMA_HOST}/api/generate`; JSON `model`, `prompt`, `stream:false`, and `options` containing `temperature`, `num_ctx`, and `num_predict` |
| Gateway → AP | `POST ${EXPLANATION_URL}${EXPLANATION_ENDPOINT}?probability=true` (or `false`); analytical-pattern graph JSON, not the gateway's plan or a multipart CSV upload |
| Gateway → AP task status | `GET ${EXPLANATION_URL}/api/v1/aps/explanation/{task_id}` until terminal status or polling timeout |

Set `LLM_API_BASE` to the provider's API root, including `/v1` if required;
the gateway appends `/chat/completions`. `LLM_API_MODEL` selects the remote model,
with comma-separated `LLM_API_MODEL_ALIASES` tried on unsuccessful HTTP responses.
`LLM_TIMEOUT` defaults to 200 seconds for outgoing gateway model calls.
Compose defaults `LLM_SSL_VERIFY` to `false` (the Python code alone defaults to
`true`); set it explicitly for the endpoint's certificate setup. AP receives its
own model settings from Compose and can use `EXPLANATION_LLM_API_MODEL` as an
override. The gateway's Ollama fallback does not configure AP's model client.

[`create_ap_template.py`](create_ap_template.py) builds AP's graph with
`Analytical_Pattern`, `Provenance_SQL_Operator` (containing the SQL), `CsvSet`,
and `CSV` nodes. Edges connect the pattern to the operator, the CSV set to the
operator, and the set to each file. CSV nodes contain `contentUrl: "s3:/name.csv"`
and, when applicable, `probabilityColumn`. Generate a request for an **already
staged** file from the repository root:

```bash
python create_ap_template.py > ap_request.json
```

That script's example references `customer.csv` and `nation.csv`; it does not
stage them. For other queries/files call `build_ap_csv_template()` with the
corresponding SQL, filenames, delimiter, and optional probability-column map.
Only submit after the named files are present in the shared bucket:

```bash
curl --fail-with-body 'http://127.0.0.1:5002/api/v1/aps/explanation?probability=true' \
  -H 'Content-Type: application/json' --data-binary @ap_request.json
# If the response contains task_id (or id), poll that identifier:
curl --fail-with-body http://127.0.0.1:5002/api/v1/aps/explanation/REPLACE_WITH_TASK_ID
```

[`ExplanationClient`](explanation_client.py) accepts POST status 200, 201, or
202. A response containing `task_id` or `id` starts polling; otherwise the JSON
is returned directly. Polls must return HTTP 200. `success`, `completed`, and
`done` are successful terminal statuses; `failure`, `failed`, `error`, and
`revoked` raise errors. Browser answer extraction reads `result.derivations`.
The client normalizes CSV table names for AP while preserving SQL aliases.

`EXPLANATION_REQUEST_TIMEOUT` is 300 seconds in Compose: the POST has that
request timeout, then polling has a separate deadline of the same duration.
The default poll interval is 2 seconds. Polling timeout includes the task ID
and last status and **does not cancel the AP task**. Before resubmitting,
inspect the existing task; do not overwrite its bucket files while it may still
be using them. `ExplanationClient` supports an optional Bearer token, but the
gateway's current client construction does not pass one.

## Error handling and troubleshooting

| Where | Observable behavior | What to inspect |
| --- | --- | --- |
| Request-body/query-parameter validation | FastAPI HTTP 422 with structured `detail` entries | Required fields, JSON types, and the generated OpenAPI schema |
| Empty/invalid input or unsupported pipeline/restriction | HTTP 400 with `{"detail":"..."}` on explicit validation paths | Input format, returned plan, pipeline IDs, blocked tables, and unsupported SQL constructs |
| NL-to-SQL provider failure | HTTP 502 after applicable gateway fallback fails | Model endpoint/key/model configuration and model/fallback logs |
| Missing UI asset, source table, or source tuple | HTTP 404 | Checkout files, dataset mounts, table name, and original row ID |
| Unhandled planning/execution failure | HTTP 500 on the corresponding non-streaming route | Container traceback and JSONL gateway events; not every SQL parse error is mapped to HTTP 400 |
| SQL reference failure/unavailable source | Run may still return HTTP 200; `comparison.status` is `unavailable`, with `comparison.reference.status` `failed` or `unavailable` | Reference error and source restrictions; selected execution can proceed independently |
| Selected AP/matching finalization failure | `/ui/run` can return HTTP 200 with `errors` containing `ap-explanation: ...`; comparison is unavailable | `errors`, `leaf_outputs`, AP task status, and service logs; an empty answer alone is not proof of no matching data |
| Failure after streaming headers were sent | NDJSON `error` or `fatal_error`; HTTP status remains 200 | Consume the whole stream and inspect final diagnostics, not only the HTTP status |
| Standalone provenance explanation failure | Missing IDs or model errors can appear in `missing_ids` / `validation_errors` on HTTP 200 | Original row IDs and availability of the selected Ollama explainer model |

For remote model failures, the gateway opens a process-wide circuit breaker
(`LLM_CIRCUIT_BREAKER_SECONDS`, default 300) and uses the configured Ollama
fallback when enabled. Subsequent requests skip the remote attempt until the
breaker expires. Compose enables fallback to `llama3:8b`. If both providers
fail, diagnostics include both failures. Generation/output-limit failures are
handled separately from endpoint outages: RAG/matching can split oversized
batches, and irreducible failures remain visible. A fallback with a smaller
context window can require rerunning with the Ollama provider to rebuild batches.
These are per-call limits and recovery paths, not a whole-query timeout or an
unlimited retry policy. There is no automatic AP POST resubmission.

For a startup or execution problem:

1. Run `docker compose ps -a` and inspect `ollama-init` logs. The gateway cannot
   start through normal Compose dependency ordering until initialization succeeds.
2. Read gateway/AP logs with the commands above. Gateway events are also written
   to `./logs/provsql_gateway_logs.jsonl` by default, including model failures,
   fallback transitions, AP requests, and UI errors.
3. Check `GET /v1/models` for gateway responsiveness; then use a small SQL-table
   query to exercise shared-file staging, AP, PostgreSQL, and result polling.
   Test RAG/model-backed paths separately.
4. For missing CSVs, verify dataset mounts and the shared bucket's two container
   paths. For offline embedding-load errors, rebuild the image with the required
   model cached. For AP failures, inspect `explanation_app`, `redis`, and
   `explanation-postgres` logs and retain the task ID.
5. Preserve responses and bucket artifacts before another run replaces them.
   Requests and diagnostics can contain source data, prompts, and model outputs.

## Code and documentation map

| File | Responsibility |
| --- | --- |
| `gateway.py` | Routes, dataset runtime, retrieval, leaf dispatch, staging and AP orchestration |
| `nl_to_sql.py`, `planner.py` | Input resolution and table-task planning |
| `pipeline_recommender.py` | Source availability and column checks for per-table pipeline recommendations |
| `rag_batching.py`, `prompt.py` | Model budgets, evidence batches and extraction prompts |
| `iterative_join_pipeline.py` | Join-guided RAG ordering and bindings |
| `semantic_join_pipeline.py` | Semantic join preparation and SQL rewriting |
| `semantic_block_matching.py`, `semantic_matching.py` | Relationship matching, assessments and audits |
| `json_to_csv.py`, `row_probability.py` | Evidence export and source probability policy |
| `explanation_client.py`, `explanation_pipeline.py` | AP submission, polling and result rendering |
| `result_comparison.py` | Typed, duplicate-aware answer comparison |
| `ui/` | Shared browser controller and demo/technical views |

Start with the [current execution contract](docs/int_docs/pipeline_behavior.md).
Other guides cover [semantic matching](docs/int_docs/semantic_matching.md),
[probabilities](docs/int_docs/explanation_probability.md),
[source navigation](docs/int_docs/source_tuple_navigation.md),
[RAG planning](docs/int_docs/planner_first.md),
[internal knowledge](docs/int_docs/internal_knowledge_logic_and_results.md),
and [Mathe](docs/int_docs/mathe.md).
[Historical implementation notes](docs/int_docs/uncommitted_changes.md) and
[the paper draft](paper/README.md) retain earlier experiments; they do not override
the current execution contract. The main [LaTeX document](docs/demo_gateway_documentation.tex)
is accompanied by a [PDF](docs/demo_gateway_documentation.pdf).

## Verification

With project dependencies installed in `.venv`, run from the repository root:

```bash
.venv/bin/python -m unittest discover -p 'test_*.py'
```

Check pipeline recommendations and overrides in the shared UI controller with
`gjs tests/ui_pipeline_recommendations.js` (requires GJS).

These tests use local fixtures and mocked service/model calls. Some semantic SQL
rewrite tests use SQLite only as a test fixture; production SQL execution uses
AP. They do not establish live model quality, running AP behavior, or deployment
health. See [the maintenance review](docs/system_review.md) for findings
and verification scope.
