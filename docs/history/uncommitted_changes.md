# Uncommitted changes: design and implementation

> Historical implementation log. For the current execution contract, including
> service-only SQL, match-only mappings, source restrictions and SQL reference
> comparison, read [pipeline behavior](../guides/pipeline_behavior.md) and
> [the maintenance review](../system_review.md). Earlier policies below describe
> their original implementation period.

Cumulative implementation notes, updated on 2026-10-01. The earlier probability
and infrastructure work is retained below alongside the newer semantic matching
and generation changes. The [original September summary](#original-september-summary-preserved)
is preserved at the end, including its historical verification state. Some work
has since entered `HEAD`; historical references are not a current Git inventory.
Linked topic guides provide additional operational details.

## Probability logic and explanation infrastructure

The probability pipeline predates semantic matching. Its design separates input
confidence from relational provenance: the gateway assigns estimates to source
rows, while AP/ProvSQL computes each answer's probability from its derivations.
The gateway does not multiply probabilities or combine alternative witnesses
itself. Original retrieval evidence and LLM assessments remain in annotations.

### Resolve probabilities per source row

`src/gateway_provenance/explanation/row_probability.py::resolve_row_probabilities` keys evidence by table and row
identity, so equal labels in different tables do not merge. The policy is:

| Input | Probability | Rationale and limits |
| --- | --- | --- |
| SQL-table execution | 1 | Deterministic execution against the selected data; not a claim that the underlying real-world fact is certain. |
| Retrieved row | Minimum of its relevance scores, provided all are valid | A conservative estimate across occurrences; relevance is not calibrated factual correctness. |
| Internal-LLM row | Its own assessment: high 0.9, medium 0.6, low 0.3 | The block assessment does not set individual row probabilities. |
| Missing or invalid evidence | Unknown | No replacement confidence is invented. |
| Later semantic bridge | Match 0.9, uncertain 0.3 | Adds relationship uncertainty alongside source-row uncertainty; no-match pairs are excluded. |

`LLM_PROBABILITY_HIGH`, `LLM_PROBABILITY_MEDIUM`, and `LLM_PROBABILITY_LOW`
override the LLM defaults. Values must be finite and in [0, 1]. Boolean,
nonnumeric, nonfinite, and out-of-range evidence is invalid. Multiple valid
assessments/scores use the minimum; any invalid occurrence makes the row unknown.
Repeated identities across leaves also merge by minimum, with unknown taking
precedence. Mixed evidence sources are labeled `mixed_pipeline`.

### Export probabilities without changing query data

`src/gateway_provenance/explanation/json_to_csv.py::planner_result_to_csv_files` resolves confidence before removing
duplicate row IDs from CSV output. This preserves the conservative estimate even
when only the first occurrence's values are exported. The function still returns
filenames; an optional `probability_metadata` dictionary carries:

- `source_probabilities` and `missing_probabilities` for diagnostics;
- `compute_probability` for the request-wide decision;
- `probability_columns` mapping CSV filenames to the custom column;
- `csv_columns` containing data columns without probability metadata;
- the newer `source_backed_columns` used by the semantic join skip check.

When all input probabilities are known, tables requiring custom estimates gain
`__probability`. Pure SQL tables need no extra column and use the service default
of 1. A source column already named `__probability` causes an explicit collision
error. `src/gateway_provenance/explanation/create_ap_template.py` sets `properties.probabilityColumn` on the relevant
CSV nodes. Its `CsvSet` label and outgoing `containedIn` edges follow the service
contract.

`protect_probability_projection` expands SELECT wildcards against exported data
columns so metadata does not alter answer columns or DISTINCT semantics.
COUNT(*) is unchanged; unresolved wildcards fail explicitly.

### Unknown inputs, submission, and returned values

If any exported source row has unknown probability, the source export omits custom
probability columns and the whole AP request uses `probability=false`.
Explanations still run. This avoids sending null probabilities, which the service
historically treated as 1. Failed confidence assessment preserves generated rows
with unknown confidence. A later semantic bridge can still carry its fixed
probability column, but it does not re-enable a disabled request.

The explanation client submits `/api/v1/aps/explanation` and polls the returned
task. The gateway reads `result.derivations[].probability` and preserves it in the
answer. UI and Markdown distinguish disabled computation from a service response
that omitted probability, using a supplied unavailable reason where present.
Request logging records the AP JSON, method, endpoint, and probability parameter
without authorization headers.

### Database design and historical probability investigation

The dedicated `explanation-postgres` service and its
`explanation_postgres_1_12_data` volume isolate explanation workloads from the
legacy database and volume. ProvSQL 1.12.0 supplies the five-argument
`create_provenance_mapping` function required by the service. The separate
database is not a migration of custom legacy tables; CSV inputs are seeded per
request.

The September investigation used official AP v1.1.0. Ordinary Jeddah JOIN results
returned null although probability computation produced 0.7192952632904053:
the probability query and semiring query assigned different answer UUIDs, so the
service's merge discarded the computed value. A diagnostic projection of `x.*`
alongside `probability_evaluate(provenance())` aligned those identities. DISTINCT
was a diagnostic comparison, not a gateway workaround, because it changes SQL
semantics. Two independent witnesses with probabilities 0.7 and 0.8 produced
`1 - (1 - 0.7) * (1 - 0.8) = 0.94` in the historical DISTINCT test.

The local diagnostic image patch was removed. At restoration time, Compose
references official AP v1.1.1 and explanation PostgreSQL/ProvSQL 17-v1.12.0; the
legacy service now references ProvSQL 1.12.0 as well. The September observations
are historical evidence, not a fresh verification of those current images.
[Explanation probabilities](../guides/explanation_probability.md) retains the detailed
requests, fingerprints, investigation, and smoke-test instructions.

## Purpose and execution flow

The main addition is an optional semantic join between extracted CSV rows.
Generated IDs identify local output positions; independently generated IDs do
not establish a factual relationship. The new mode compares descriptive
attributes, materializes retained pairs as a bridge table, and delegates SQL
execution and provenance calculation to the existing AP service.

```mermaid
flowchart TD
    A[UI request] --> B[Validate semantic SQL shape when enabled]
    B --> C[Execute leaf pipelines and export CSVs]
    C --> D{Semantic mode enabled?}
    D -- No --> J[Original query to AP]
    D -- Yes --> E{Both join IDs preserved from source?}
    E -- Yes --> J
    E -- No --> F[Compare descriptive row pairs]
    F --> G[Publish bridge CSV and rewrite SQL AST]
    G --> H[Rewritten query and three CSVs to AP]
    H --> I[Annotate answer with source and bridge provenance]
    J --> I
```

Ordinary AP execution remains the default. CSV export, matching, rewriting, and
AP execution share the existing bucket lock. The next run clears the bucket,
including matching audits; these artifacts are not permanent history.

## Component responsibilities

| Component | Implementation responsibility |
| --- | --- |
| `src/gateway_provenance/matching/semantic_match_prompt.py` | Versioned relationship instructions and candidate serialization; local IDs are excluded from evidence. |
| `src/gateway_provenance/matching/semantic_matching.py` | Standalone CSV validation, bounded all-pairs batching, provider adapters, decision validation/retries, cardinality policy, and audits. |
| `src/gateway_provenance/matching/semantic_join_pipeline.py` | Query validation, source-ID skip decision, descriptive fields, bridge publication, and SQLGlot AST rewriting. |
| `src/gateway_provenance/explanation/json_to_csv.py` | Existing row/probability export plus new `source_backed_columns` metadata. |
| `src/gateway_provenance/api/app.py` | Request option, leaf preparation, orchestration/events, probability transport, provenance annotations, bounded generation, and duplicate removal. |
| `ui/app.js`, `ui/index.html`, `ui/styles.css` | Execution selector, matching progress, retained-pair cards, diagnostic details, generation previews, and request errors. |
| `src/gateway_provenance/explanation/explanation_pipeline.py` | Uses a supplied probability-unavailable reason, falling back to the existing unknown-input explanation. |

See [Semantic matching](../guides/semantic_matching.md) for CLI and UI usage.

## Semantic join design

Both `/ui/run` and `/ui/run/stream` accept `semantic_matching: true`. Before
extraction, `_prepare_ui_semantic_tasks` requires a single SELECT over two
distinct base tables with one inner join. It adds available `name`, `location`,
and `*_name` fields to leaf projections. Export retains `<table>_rownum` so
mapping rows can refer to extracted rows independently of generated IDs.

`source_backed_columns` intersects verified columns across rows and leaves for
each table. SQL-table values qualify directly; retrieved values qualify only
when equal to the corresponding source-row value. Internal-LLM values never
qualify. Matching is skipped only if both equality columns have identifier-like
names, appear in this metadata, and exist in the exported CSV headers. No overlap
between ID values is required: an ordinary join may correctly return nothing.
This is a pipeline-metadata heuristic, not a general foreign-key proof.

Otherwise, `build_mapping` compares the Cartesian product of exported rows.
Defaults are 10,000 pairs, 5 pairs per request, and 24,000 prompt characters.
An oversized individual candidate fails instead of losing attributes through
truncation. The gateway excludes identifier/probability columns from descriptive
evidence and uses the generic relationship definition with `many_to_many`.
The standalone CLI accepts an explicit definition and defaults to `one_to_one`.

Each decision needs a known pair ID, `match`, `uncertain`, or `no_match`, and a
nonempty reason. Missing and duplicate decisions receive one individual retry;
all decisions for a duplicated ID are discarded before retrying. Invalid JSON,
invented IDs, or failed recovery abort the run. A mapping is published only after
the complete model run succeeds. `match` receives fixed probability 0.9,
`uncertain` receives 0.3, and `no_match` is excluded. Zero retained pairs produces
a valid header-only bridge.

The standalone one-to-one rule withholds all conflicting `match` edges across
batches; uncertain edges are exempt. Gateway many-to-many matching permits shared
entities and can multiply SQL join results. Matching probabilities are separate
from configurable internal-LLM confidence levels.

### SQL rewrite and provenance

For example, the selected predicate in:

```sql
SELECT c.name
FROM races r JOIN circuits c ON r.circuitId = c.circuitId
WHERE r.year = 2021
```

becomes this conceptual query before service-specific quoting and numeric casts:

```sql
SELECT c.name
FROM races r
JOIN races_circuits ON r.races_rownum = races_circuits."idA"
JOIN circuits c ON c.circuits_rownum = races_circuits."idB"
WHERE r.year = 2021
```

The bridge contains `idA`, `idB`, `races_circuits_rownum`, and `__probability`.
SQLGlot replaces exactly one qualified cross-table equality while preserving
other conjunctive ON conditions, filters, projections, grouping, ordering, and
limits. SELECT * is restricted to the original tables; probability projection
protection excludes metadata columns. COUNT(*) remains unchanged. Outer joins,
self-joins, CTEs/subqueries, composite joins, OR predicates, and relevant naming
collisions fail explicitly. The restricted scope keeps the transformation
inspectable without claiming support for arbitrary SQL.

AP receives the mapping probability through `probabilityColumn: __probability`.
Source-row probabilities still participate; unknown source probabilities still
disable computation under the existing policy. The gateway does not multiply
final probabilities locally. `_annotate_final_answer` adds mapping rows and their
probabilities to the result evidence. Page-zero aliases can resolve to retained
mapping rows; otherwise recognized bridge tokens retain their exact AP identity
instead of guessing a CSV row number. Only contributing tokens are attributed.

## Audit and UI behavior

Standalone runs save input hashes, selected fields, the effective definition,
pair-ID lookup, decisions, dispositions, and retained-pair attributes/reasons in
`audit.json`, plus exact prompt/response files and `matches.csv`. Gateway runs
also save `rewrite.json` under `semantic_audit_<run>` and publish the bridge at
the bucket root. Non-comma AP inputs are normalized into separate comma CSVs for
the matcher. Failed model runs retain diagnostics without publishing a partial
mapping or falling back to the original unrelated ID join.

Matching events expose start, prompts, responses, request counts, completion,
skip, failure, and final service SQL. Retries increase the total request count;
the percentage measures requests, not elapsed time. The UI shows retained records
side by side with decisions, reasons, probabilities, and mapping row IDs.
Expandable details contain model calls, rewritten SQL, and mapping CSV text.
These diagnostics survive later AP failures. HTTP errors expose FastAPI detail
strings or validation messages, and completed runs containing errors display Error.

The adapters have no browsing tools. Prompts permit supplied evidence and model
knowledge, but do not verify citations automatically. The generic relationship
definition is not derived from the SQL predicate, so inferred relationships may
differ from the intended join. Matching cannot recover rows omitted by extraction.
The mode remains experimental; unit tests do not establish factual accuracy.

## Bounded generation and internal knowledge

The gateway sends `LLM_MAX_TOKENS` (default 8192, minimum 1) as remote `max_tokens`
and Ollama `num_predict`. With a status callback, the remote adapter parses SSE
and emits `model_stream_start`, `model_stream_delta`, and `model_stream_end`.
Answer text and provider-exposed reasoning are separate channels; only answer
text enters JSON validation. A finish reason or `[DONE]` completes the stream;
premature termination fails, and the HTTP response is closed. Calls without a
callback and Ollama calls remain non-streaming. Semantic model calls currently
show complete prompts/responses rather than token deltas.

Remote `finish_reason: length` raises `GenerationLimitError`. Streaming answer
text is also checked for four exact repetitions of a block 128–2048 characters
long within the final 8192 characters, after at least 256 new characters between
checks. This detects sustained repetition, not arbitrary semantic duplication.
Non-streaming remote responses receive the finish-reason check; Ollama receives
the cap without these remote stream checks.

Generation-limit errors bypass endpoint circuit-breaker/fallback handling and
are retried by `_call_model_with_retry` with instructions to return each entity
once and close the array. Internal generation permits two attempts. Exhaustion
raises an explicit error without accepting a partial answer; the stream route
can emit `fatal_error` with `error_type: generation_limit`. Other endpoint errors
retain existing fallback/circuit-breaker behavior.

UI previews keep only the last 50,000 characters per channel, escape text, and
batch rendering through `requestAnimationFrame`. The backend still validates the
full completed answer. Confidence assessment has its own displayed stage.

The compact Formula 1/arXiv prompt asks for known entities satisfying all
constraints, null for unknown attributes, and no duplicates. Questions use the
table name directly; the prompt supplies domain context. Gateway plain-result
parsing validates rows, removes exact duplicate non-ID attribute objects, and
reassigns consecutive synthetic IDs before assessment, export, and matching.
This prevents identical generated facts from becoming independent evidence. It
does not merge near-duplicates. Raw output remains available. The evaluation
runner does not inherit this gateway-only deduplication step.

See [Execution contract](../guides/pipeline_behavior.md) for
assessment contracts and historical evaluation results.

## Configuration and supporting changes

- `.env.example` documents `LLM_TIMEOUT=200` and `LLM_MAX_TOKENS=8192` for the
  gateway. Compose forwards the cap and mounts all three semantic modules.
- `EXPLANATION_LLM_API_MODEL` independently selects the AP service model using
  the provider-qualified name required by its LiteLLM integration. Compose falls
  back to `LLM_API_MODEL` when the override is unset.
- The standalone matcher retains `LLM_CONNECT_TIMEOUT`/`LLM_READ_TIMEOUT` and
  does not implement the gateway's new streaming or token-cap behavior.
- `src/gateway_provenance/retrieval/embedding_strategies.py` normalizes device strings, passes the resolved device
  to both FlagEmbedding constructors, and enables FP16 only for CUDA. CPU
  selection no longer clears process-wide `CUDA_VISIBLE_DEVICES`. No GPU Compose
  override file is present in this snapshot.
- The official explanation image and separate explanation PostgreSQL service
  already exist in `HEAD`; they are not new changes here. There is no local
  probability image patch. See [Explanation probabilities](../guides/explanation_probability.md)
  for the existing policy and historical service diagnosis.
- `scripts/data/download_wikidata_movies.py` adds batched/cached extraction, relational CSVs,
  schema metadata/SQL, and deterministic row IDs. See
  [Wikidata Movies indexing](../guides/wikidata_movies_index.md) and
  [arXiv indexing](../guides/relarxiv_index.md) for index/build/serving details. `.gitignore`
  adds Wikidata index/checkpoint and download-cache exclusions. Dataset counts
  in those guides were not remeasured during this update.

## Verification

On 2026-10-01 this command passed **114 tests**:

```sh
.venv/bin/python -m unittest \
  test_explanation_client test_internal_knowledge test_leaf_validation \
  test_model_diagnostics test_planner test_probability_integration \
  test_prompt_pushdown test_wildcard_planning test_semantic_matching \
  test_semantic_join_pipeline test_iterative_join_pipeline
```

Coverage includes streaming and generation failures, row normalization, matching
retries/cardinality, source-ID skips, SQL rewriting with SQLite fixtures,
probability transport, provenance, planning, and retrieval contracts. Some gateway
tests load selected definitions through AST fixtures; this is not a full
application startup or browser test.

`git diff --check` passed. No live model calls, AP/ProvSQL smoke runs, Docker builds,
or dataset downloads were performed for this documentation update.
`tests/integration/explanation_probability_smoke.py` and `scripts/diagnostics/ap_request.py` provide
separate real-service checks. Saved `artifacts/test_bucket/` and `probability_test.json`
artifacts do not substitute for a fresh run. See the
[probability verification guide](../guides/explanation_probability.md#verification).

## Original September summary (preserved)

The text below restores the summary that preceded this documentation update.
It is historical: counts, image versions, missing-file references, and test
status describe that snapshot rather than the current tree. In particular, the
GPU override and local probability patch mentioned below are not present now;
the final patch reference was already inconsistent with the earlier removal
note. Current design and verification are documented above.

### Uncommitted changes summary

Snapshot reviewed on 2026-09-18, relative to `HEAD`. Before adding this summary,
there were 7 modified tracked files and 15 untracked files, with no staged changes.
The tracked diff contained 73 insertions and 18 deletions; that count excludes
untracked files.

### Explanation probabilities and Docker (updated 2026-09-21)

- `docker-compose.yml` uses the official, unmodified explanation v1.1.0 image.
  It connects the explanation
  service to a new `explanation-postgres` service using ProvSQL 1.12.0 and a
  separate persistent volume. The legacy database service and volume remain.
- The experimental local probability patch and its Docker build files have
  been removed; the explanation service has no local build configured.
- Compose forwards configurable LLM probability levels (defaults: high 0.9,
  medium 0.6, low 0.3) and mounts the probability, CSV, AP-template, explanation
  client, and explanation pipeline modules into the gateway.
- `src/gateway_provenance/explanation/create_ap_template.py` changes comments only, clarifying the exact `CsvSet`
  label and outgoing `containedIn` edges expected by the service.
- New `docs/explanation_probability.md` documents input policies, probability
  transport, unknown-input handling, wildcard expansion, database requirements,
  the probability investigation, and verification commands. These descriptions include
  existing application behavior; the corresponding application modules are not
  themselves modified in this snapshot.

### Embedding device selection

- `src/gateway_provenance/retrieval/embedding_strategies.py` normalizes the requested device, treats an empty
  value as `auto`, passes the resolved device explicitly to both FlagEmbedding
  constructors, and enables FP16 only for CUDA devices.
- CPU selection no longer clears the process-wide `CUDA_VISIBLE_DEVICES` value.
- New `docker-compose.gpu.yml` optionally reserves all NVIDIA GPUs for the
  gateway. Its usage requires a host configured with NVIDIA Container Toolkit.

### Internal knowledge and dataset documentation

- `src/gateway_provenance/llm/prompt_internal_knowledge.py` removes the instruction to generate sequential
  IDs from the Formula 1 and arXiv prompts. The TPC-H prompt is unchanged.
- `docs/guides/pipeline_behavior.md` explains response-local ID
  assignment and validation, plus separate block and row confidence assessments.
  The gateway and evaluation implementations described here are outside this diff.
- `docs/relarxiv_index.md` documents the existing UI dataset option, serving
  index directory, path overrides, and gateway recreation command. It distinguishes
  the build output directory from the default serving directory.

### Wikidata Movies tooling

- New `scripts/data/download_wikidata_movies.py` builds nine relational CSV tables from
  Wikidata Query Service, plus dataset/schema metadata, PostgreSQL schema SQL,
  and raw movie candidates. Defaults target up to 10,000 movies from 2000–2025.
  It includes batched queries, caching/retries, statement identifiers, and
  deterministic row IDs for provenance.
- New `docs/wikidata_movies_index.md` describes document generation, semantic-join
  textualization, BGE-M3 embeddings, CPU/GPU execution, checkpoints, and output
  artifacts. Its reported dataset counts were not independently verified during
  this summary. Gateway integration is documented as a separate step.
- `.gitignore` excludes Wikidata Movies FAISS index/checkpoint directories and
  the dataset's download cache.

### Added tests

All of these test files are currently untracked. Their presence describes
coverage, not a confirmed passing run:

| File | Coverage |
| --- | --- |
| `test_explanation_client.py` | Polling deadlines, explicit poll limits, and service failures |
| `test_internal_knowledge.py` | Dataset-specific prompts, generated IDs, assessment validation, and invalid results |
| `test_leaf_validation.py` | Required columns, source grounding, case handling, and explanation export |
| `test_model_diagnostics.py` | Fallback logging, circuit breaker behavior, HTTP errors, and key redaction |
| `test_planner.py` | Column resolution, predicate placement, aggregates, joins, and ambiguity |
| `test_probability_integration.py` | Probability policies, CSV/AP transport, duplicate rows, unknown inputs, wildcards, and UI forwarding |
| `test_prompt_pushdown.py` | Opt-in predicates, prompt context, continuation, and gateway routing |
| `test_wildcard_planning.py` | Wildcard planning and full-row preservation across pipelines |
| `tests/integration/explanation_probability_smoke.py` | Real explanation-service/ProvSQL joins, DISTINCT witnesses, boundary probabilities, empty results, and disabled computation |

### Validation and resumption

This summary was produced by inspecting Git status, the tracked diff, and the
untracked files. No tests, image builds, dataset downloads, or service changes
were run while preparing it.

`git diff --check` reports an existing extra blank line at the end of `.gitignore`
(line 41). It was left unchanged.

Run the added unit tests in the configured project environment:

```sh
.venv/bin/python -m unittest \
  test_explanation_client test_internal_knowledge test_leaf_validation \
  test_model_diagnostics test_planner test_probability_integration \
  test_prompt_pushdown test_wildcard_planning
```

For the image build and real-service smoke test, follow
[Explanation probabilities](../guides/explanation_probability.md#verification). The new
explanation database starts separately; it does not migrate custom tables from
the legacy database. The local image patch is tied to upstream v1.1.0 and needs
review when changing that base image.
