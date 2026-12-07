# Explanation probabilities

Current Compose configuration selects AP explanation v1.1.1. The service
failures and fingerprints below are historical observations against v1.1.0;
they have not been reverified against v1.1.1 in this documentation review.
See [Current pipeline behavior](pipeline_behavior.md) for current route semantics.

The gateway submits `POST /api/v1/aps/explanation?probability=true` and polls
`GET /api/v1/aps/explanation/{task_id}`. Each result's probability comes from
`result.derivations[].probability`; the gateway does not multiply contributing
row probabilities locally.

## Input policy

- Semantic matching retains only explicit `match` pairs, with fixed weight
  0.9. `unmatch` and `uncertain` decisions are audit-only; omitted pairs are
  unassessed, not inferred rejections. The mapping CSV supplies `__probability`
  to the service alongside source-row probabilities. This weight is assigned by
  the acceptance policy, not elicited separately for each match.
- SQL tables use the service default of 1, with no extra column.
- Retrieved rows use the minimum available relevance score for that row.
- Internal-LLM rows map their own self-assessment: high = 0.9, medium = 0.6,
  low = 0.3. The block assessment does not determine individual probabilities.
- Missing, nonnumeric, nonfinite, boolean, or out-of-range scores are unknown.
  Failed LLM assessment requests preserve generated rows with unknown confidence.

These inputs are estimates: retrieval relevance and LLM self-assessment are not
calibrated probabilities of factual correctness. Original assessments remain
available in pipeline annotations.

Configure the LLM mapping through `LLM_PROBABILITY_HIGH`,
`LLM_PROBABILITY_MEDIUM`, and `LLM_PROBABILITY_LOW`. Docker Compose forwards these
variables, with the defaults above. Mapping values must be finite and in [0, 1].

## CSV and AP transport

`planner_result_to_csv_files` continues returning filenames. Its optional
`probability_metadata` output dictionary carries the per-file probability-column
mapping, original column lists, source probabilities, missing probabilities, and
whether computation is enabled.

Custom probabilities are exported as `__probability`, matching the requested
AP contract, and each corresponding CSV
node sets `properties.probabilityColumn` to that name. A collision with an
existing data column raises an error. Duplicate row identifiers within a table
use the minimum probability across occurrences; any unknown occurrence makes
that row unknown. CSV row order and existing identifier behavior are preserved.

Before submission, SELECT wildcards are expanded against exported data columns
so the added probability column does not change the result or DISTINCT semantics.
COUNT(*) is unchanged. Queries whose wildcard cannot be resolved fail explicitly.

Every gateway submission records an `ap_explanation_request` event in
`logs/provsql_gateway_logs.jsonl` (or `GATEWAY_LOG_PATH`). It contains the exact
AP JSON sent, endpoint, HTTP method, and `probability` query parameter. The client
also emits this event through its Python INFO logger. Authorization headers are
excluded. UUIDs are generated per request; SQL retains the gateway's existing
CSV compatibility quoting and numeric casts.

### Jeddah diagnosis, 2026-09-22

Reproduced directly with the running official service image and copies of the
bucket CSVs, renaming the race probability column to `__probability` and setting
the AP's `probabilityColumn` accordingly. The race probability was
`0.7192952632904053`; circuits used the default probability 1.

The service computed the correct probability, but returned `probability: null`:

- Semiring answer UUID: `980e044c-110b-5728-9414-bfb8219650c4`.
- Probability-query UUID: `b7a8c8c9-ee06-5cbd-ae38-13c78e28f366`, value
  `0.7192952632904053`.
- `ProvenanceService.compute_provenance` merges by UUID, logs
  `Probability computed for row ... which no semiring returned`, and discards
  that value because the answer has a different UUID.

`SqlRewriter.rewrite_probability` selects only
`PROBABILITY_EVALUATE(PROVENANCE())` from the wrapped query. In an isolated
diagnostic process, selecting `x.*` as well preserved the answer projection,
produced the same UUID as the semiring query, and returned the expected
`0.7192952632904053` for Jeddah. This confirms an explanation-service query
rewriting/result-merging defect, independent of the probability column name.
The deployed service image has not been patched; this fix belongs in its
`ap_explanation/internal/sql_rewriter.py` and needs its own regression coverage.

## Unknown inputs

If any exported row has an unknown probability, the entire request runs with
`probability=false` and without added probability columns. Explanations still
run, and the UI/Markdown reports probability unavailable. This also avoids sending
null cells: the service currently treats a null probability as 1, not unknown.
There is no automatic numeric fallback for unknown assessments.

## Verification

The Compose explanation service uses a dedicated `explanation-postgres` database
with ProvSQL 1.12.0. The service's maintained provenance mappings require the
five-argument `create_provenance_mapping` function (ProvSQL >= 1.11). The legacy
`postgres-provsql` service uses 1.7.0-dev, which lacks both that function signature
and a supported extension upgrade path in the new image.

The dedicated database uses `explanation_postgres_1_12_data`; the original
`wp4_poc_postgres_data` volume and database remain intact. CSV inputs are seeded
into the new playground per request. The new database starts with the image's
bundled fixtures, not a migration of custom tables from the legacy database.

The historical verification below used the official, unmodified
`ghcr.io/datagems-eosc/datagems-eosc/ap-explanation:v1.1.0` image with
`ghcr.io/datagems-eosc/postgres-provsql:17-v1.12.0`. The local image patch and its
build files have been removed. Compose has no local build configured for this
service.

Pull and apply the official images with:

```sh
docker compose pull explanation_app explanation-postgres
docker compose up -d explanation_app
```

On 2026-09-21, the playground database reported PostgreSQL 17.11 and ProvSQL
1.12.0. Testing the official service still reproduced missing probabilities for
the ordinary JOIN cases, with `Probability computed for row ... which no semiring
returned`. The DISTINCT case passed with probability 0.94 for the two independent
Jeddah witnesses (0.7 and 0.8); empty results and disabled computation also passed.
The official bundled example was also run directly in the unmodified service,
bypassing the gateway and UI. It reproduced `0.9640000000000004` with
`SELECT DISTINCT topic FROM assessment LIMIT 3`. Its four topic-14 rows have
reliabilities 0.9, 0.5, 0.2, and 0.1, giving
`1 - (1 - 0.9) * (1 - 0.5) * (1 - 0.2) * (1 - 0.1) = 0.964`.

Using the current `races.csv` and `circuits.csv` directly in the same official
service reproduced these results:

| Query | Result probability |
| --- | --- |
| Jeddah JOIN with `SELECT c.name` | null |
| Same JOIN and inputs with `SELECT DISTINCT c.name` | 0.7192952632904053 |

The JOIN's SQL sent to the service was:

```sql
SELECT c.name
FROM races r JOIN circuits c ON r."circuitId" = c."circuitId"
WHERE r.year::numeric = 2021 AND r.name = 'Saudi Arabian Grand Prix';
```

Quoting and the numeric cast accommodate the CSV schema; the gateway UI accepts
the original `r.circuitId = c.circuitId` and `r.year = 2021` form. The latest HTTP
task response also contained `probability: null`, before any UI rendering.
DISTINCT is a diagnostic comparison here, not an automatic query replacement:
it changes duplicate-result semantics. The user confirms the admin used the same
SQL and bucket CSVs; their complete request metadata and service image digest
have not yet been compared, so the difference between installations remains
unresolved.

The Jeddah comparison was repeated against a disposable, newly initialized
PostgreSQL/ProvSQL container, using the official explanation image and the actual
bucket files, with no gateway imports. It reproduced the same null/0.7192952633
results. This excludes the existing database volume and gateway/UI code as
requirements for reproducing the failure. The disposable container was removed
after testing.

Comparison fingerprints recorded on 2026-09-21:

- AP image revision: `5bdbd5acab3aea987cbec16c800b422999f31913`
- `sqlglot`: `30.18.0`; `psycopg`: `3.3.5`; `pydantic`: `2.13.5`
- SQL rewriter SHA-256: `bd2586da78bc9074f6c54ba3cdbd517694c708a80d945f5df3515aa79fb21a88`
  (identical in the running container and an untouched official-image container)
- `bucket/races.csv` SHA-256: `b454fb488e84f3415744217e97cf587787861e236215d9bd6d0b1d9f1b59e6be`
- `bucket/circuits.csv` SHA-256: `fc795d390ee7ca16a49c16014d42bca02b70cbb75f65e6ec1ecfba6055083650`

Image digests used in that test:

- AP explanation: `sha256:5d814772659ce3c8d004ed45dbe201891c42a6f842582abc444923b76a2d662a`
- PostgreSQL/ProvSQL: `sha256:199abd0adbcd7bd5ef4c7e6df3170ea9ff626c3dbd87fdf0d5cf8a32a9caf5f2`

An earlier diagnostic patch preserved the answer columns in the service's
probability query (`SELECT x.*, probability_evaluate(provenance()) ...`), which
made its result token match the ordinary JOIN's provenance token. That patch is
no longer included in this repository or used by Compose.

Run:

```sh
.venv/bin/python -m unittest tests.test_probability_integration tests.test_explanation_client tests.test_internal_knowledge tests.test_wildcard_planning
```

These tests use mocked HTTP responses; they do not require the explanation service
or model servers. To test the real service and ProvSQL with a join, duplicate
answer values, DISTINCT alternative witnesses, zero/one probabilities, empty
results, and disabled computation, run from the repository root:

```sh
docker compose up -d explanation-postgres
docker compose run --rm --no-deps -T -e LITELLM_LOCAL_MODEL_COST_MAP=true \
  -e PYTHONPATH=/gateway-test/src \
  -v "$PWD:/gateway-test:ro" --entrypoint /app/.venv/bin/python \
  explanation_app /gateway-test/tests/integration/explanation_probability_smoke.py
```

The smoke test uses its own temporary CSVs and database schema, drops the schema
on exit, and does not call the LLM.
