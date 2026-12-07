# SQL and natural-language input

The gateway resolves the input before planning. Direct SQL bypasses the model.
A natural-language question is translated with the selected dataset's schema,
validated, and passed to the same planner and execution pipelines as direct SQL.

```mermaid
flowchart LR
    Input[Question or SQL] --> Detect[Input format]
    Detect -->|Natural language| Translate[NL-to-SQL using dataset schema]
    Translate --> Validate[Validate and qualify SQL]
    Validate --> Plan[Query planner]
    Detect -->|SQL| Plan
    Plan --> Review[Review SQL and choose leaf pipelines]
    Review --> Execute[Gateway execution and provenance]
```

## Try it in the browser

From the repository root, load the reviewed code and its new component mount:

```bash
docker compose up -d --no-deps gateway
```

This assumes the existing Ollama and explanation services are already running.
For a fresh deployment, use `docker compose up -d` to start dependencies too.
The Compose configuration mounts `src/gateway_provenance/planning/nl_to_sql.py`, so adding this component does
not require rebuilding the existing gateway image.

1. Open [the demo](http://localhost:9006/ui/demo) or
   [the technical workspace](http://localhost:9006/ui/technical).
2. Select **RELF1** and leave **Input format** on **Detect automatically**.
3. Enter `Show me five driver surnames`.
4. Click **Prepare query** in the demo or **Generate plan** in the technical view.
5. Review **SQL used by the gateway**. In the live model check, it was:

   ```sql
   SELECT drivers.surname AS surname
   FROM drivers AS drivers
   LIMIT 5
   ```

6. Select a pipeline for each table. For this example, select **PostgreSQL** on
   `drivers` to obtain stored records. RAG and LLM remain available as usual.
7. Click **Find answers** or **Run selected pipelines**.

The model may phrase equivalent SQL differently. To edit the SQL, paste your
version into the query box, select **SQL**, and prepare it again. The SQL preview
is read-only.

Changing the question, dataset, or input format clears the prepared plan and SQL
preview. Running requires a plan for the current inputs. A late response from an
older planning request cannot replace the current plan. Query controls are
disabled during execution so the displayed inputs remain tied to that run.

## API usage

Translate and plan a question:

```bash
curl -sS http://localhost:9006/ui/plan \
  -H 'Content-Type: application/json' \
  -d '{"question":"Show me five driver surnames","dataset":"relf1","input_type":"nl"}'
```

The response contains `sql`, `dataset`, `plan`, and `query_resolution`:

```json
{
  "sql": "SELECT drivers.surname AS surname FROM drivers AS drivers LIMIT 5",
  "input_type": "nl",
  "translated": true
}
```

The object above is the `query_resolution` portion. For execution, send the
returned `sql`, `dataset`, and `plan` with your `leaf_pipeline_choices` to
`/ui/run` or `/ui/run/stream`. Those execution endpoints consume prepared SQL;
they do not translate again. The UIs perform this handoff automatically.

Plan SQL directly without a translation call:

```bash
curl -sS http://localhost:9006/ui/plan \
  -H 'Content-Type: application/json' \
  -d '{"sql":"SELECT surname FROM drivers LIMIT 5","dataset":"relf1"}'
```

A nonempty explicit `sql` always takes precedence and bypasses translation.
For `question`, `input_type` can be `auto` (default), `nl`, or `sql`.
Automatic detection recognizes leading SQL keywords; for a question such as
“Select all drivers”, choose `nl` explicitly. “Show me…” questions are treated
as natural language.

The chat endpoint resolves input through the same component and returns
`query_resolution` metadata alongside the normal completion:

```bash
curl -sS http://localhost:9006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sql-table","dataset":"relf1","input_type":"nl","messages":[{"role":"user","content":"Show me five driver surnames"}]}'
```

## Configuration and validation

Translation reuses `PLANNER_LLM_PROVIDER`, `PLANNER_LLM_MODEL`, model endpoint
settings, timeout, and the existing fallback configuration. It uses temperature
zero, independently of the execution temperature. It receives schema metadata,
including columns and key relationships, without retrieving table rows.

Generated output must be a single flat SELECT referencing existing tables and
unambiguous columns. Before validation, generated column identifiers are matched
to the referenced tables' schema names: for example, unquoted `circuitId` or
`circuitid` becomes `"circuitId"`. Case-insensitive corrections require a unique
schema match; string literals and direct SQL input are unchanged. Column qualification
ensures the planner assigns projected join columns to their source tables.
CTEs, subqueries, set operations, and self joins are rejected because the current
planner cannot reliably represent them. Direct SQL follows the existing planner
behavior; this component does not extend the planner's supported SQL constructs.

Unsupported questions and invalid generated SQL return HTTP 400. Model endpoint
failures return HTTP 502. No execution is started when translation fails. Schema
validation checks structure and identifiers; reviewing the SQL is still needed
to confirm the model interpreted the question correctly.

## Verification

On 13 November 2026, an isolated container using the Compose configuration and
the configured model translated the example question and built a `drivers` leaf.
A direct SQL request in the same container passed with model calls forbidden.
That check did not execute the translated query through the explanation service
and did not start the stopped gateway service.

Regression checks:

```bash
.venv/bin/python -m unittest tests.test_nl_to_sql tests.test_planner tests.test_sql_leaf_execution tests.test_source_restrictions tests.test_wildcard_planning
gjs tests/ui/ui_query_input.js
gjs tests/ui/ui_execution_comparison.js
gjs tests/ui/ui_matching_assessments.js
gjs tests/ui/ui_provenance_rendering.js
```

These cover translation validation, SQL bypass, planner handoff for joins,
consistent UI/chat resolution and errors, stale browser input, concurrent planning
responses, the execution payload, and existing comparison/provenance rendering.
