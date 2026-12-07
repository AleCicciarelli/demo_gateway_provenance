# Iterative RAG Pipeline Changes

This document summarizes the final changes made to the iterative RAG pipeline.
It covers model-status reporting, retrieval-query design, mixed-table context,
join bindings, model output validation, and runtime performance.

## 1. Clear Model Status

The UI previously displayed the configured model and provider as though the
model were already processing the request:

```text
Model: openai/kimi-k2.6
Provider: openai
```

That information did not prove that the gateway had connected to Kimi or
received a response.

The UI now distinguishes three states:

- **Requested model/provider** while a request is being attempted.
- **Fallback model/provider** when the gateway switches to Ollama.
- **Active model/provider** only after a response has been received.

While waiting, the heartbeat reports:

```text
Attempting openai/kimi-k2.6 for races;
no response received yet (30s elapsed).
```

When fallback begins, it reports:

```text
No response from openai/kimi-k2.6;
falling back to Ollama llama3:8b.
```

## 2. Compact Retrieval Queries

The previous retrieval query mixed retrieval criteria with verbose provenance:

```text
Retrieve rows from circuits...
linked to races_1038, races_1057...
source values: full race rows...
target table: circuits...
```

The new query contains only information intended to influence retrieval:

```text
Table: circuits.
Columns: name, circuitId.
Filters: (circuitId is 3 or circuitId is 77)
```

A first-leaf query with local predicates looks like:

```text
Table: races.
Columns: raceId, circuitId, year, name.
Filters: year = 2021 and ...
```

Source row IDs and complete source values remain available in iterative state
and UI progress details. They are not included in the text embedded for FAISS.

This separates two responsibilities:

```text
Retrieval query: what evidence should be retrieved?
Provenance state: which earlier rows produced the join bindings?
```

## 3. RAG Remains Active for Every Leaf

Every leaf in a `rag-iterative` query continues to use RAG, including later leaves such as
`circuits`:

```text
compact retrieval query
    ↓
FAISS semantic retrieval
    ↓
mixed-table context
    ↓
LLM row extraction
```

There is no direct CSV lookup and no deterministic replacement for RAG.

## 4. Mixed-Table Retrieval Is Preserved

FAISS searches the shared multi-table index. Retrieved rows are not discarded
because they belong to a table other than the current leaf's target table.

Relationally correlated-row expansion is explicitly disabled for iterative
leaves and defaults to disabled for ordinary RAG leaves. The model may use
rows from any retrieved table as evidence, but its prompt specifies a target:

```text
TARGET_TABLE: circuits
```

The model must emit only rows from that target table:

```text
FAISS → broad relational evidence
LLM   → target-table selection
```

## 5. Join-Binding Creation and Propagation

The SQL planner creates a join edge such as:

```text
races.circuitId ↔ circuits.circuitId
```

After the model selects race rows, the controller extracts the join-key values:

```text
races_1038.circuitId = 3
races_1057.circuitId = 77
```

It creates the binding:

```json
{
  "circuitId": ["3", "77"]
}
```

The controller also records which source row produced each binding. The
bindings are then included in:

- the compact retrieval query for the next leaf;
- the next leaf's model prompt;
- the UI explanation;
- iterative provenance state.

## 6. Source-Validated Model Responses

The iterative model returns selected row IDs and source values. Required-column
projections are allowed; projection wildcards require full rows. For example:

```json
[
  {
    "row_id": "circuits_3",
    "values": {
      "circuitId": "3",
      "name": "Bahrain International Circuit",
      "__rid__": "circuits_3"
    }
  }
]
```

The gateway validates that:

- the row ID exists in the retrieved target-table context;
- each item contains exactly `row_id` and `values`;
- `values` contains all required columns (all source columns for a wildcard);
- the values exactly match the retrieved source row;
- `__rid__`, when present, matches `row_id`;
- duplicate row IDs are rejected.

A temporary row-ID-only output design was considered and then reverted. The
current implementation retains source values rather than row IDs alone.

## 7. Provider Timeouts and Fallback

Both Ollama and OpenAI-compatible HTTP requests currently use `LLM_TIMEOUT`
(default 200 seconds). The previously documented `LLM_CONNECT_TIMEOUT`,
`LLM_READ_TIMEOUT`, and `OLLAMA_REQUEST_TIMEOUT` are not read by `src/gateway_provenance/api/app.py`.
This is a requests timeout, not a whole-query wall-clock budget.

## 8. Provider Circuit Breaker

After provider failure, the shared circuit breaker can route subsequent calls
to the configured Ollama fallback for `LLM_CIRCUIT_BREAKER_SECONDS` (default
300 seconds). A successful remote response closes the circuit. Fallback requires
`PLANNER_LLM_FALLBACK_ENABLED` and uses `PLANNER_LLM_FALLBACK_MODEL`.

## 9. Deployment Configuration

Compose sets `LLM_TIMEOUT` (default 200), `LLM_MAX_TOKENS` (default 8192), and
`RETRIEVER_CANDIDATE_K=10`. See `docker-compose.yml` for deployment values and
[Current pipeline behavior](../guides/pipeline_behavior.md) for the execution contract.

## 10. Progressive FAISS Retrieval Before Extraction

Retrieval starts at `RETRIEVER_CANDIDATE_K` and doubles k each round
until no new documents appear, any relevance score falls below
`RETRIEVER_MIN_SIMILARITY` (default 0.3), or the index is exhausted. It
accumulates deduplicated source rows scoring at or above the threshold before
calling the leaf model. Context budgeting (one usable model window by default),
two no-new-row rounds, and a ten-round backstop also bound retrieval. Shared-index mixed-table context remains enabled;
linked-row expansion remains disabled in standard leaf routes.

See [Current pipeline behavior](../guides/pipeline_behavior.md) for filtering, stopping
and configuration details. The earlier one-search optimization has been replaced
by this feedback loop; rounds may repeat embedding/search work.

## 11. Reduced Logging Overhead

Full prompts and model outputs were previously printed to container output and
stored in JSONL attempt logs. This could generate substantial Docker logging
and disk I/O.

Verbose logging is now disabled by default:

```yaml
VERBOSE_MODEL_LOGS: "false"
```

Normal attempt logs retain compact diagnostic information:

- model and provider;
- attempt number;
- validation result and error;
- prompt and output lengths;
- request duration.

Set `VERBOSE_MODEL_LOGS=true` when complete prompts and model responses are
needed for debugging.

## 12. Stage Timings

Progress events now include durations for:

- retrieval;
- individual model requests;
- completed model extraction.

The UI displays values such as:

```text
Duration: 1.24s
```

This helps distinguish retrieval latency, remote Kimi latency, Ollama fallback
latency, and model-validation retries.

## 13. Final Runtime Flow

The final pipeline is:

```text
SQL plan
    ↓
Compact RAG query
    ↓
Progressive shared-index FAISS retrieval
    ↓
Mixed-table FAISS context
    ↓
LLM returns target-table IDs and required source values
    ↓
Gateway validates IDs, required columns, and exact source values
    ↓
Controller propagates join bindings
    ↓
Repeat retrieval and extraction for the next leaf
    ↓
Execute final SQL and provenance processing
```

## 14. Modified Files

- `src/gateway_provenance/api/app.py`
  - shared `LLM_TIMEOUT` for model requests;
  - Kimi circuit breaker and Ollama fallback events;
  - progressive scored FAISS retrieval;
  - compact model logging;
  - retrieval and model timings.

- `src/gateway_provenance/pipelines/iterative_join_pipeline.py`
  - compact retrieval-query construction;
  - separation of provenance details from embedded query text.

- `ui/app.js`
  - requested, fallback, and active model states;
  - duration display.

- `docker-compose.yml`
  - shared model timeout and circuit-breaker configuration;
  - retrieval candidate budget;
  - verbose-logging configuration.

- `docs/iterative_join_aware_pipeline.md`
  - updated retrieval and runtime architecture.

## 15. Natural-Language Provenance Explanations

The AP explanation service is configured with the same OpenAI-compatible Kimi
endpoint as the gateway:

```yaml
LLM_API_BASE: https://172.16.59.5:32443/api
LLM_API_MODEL: openai/kimi-k2.6
LLM_SSL_VERIFY: "false"
```

When these variables were absent, the service selected its `NoOpExplainer` and
returned `"No explanation"` even though structured provenance derivations were
computed successfully. After recreating `explanation_app`, successful tasks use
Kimi to translate those derivations into a natural-language explanation.

The endpoint is available only when the container can reach the required
private network or VPN route. Structured provenance computation and the Kimi
explanation call are separate stages.

## 16. Minimal REL-F1 Internal-Knowledge Prompt

When `llm-internal` is selected with the REL-F1 dataset, the gateway uses a
concise Formula 1 prompt. It sends a natural-language question, includes the
REL-F1 logical table schemas, and requests a JSON array of structurally valid
result rows.

For a `circuits` leaf without predicates, the generated question is:

```text
List all the circuits related to Formula 1.
```

The prompt requires table-valid column names, forbids mixed-table row objects
and local `_rownum`/`__rid__` fields, and asks for complete logical rows when
the question represents `SELECT *`. It does not request provenance. The gateway
normalizes each returned row to `{result: row, provenance: []}` for compatibility
with existing rendering and downstream data structures. TPC-H behavior is
unchanged.

## 17. Kimi Routing for Internal Knowledge

The `llm-internal` answer and confidence-assessment calls use the same provider
routing as the RAG/planner pipeline. With `PLANNER_LLM_PROVIDER=openai`, they
first request `PLANNER_LLM_MODEL` (currently `openai/kimi-k2.6`). If that
private endpoint is unreachable, the shared circuit breaker and Ollama fallback
apply exactly as they do for RAG extraction.

When `PLANNER_LLM_PROVIDER=ollama`, internal knowledge uses
`OLLAMA_MODEL_INTERNAL_KNOWLEDGE` directly. Confidence annotations record both
the requested model and provider.
