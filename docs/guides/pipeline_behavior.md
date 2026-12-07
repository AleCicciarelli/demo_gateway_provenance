# Current pipeline behavior

Reviewed against the repository on 2026-11-16. This is the shared execution
reference; topic guides add details and historical evaluation notes do not
define current behavior. SQL runs through AP/PostgreSQL, with no gateway SQLite
evaluator. `src/gateway_provenance/retrieval/rag_batching.py` remains part of RAG model preparation.

## Routes and final SQL execution

| Entry point | Behavior |
| --- | --- |
| Browser `/ui/plan` | Resolves SQL/NL input, returns SQL and table tasks; does not execute it. |
| Browser `/ui/run`, `/ui/run/stream` | Runs a source SQL reference first, then leaf pipelines, CSV export, AP final SQL/provenance, annotations and answer comparison. |
| Chat `rag` | Returns extraction trace; does not call AP. |
| Chat `rag-pushdown` | Predicate-guided extraction trace; does not call AP. |
| Chat `rag-explanation` | Ordinary RAG extraction followed by CSV export and AP. |
| Chat `rag-iterative` | Join-guided RAG followed by CSV export and AP. |
| Chat `sql-table` | Supplies source CSV tables to AP. |
| Chat `llm-internal` | Generates and assesses answers directly; browser internal leaves instead participate in CSV/AP execution. |

`planner-only` and `planner-first` alias `rag`; `iterative-join-aware` aliases
`rag-iterative`. Derived RAG modes need not appear in `/v1/models` to be accepted.
The gateway does not execute `plan.post_ops`; AP executes the submitted SQL over
materialized evidence, including any semantic mapping rewrite.

## Browser input, comparison and source availability

`/ui/demo` and `/ui/technical` share the same backend; `/ui` aliases the technical
view. Input can be SQL or natural language. `/ui/plan` translates only when needed,
using schema-constrained generation; explicit nonempty `sql` takes precedence.
The UI shows resolved SQL before execution, which does not translate again.

Planning adds `pipeline_recommendation` (pipeline, reason code, reason, source
status, required columns and missing columns) to each table task. Readable source
CSVs with the required columns and execution row identifiers recommend SQL.
Missing, incomplete, unreadable or explicitly blocked sources recommend LLM
internal. Empty tables and zero-result predicates do not trigger generation.
Checks inspect source headers, not query results or real-world completeness.
Additional document ingestion and web search remain deferred; RAG is a manual
choice. The browser preselects recommendations, shows their reasons, and allows
overrides or restoring the suggestion. Run endpoints refresh recommendations in
the retained plan, use them for omitted choices, and preserve explicit choices.

Browser runs compare selected results with an AP execution over permitted source
CSVs without semantic matching. Comparison uses typed full values and duplicate
counts, ignoring ordering and provenance. Reference failure or selected errors
makes comparison unavailable. LIMIT without unique ordering can yield different
valid subsets. This reference adds an AP execution to each browser run.

`unavailable_tables` blocks stored evidence for a run. SQL/RAG access to those
tables is rejected, retrieval excludes their rows, and directly joined completed
leaf records provide the only sequential evidence passed to generation. No
source-lookup enrichment is performed. Iterative RAG is incompatible with these
restrictions. The reference cannot answer queries requiring unavailable tables.
Restrictions do not remove files or restrict standalone source browsing/chat.

SQL leaves stage every cached row with required projection, join and predicate
columns, stable IDs and `pushdown: false`. Leaf SQL is metadata; the complete
run SQL is submitted to AP. There is no per-leaf SQLite execution.

## Leaf pipelines

| Mode | Evidence collection | Local predicates |
| --- | --- | --- |
| RAG | Progressive shared-index FAISS searches; model copies retrieved target-table rows. | Ordinary mode leaves filtering to AP. |
| Pushdown RAG | Same progressive retrieval, with predicates in retrieval text and selection prompt. | Model-side selection, not an exact database prefilter. |
| Iterative RAG | Progressive retrieval per table, guided by previously selected join-key values. | Always included, independently of the pushdown toggle. |
| SQL table | Loads all source rows and required columns, retaining row identity. | Applied by AP, not the leaf loader. |
| LLM internal | Generates records, normalizes identities and requests self-assessment. | Included in the generated question; source fidelity is not established. |

The browser exposes pushdown and iterative options on RAG leaves, but enabling
iterative on any leaf currently switches **all leaves to iterative RAG**,
overriding other selections. The controller visits each table once; it does not
repeat earlier leaves to reach a fixed point. It prioritizes inherited bindings,
local predicate counts and join-key counts. Bindings guide embedding queries
and prompts, not exact key lookup. The controller propagates all accepted
candidate rows without deterministic predicate/binding post-filtering.

When internal leaves are present outside iterative mode, completed directly
joined records guide subsequent leaves. An empty linked predecessor can skip a
later leaf. Generated IDs are not assumed to be original dataset keys: supported
inner joins involving internal tables use descriptive semantic mappings, unless
both join columns preserve source identifiers. Only accepted `match` mappings enter bridge CSVs, with fixed weight 0.9.
`unmatch` and `uncertain` remain audit-only, including validation downgrades.

## Semantic matching execution contract

The default is sparse block matching (`MATCH_MODE=block`, prompt version
`6-sparse-block`), with at most `MATCH_BLOCK_ROWS=8` rows per side before budget
splitting. Requests transmit each row once per block using opaque references.
The response can explicitly classify candidate pairs as `match`, `unmatch`, or
`uncertain`. Omitted pairs are unassessed, not explicit rejections. Every left
row must have a selected match/uncertain candidate, exhaustive explicit pair
rejections, or a reasoned `no_partner`/`unresolved` row assessment. Invalid or
incomplete block assessments are retried once, then fail. Explicit output-limit
errors split the block into smaller requests.

The contextual multi-join block path stores selected relationship metadata, not
a complete Cartesian pair list. It can restrict candidates using trusted
source-backed equality links; this is not local SQL predicate execution. All
remaining left blocks meet all right blocks. SQL leaves are unfiltered, so a
WHERE clause alone does not shrink matching inputs before AP runs.
The one-join path and legacy row mode retain pair-oriented bookkeeping and
limits. Only legacy row mode retries missing/duplicate pair IDs individually.

Automatic matching reserves `min(LLM_MAX_TOKENS, context_window // 4)` output
tokens with 20% context headroom. The automatic 8192-context default therefore
uses 2048 output tokens. Direct multi-join blocks split by input context,
optional pair caps, and actual output exhaustion, not a worst-case output
estimate for every possible relationship.

Gateway mappings allow many-to-many relationships. The standalone CLI defaults
to one-to-one and withholds conflicting matches. Both export only accepted
`match` edges with fixed weight 0.9. Uncertain/unmatch decisions remain audit-only.
These values are not calibrated factual probabilities. Prompts permit remembered
knowledge and supplied evidence; the adapters have no browsing integration. Audit
artifacts distinguish selected decisions and request metadata, but do not
establish factual correctness. Copy artifacts outside the bucket before another
run clears them. See [Semantic matching](semantic_matching.md) for configuration,
rewriting restrictions, and provider-specific behavior.

## Retrieval and correlated rows

`retrieve_context_data_iterative()` requests top-k candidates repeatedly, starting
at `RETRIEVER_CANDIDATE_K` and doubling k each round (Compose
default 10: 10, 20, 40, ...). Without that setting, the initial top-k is
`RETRIEVER_K * max(MAX_ITERATIVE_RETRIEVALS, 1)` (12 * 2 by code defaults).
The legacy iteration variable derives that default; `RETRIEVER_MAX_ROUNDS`
(default 10) caps search rounds.

Every search requests relevance scores, even without annotation collection.
Rows scoring below `RETRIEVER_MIN_SIMILARITY` (default 0.3, configurable in
[0, 1]) are excluded. Equality with the threshold is accepted. Each round
processes all qualifying candidates without assuming returned score ordering.
Retrieval stops on no new document identities, any score below the threshold,
index exhaustion, or `RETRIEVER_NO_NEW_ROWS_PATIENCE` consecutive rounds without
new usable source rows (default 2). A separate context budget can stop processing
within a round before an additional row would overflow that budget.
Document identity uses metadata and content; row deduplication separately uses
(table, row ID). Filtering out other tables or unresolved rows does not itself
mean that no new documents were retrieved. Invalid nonfinite/nonnumeric scores
fail explicitly rather than bypassing the threshold.

Qualifying rows accumulate across rounds; the model is called only after
retrieval completes. Logs report round budgets, new-document counts, threshold,
and stop reason. Discovery defaults to one usable model context window
(`RETRIEVER_CONTEXT_WINDOWS=1`), after reserving batch output tokens,
`RAG_PROMPT_RESERVE_TOKENS`, the retrieval query and 1024 tokens for instructions.
Increase the window multiplier to retrieve more evidence for batching. Row costs
use the configured counter on serialized source rows; this is an approximate
discovery budget, while batch planning checks complete prompts. A single source
row exceeding the discovery budget fails explicitly. Logs include budget usage
and the stopping reason (`context_budget`, `no_new_rows`, or `max_rounds`, as
well as the earlier stopping reasons). The cutoff is a relevance heuristic,
not evidence of complete source coverage or a factual confidence guarantee.

The index is shared across tables. Standard leaf callers retain mixed-table
matches, resolve their identifiers back to source CSV rows, and deduplicate
rows. `MAX_TABLES` bounds distinct context tables. An optional `target_tables`
filter is applied after global search; it is not a per-table candidate budget.

Ordinary leaf calls use `include_correlated_rows=False` by default. Iterative
calls explicitly pass false. The helper's explicit opt-in expansion capability
also requires `INCLUDE_CORRELATED_CONTEXT_ROWS` and is bounded by
`MAX_CORRELATED_CONTEXT_ROWS`; these settings alone do not enable expansion in
standard routes. Expansion adds source context, not numeric FAISS evidence.

The direct base/fine-tuned model helper `_retrieve_context_data()` instead uses
`RETRIEVER_K`, `MAX_CONTEXT_ROWS` and `MAX_TABLES`. It does not expand linked rows.

## Output validation and completeness

RAG items contain exactly `row_id` and `values`. IDs must exist in target-table
context and cannot repeat. Values must include every required column and each
returned value must match its source. Column spelling is normalized to source
spelling. A projection wildcard requires every source column. Extra source
columns are allowed; invented columns and altered values are rejected.

Each extraction batch permits up to two validation attempts; explicit output
exhaustion immediately splits the batch instead of repeating it. Individually valid
rows can survive a partially invalid output; errors remain visible. Validation
does not prove that all required evidence was retrieved or emitted. In
particular, an empty candidate result does not establish absence in the source,
and aggregates over incomplete evidence may be wrong.

## Explanation, confidence and runtime

CSV export preserves row identities and string whitespace; trimming validated
source values would change SQL comparisons relative to the source reference.
AP computes SQL results and
derivations. Natural-language rendering is a separate service stage and depends
on its configured LLM. Generated-row provenance traces generated records; it is
not an external factual citation.

SQL source rows use probability input 1; RAG uses available valid relevance
scores; internal rows use their own high/medium/low self-assessment mapping
(default 0.9/0.6/0.3). These estimates are not calibrated factual probabilities.
Unknown exported input probabilities disable probability computation for the
request. AP, rather than the gateway, combines derivations. See
[Explanation probabilities](explanation_probability.md) for historical service
failures and verification scope.

Both gateway model providers use `LLM_TIMEOUT` (default 200 seconds), with
`LLM_MAX_TOKENS` limiting generation. `LLM_CONNECT_TIMEOUT`, `LLM_READ_TIMEOUT`
and `OLLAMA_REQUEST_TIMEOUT` are not current gateway settings. The configured
fallback and shared circuit breaker can route unavailable remote calls to
Ollama; the breaker defaults to 300 seconds. These are request settings, not a
whole-query deadline.

## RAG context windows and batching

Retrieval completes before model extraction. `src/gateway_provenance/retrieval/rag_batching.py` partitions the
accumulated context by input size, reserving generation and retry space.
Predicted copied-output size is diagnostic only and does not force splitting. Ordinary,
pushdown and iterative RAG use the same batching path. Batch outputs are validated
against each batch's source rows, deduplicated and merged in original source
order. The full retrieved context remains in `context_data`; `batches` records
prompts, responses, estimates and validation errors. A partially invalid batch
keeps valid rows but marks the leaf invalid. Oversized indivisible input rows/prompts
fail explicitly rather than being silently dropped.

For OpenAI-compatible providers, set `RAG_CONTEXT_TOKENS` to the context window
actually supported by the deployed model/server. It falls back to
`MATCH_CONTEXT_TOKENS`, then `OLLAMA_NUM_CTX`, then 8192. For Ollama, `OLLAMA_NUM_CTX` controls both batching
and the runtime `num_ctx` option. There is no hardcoded 8192 upper ceiling and no
automatic inference from model names. Server configuration and available memory
must support the chosen window.

`LLM_MAX_TOKENS` remains the output upper limit. Each RAG request reserves
`min(LLM_MAX_TOKENS, context_window // 4)` output tokens, plus
`RAG_PROMPT_RESERVE_TOKENS` (default 1024) for chat wrapping and validation
retries; the remaining window is available to the prompt. Actual
provider requests receive the batch output limit. If the provider explicitly
reports output exhaustion (`finish_reason=length` or Ollama `done_reason=length`),
the gateway discards that partial response, splits target rows in half, and
processes the children. It does not repeat the identical oversized request first.
Children retain supporting context and may split again. A one-target-row batch
that still exhausts output fails explicitly. Repetition, network errors and
generic invalid JSON do not trigger output-based splits. Recovered parent
splits remain in batch diagnostics without marking successfully recovered leaves
invalid. Retry prompts are checked
again before submission. The reserve is an estimate for chat-template overhead,
not an exact count of provider-specific hidden tokens.

Set `RAG_TOKENIZER_PATH` to a matching local Hugging Face tokenizer directory
visible inside the gateway container for model-specific text token counts. It
loads offline without remote code. Otherwise the counter conservatively uses
UTF-8 byte length; this is explicitly an estimate and may substantially
underuse a large window. Exact server token usage depends on its chat template.

Supporting tables are repeated across target-row batches. When supporting
context itself is too large, it is split and target rows are repeated so every
target/support row pair is presented in a batch; results are deduplicated. This
can increase model calls and does not guarantee reasoning that requires all
support rows simultaneously. A fallback batch that cannot fit Ollama's smaller
configured window fails explicitly; rerun using the Ollama provider to rebuild
batches for that window.

Example for a remote deployment configured for 128K context:

```dotenv
RAG_CONTEXT_TOKENS=131072
LLM_MAX_TOKENS=8192
```

This permits prompts beyond 8192 tokens while retaining an independent output
cap. Do not copy the example window without checking the deployed server.

## Sources and verification

- `src/gateway_provenance/api/app.py`: routing, retrieval, validation, orchestration and annotations.
- `src/gateway_provenance/retrieval/rag_batching.py`: provider context budgets, token estimates and evidence batching.
- `src/gateway_provenance/planning/planner.py`, `src/gateway_provenance/pipelines/iterative_join_pipeline.py`: plan and binding controller.
- `src/gateway_provenance/llm/prompt.py`: ordinary, pushdown and iterative selection contracts.
- `src/gateway_provenance/matching/semantic_join_pipeline.py`: supported join rewrites and mappings.
- `src/gateway_provenance/explanation/json_to_csv.py`, `src/gateway_provenance/explanation/row_probability.py`, `src/gateway_provenance/explanation/explanation_client.py`: AP transport.
- `docker-compose.yml`: deployment overrides and service image versions.

Relevant offline regression modules include `test_rag_batching`, `test_retrieval_metadata`,
`test_prompt_pushdown`, `test_iterative_join_pipeline`, `test_leaf_validation`,
`test_wildcard_planning`, and `test_probability_integration`. Mocked checks do
not establish the behavior of a running model or external AP deployment.
