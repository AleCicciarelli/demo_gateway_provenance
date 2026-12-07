# Semantic matching review and corrective update

Initially reviewed 2026-11-10. The seven agreed corrections below are now
implemented. The original review is retained afterward as a historical baseline;
its descriptions of those defects do not describe the corrected behavior.
Current operational details are in [semantic_matching.md](../guides/semantic_matching.md).

## Implemented corrections

| Issue | Current behavior |
|---|---|
| Parentheses | Context eligibility unwraps parentheses while still rejecting residual predicates. |
| Contradictory prompt | Gateway relationship definitions are response-format neutral. Row and block contracts remain separate; sparse validation stays strict. |
| Default budgets | New `resolve_matching_limits` adapts automatic output ceilings to at most a quarter of context. Explicit allocations are honored and validated. Planner, request metadata and actual provider payloads use the same effective allowance. |
| Smaller fallback | The gateway passes the effective allocation explicitly, activating the existing smaller-window refusal. Direct Ollama planning also uses its actual runtime window. No automatic fallback replanning. |
| Progress | Aggregation retains current-edge counters and separate edge counts. UI identifies the current edge; only the final query event advertises published mappings. |
| Publication | Multi-join bridges are staged privately. New `_publish_semantic_mappings` publishes completed files exclusively and rolls back this run on failure without overwriting unrelated files. |
| Fields | New `identifier_fields` uses primary/foreign keys and row identifiers from dataset schema metadata. Narrow naming conventions apply to unknown columns; `grid`, `paid`, and `valid` are preserved. |

Context CSV duplicate headers are also rejected consistently with endpoint
validation. Compatibility arguments such as the unused `source_context` and
non-enforcing sparse `max_pairs` remain unchanged.

Additional new UI helper: `matchingEdgeLabel`. Existing functions updated:
`descriptive_fields`, `_query_matching_context`, `_prepare_semantic_pair`,
`prepare_semantic_joins`, `build_mapping`, `build_sparse_block_mapping`,
`model_from_env`, the gateway handoff, and progress rendering.

Validation: 126 targeted matching, probability-integration and model-diagnostics
tests; JavaScript syntax parsed and progress functions exercised with mocked
events in the V8 tool runtime. No live provider/deployment accuracy claim.

## Original review baseline

## Review findings

| Priority | Finding | Evidence / consequence |
|---|---|---|
| High | Remote-model fallback can use an incompatible context window. | Matching budgets against `MATCH_CONTEXT_TOKENS`, but the gateway matching lambda calls `_generate_model` without its explicit `max_output_tokens` argument. The smaller-window fallback check in `_generate_model` runs only when that argument is supplied. A job planned for a large remote window can therefore be sent to Ollama with `OLLAMA_NUM_CTX=8192` without that check. This is established by source inspection, not a live provider call. |
| Medium | Pure fallback context/output defaults are incompatible. | Both context and output fall back to 8192, but only 80% of context is usable. `8192 >= int(8192 * .8)` fails before model execution. Reproduced. The local `.env` sets matching context to 262144, which avoids this particular configuration failure if loaded. |
| Medium | Parentheses can silently remove context. | `_query_matching_context` compares `join.on` directly with its extracted equality. `ON (a.id=b.id)` is a `Paren`, so it fails that comparison although pair validation accepts it. Reproduced: an otherwise valid three-table query receives no race context. |
| Medium | The gateway block prompt contains contradictory output instructions. | `_prepare_semantic_pair` puts “Use no_match for contradictory attributes” in its match definition. `build_block_match_prompt` says return only `match` or `uncertain`, omitting nonmatches. Both occur in the same actual prompt. Returning explicit `no_match` then fails parser validation. Reproduced. |
| Medium | Multi-join progress counters are lost during event aggregation. | The edge trace receives `total_requests` and `completed_requests`; `prepare_semantic_joins.relay` copies calls and status but not those counters into the top-level trace. Reproduced: both progress events lack counters that exist on the completed edge trace. The UI reads the top-level counters. |
| Medium | Publication is atomic per matching edge, not per whole query. | Each completed edge publishes its bridge immediately. If the next edge fails, the previous CSV remains. Reproduced with two generated edges: `a_b.csv` exists after `b_c` fails. The gateway does not proceed to AP for that failed run, but the leftover file can conflict with a direct retry that reuses the same bucket. |
| Medium | Descriptive-field detection is a naming heuristic, not schema-aware. | `descriptive_fields` excludes every name ending in `id`, including the useful F1 column `grid`. Reproduced. Dataset-independent traversal is implemented, but field classification is not universally correct. |
| Low | Context CSV validation is weaker than endpoint validation. | `read_source` rejects duplicate headers; `_query_matching_context.load` does not, so a context-only table can silently lose duplicate-named fields through `DictReader`. |
| Low | Several compatibility arguments are misleading. | `source_context` is accepted but unused. Direct sparse matching accepts `max_pairs` but only validates it is positive; it does not enforce it. `matching_mode` is accepted by the direct sparse function but only the dispatcher validates mode. |

These findings do not invalidate the tested sparse behavior: direct multi-join
blocks do not construct Cartesian row-pair objects, and their saved pair-ID
lookup contains only selected relationships. They do mean the entire integration
is not yet fully coherent.

## Entry and execution flow

1. `_prepare_ui_semantic_tasks` prevalidates SQL when matching is explicitly
   enabled or an LLM-internal leaf pipeline is selected.
2. Leaf pipelines run. `planner_result_to_csv_files` exports their rows and
   records `llm_tables` and `source_backed_columns` metadata.
3. `_run_ui_ap_explanation_for_csv_files` enters matching if the explicit flag
   is set or generated tables are present.
4. `prepare_semantic_joins` parses the SQL AST and validates its joins before
   making any matching model call. The matching tree is derived from SQL, not
   directly from the UI visualization or its plan JSON.
5. Automatic mode considers edges touching generated tables; explicit matching
   mode considers every supported edge. An edge preserving source IDs on both
   endpoints is skipped and retains its original equality.
6. One-join queries use the existing `build_mapping` implementation. Queries
   with two or more joins receive a context callback and use
   `build_contextual_mapping`: sparse row blocks by default, legacy pair mode
   when `MATCH_MODE=row`.
7. The matcher writes decisions and a bridge CSV. `_prepare_semantic_pair`
   replaces only the selected join equality with bridge row-reference joins.
8. The gateway submits rewritten SQL and leaf/bridge CSVs to AP. Final SQL
   joins, residual predicates, filters, projections, grouping, ordering, and
   limits execute there, after semantic matching.

The source-backed context lookups in step 6 are evidence attachment, not
execution of the final relational query. They neither evaluate WHERE clauses
nor materialize the final joined relation.

## Dispatch and execution cases

| Case | Behavior |
|---|---|
| Matching disabled, no generated leaf | Gateway uses the ordinary explanation path. |
| No joins | `prepare_semantic_joins` returns a skipped trace after basic SELECT/source-shape checks. |
| One join, generated endpoint or explicit matching | Existing pair-oriented internals, with row or block prompts according to `MATCH_MODE`. No added query context. |
| Two or more joins, `MATCH_MODE=block` | Direct sparse blocks with optional query context. No Cartesian pair list or 10000-total-pair rejection. |
| Two or more joins, `MATCH_MODE=row` | Legacy exhaustive pairs with context. The 10000-total-pair limit still applies. |
| Automatic matching, edge touches no generated table | Keep its ordinary SQL join. |
| Explicit matching flag | Gateway passes `llm_tables=None`, meaning all supported edges are eligible. Source-backed-column checks still apply. |
| Both equality columns are source-backed identifier-shaped fields and present in CSVs | Skip matching even if their values do not overlap. |
| One or both equality columns are not source-backed | Eligible edge is matched semantically. Synthetic ID coincidence is not evidence. |
| No trusted context relationship | Send ordinary endpoint attributes; no context section. There is no hidden database lookup. |
| Multiple generated leaves | Match each eligible edge separately. Do not traverse generated-table edges as trusted context links when their identities are supplied. |
| Identifier-only endpoint in multi-join path | Allowed. Linked records may supply its descriptive evidence; without such evidence it remains underdetermined. |
| Empty endpoint CSV with valid headers/key fields | No model calls for that edge; write header-only mapping. Existing one-join descriptor validation still applies before this. |
| Sparse model response has no selections | Successful response, no omission retries; write a header-only mapping if the whole edge has no selections. |
| Sparse response omits a relationship | Treat as nonmatch; no decision or pair object is saved for it. |
| `uncertain` relationship | Keep it in the mapping at probability 0.3. It may contribute to final answers. |
| Many partners for one row | Gateway allows them (`many_to_many`). This can multiply final SQL rows. |
| One-to-one API/CLI policy | Withhold all explicit match edges whose endpoint has multiple match partners across the entire run. Uncertain edges are still retained. |
| Dry run (`model_call=None`) | Save prompts and audit; do not publish `matches.csv`. Available on matcher APIs/CLI, not the gateway pair wrapper. |
| Oversized single-row pair plus context | Fail rather than silently drop fields or evidence. |
| Invalid JSON, unknown references, duplicate sparse selections, empty reason, explicit sparse `no_match` | Fail the edge. No general malformed-response recovery. |

Supported SQL is a single SELECT over distinct base tables/aliases, with INNER
JOIN ON and exactly one qualified cross-table equality per edge. Additional
non-OR residual predicates can remain in ON, but are not used to attach context.
WHERE/GROUP BY/ORDER BY/LIMIT and ordinary projections are retained. `SELECT *`
expands to source aliases so bridge columns do not leak into the answer;
`COUNT(*)` remains unchanged. Modified wildcard projections, multiple
statements, CTEs, subqueries, outer/cross/USING joins, self-joins, OR join
predicates, and composite cross-table equality keys are unsupported. Reserved
mapping names/aliases and ambiguous unqualified `idA`/`idB` are rejected.

## How context is attached

For each target edge:

1. Inspect other equalities in the same query.
2. Exclude the target edge and edges touching a known generated table.
3. Require both equality columns to appear in `source_backed_columns`.
   That metadata is conservative: a column must be preserved from source across
   every exported leaf row. LLM-internal leaves contribute no verified columns.
4. Require a plain equality with no residual ON condition. Parentheses currently
   cause the review finding above.
5. Build exact-string indexes over exported CSV values. Empty strings do not
   form links. This does not reproduce SQL casts, numeric coercion, or collation.
6. Starting at each current block candidate, follow these relationships in
   either direction through other source-backed query tables. Do not enter
   either target endpoint through another path. A visited set prevents cycles.
7. Return descriptive records with opaque context references, their immediate
   parent reference, and the equality that attached them. Cache each candidate's
   evidence. The context graph is represented as a traversal tree, not every
   possible alternative path.

Only current block candidates' reachable evidence is included. There is no
hardcoded driver/race routing rule, no schema-wide foreign-key discovery, no
retrieval of tables absent from the query, and no database expansion through
the unused `source_context` argument. Query WHERE text is supplied as context
when evidence exists, but matching preparation does not evaluate it.

There is no fixed context-record count or traversal-depth cap. A large linked
neighborhood can exceed the prompt budget even for one candidate, causing a
failure. Context records shared by several candidates may be repeated in the
serialized prompt under their separate candidate entries.

## Sparse-block example and request counts

Suppose the exported leaves contain:

```text
races:   raceId=1096, name=Belgian Grand Prix, year=2022
results: raceId=1096, driverId=830, positionOrder=1
drivers: surname=Verstappen                 [generated]
```

The target is `results.driverId = drivers.driverId`; the source context
relationship is `races.raceId = results.raceId`. Local IDs are used to attach
the evidence internally but omitted from descriptive matching attributes.

```json
{
  "left_rows": {"l0": {"positionOrder": "1"}},
  "right_rows": {"r0": {"surname": "Verstappen"}},
  "candidate_context": {
    "l0": [{"ref": "context0", "linked_from": "candidate", "table": "races",
            "relationship": "results.raceId = races.raceId",
            "attributes": {"name": "Belgian Grand Prix", "year": "2022"}}]
  }
}
```

This is a compact illustration of the information sent; the actual prompt
contains separately labelled context, left-row and right-row sections.
The model selects `l0`–`r0` only if it can establish the relationship. In this
example identifying the driver from event/rank needs model knowledge or more
supplied evidence, so descriptive context alone is not proof.

For block row cap B and endpoint counts L and R, the initial request count is
`ceil(L/B) * ceil(R/B)`, before prompt-size splitting and output-limit retries.

With L=100, R=100, B=8 there are 13*13=169 initial requests, not 10000 requests.
Each full request carries 8 left rows and 8 right rows, not 64 pair objects.
With L=101, R=100, B=8 the initial count is also 169.
If all 100 rows per side fit a block with B=100, there is one initial request;
that can be expensive, inaccurate, or require output-limit splitting and is not
automatically a recommended setting.

All left blocks still meet all right blocks. Direct blocks avoid explicit pair
enumeration and exhaustive nonmatch output, not the underlying full search
coverage. No nearest-neighbor retrieval, clustering, semantic blocking, or
candidate routing currently reduces which blocks meet. Blocks are sliced in
input order, not grouped semantically. Requests run sequentially.

## All size and policy settings

| Setting or fixed rule | Value / default | Scope and behavior |
|---|---|---|
| `MATCH_MODE` | `block` | Dispatcher choice. `row` explicitly selects legacy pairs. |
| `block_rows` / `MATCH_BLOCK_ROWS` | 8 | Maximum endpoint rows on each side of each initial block. Python argument takes precedence. Not a minimum, semantic cluster size, or evidence-row cap. |
| `context_tokens` | argument, then `MATCH_CONTEXT_TOKENS`, then `OLLAMA_NUM_CTX`, then 8192 | Matcher planning budget; does not discover provider limits or configure remote model context. |
| `max_output_tokens` / `LLM_MAX_TOKENS` | argument, then environment, then 8192 | Reserved once per request. Gateway passes its configured global value. Environment-derived values are clamped to at least 1. |
| Usable input+output budget | `int(context_tokens * 0.8)` | Fixed 20% headroom. |
| Prompt token estimate | `ceil(UTF8_bytes / 3)` | Heuristic, includes context; does not use `RAG_TOKENIZER_PATH`. |
| `batch_size` | `None` | Optional Python/CLI relationship-space cap per request. Gateway does not supply it. In direct block mode it can split a block without enumerating pairs. |
| `max_pairs` | 10000 | Total Cartesian limit in legacy `build_mapping`, including its block-prompt mode. Direct sparse mode accepts this compatibility argument but does not apply it as a cap. |
| Legacy estimated output per relationship | 96 tokens | Only old block planning uses `max(1, max_output_tokens // 96)` as a potential-pair cap. Direct sparse blocks do not. |
| Probability of explicit `match` | 0.9 | Fixed estimate, not the model's calibrated confidence. |
| Probability of explicit `uncertain` | 0.3 | Retained, not rejected by an acceptance threshold. |
| Gateway cardinality | `many_to_many` | Multiple partners are legitimate mapping rows. |
| Matcher API and CLI cardinality default | `one_to_one` | Global conflict withholding for explicit matches. |
| Gateway matching temperature | 0 | Adapter call uses deterministic-temperature configuration, not guaranteed deterministic results. |
| Legacy missing/duplicate-decision recovery | One individual retry per affected pair | Row mode only. Sparse omissions are nonmatches; duplicate sparse selections fail. |
| Output-limit recovery | Split larger row dimension in half | Direct sparse blocks; stop splitting at 1x1. There is no fixed retry-attempt count. Parent failed requests count in progress, and successful child responses replace them. |
| Initial direct block cap | B rows per side | Context/output recovery may shrink it. No worst-case Cartesian-output pre-splitting. |
| Total model requests, selected relationships, linked-context count, graph depth | No explicit global cap in sparse path | Planning, diagnostics and selected outputs can still consume substantial memory/time. |
| Model-call concurrency | 1 | Requests execute sequentially. |
| Audit directory token | 12 hexadecimal UUID characters | `semantic_audit_<token>`, and normalized input directory when needed. |
| Endpoint references | `l0`, `r0`, ... | Zero-based row addresses; never evidence. |
| Selected pair IDs | `p<left_index * right_count + right_index>` | Arithmetic ID assigned only for returned sparse relationships. Large numeric suffixes do not imply materialized pairs. |
| Mapping row references | `<left>_<right>_1`, ... | One-based output row references. |

The local `.env` contains `MATCH_CONTEXT_TOKENS=262144`,
`OLLAMA_NUM_CTX=8192`, and `LLM_TIMEOUT=500`. It does not explicitly set block
rows, matching mode, or output tokens. With normal defaults applied, those are
8, block, and 8192 respectively. At context 262144 the matcher allows
209715 usable tokens, of which 8192 are reserved for output, leaving at most
201523 estimated prompt tokens. This is file configuration, not a verified live
container or model-server configuration. Gateway and standalone matcher read
process environment; importing them does not automatically load `.env`.

Provider transport differs between standalone CLI and gateway. Standalone
`model_from_env` uses temperature 0; Ollama connection timeout is 5 seconds and
read timeout defaults to `OLLAMA_REQUEST_TIMEOUT=700`; OpenAI-compatible
timeouts default to `LLM_CONNECT_TIMEOUT=5` and `LLM_READ_TIMEOUT=120`.
Gateway adapters instead use their gateway configuration, including
`LLM_TIMEOUT` (default 200 seconds). Provider fallback is gateway behavior, not
standalone matcher behavior. Standalone response adapters do not translate
provider finish reasons into the gateway's `output_token_limit` exception.

## Complete function inventory

### SQL orchestration: src/gateway_provenance/matching/semantic_join_pipeline.py

| Function | Responsibility |
|---|---|
| `inspect_semantic_join` | Parse and validate a supported isolated two-table equality join. |
| nested `flatten` | Unwrap parentheses and split AND predicates for validation. |
| `descriptive_fields` | Exclude identifier/probability/provenance-shaped column names using name heuristics. |
| `_query_matching_context` | Capture the source-backed query relationship graph for a target edge; return a context callback. |
| nested `load` | Read/cache a context CSV, validate row IDs and row shape, assign opaque context references. |
| nested `linked` | Traverse indexed equalities for a candidate, retain parent links, prevent cycles, cache evidence. |
| nested `context` | Attach evidence to current block row references or legacy pair-side addresses. |
| `_prepare_semantic_pair` | Skip trusted ID joins, validate inputs, normalize delimiter, call appropriate matcher, publish bridge and rewrite equality. |
| nested `send` | Emit a JSON-copied edge trace. |
| nested `report_progress` | Copy matcher progress into the edge trace and emit it. |
| nested `request_started` | Save current request metadata for the model-call trace. |
| nested `call` | Save exact prompt/response and emit model events around the injected model callable. |
| `prepare_semantic_joins` | Validate SQL, select eligible edges, create context callbacks before rewriting, match/rewrite edges and combine traces. |
| nested `aggregate` | Produce combined SQL, calls, mapping files and accepted counts. |
| nested `relay` | Forward current-edge events inside the aggregate trace; currently loses progress counters. |
| `validate_semantic_query` | Run shape validation without CSV reads or model calls. |

### Direct contextual blocks: src/gateway_provenance/matching/semantic_block_matching.py

| Function | Responsibility |
|---|---|
| `build_contextual_mapping` | Dispatch contextual jobs to explicit legacy row mode or direct sparse blocks. |
| `parse_sparse_block_decisions` | Validate selected refs, decisions and reasons, reject duplicates, assign selected pair IDs. |
| `build_sparse_block_mapping` | Read endpoints, plan direct row blocks, call model, collect sparse decisions, apply global cardinality policy, save audit/mapping. |
| nested `prompt_for` | Build block prompt and attach candidate-specific context without constructing pairs. |
| nested `split` | Bisect the larger endpoint row dictionary; reject further splitting at 1x1. |
| nested `plan` | Recursively split blocks to fit input tokens and optional explicit `batch_size`. |
| nested `report` | Emit request totals/completion and endpoint row counts. |

### Existing matcher and CLI: src/gateway_provenance/matching/semantic_matching.py

| Function | Responsibility |
|---|---|
| `read_source` | Validate headers, fields, row shape, unique nonempty key; separate attributes from internal IDs; hash source bytes. |
| `parse_decisions` | Validate explicit pair decisions; optionally defer missing/duplicate decisions for row-mode recovery. |
| `parse_block_decisions` | Resolve sparse selections through the legacy matcher's prebuilt pair lookup. |
| `model_from_env` | Build a standalone Ollama/OpenAI-compatible HTTP callable. |
| nested `call` | Execute provider request and extract textual content. |
| `build_mapping` | Existing exhaustive candidate construction, old block or row batching, retries, cardinality, audit and mapping. |
| nested `make_prompt` | Build row or old block prompt; optionally attach contextual evidence. |
| nested `prompt_tokens` | Estimate full prompt tokens with UTF-8 bytes divided by three. |
| nested `fits` | Check context/output budget and optional pair cap. |
| nested `add_block` | Recursively plan old blocks from prebuilt pairs, including the 96-token output estimate. |
| nested `record_request` | Save request metadata and invoke request-start callback. |
| nested `report_progress` | Emit old matcher request counters. |
| `main` | Parse CLI options, constrain inputs to bucket, configure provider, invoke existing matcher. |

### Prompt construction: src/gateway_provenance/matching/semantic_match_prompt.py

| Function | Responsibility |
|---|---|
| `build_match_prompt` | Build legacy explicit-pair JSON instructions, default relationship definition and candidate list. |
| `build_block_match_prompt` | Adapt shared rules to left/right row blocks and sparse match/uncertain output. |
| `with_matching_context` | Prepend structured context, address semantics and evidence-use instructions; return prompt unchanged for empty context. |

Prompt constants are `PROMPT_VERSION=4`, `BLOCK_PROMPT_VERSION=6-sparse-block`,
and a separately hardcoded direct-block audit label `7-context-sparse-rows`.
Shared prompts permit relevant model knowledge, require reasons to distinguish
it from supplied evidence, prohibit fabricated citations/browsing claims, and
treat supplied records as untrusted data. There is no actual web search tool,
automatic citation checking, or factual validation of model reasons.

### Integration functions

| Function | File | Responsibility |
|---|---|---|
| `source_backed_columns` | src/gateway_provenance/explanation/json_to_csv.py | Verify preserved source columns across all rows of a table. |
| `planner_result_to_csv_files` | src/gateway_provenance/explanation/json_to_csv.py | Export leaf CSVs and generated-table/source-column/probability metadata. |
| `_prepare_ui_semantic_tasks` | src/gateway_provenance/api/app.py | Prevalidate eligible query shapes without expanding leaf projections. |
| `_run_ui_ap_explanation` | src/gateway_provenance/api/app.py | Choose matching-aware export/explanation path for generated leaves or explicit flag. |
| `_run_ui_ap_explanation_for_csv_files` | src/gateway_provenance/api/app.py | Run matcher/rewrite, attach bridge probability metadata, submit SQL/CSVs to AP. |
| `_annotate_final_answer` | src/gateway_provenance/api/app.py | Resolve matching bridge rows into final provenance and probability annotations. |
| `_generate_model`, `_openai_compatible_generate`, `_ollama_generate` | src/gateway_provenance/api/app.py | Call configured model, signal recognized output limits, and handle provider fallback. |
| `matchingRequestSize` | ui/app.js | Show existing pair counts or direct-block left/right row counts. |
| `updateMatchingProgress` | ui/app.js | Display request progress and matching status from emitted trace. |

## Outputs, errors and validation

Successful edge output includes exact `prompt_XXXX.txt`, `response_XXXX.txt`,
`audit.json`, `matches.csv`, and the wrapper's `rewrite.json`. The exported
bridge is `<left>_<right>.csv` with columns `idA,idB,<mapping>_rownum,__probability`.
The mapping uses original exported endpoint row IDs, never generated SQL join
IDs as identity evidence. For semicolon AP CSVs, endpoint copies are normalized
to comma CSV for matching and the bridge is written in the AP delimiter.

All supported join shapes are validated before matching starts. CSV/data
validation occurs as each edge is processed; context-budget planning can fail
before the matcher creates its audit directory. The wrapper still emits a
failed trace, but there may be no saved matcher audit for a preplanning failure.
After the request loop starts, model/parser failures retain the audit and saved
completed request files. No bridge is published for that failed edge. Earlier
completed edges may already have published bridges, as described above.

Validation run:

```text
.venv/bin/python -m unittest \
  test_semantic_block_matching test_semantic_matching \
  test_semantic_join_pipeline test_probability_integration

93 tests passed
```

Additional isolated reproductions confirmed incompatible pure defaults,
parenthesized-context loss, dropped aggregate progress counters, contradictory
block instructions, earlier bridge persistence on a later failure, and `grid`
being excluded as descriptive data. These were local fixture/model doubles;
no live model accuracy, deployed provider context, or remote AP behavior was
validated by this review. Existing tests validate control flow and formatting,
not semantic matching accuracy on all datasets.
