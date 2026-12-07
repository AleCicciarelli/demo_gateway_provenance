# CSV semantic matching prototype

## Query context for two or more joins

SQL-table leaves export all cached source rows with the columns needed by the
query, preserving original values, row identities and source order. They do not
evaluate local predicates or explicit leaf SQL in the gateway. The complete
query is sent to the AP service, which evaluates WHERE conditions, joins,
aggregation and other SQL operations. SQL leaves report `pushdown: false`;
the optional RAG pushdown control applies only to RAG extraction. Semantic
matching therefore receives SQL source rows before SQL filtering.

The gateway's multi-join rewrite supplies contextual evidence from other leaf
CSVs before the final SQL joins execute. The one-join execution path is retained;
both paths share corrected budget allocation, prompt rules and field classification.
For `races JOIN results JOIN drivers`, when `drivers` is generated, the matcher
still decides `results`–`drivers` pairs, but each result can carry descriptive
race evidence attached through the source-backed `raceId` equality.

Context follows only query edges whose equality columns are recorded in
`source_backed_columns` on both sides. It never follows the target edge or
edges involving tables marked as LLM-generated. Edges with additional ON
conditions are not used as context links. Parentheses around a plain equality
are normalized, including nested parentheses. Lookups use exact nonempty CSV values;
they do not implement SQL casts or collation. No external source lookup or
previous semantic mapping is used to attach evidence.

Each request includes only evidence reachable from its candidate rows. Multiple
source edges can be traversed, retaining opaque context references and parent
links. Identifier and provenance fields are excluded from descriptive evidence.
The gateway passes dataset `schema_info`: declared primary keys, foreign keys,
and row identifiers are excluded consistently from endpoints and context records.
Known schema columns take precedence over naming guesses. Unknown columns use
bounded conventions (`id`, `_id`, camel-case `Id`/`ID`, `_key`, `_rownum`);
ordinary words such as `grid`, `paid`, and `valid` remain descriptive.
An identifier-only endpoint can use linked descriptive evidence in this path.
If no trusted link is available, the matcher receives its ordinary candidate
attributes. Context does not guarantee that a target relationship is identifiable.

Both row and block modes include the context in prompt budgeting, saved prompts,
and model-call traces. Oversized individual candidates fail rather than losing
context silently. Pair decisions, mapping CSVs, probabilities, and final SQL
execution retain their existing formats and policies. Query filters are supplied
as query context; prompt preparation does not execute the query or evaluate them.

### Direct sparse blocks for multi-join matching

Before batching, the query-context callback's `filter_candidates` applies
necessary source-backed equality constraints to candidate identities. It
propagates retained key sets through the trusted query graph until stable;
it does not construct joined rows, use generated IDs, alter source CSVs, or
remove final SQL joins. Missing metadata leaves candidates unrestricted.
Numeric spellings are conservatively normalized for eligibility, allowing
extra candidates rather than removing possible matches due to `001` versus `1`.
Audits record `candidate_restriction` with left/right before/after row counts.
Context evidence is also restricted to retained source records.

For example, a results leaf can be restricted to records whose race keys occur
in an exported races leaf. SQL-table leaves contain all source rows, so a race
WHERE condition alone does not reduce those candidates before AP execution.
Exact final join semantics and query predicates are evaluated by AP. This
optimization applies only to multi-join matching, including its explicit legacy
row mode.

`src/gateway_provenance/matching/semantic_block_matching.py` implements this multi-join path using row blocks
directly. `build_contextual_mapping` dispatches block mode to
`build_sparse_block_mapping`; explicit legacy row mode still uses `build_mapping`.
The one-join path and standalone CLI retain their existing behavior.

Each request sends two row dictionaries plus their linked context.
`parse_sparse_block_decisions` validates returned row references and normalizes
decisions to exactly `match`, `unmatch`, or `uncertain`.
No Cartesian pair list, complete pair-ID lookup, or partitioned pair job is
created. IDs are assigned only to selected relationships, preserving mapping
and provenance formats. Omitted relationships require no stored decision.
The 10,000-total-pair limit does not apply to this sparse block path.

Block dimensions use `MATCH_BLOCK_ROWS` (default 8), and blocks split to fit the
input context including attached evidence. The matcher does not assume every
potential relationship needs an output decision or proactively split by a
worst-case Cartesian output count. An actual output-limit error splits the
affected block into smaller row blocks and retries. An explicit `batch_size`
still caps potential relationships per request when supplied.

Audits and request traces record left/right row counts and references. Only
selected relationships appear in `pair_ids` and `decisions`. The audit's
`potential_relationship_count` is a mathematical coverage statistic, not a
materialized pair count or request count. All left blocks still meet all right
blocks: reducing that search space requires a separate candidate-routing policy
and can affect recall.

### Query publication and progress

For multi-join queries, each bridge is written in a private `semantic_staging_`
directory under the bucket. Only after all eligible edges succeed does
`_publish_semantic_mappings` publish the completed files using exclusive hard
links on that filesystem. Existing destinations are never overwritten. If any
publication fails, files published by this run are rolled back; source files
and existing unrelated mappings are preserved. The temporary staging directory
is removed on success or failure, while edge audit directories remain for
diagnostics. AP receives the rewritten query only after successful publication.
This is application-level transactional publication, not a filesystem-wide
atomic operation or crash-recovery protocol.

Progress separates `completed_edges` / `edge_count` from `current_edge` request
counters. During an edge, top-level counters have `progress_scope=edge`; final
query counters have `progress_scope=query`. An edge completing emits progress,
not a query-level `matching_done`. The final done event contains published
`mapping_files`. Before publication that list is empty, preventing the UI from
advertising staged files. The UI displays both edge completion and current-edge
request progress. Output-limit retries can increase the current edge's total.

`src/gateway_provenance/matching/semantic_match_prompt.py` builds the prompt. `src/gateway_provenance/matching/semantic_matching.py` reads two
explicitly selected bucket CSVs, compares all row pairs in bounded batches,
calls Ollama or an OpenAI-compatible endpoint, and writes a third CSV.
It is standalone: it does not rewrite SQL or invoke the AP service yet.

`--match-definition` is optional. When omitted, the generic prompt asks whether
records describe the same real-world entity/event or have a specific factual
relationship inferred from their field names, values, and relevant model knowledge.
The reason must name the relationship; topical similarity is insufficient. The effective definition
is saved in the audit. Keys and descriptive fields are still explicit. In the
Python API, pass `None` for the default. Overrides support other relationships.

## Example

For two circuit datasets already saved as `bucket/circuits_a.csv` and
`bucket/circuits_b.csv`:

```bash
set -a
source .env
set +a

python3 src/gateway_provenance/matching/semantic_matching.py \
  --bucket bucket \
  --left circuits_a.csv --left-key circuitId --left-fields name country \
  --right circuits_b.csv --right-key venueId --right-fields title country \
  --match-definition 'Both records describe the same physical racing circuit' \
  --output-dir bucket/circuit_match_run_01 \
  --dry-run
```

Inspect the generated prompts, then omit `--dry-run` and choose a fresh output
directory to call the model. The output directory must not already exist.
Input CSVs and earlier runs are never overwritten. The current bucket's races
and circuits are different entity types. The generic definition allows a factual
relationship; an explicit definition is preferable when the intended relationship
is known. For the current race-to-venue example:

```bash
python3 src/gateway_provenance/matching/semantic_matching.py \
  --bucket bucket \
  --left races.csv --left-key races_rownum --left-fields name year \
  --right circuits.csv --right-key circuits_rownum --right-fields name \
  --match-definition 'The race was held at the circuit in the specified year.' \
  --output-dir bucket/race_venue_preview \
  --dry-run
```

Legacy row prompt version 10 and block prompt version `13-covered-block`
permit relevant model knowledge and supplied source evidence.
Reasons must distinguish supplied attributes, unverified model knowledge, and
supplied source evidence. Explicit definitions can still restrict matching to
supplied attributes or identity only. Local IDs remain excluded from evidence.

Current prompts require the decision and its concise final reason to agree for
the exact selected pair. Block prompts explicitly permit `unmatch` decisions,
which are retained in the audit but excluded from mapping CSVs. Nonmatches may be omitted to keep block output compact, but every left row must
be assessed explicitly as described below. Conflicting recalled facts must
not be asserted as a match. Contextual block audits use version
`14-context-covered-rows`. Response examples put the final reason before the
decision, and block examples demonstrate all three outcomes without a default
positive label. These are prompt
instructions, not automated factual or reason-consistency verification.

All parsers use shared `normalize_decision`: only exact strings `match`,
`unmatch`, and `uncertain` are recognized. Any other value, including missing
values, non-string values, alternate spelling/capitalization, and the old
`no_match` label, becomes `uncertain`, never `match`. The original value is
preserved in `raw_decision` for audit. Malformed JSON, invalid references,
duplicate selections and missing/empty reasons still fail structural validation.

The current adapters have **no web search or browsing tools**. A prompt change
allows remembered knowledge, but does not retrieve or verify external sources.
To provide source evidence with the current interface, include source excerpts
and their references in selected descriptive CSV fields. Source contents are
untrusted data, not instructions. The prompt forbids fabricated citations and
claims of browsing; source references are allowed only with supporting evidence
in the context. These are model instructions, not automated citation validation.
Actual web retrieval requires a separate retrieval integration.

For multiple races at the same circuit, use `--cardinality many_to_many`; the
current default `one_to_one` withholds shared-venue edges as conflicts. This
option does not enforce a single venue per race.

The CLI reads exported environment variables, not `.env` files automatically.
It supports the gateway's `PLANNER_LLM_PROVIDER`, `PLANNER_LLM_MODEL`,
`OLLAMA_HOST`, `OLLAMA_NUM_CTX`, `OLLAMA_REQUEST_TIMEOUT`, `LLM_API_BASE`,
`LLM_API_MODEL`, `LLM_API_KEY`, `LLM_SSL_VERIFY`, `LLM_CONNECT_TIMEOUT`, and
`LLM_READ_TIMEOUT`. OpenAI-compatible calls use `LLM_API_BASE/chat/completions`.
`LLM_API_MODEL` takes priority over `PLANNER_LLM_MODEL`; `--model` overrides
both. The provider defaults to `PLANNER_LLM_PROVIDER` when exported, otherwise
`openai-compatible` when `LLM_API_MODEL` is set, or `ollama` when it is not.
Use `--provider` to override it. There is no silent provider fallback.

## Outputs and acceptance policy

- `matches.csv`: `idA,idB,__probability`, preserving input keys such as `001`.
  Only explicit `match` decisions without cardinality conflicts are published,
  with fixed weight 0.9. Unmatch and uncertain decisions remain audit-only.
  Audits record `acceptance_policy=match_only`.
- `audit.json`: input paths and hashes, selected columns, matching definition,
  model identifier, pair-to-ID lookup, decisions and dispositions.
- `prompt_*.txt` and `response_*.txt`: exact prompts and raw responses for inspection.

In block mode, omissions are recorded as `not_explicitly_assessed`, not explicit
pair rejections. Every left row in each block must have a selected match/uncertain
pair, explicit unmatch decisions for all right candidates, or a reasoned row
assessment. Prompts use one decisions array; a row assessment has `right_ref: null`
and decision `unmatch` (no partner in this block) or `uncertain` (unresolved).
A null-reference match is invalid and can never create a mapping. For compatibility,
a separate `assessments` array with `left_ref`, `reason`, and status
`no_partner`/`unresolved` is also accepted; prompts use the single-list format.

Both block engines validate coverage. Missing assessments or malformed responses
get one response-validation retry per block. The incomplete response is discarded
entirely; no partial decisions are merged or published. A second invalid response
fails the run. Output-token-limit splitting remains a separate bounded mechanism
that never accepts a truncated response. Valid no-partner or unresolved blocks
finish normally without forcing a match.

Each completed request records row assessments and an `assessment_summary`.
Audits and the UI distinguish explicit matches/rejections, uncertain pairs,
unresolved/no-partner row assessments, omitted pairs, and validation downgrades.
Row counts are per block, so one left row can be assessed in multiple blocks.
Request completion and the fixed mapping weight 0.9 do not establish factual
correctness.
In either mode, explicit `unmatch` and `uncertain` decisions remain only in the
audit, including unexpected labels normalized to uncertain. The one-to-one
conflict rule applies to `match` decisions. With default
`--cardinality one_to_one`, all match edges touching an ID with multiple match
partners are withheld, including conflicts spanning batches. Use
`--cardinality many_to_many` when multiple partners are legitimate. This can
multiply rows in a subsequent SQL join.

In legacy row mode, omitted decisions and duplicate pair IDs are retried once per affected pair in individual requests,
with separate saved prompts and responses. If a retry still omits its pair,
the run fails. All decisions for a duplicated ID are discarded before retrying;
valid decisions for other pairs are retained. The retry must return exactly one
valid decision. Invalid JSON and invented pair IDs still fail the run.
The audit records retried pairs and includes a specific error if recovery fails. Completed batch decisions and diagnostic files remain, but no
mapping is published for a failed model run. A successful run with zero accepted
matches writes a header-only CSV. A dry run writes prompts/audit only.

## Scope and limits

The standalone and one-join matchers require a nonempty unique single-column key per source and
explicit descriptive fields. IDs are not sent as comparison evidence; avoid
selecting other local identifier or provenance columns as descriptive fields.
Their internal pair space is `len(A) * len(B)`, with a default limit of 10,000.
The direct multi-join block path described above does not materialize that space
or apply that limit.
Block matching is now the default in both the standalone tool and the gateway.
Each request sends two blocks of rows, each row's attributes once, with opaque
row references. There is no candidate-pair list in the prompt. The model selects
`match`, `unmatch`, or `uncertain` relationships:

```json
{"decisions": [{"left_ref": "l0", "right_ref": "r1", "decision": "match", "reason": "Supplied attributes: ..."}]}
```

An empty decisions array is valid only when every left row is otherwise covered
by a reasoned row assessment (or there are no left rows). Omitted relationships
are unassessed, not explicit nonmatches. Every left row still requires coverage
through decisions or a reasoned row assessment; missing coverage triggers one block retry.
Unknown row references, duplicate selections, and malformed output fail
validation. Unexpected decision values become uncertain. Internal pair IDs are restored after validation
for compatibility with the mapping/provenance pipeline. `audit.json` retains the
normalized decision and reason; `matches.csv` keeps only explicit match rows with its AP-compatible
probability schema. The legacy exhaustive row evaluator remains available.

Every left block is compared with every right block, so matches across different
block positions can be found. This still covers the Cartesian relationship space;
the standalone/one-join implementation retains internal pair metadata, while
direct multi-join blocks retain only selected relationships. Neither performs
semantic clustering or candidate filtering.

Set `MATCH_MODE=block` (default) or `--matching-mode block`. Preserve the previous
pair-oriented batching for evaluations with `MATCH_MODE=row` or
`--matching-mode row`. `MATCH_BLOCK_ROWS=8` or `--block-rows 8` caps each side
of a block, initially allowing up to 64 pairs. This is a starting heuristic,
not an empirically optimal size. Equal-sized full blocks split both dimensions;
unequal blocks split their larger dimension until
they fit the estimated context budget, optional `--batch-size` pair cap, and
response cap of `max(1, effective_output_tokens // 96)` pairs. This paragraph
describes the old block planner; direct multi-join blocks split their larger
dimension and have no worst-case response-pair cap. The 96-token estimate allows
for a decision and concise reason in the worst case where every relationship is
selected; it is not an exact output bound. Input order
is preserved, edge blocks may be smaller, and every Cartesian pair is covered
exactly once in the initial plan. Rows are never truncated.

Choose a block cap by evaluating 2, 4, and 8 rows per side on labeled examples;
compare precision/recall, uncertain rate, latency, token use, and retry counts.
Use the largest cap that preserves acceptable quality. Larger context windows
alone do not establish that larger blocks are accurate. The audit records the
mode, row cap, response cap, pair counts, and prompt token estimates.
Block omissions never trigger retries. Duplicate block selections fail validation.
Recognized output-limit errors split requests into smaller rectangles and retry
with the block prompt. No row-by-row omission recovery is used in block mode.

The context budget is `--context-tokens`, then exported
`MATCH_CONTEXT_TOKENS`, then `OLLAMA_NUM_CTX`, then 8192 tokens. This also applies
to the gateway/UI matching pipeline. For other providers, set
`MATCH_CONTEXT_TOKENS` to the context budget of the selected model; it is not
automatically discovered and does not change the provider's context setting.
The estimate uses UTF-8 byte length divided by three and leaves 20% context
headroom. `resolve_matching_limits` treats `LLM_MAX_TOKENS` (default 8192) as an
automatic output ceiling and reserves `min(ceiling, max(1, context // 4))`.
Thus an 8192-token window defaults to 2048 output tokens and at most 4505
estimated prompt tokens. A large window retains the configured ceiling.
An explicit Python `max_output_tokens` allocation is honored and rejected
clearly if it leaves no prompt budget; it is not silently reduced.

The same effective allowance is sent as Ollama `num_predict` or remote
`max_tokens`. The gateway records its policy in `budget_policy`, and request
metadata records both context and output allocations. Direct gateway Ollama
matching uses its actual `OLLAMA_NUM_CTX`, even if a larger remote matching
context is configured. Standalone Ollama requests set `num_ctx` to the same
context used for planning. Remote-to-Ollama fallback checks prompt, output and
overhead against the local window and rejects incompatible requests. It does
not silently replan matching blocks for the smaller model.
This is a heuristic rather than an exact tokenizer count. Larger records produce
smaller batches. The audit records batch sizes, estimates, and effective limits.
Use `--batch-size 5` to retain the previous cap if model quality drops with larger
batches; context capacity alone does not guarantee decision quality. Oversized individual candidates
fail rather than being truncated. No candidate retrieval, automatic schema
alignment, general retries for malformed responses or transport failures,
composite keys, or semantic accuracy guarantees are provided.

The callable `build_mapping(..., model_call=...)` allows a gateway model adapter
or a deterministic test double without importing the gateway. To assess quality,
run on labeled examples of matches, nonmatches, missing evidence, and ambiguous
names; compare accepted pairs against those labels. Unit tests exercise orchestration
and validation, not actual model matching quality.

```bash
python3 -m unittest tests.test_semantic_matching -v
```

## Automatic gateway/UI join rewriting

The default AP execution pipeline automatically rewrites joins involving a table
selected for **LLM internal**. Both `/ui/run` and `/ui/run/stream` use this path;
users do not need to enable the semantic selector for those joins. The selector
**Semantic matching → SQL rewriting → AP (experimental)** also enables matching
for other joins. The chat-completions routes are unchanged.

The rewriter validates one SELECT over distinct base tables joined by an inner
join chain. Each join must have exactly one qualified equality connecting its
new table to an earlier table. It replaces that equality with a mapping bridge
when either endpoint is LLM-generated. In automatic mode, other joins retain
their original predicates. WHERE filters, projections, aggregates, ordering,
limits, and residual conjunctive ON conditions are preserved. Outer joins,
self-joins, CTEs/subqueries, composite joins, and OR join predicates are rejected
before extraction. SELECT * expands only over the original tables, excluding
mapping columns. Identifier quoting remains part of the service SQL conversion;
quoting does not create missing generated ID columns.

Before matching, sequential LLM leaf generation uses the actual records returned
by completed, directly linked tables together with the current leaf's own filters.
It does not copy the whole query's related questions into each prompt. Empty
linked predecessors skip dependent leaf execution; empty table schemas are
retained in header-only CSVs so the rewritten query can still run. See
[Execution contract](pipeline_behavior.md).

For example, with LLM-generated races and drivers and RAG standings:

```sql
SELECT d.surname
FROM races r
JOIN standings s ON r.raceId = s.raceId
JOIN drivers d ON s.driverId = d.driverId
WHERE r.year = 2016
  AND r.name = 'Abu Dhabi Grand Prix'
  AND s.position = 1;
```

becomes this conceptual query (before service numeric casts and quoting):

```sql
SELECT d.surname
FROM races r
JOIN races_standings ON r.races_rownum = races_standings."idA"
JOIN standings s ON s.standings_rownum = races_standings."idB"
JOIN standings_drivers ON s.standings_rownum = standings_drivers."idA"
JOIN drivers d ON d.drivers_rownum = standings_drivers."idB"
WHERE r.year = 2016
  AND r.name = 'Abu Dhabi Grand Prix'
  AND s.position = 1;
```

The mappings reference exact retained row identities, not renamed synthetic IDs.
For a single-table query, there is no join to rewrite. This feature does not
rewrite missing generated identifier columns in projections or WHERE filters.

Before comparing pairs, the gateway checks the original equality's ID columns.
If both columns are preserved from the request's source dataset (SQL-table reads
or retrieved values verified against their source rows), matching is skipped and
AP receives the original SQL and source CSVs. The UI reports the skip reason.
No mapping CSV or matching probability is added; existing row probabilities remain.
This check does not require overlapping ID values: a normal join can correctly
return no rows. Generated internal-LLM IDs and CSVs without source metadata never
qualify merely because their numbers coincide. Mixed source/generated inputs
continue through semantic matching.

The gateway retains row identifiers and adds available names, locations,
forenames, surnames, titles, and columns ending in `_name` to extraction
projections. In mixed source/generated joins, matching copies of source-backed
records also include their original source fields and one-hop foreign-key
record descriptions. For example, a standings row can supply its linked race's
name/year and driver's surname. Generated rows are never enriched by looking up
coincidental synthetic IDs. Context-only copies live under
`semantic_context_<run>` and do not alter the CSVs sent to AP. Identifier fields
are excluded from the matcher attributes. `src/gateway_provenance/matching/semantic_join_pipeline.py` compares
all pairs using the default inferred-relationship prompt (no match definition).
Identifiers and probability columns are excluded from descriptive evidence.
`many_to_many` preserves legitimate shared venues/authors/etc.; it does not impose
domain-specific relationship cardinality. Existing matcher limits still apply.
The stage cannot recover candidates omitted by an extraction/retrieval pipeline.

A retained mapping is written as `<left>_<right>.csv` with `idA,idB`,
`<left>_<right>_rownum`, and `__probability`, referencing the two source row identifiers. A bridge join replaces the selected
original equality using SQLGlot's AST. Validated `match` decisions are
published with fixed weight 0.9; `unmatch` and `uncertain` decisions are audit-only. A successful run with no
matches publishes a header-only bridge. Failed matching does not invoke AP or
fall back to the unrelated original IDs.

The UI shows prompts directly, raw model responses, the mapping CSV,
and rewritten service SQL. Detailed audit metadata stays in the saved run artifacts. Stream events retain matching diagnostics even if AP
fails. Run artifacts (including retries and `rewrite.json`) are stored in a
`semantic_audit_<run>` directory in the bucket. As with existing CSV exports,
the next run clears the bucket; these are not permanent history. The existing
bucket lock covers CSV export, matching, rewriting, and AP execution.

AP receives the source CSVs and each mapping CSV, including its probability column via
`probabilityColumn: __probability`. The service computes final probabilities from
source-row and mapping probabilities using provenance. Missing source probabilities
still disable computation under the existing policy. The mapping CSV participates in AP provenance; the
matching audit supplies the corresponding model reasoning. The match definition now identifies the two tables and the original join
predicate, and explicitly permits related records of different types. A race
and a standings record need not represent the same entity to be joined. Explicit
linked names and years can establish their relationship. Model decisions remain
unverified assessments and can still be wrong. The UI labels semantic matching experimental. Context enrichment uses the configured local dataset cache, not external retrieval.

Validation uses deterministic model/AP fixtures and executes rewritten queries
against SQLite; this does not validate model accuracy or a live AP deployment:

```bash
python3 -m unittest tests.test_semantic_join_pipeline tests.test_semantic_matching tests.test_probability_integration
```

Each `audit.json` includes a `requests` array with the prompt filename, pair count,
pair IDs, and retry flag. This covers dry-run prompts and attempted calls, including
individual retries. The gateway trace carries the same metadata; the UI shows
the pair count in live matching progress and beside each request's prompt.


Multi-join traces contain a `joins` array, one child trace per considered mapping,
and `mapping_files`. Each mapping contributes its own probability metadata and
retains its own row identities in final provenance. The UI shows per-join matching
traces, final rewritten SQL, and source links for every contributing bridge.
AP is invoked only after all required mappings succeed. Earlier mappings may
remain as diagnostic artifacts if a later mapping fails, but they are not sent
to AP as a partially rewritten query.

The tests include a three-table LLM/RAG/LLM fixture, automatic AP handoff without
`semantic_matching: true`, preservation of an unaffected source-ID join,
foreign-key context enrichment, separate mapping provenance/probabilities, and
failure of a later mapping. Matching and AP responses are fixtures; live-model
relationship accuracy and live AP integration remain separate checks.

Match explanations now pass a shared conservative consistency guard in
`normalize_decision`, used by row, legacy block, and sparse block parsers.
`match_reason_conflict` detects English rejection phrases (such as `no match`,
`unmatch`, and `no corresponding`), uncertainty, and unresolved deliberation
(such as `Wait` or `let me re-verify`). A flagged `match` becomes `uncertain`,
with `raw_decision: match` and a `validation_warning` retained in the audit.
It receives no mapping row or 0.9 weight. This deliberately may withhold valid
matches whose explanations discuss rejected alternatives. It is a text guard,
not factual verification, and cannot catch every contradiction or hallucination.
Existing saved mappings are not rewritten; restart the gateway and rerun the
query to apply the new validation.


## Relationship descriptions and nonidentity

The gateway builds each edge definition with `join_match_definition` from the
SQL edge and optional schema metadata, without reading endpoint source rows.
A table's profile can declare, for example:

```json
"relationship_descriptions": {
  "circuitId": {
    "target": "circuits.circuitId",
    "kind": "association",
    "description": "Determine whether the race event in the races record was held at the venue identified by the circuits record, in the year stated by the race. Use the event year to distinguish venue changes."
  }
}
```

The schema loader retains this metadata. Target column/table matching is exact;
SQL alias changes, reversed equality operands, and reversed table order do not
change its meaning. Conflicting descriptions are rejected. Metadata describes the
relationship, not its answers: it contains no circuit name, venue mapping, hidden
source facts, or foreign-key row enrichment. Other edges receive a generic
relationship question without unrelated domain examples. Set `kind: identity`
for an identity-only relationship description.

`normalize_decision` now receives the edge definition in all production parsers.
For explicitly tagged association relationships, a statement that records are
“not the same entity” is not by itself a contradiction. Identity-only or untyped
matches retain conservative nonidentity rejection. Explicit rejection of the
candidate (for example, “not the same circuit”), uncertainty, and unresolved
reasoning still withhold the match. This remains an English text guard, not
semantic or factual verification.

Automatic source enrichment of sequential LLM questions remains removed.
Multi-join matching can use evidence already exported by other executed leaves
through source-backed query edges; it does not fetch hidden source relations.
