# Matching review: Spanish Grand Prix false negative

Reviewed 2026-11-12 against the current working tree and the saved Spain-query
execution. The findings below record the original behavior; the corrections
listed here are now implemented.

## Implemented corrections

- Edge definitions use optional schema relationship descriptions, with an explicit
  event-to-venue description for `races.circuitId → circuits.circuitId`. No venue
  answers or source-row enrichment are added.
- Both block paths require explicit assessment of every left row. A single
  decisions list includes candidate pairs and null-right-reference outcomes for
  no-partner/unresolved rows. Missing or invalid responses get one validation
  retry and then fail; incomplete decisions are discarded.
- Reason normalization distinguishes association nonidentity from identity-only
  rejection while retaining conservative contradiction/uncertainty checks.
- Audits and UI summaries distinguish explicit rejections, uncertainty, omitted
  pairs, no-partner/unresolved rows, and validation downgrades from request counts.

The first live checks exposed an ambiguity between two response arrays; the
final prompt uses one decisions list. The tests cover both engines, bounded
retry, malformed/contradictory assessments, no forced matches, partial-response
discarding, alias/orientation handling, and source restriction preservation.

## Implementation validation

179 targeted Python tests pass. The shared UI JavaScript parses, and executable
UI checks cover diagnostic counts, escaping, multi-join summaries, old audits,
and existing provenance rendering.

A live replay copied the saved 22 race rows and 5 generated Spanish circuits to
an isolated temporary directory, without hidden circuit source lookup. The full
run did not complete: the configured model returned an invalid null-reference
match after a bounded retry. The matcher rejected it and published no partial
mapping. Earlier checks also exposed malformed JSON and misplaced row assessments;
the final single-list contract and bounded validation retry address response
handling, but do not guarantee model compliance or factual accuracy. The earlier
focused-definition experiment remains evidence about the prompt, not proof that
the final full demonstration succeeds.

## Findings

### High: the join definition leaves the factual relationship underspecified

`semantic_join_pipeline._prepare_semantic_pair` describes table names and a SQL
equality, then asks the model to infer the relationship. The same definition
includes examples about drivers and standings even for a races/circuits edge.
An opaque `circuitId` equality expresses database mechanics without explicitly
asking the factual question: was this race held at this circuit in this year?

The failing first request contains both the positive race and the positive
circuit. Its response is an empty decisions array. This is not candidate loss,
a source restriction, a JSON parsing error, or an ID equality problem.

Three diagnostic calls used the configured gateway model, temperature zero,
the saved first block, and the existing matching output allowance:

| Experiment | Result |
| --- | --- |
| Replay original 8-race × 5-circuit block and original prompt | Empty decisions array again. |
| Same block, replace only MATCH DEFINITION with explicit event-to-venue question | Returned one match: Spanish Grand Prix 2021 → Circuit de Barcelona-Catalunya; the other 39 pairs were explicitly rejected. |
| Same positive pair alone, explicit pair-response contract and focused definition | Returned match, with a reason identifying the historical event-to-venue relationship. |

The focused definition asked whether the race was held at the candidate circuit
in its stated year, allowed supplied attributes and remembered knowledge,
distinguished relatedness from identity, and prohibited country-only inference.
It supplied neither the correct venue nor source-backed enrichment. The original
CSV relationship was checked separately as evaluation ground truth, not passed
to the model. Circuit source restrictions and the prohibition on automatic
foreign-key enrichment were unchanged.

These are single calls per variant, not an accuracy benchmark. The block
comparison supports improving the relationship definition; the single-pair
comparison changes both definition and response format and cannot isolate their
individual effects. The focused block also returned more nonmatch detail than
requested, which increases output cost if repeated on larger inputs.

### High: sparse omission hides failure to assess a pair

`semantic_matching.parse_block_decisions` and
`semantic_block_matching.parse_sparse_block_decisions` accept an empty decisions
array. Both block paths interpret omitted pairs as nonmatches and do not retry
them. Thus an overlooked positive pair is operationally indistinguishable from
an assessed rejection. All requests can complete successfully while producing
an empty bridge and answer.

An empty block can legitimately have no matches. Automatically forcing a match,
retaining uncertain decisions, or retrying until a match appears would introduce
false positives. The correction should improve assessment coverage and expose
the distinction between explicit rejection and omission, without assuming every
record has a partner in the filtered candidate set.

### Medium: the reason guard confuses nonidentity with relationship rejection

`semantic_matching.match_reason_conflict` rejects any explanation containing
“not the same.” Reproduced offline:

```text
decision: match
reason: Model knowledge (unverified): these are not the same entity;
        the 2021 Spanish Grand Prix was held at Circuit de Barcelona-Catalunya.
normalized decision: uncertain
```

That explanation supports the requested event-to-venue relationship while
rejecting entity identity. The guard lacks the match definition, so it cannot
distinguish those meanings. This did not cause the observed empty-array response:
there was no returned match to normalize. It is an independent false-negative
path. The guard also performs English pattern matching, not factual validation.

### Medium: completion and confidence can be misread as validation

The UI's completed-request counter reports execution progress, not matching
accuracy. Accepted mappings receive the fixed value 0.9 from
`MATCH_PROBABILITIES`; that is an assigned weight rather than measured confidence
in the event-to-venue fact. Neither establishes correctness.

### Candidate generation is broader than the final race relationship

The generated circuits include five Spanish circuits; only Barcelona-Catalunya
is relevant to a 2021 race in this query. The query asks for circuits in Spain,
so these extra candidates are not themselves a matching implementation defect.
The join must exclude unrelated circuits. No match is expected for most pairs.
The second pasted block has no expected positives; its empty response is valid.

## Recommended correction sequence

1. Make each edge's factual relationship explicit before pair assessment.
   For this case: “Was this race held at this circuit in the stated year?”
   Generalize through reviewed relationship descriptions or a separately
   validated interpretation of table/column/schema metadata. Do not hard-code
   the correct circuit, recover hidden source rows, or mix unrelated examples
   into every join definition. A free-form extra model interpretation step would
   itself require validation.
2. Add assessment coverage to block responses. For example, account for every
   left row with selected candidate references or an explicit unresolved/no-partner
   assessment for that block. Validate coverage and retry missing assessments
   with a bounded policy. Keep omitted pairs distinct from explicit rejections
   in diagnostics. Coverage detects missing assessments, not factual mistakes.
3. Keep final mappings restricted to explicit supported matches. No automatic
   promotion of uncertain decisions, no guaranteed-partner assumption, and no
   retry-until-positive policy.
4. Make contradiction validation relationship-aware. Do not treat a statement
   that two records have different entity types as rejection of a supported
   relationship. Test explicit identity rejection separately from relationship
   support before changing the existing guard.
5. Report accepted mappings, explicit rejections, uncertainty, omissions, and
   validation downgrades separately from request progress.

## Evaluation before changing the default

Freeze generated leaf outputs so prompt comparisons use identical candidates.
Cover the Spain case, the Italy case (two positive relationships), a block with
no partners, a venue that changes across years, identity-only matching, and
multi-join queries. Keep source restrictions enabled where applicable.

Measure positive recall, false positives, explicit assessment coverage, request
counts, token cost, and final SQL results. Include both block orientations and
several block sizes. Deterministic tests should check response contracts and
validation; model-backed checks must separately measure factual decisions.

The existing exhaustive `MATCH_MODE=row` is useful for a controlled diagnostic
because it requires a decision per pair and retries missing IDs. It can be
expensive and still make factual mistakes, so it should not replace sparse
matching by default on the strength of this one case.
