# Source tuple navigation

The final answer table connects each result tuple to its contributing source
tuples. This makes the provenance inspectable: users can move from an answer to
the actual record, including columns that were not projected into the answer.

## Using the feature

1. Run a query and inspect the final answer table.
2. In the **Sources** column, click a `table · row_id` link. A result supported by
   several tuples has several links, potentially across different tables.
3. A new tab opens the source table on the page containing that tuple. The tuple
   is highlighted, and the page scrolls to it. The query workspace stays open.
4. Use **Previous** and **Next** to browse nearby rows, or **Go to source tuple**
   to return to the contributing record. Each page contains at most 100 rows.

The **Provenance** view shows a **Contributing tuples** list beneath each
result formula, with explicit row identifiers such as `races_1100`,
`circuits_internal_23`, and `races_circuits_23`, plus source links.
The UI reads the service's per-semiring `data` entries (`reference` plus the
resolved row's `table_rownum`), deduplicates rows across semirings, and merges
existing provenance annotations. SQL-reference provenance uses the same display.
Opaque UUID tokens without returned row data are never assigned guessed row
numbers; missing mappings are reported explicitly.

The **Provenance** view exposes the same source links alongside its formulas.
Source links use a table label, a separate row identifier, and a **Generated**
badge when applicable. The arrow indicates that the table opens in a new tab.
In the answer table, the probability panel leads with the final result
probability and lists contributing source probabilities below, expressed as
percentages. Each source identifies its assessment basis (RAG relevance, LLM
self-assessment, SQL execution, or semantic matching). A separate LLM confidence
label is omitted when the same LLM assessment is already represented in the
source probability list; otherwise it reads **LLM self-assessed confidence**.
Probability badges use green for values at least 75%, amber for values from 50%
to below 75%, and red for values below 50%, with a legend above the result table.
The final probability card has a matching colored edge and filled percentage
badge. Source probabilities have filled badges and small proportional bars.
The selected source tuple uses a pale blue highlight and blue edge, so row
selection is visually distinct from probability colors.
The source browser highlights one clicked tuple at a time. It does not change
the query or rerun retrieval, generation, or the explanation service.

## Original and generated tables

| Source pipeline | Table shown | Where the data comes from |
| --- | --- | --- |
| RAG | Original dataset table | Gateway's loaded CSV dataset |
| SQL table | Original dataset table | Gateway's loaded CSV dataset |
| LLM internal | Generated table, labelled `(generated)` | Parsed leaf outputs from that query run |
| Semantic matching | Generated mapping table, labelled `(generated)` | Mapping rows from that query run |

Original tables show the complete stored source record, rather than only the
columns selected by the query. SQL-table links use the configured dataset's CSV
representation; they do not perform a live PostgreSQL table lookup.

Generated tables show the values produced for the run. They are not asserted to
be original dataset records. The generated CSV page at `/ui/csv` remains a
separate view of the files prepared for the explanation service.

## How the links are resolved

In `ui/app.js`, `resultSources()` first reads
`provenance_annotations[].source_rows`. Each source supplies its table, stable
row ID, and pipeline. When those annotations are absent, the UI falls back to
row IDs in array provenance that can be found in `rows_by_id`.

`renderAnswerTable()` adds the Sources column when at least one answer row has
resolved sources. A row without resolved sources displays
`No source tuples available` when that column is present. The UI does not infer
missing provenance by comparing displayed values.

`sourceLink()` opens `/ui/source.html` with `dataset`, `table`, and `row_id`
query parameters, using `target="_blank"` and `rel="noopener"`. Labels are HTML
escaped and parameters are URL encoded.

### Original dataset lookup

`ui/source.js` requests:

```text
GET /ui/data/source-table?dataset=mathe&table=material_type&row_id=1
```

The gateway loads the selected dataset through `_load_csvs_once()`, finds the
table in `csv_cache`, and resolves the exact row ID through that table's
`csv_rid_index`. The initial page is `row_position // 100`. The response includes
`table`, `dataset`, `total`, `page`, `page_size`, and the page's `rows`.

Subsequent page requests supply `page` without `row_id`; otherwise the row ID
would force navigation back to the source page. Page numbers are clamped to the
table's valid range. Unknown tables or row IDs return HTTP 404 rather than
selecting a different row. Table names are cache keys, not user-supplied file
paths.

### Generated snapshots

Generated links also contain a `snapshot` key. The workspace stores the run's
generated tables as JSON in browser `localStorage`, deduplicating internal rows
by table and row ID. Semantic mapping rows are included separately.
For a multi-table rewritten query, all mapping tables in the join traces are
included, so each contributing bridge row can open its own source view.
A WeakMap associates the current output object with its snapshot key; snapshots are
prepared once per output render.

The new tab reads that snapshot on the same browser origin and paginates it
locally. This avoids depending on the shared CSV bucket, which a later query may
replace. Keys are generated with `crypto.randomUUID()` when available, with a
timestamp/random fallback for HTTP environments where that API is unavailable.

The viewer renders record values with DOM `textContent`, hides the internal
`__rid__` helper column, highlights the matching ID, and ignores stale responses
when a newer navigation request has started.

## Limits and failure behavior

- Original links refer to the currently loaded dataset cache, not a historical
  dataset snapshot. They depend on the same table and row IDs remaining available.
- Generated links work in the same browser and origin. Clearing browser storage,
  changing origin, or sharing the URL with another browser can make them unavailable.
- Generated snapshots persist in local storage and are not automatically cleaned
  up. If browser storage is unavailable or full, the workspace displays
  `preview unavailable` instead of a generated link.
- A missing snapshot, table, or tuple produces an explicit message in the viewer.
  Some semantic provenance tokens may not resolve to a mapping row; those are
  reported as unavailable rather than guessed.
- Only sources represented in the returned provenance are linked. Unrelated
  retrieved context is not automatically treated as contributing evidence.

## Files and verification

| File | Responsibility |
| --- | --- |
| `src/gateway_provenance/api/app.py` | Source-table JSON endpoint and serving the new viewer assets |
| `ui/app.js` | Source resolution, links, and generated snapshots |
| `ui/source.html` | Source table page and navigation controls |
| `ui/source.js` | Loading, pagination, table rendering, and highlighting |
| `ui/styles.css` | Source link layout and highlighted row styling |
| `test_source_navigation.py` | Dataset selection, exact lookup, pagination, and missing-source checks |

Run the isolated source lookup tests with:

```bash
python -m unittest tests.test_source_navigation
```

These tests extract the endpoint function without importing the gateway's model
dependencies. They do not exercise FastAPI HTTP routing. JavaScript syntax and
isolated link rendering were also checked locally. A full browser and running
gateway integration check remains to be performed.
