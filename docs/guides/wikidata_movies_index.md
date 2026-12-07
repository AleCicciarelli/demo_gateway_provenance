# Wikidata Movies documents and BGE-M3 embeddings

## Build

Use the Wikidata commands in [local indexing](indexing.md). Document generation
requires only the standard library. The embedding step uses
`scripts/indexing/build_row_faiss_index.py`, with CPU or CUDA model encoding and
CPU FAISS. The separate F1 shell wrapper retains its `rich` text default.

## How documents are created

`scripts/data/prepare_wikidata_movies_documents.py` reads only `datasets/wikidata_movies/csv/*.csv`.
It uses the explicit primary/foreign keys in `metadata/schema.json`, validates
unique nonempty primary keys and provenance IDs, and checks every foreign key.
It does not index raw download candidates or cached Wikidata responses.

Every CSV ends with a `<table>_rownum` column containing one-based IDs such as
`movies_1` and `cast_1`, matching relf1. There is exactly one document per CSV row:

| Table | Documents |
| --- | ---: |
| movies | 10,000 |
| people | 53,707 |
| directors | 10,706 |
| cast | 92,669 |
| genres | 338 |
| movie_genres | 19,060 |
| countries | 261 |
| movie_countries | 12,919 |
| person_citizenships | 50,064 |
| **Total** | **249,724** |

Each JSONL line has `page_content` and `metadata`. Text uses
`column is value; column is value`, with empty fields rendered as `NULL` and
individual values longer than 120 characters shortened with `...`, matching
the existing compact textualization. Text excludes `<table>_rownum` and `statement_id`
because these are provenance identifiers. Entity IDs remain in the text.

For example, the first cast row becomes:

```text
movie_id is Q1000210; person_id is Q63910
```

Its metadata includes:

- `table: cast`, `rid: cast_1`, and `row_id: cast:cast_rownum=cast_1`;
- `rownum_column: cast_rownum` and `rownum_value: cast_1`, following the
  same provenance convention as relf1;
- the declared primary key (`<table>_rownum` for relationship tables, entity ID for
  entity tables);
- `values`: every original field, including the full Wikidata `statement_id`;
- `linked_rows`: declared relationships and up to four readable fields from
  each referenced row, such as the movie title and person name;
- `textualization_strategy: semantic-join`.

CSV values are preserved as strings, with empty fields represented as JSON
`null`; full values are retained in metadata without the text truncation.
Unlike the existing pandas reader, numeric-looking values are not inferred
as numbers. No CSV files are modified.

The compact format does not add linked titles/names to the embedded text.
For a cast row, the vector therefore represents its IDs; movie titles and actor
names are embedded in their respective entity-row documents. There is no
single combined document per film, no chunking, and no generated summary.

## How embeddings are created

The existing `scripts/indexing/build_row_faiss_index.py` loads each JSONL record as a LangChain
`Document` and sends only `page_content` to `BAAI/bge-m3`. The model produces
one normalized 1,024-dimensional dense vector per document. Metadata is kept
alongside the vectors and is not separately embedded. No model training occurs.

The script adds 256 documents at a time to LangChain FAISS. Within that batch,
the default model encoding batch size is 64 (`--encode-batch-size`). The
existing FAISS builder uses its default flat L2 index; with normalized vectors,
L2 distance and cosine similarity produce equivalent nearest-neighbor ranking.
GPU use is for model encoding; FAISS uses `faiss-cpu`.

Outputs under `artifacts/indexes/wikidata_movies_rows_bge_m3_semantic_join/`:

- `row_documents_wikidata_movies.jsonl`: text and row metadata;
- `index.faiss`: vectors, created by the embedding step;
- `index.pkl`: LangChain documents and vector-to-document ID mapping;

Choose checkpoint intervals with `--checkpoint-every-batches`; the builder resumes
the latest checkpoint by default. Keep inputs fixed while resuming and use fresh
output/checkpoint folders after changes. Document export uses an atomic rename.

This build creates retrieval artifacts. Adding `datasets/wikidata_movies` to the gateway
dataset selector and Docker mounts is a separate integration step.
