# rel-arxiv BGE-M3 index

The arXiv index uses normalized, 1024-dimensional `BAAI/bge-m3` dense embeddings.
Linked-row metadata uses the declared RelBench primary/foreign keys recorded in
`datasets/relarxiv/schema_profile_relarxiv.json`. Tables without primary keys
use CSV row positions for document IDs. Text values retain the builder's
120-character truncation; full values remain in document metadata.

Export data with `scripts/data/relbench_data.py --dataset rel-arxiv`, then use
[local indexing](indexing.md) to prepare semantic-join documents and embeddings.
Indexes and checkpoints can require substantial host RAM and disk in addition
to model memory. Use a fresh index/checkpoint folder after changing inputs.

The UI offers `rel_arxiv` as a dataset. The gateway uses `BAAI/bge-m3` and
serves the existing `artifacts/indexes/relarxiv_bge_m3_is/` index, mounted by Docker
Compose alongside `datasets/relarxiv/`. If building into a different output directory, set `RELARXIV_FAISS_INDEX_FOLDER` and mount the
corresponding directory to serve a different index. `RELARXIV_CSV_DIR` and
`RELARXIV_SCHEMA_PROFILE` can also override the dataset paths.

After updating the checkout, recreate the gateway to apply the new mounts:

```bash
docker compose up -d --no-deps --force-recreate gateway
```

## Troubleshooting UI runs

A `400 Bad Request` from `/ui/run/stream` is a request-validation failure before
streaming begins. The UI displays the response's `detail` message. If semantic
matching is enabled, the query must currently use exactly two distinct base
tables and one inner join with a single qualified cross-table equality.
Multi-table arXiv queries (for example, papers → paperAuthors → authors) are
unsupported in that mode. Select the standard execution mode to run those
queries using their SQL joins, or use a supported two-table query when semantic
matching is required.

An explanation-service trace-export error for `localhost:4317` means its
telemetry exporter cannot connect to a collector inside that container. It is
separate from the gateway's pre-stream request validation; fixing collector
connectivity does not resolve a rejected SQL execution request.
