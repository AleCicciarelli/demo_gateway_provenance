# Mathe

## Example questions

See [20 MATHE questions with SQL](../../datasets/mathe/questions/mathe_questions.md) and the
[JSON question set](../../datasets/mathe/questions/mathe_questions.json). Examples cover selections,
one to four joins, and aggregations, with result row counts validated against
the local CSV export. Gateway and ProvSQL execution has not been verified.

## Prepare the dataset

The PostgreSQL dump is not bundled in this checkout. Obtain it separately,
then prepare gateway data before starting the gateway:

```bash
python3 scripts/data/prepare_mathe.py --source /path/to/01_mathe_pgsql.sql
docker compose up -d --no-deps --force-recreate gateway
```

The exporter creates 11 CSVs (39,683 rows) and
`datasets/mathe/csv/schema_profile_mathe.json`, preserving declared column types,
primary keys, and all 17 foreign keys. PostgreSQL COPY escapes are decoded;
SQL NULLs become empty CSV fields, as in the gateway's CSV representation.
Each CSV includes a text `<table>_rownum` column for provenance, with stable,
one-based values such as `material_top_sub_1`, matching the relf1 convention.
The row index stores the same value as `rid`. After updating an older checkout,
run `python3 scripts/data/prepare_mathe.py` and restart the gateway to load the corrected
CSVs. Existing numeric Mathe index IDs are resolved to the prefixed CSV IDs by
the gateway, so this migration does not require recomputing embeddings.
CSV files and generated indexes are ignored by Git; regenerate CSVs on a new
checkout. The schema profile is kept with the project.

Select **Mathe** in the UI, or pass `"dataset": "mathe"` in API requests.
Use unqualified table names, for example:

```sql
SELECT t.id, t.name FROM platform__topic t WHERE t.id = 1
```

SQL-table and internal-knowledge planning use the exported schema immediately.
RAG builds its BGE-M3 index on first use, in
`artifacts/indexes/mathe_rows_bge_m3/`. Gateway paths can be overridden with
`MATHE_CSV_DIR`, `MATHE_SCHEMA_PROFILE`, and `MATHE_FAISS_INDEX_FOLDER`;
custom container paths also require matching Compose mounts.

## Build the semantic-join FAISS index locally

Use the document and embedding commands in [local indexing](indexing.md), with
`datasets/mathe/csv`, its schema profile, and the output directory
`artifacts/indexes/mathe_rows_bge_m3`. Select `--device cpu` or `--device cuda`
for the embedding step. Keep source IDs and both FAISS files together.

## PostgreSQL import

The dump creates a `mathe` schema, within the existing `mathe` database.
The optional `legacy-mathe` Compose profile mounts it into `postgres-provsql`'s
initialization directory; this database is not part of default AP execution.
Start it with an existing dump path:

```bash
MATHE_SQL_DUMP=/path/to/01_mathe_pgsql.sql docker compose --profile legacy-mathe up -d postgres-provsql
```

A fresh legacy database volume imports it automatically. Existing volumes do not run
initialization scripts again. If an existing database has no `mathe` schema,
import explicitly with:

```bash
docker compose exec -T postgres-provsql psql -U provdemo -d mathe -v ON_ERROR_STOP=1 --single-transaction < 01_mathe_pgsql.sql
```

Do not repeat the import into an already populated schema. This dump contains
ordinary tables; importing it does not itself add ProvSQL provenance columns.
The explanation service has its own PostgreSQL volume and receives gateway
results through the existing CSV/AP transport.

The explanation service normalizes CSV table names by collapsing runs of
non-alphanumeric characters to `_` and lowercasing them. For example,
`platform__sna__questions.csv` becomes `platform_sna_questions`. The gateway's
explanation client rewrites physical table references to those imported names,
preserving aliases and removing source schema qualifiers. Without that rewrite,
the service can report a missing table as "Table is not annotated for provenance
tracking" even though it successfully annotated the imported CSV table.

## Memory limits

Both ProvSQL PostgreSQL services have a configurable 2 GB memory cap, expressed
as `mem_limit` and `deploy.resources.limits.memory`. `memswap_limit` equals
the memory cap to prevent extra swap consumption. Docker documents memory
resource limits in its [Compose specification](https://docs.docker.com/reference/compose-file/deploy/#resources).
Set these independently in `.env` for the available host RAM:

```dotenv
PROVSQL_MEMORY_LIMIT=2g
EXPLANATION_POSTGRES_MEMORY_LIMIT=2g
```

Apply changed limits by recreating the database containers:

```bash
docker compose up -d --no-deps explanation-postgres postgres-provsql
```

This briefly interrupts database connections. The cap contains memory growth;
it does not fix the reported ProvSQL issues
[#103](https://github.com/PierreSenellart/provsql/issues/103) and
[#102](https://github.com/PierreSenellart/provsql/issues/102). A query that
exceeds the cap may cause PostgreSQL to be killed and restarted. Begin with
selective predicates and small joins; an output LIMIT alone may not bound the
intermediate join or provenance computation.
