# Local data preparation and indexing

Run commands from the repository root. Install `requirements-index.txt` for
embedding builds, using a PyTorch installation appropriate to the selected CPU
or GPU. Install the application with `pip install --no-deps -e .` if using only
the indexing dependencies. All builders retain their command-line options;
inspect them with `--help`.

## Source data

Source CSVs and schemas live under `datasets/`. TPCH, F1, and Wikidata source
files are versioned. Large optional arXiv/Stack CSVs and Mathe CSV exports are
ignored; their schema metadata and question sets are tracked.

```bash
python scripts/data/prepare_mathe.py --source /path/to/01_mathe_pgsql.sql
python scripts/data/relbench_data.py --dataset rel-arxiv
python scripts/data/relbench_data.py --dataset rel-stack
python scripts/data/download_wikidata_movies.py --help
python scripts/data/schema_extractor.py --help
```

RelBench export requires the optional `relbench` package. Wikidata downloading
requires network access. The Mathe dump is supplied separately.

## TPCH runtime index

The TPCH builder uses the same embedding and FAISS implementation as lazy
gateway indexing. Its default model is `sentence-transformers/all-mpnet-base-v2`.

```bash
python scripts/indexing/build_faiss_index.py \
  --csv-dir datasets/tpch --index-folder artifacts/indexes/tpch
```

## Schema-aware row indexes

Generate documents first, then embed them. For the F1 semantic-join index used
by the gateway:

```bash
python scripts/indexing/build_row_index.py \
  --csv_dir datasets/relf1 \
  --schema_profile datasets/relf1/schema_profile_relf1.json \
  --documents_out artifacts/indexes/relf1_rows_bge_m3_semantic_join/documents.jsonl \
  --textualization-strategy semantic-join --documents-only

python scripts/indexing/build_row_faiss_index.py \
  --documents artifacts/indexes/relf1_rows_bge_m3_semantic_join/documents.jsonl \
  --index-folder artifacts/indexes/relf1_rows_bge_m3_semantic_join \
  --checkpoint-folder artifacts/indexes/relf1_rows_bge_m3_semantic_join.checkpoint \
  --embedding-model BAAI/bge-m3 --device cpu
```

Use the corresponding CSV/schema pair for other datasets:

| Dataset | CSV directory | Schema profile |
| --- | --- | --- |
| arXiv | `datasets/relarxiv` | `datasets/relarxiv/schema_profile_relarxiv.json` |
| Stack | `datasets/relstack` | `datasets/relstack/schema_profile_relstack.json` |
| Mathe | `datasets/mathe/csv` | `datasets/mathe/csv/schema_profile_mathe.json` |

The gateway serves arXiv from `artifacts/indexes/relarxiv_bge_m3_is` and Mathe
from `artifacts/indexes/mathe_rows_bge_m3`. Stack remains a preparation/indexing
workflow; it is not registered as a gateway dataset.

`bash scripts/indexing/build_rows.sh` retains the F1 `rich` document workflow,
writing its separate `relf1_rows_bge_m3` index. It accepts the existing
`ROW_*`, `FAISS_*`, and `VENV_DIR` environment overrides.

## Wikidata documents

The Wikidata exporter validates declared relationships using only the standard
library. It preserves CSV strings and full values in document metadata.

```bash
python scripts/data/prepare_wikidata_movies_documents.py
python scripts/indexing/build_row_faiss_index.py \
  --documents artifacts/indexes/wikidata_movies_rows_bge_m3_semantic_join/row_documents_wikidata_movies.jsonl \
  --index-folder artifacts/indexes/wikidata_movies_rows_bge_m3_semantic_join \
  --checkpoint-folder artifacts/indexes/wikidata_movies_rows_bge_m3_semantic_join.checkpoint \
  --embedding-model BAAI/bge-m3 --device cpu
```

Wikidata remains a preparation/indexing workflow, separate from the gateway's
registered datasets.

## Checkpoints and serving

Choose `--device cuda` for GPU embedding; FAISS remains the CPU implementation.
Reduce `--encode-batch-size` if memory is limited. The row FAISS builder resumes
checkpoints by default; `--no-resume` starts over. Keep inputs and embedding
settings unchanged when resuming. Use a fresh output/checkpoint directory after
changing sources, document format, or model. The retired cluster wrappers'
source-fingerprint and final-count checks are no longer part of the build.

Keep `index.faiss` and `index.pkl` together. Indexes are ignored by Git and
mounted at runtime. Restart the gateway after replacing an index so cached
state is cleared. Path environment overrides must match the container mounts.

Existing container-owned directories may remain at their original host
locations through symlinks under `artifacts/`. These preserve existing files;
Compose resolves the symlink paths when mounting each directory.

## Diagnostics

`scripts/diagnostics/query_row_documents.py` searches exported documents,
`visualize_emb.py` plots saved embeddings, and `ap_request.py` prepares or
submits small AP requests. Use `--help` for each. Embedding plots require the
optional `matplotlib` and `scikit-learn` packages; AP submission requires a
running explanation service.
