# rel-stack data and BGE-M3 indexing

RelBench export writes the complete rel-stack database to `datasets/relstack`,
including records following the test timestamp. Its schema profile uses the
source's declared primary and foreign keys, with lower-case table names.

```bash
python -m pip install relbench
python scripts/data/relbench_data.py --dataset rel-stack
```

CSV files are ignored by Git; the schema profile is tracked. Use the schema-aware
row commands in [local indexing](indexing.md) with
`datasets/relstack/schema_profile_relstack.json`. Select `semantic-join` text
and `BAAI/bge-m3` embeddings, writing into `artifacts/indexes/`.

Model encoding supports CPU or CUDA. FAISS uses the CPU implementation. Large
indexes accumulate vectors and document metadata in host RAM; checkpoints also
consume disk space. Use fresh output/checkpoint directories after changing
inputs or model settings.

Stack remains a data preparation and indexing workflow. Serving it requires
registering a gateway dataset and adding matching Docker mounts.
