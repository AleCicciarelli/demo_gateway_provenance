# Unstructured Data Ingestion and Tabular Extraction

This note summarizes how the current provenance gateway could support user-uploaded unstructured data, and how those data can be transformed into structured tables compatible with the existing CSV, FAISS, planner, and provenance-oriented workflow.

## Current System Shape

The current demo is centered on structured CSV data:

```text
CSV files
 -> row-level documents
 -> FAISS index
 -> retrieval
 -> planner / LLM extraction
 -> generated CSVs
 -> provenance explanation service
```

This works well when the data already has tables, row identifiers, and schema information. Unstructured data such as PDFs, reports, notes, contracts, web pages, and emails need an ingestion layer before they can enter this flow.

## Option 1: Direct Document RAG

The simplest path is to treat uploaded files as documents and build a document-level retrieval pipeline.

```text
uploaded files
 -> text extraction
 -> chunking
 -> chunk embeddings
 -> FAISS document index
 -> retrieval
 -> answer with citations
```

In this mode, provenance is document provenance rather than relational provenance. The answer is supported by references such as:

```text
contract.pdf, page 4, paragraph 2
report.docx, section 3.1
notes.txt, lines 30-45
```

This requires moderate adaptation. The gateway can reuse the existing retrieval and LLM orchestration ideas, but it needs upload handling, document parsing, chunk storage, document indexing, and UI support for showing cited snippets.

This mode is best for free-form question answering over documents.

## Option 2: Transform Documents into Tables

If we want to reuse the existing structured planner and provenance workflow, the stronger approach is to extract structured records from the unstructured files.

```text
uploaded files
 -> raw document store
 -> text extraction
 -> chunking
 -> schema selection or schema inference
 -> structured extraction
 -> validation and normalization
 -> CSV table generation
 -> schema profile generation
 -> row-level FAISS index
 -> existing planner/provenance pipeline
```

For example, a sentence such as:

```text
Lewis Hamilton finished 2nd in the 2021 Spanish GP for Mercedes.
```

could become rows in tables such as:

```text
drivers
driver_id | name

races
race_id | name | year

constructors
constructor_id | name

results
driver_id | race_id | constructor_id | position | source_file | source_page | source_chunk_id
```

The important design point is to preserve the original document source for every extracted row.

## Two-Layer Provenance

When unstructured data are transformed into tables, the system can keep two layers of provenance:

```text
answer
 -> structured rows used by the planner/provenance pipeline
 -> original document locations that produced those rows
```

Example:

```text
Answer: Hamilton finished 2nd.

Structured provenance:
  results_42

Document provenance:
  results_42 was extracted from race_report.pdf, page 7, chunk 3
```

Recommended source columns for generated tables:

```text
source_file
source_page
source_section
source_chunk_id
source_text_span
source_text_excerpt
extraction_confidence
extraction_method
```

These columns make the generated tables auditable and allow the UI to link an answer back to the original uploaded document.

## User Upload Flow

A practical upload flow would be:

```text
1. User creates or selects a dataset.
2. User uploads one or more files.
3. Gateway stores the raw files.
4. Gateway extracts text and metadata.
5. Gateway either:
   - indexes chunks directly for document RAG, or
   - extracts structured rows into CSV tables.
6. Gateway builds or refreshes the FAISS index.
7. User asks questions against the selected dataset.
8. UI shows answers, retrieved evidence, and provenance.
```

For a demo, named persistent datasets are preferable to temporary session-only uploads, because indexing can be expensive and should be reused across questions.

## Schema Strategy

Fully automatic schema inference is possible, but risky. The planner and provenance components are much more reliable when the target schema is stable.

Recommended order of maturity:

```text
1. User selects a predefined schema/template.
2. System extracts rows into that schema.
3. User reviews and corrects extracted rows.
4. System builds CSVs and indexes.
5. Later, add schema suggestion/inference as an assisted feature.
```

For example, for Formula 1 documents, a predefined schema could match the existing `datasets/relf1` tables. For contracts, a schema might include `parties`, `obligations`, `dates`, `payments`, and `clauses`.

## Adaptation Effort

### Basic Document RAG

Effort: moderate.

Needed pieces:

- file upload endpoint
- raw file storage
- text extraction for supported formats
- chunking strategy
- document metadata model
- FAISS index per uploaded dataset
- prompt format for cited document chunks
- UI for upload, indexing status, and source snippets

### Structured Extraction into Tables

Effort: medium to high.

Additional needed pieces:

- schema templates or schema approval flow
- LLM-based extraction prompts
- validation rules per table
- normalization and deduplication
- generated row identifiers
- source provenance columns
- CSV generation
- schema profile generation
- index refresh after extraction
- optional human correction UI

### Full Relational Provenance Explanation

Effort: high.

The current explanation service expects CSV-like analytical patterns and relational data. This can be reused after extraction, but the quality depends on having clean tables, stable row identifiers, and valid relationships between tables.

## Recommended MVP

The most practical first version is:

```text
MVP 1:
  Upload documents
  -> extract text
  -> chunk and index
  -> answer with document citations

MVP 2:
  Add schema-based extraction
  -> generate CSV tables with source columns
  -> build row FAISS index
  -> run planner-only pipeline

MVP 3:
  Connect generated CSVs to the explanation service
  -> show structured row provenance
  -> show original document provenance for each row
```

This avoids trying to solve document parsing, schema inference, extraction quality, relational reasoning, and provenance explanation all at once.

