"""Recommend evidence pipelines without querying rows or calling a model.

Readable CSVs use SQL; table-matched non-CSV data recommends RAG, although RAG
execution still requires CSV-derived indexes. Source checks establish structural
availability, not factual completeness or document column coverage.
"""

import csv
from pathlib import Path
from typing import Any, Iterable

from gateway_provenance.llm.prompt import required_leaf_columns


# These formats can be recommended for RAG, but are not ingestion formats yet.
NON_CSV_SOURCE_EXTENSIONS = {
    ".txt", ".md", ".pdf", ".docx", ".html", ".htm", ".json", ".jsonl",
    ".xml", ".tsv", ".xls", ".xlsx", ".parquet",
}


def recommend_leaf_pipelines(
    leaf_tasks: list[dict[str, Any]],
    csv_dir: str | Path,
    schema_info: dict[str, Any],
    *,
    dataset: str = "",
    unavailable_tables: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    blocked = set(unavailable_tables)
    sources = {
        (path.stem.lower() if dataset == "rel_arxiv" else path.stem): path
        for path in Path(csv_dir).glob("*.csv")
    }
    non_csv_sources: dict[str, list[Path]] = {}
    for path in sorted(Path(csv_dir).glob("*")):
        if path.suffix.lower() in NON_CSV_SOURCE_EXTENSIONS and path.is_file():
            table = path.stem.lower() if dataset == "rel_arxiv" else path.stem
            non_csv_sources.setdefault(table, []).append(path)
    recommendations = {}
    for task in leaf_tasks:
        if not isinstance(task, dict):
            continue
        table = str(task.get("table_name") or task.get("table") or "").strip()
        if not table:
            continue
        required = (list((schema_info.get(table) or {}).get("columns") or [])
                    if task.get("all_columns") else required_leaf_columns(task))
        recommendation = {
            "pipeline": "llm-internal",
            "reason_code": "source_missing",
            "reason": "No source table is available. Use LLM knowledge to generate records.",
            "source_status": "missing",
            "required_columns": required,
            "missing_columns": [],
        }
        recommendations[table] = recommendation
        if table in blocked:
            recommendation.update(
                reason_code="source_blocked", source_status="blocked",
                reason="Source data is marked unavailable for this run. Use LLM knowledge to generate records.",
            )
            continue
        source = sources.get(table)
        if source is None:
            candidates = non_csv_sources.get(table, [])
            readable = []
            for candidate in candidates:
                try:
                    with candidate.open("rb") as stream:
                        if stream.read(1):
                            readable.append(candidate.name)
                except OSError:
                    continue
            if readable:
                recommendation.update(
                    pipeline="rag", reason_code="non_csv_source_available", source_status="available",
                    source_files=readable,
                    reason="Non-CSV source data is available: " + ", ".join(readable)
                           + ". RAG is recommended for this format. Current RAG execution only supports "
                           "CSV-derived indexes; convert the data to schema-compatible CSVs with row "
                           "identifiers and rebuild the index before running.",
                )
            elif candidates:
                recommendation.update(
                    reason_code="source_unreadable", source_status="unreadable",
                    reason="The non-CSV source files are empty or could not be read. Restore source "
                           "access or use LLM-generated records.",
                )
            continue
        try:
            with source.open(encoding="utf-8", newline="") as stream:
                sample = stream.read(4096)
                try:
                    delimiter = csv.Sniffer().sniff(sample, delimiters=",|").delimiter
                except csv.Error:
                    header = sample.splitlines()[0] if sample else ""
                    delimiter = "," if header.count(",") > header.count("|") else "|"
                stream.seek(0)
                columns = next(csv.reader(stream, delimiter=delimiter), [])
        except (OSError, UnicodeError, csv.Error):
            recommendation.update(
                reason_code="source_unreadable", source_status="unreadable",
                reason="The source table could not be read. Restore source access or use LLM-generated records.",
            )
            continue
        if not columns:
            recommendation.update(
                reason_code="source_header_missing", source_status="incomplete",
                reason="The source file has no column header. Restore the table or use LLM-generated records.",
            )
            continue
        missing = [column for column in required if column not in columns]
        if missing:
            recommendation.update(
                reason_code="columns_missing", source_status="incomplete", missing_columns=missing,
                reason="The source table lacks required columns: " + ", ".join(missing)
                       + ". Use LLM knowledge to generate records.",
            )
            continue
        if dataset != "rel_arxiv" and f"{table}_rownum" not in columns:
            recommendation.update(
                reason_code="source_identity_missing", source_status="incomplete",
                reason="The source table lacks the row identifiers required for execution. Restore the table or use LLM-generated records.",
            )
            continue
        recommendation.update(
            pipeline="sql-table", reason_code="source_available", source_status="available",
            reason="The source table contains the required columns. SQL will evaluate the query over its rows.",
        )
    return recommendations
