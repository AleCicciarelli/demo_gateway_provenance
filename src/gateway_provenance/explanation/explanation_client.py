# Client for interacting with the AP Explanation API, which runs an explanation of a SQL query against provided CSV files and returns the result.

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from gateway_provenance.explanation.create_ap_template import build_ap_csv_template
from gateway_provenance.explanation.row_probability import protect_probability_projection


logger = logging.getLogger(__name__)


def normalize_csv_table_references(sql_query: str, csv_files: List[str]) -> str:
    """Match the explanation service's CSV table names, preserving SQL aliases."""
    names = {}
    for filename in csv_files:
        stem = Path(filename).stem
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
        if safe in names.values():
            raise ValueError(f"CSV table names collide after normalization: {filename}")
        names[stem] = safe

    tree = sqlglot.parse_one(sql_query, read="postgres")
    changed = False
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            # CTE and subquery sources are Scope objects, not physical tables.
            if not isinstance(source, exp.Table) or source.name not in names:
                continue
            original = source.name
            safe = names[original]
            if original == safe and not source.db and not source.catalog:
                continue
            if original != safe and not source.args.get("alias"):
                source.set("alias", exp.TableAlias(this=source.this.copy()))
            source.set("this", exp.to_identifier(safe))
            source.set("db", None)
            source.set("catalog", None)
            for column in scope.columns:
                if column.table == source.alias_or_name:
                    column.set("db", None)
                    column.set("catalog", None)
            changed = True
    return tree.sql(dialect="postgres") if changed else sql_query


class ExplanationClient:
    def __init__(
        self,
        base_url: str,
        post_endpoint: str,
        timeout: float = 300,
        poll_interval: float = 2,
        max_polls: Optional[int] = None,
        token: Optional[str] = None,
        event_logger: Callable[[Dict[str, Any]], None] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.post_endpoint = post_endpoint
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_polls = max_polls
        self.token = token
        self.event_logger = event_logger

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}

        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        return headers

    def run_explanation(
        self,
        sql_query: str,
        csv_files: List[str],
        delimiter: str = ",",
        compute_probability: bool = True,
        probability_columns: Dict[str, str] | None = None,
        csv_columns: Dict[str, List[str]] | None = None,
    ) -> Dict[str, Any]:
        if probability_columns:
            sql_query = protect_probability_projection(sql_query, csv_columns)
        sql_query = normalize_csv_table_references(sql_query, csv_files)
        payload = build_ap_csv_template(
            sql_query=sql_query,
            csv_files=csv_files,
            delimiter=delimiter,
            probability_columns=probability_columns,
        )

        post_url = f"{self.base_url}{self.post_endpoint}"
        params = {"probability": str(compute_probability).lower()}
        event = {"type": "ap_explanation_request", "method": "POST",
                 "url": post_url, "params": params, "ap": payload}
        logger.info("AP explanation request: %s", json.dumps(event, ensure_ascii=False))
        if self.event_logger is not None:
            self.event_logger(event)

        response = requests.post(
            post_url,
            json=payload,
            params=params,
            headers=self._headers(),
            timeout=self.timeout,
        )
        print("REQUEST URL:", response.request.url)
        print("REQUEST BODY:", response.request.body)
        print("RAW STATUS:", response.status_code)
        print("RAW TEXT:", response.text)

        if response.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"Explanation POST failed: {response.status_code} {response.text}"
            )

        task_data = response.json()

        print("RAW JSON:")
        print(json.dumps(task_data, indent=2))
        task_id = task_data.get("task_id") or task_data.get("id")

        if not task_id:
            return task_data

        return self.poll_result(task_id)

    def poll_result(self, task_id: str) -> Dict[str, Any]:
        poll_url = f"{self.base_url}/api/v1/aps/explanation/{task_id}"

        started_at = time.monotonic()
        deadline = started_at + self.timeout
        polls = 0
        last_status = "not polled"
        logger.info("Explanation polling started: task_id=%s timeout_seconds=%s", task_id, self.timeout)

        while self.max_polls is None or polls < self.max_polls:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            response = requests.get(
                poll_url,
                headers=self._headers(),
                timeout=remaining,
            )
            polls += 1

            if response.status_code != 200:
                raise RuntimeError(
                    f"Explanation polling failed: {response.status_code} {response.text}"
                )

            data = response.json()
            print(f"\n=== POLL {polls} ===")
            print(json.dumps(data, indent=2))

            status = str(data.get("status", "")).strip().lower()

            if status in {"success", "completed", "done"}:
                print("\n=== COMPLETED TASK ===")
                print(json.dumps(data, indent=2))
                return data
            if status != last_status:
                logger.info("Explanation task status: task_id=%s status=%s poll=%s", task_id, status, polls)
            last_status = status

            if status in {"success", "completed", "done"}:
                return data

            if status in {"failure", "failed", "error", "revoked"}:
                raise RuntimeError(f"Explanation task failed: {data}")

            if self.max_polls is not None and polls >= self.max_polls:
                break
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(self.poll_interval, remaining))

        elapsed = time.monotonic() - started_at
        message = (
            f"Explanation polling timed out after {elapsed:.1f}s and {polls} polls. "
            f"task_id={task_id}; last_status={last_status}. "
            "The service task may still complete; polling timeout does not cancel it."
        )
        logger.warning(message)
        raise TimeoutError(message)
