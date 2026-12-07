#!/usr/bin/env python3
"""
Build a reproducible relational "Wikidata Movies" dataset from WDQS.

Outputs (CSV):
  movies.csv
  people.csv
  directors.csv
  cast.csv
  genres.csv
  movie_genres.csv
  countries.csv
  movie_countries.csv
  person_citizenships.csv

Also writes:
  metadata/dataset.json
  metadata/schema.json
  schema.sql
  raw/candidates_<year>.csv

Design:
- First define a fixed universe of movies.
- Then query only those movie QIDs in small VALUES batches.
- Relationship tables use Wikidata statement nodes (p:/ps:) and keep statement_id.
- Deprecated statements are excluded.
- All CSVs get deterministic <table>_rownum values for row-level provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import requests


WDQS_ENDPOINT = "https://query.wikidata.org/sparql"

# Override this with an identifying User-Agent if desired:
# export WIKIDATA_USER_AGENT="wikidata-movies-benchmark/1.0 (contact: you@example.org)"
USER_AGENT = os.getenv(
    "WIKIDATA_USER_AGENT",
    "wikidata-movies-benchmark/1.0 (academic research dataset builder)",
)

PREFIXES = """
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""

QID_RE = re.compile(r"/entity/(Q\d+)$")
STATEMENT_RE = re.compile(r"/statement/([^/]+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a relational Wikidata Movies benchmark."
    )
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--max-movies", type=int, default=10_000)
    parser.add_argument(
        "--per-year-limit",
        type=int,
        default=1000,
        help="Maximum movie candidates fetched per year before balanced selection.",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Pause in seconds between uncached WDQS requests.",
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/wikidata_movies"),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable local query cache.",
    )
    return parser.parse_args()


class WDQSClient:
    def __init__(
        self,
        cache_dir: Path,
        *,
        sleep_seconds: float = 0.25,
        timeout: int = 120,
        max_retries: int = 6,
        use_cache: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cache = use_cache

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/csv",
            }
        )

    @staticmethod
    def _cache_key(query: str) -> str:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()[:20]

    def query(self, query: str, cache_namespace: str = "query") -> pd.DataFrame:
        cache_key = self._cache_key(query)
        cache_file = self.cache_dir / f"{cache_namespace}_{cache_key}.json"

        if self.use_cache and cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as f:
                records = json.load(f)
            return pd.DataFrame.from_records(records)

        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    WDQS_ENDPOINT,
                    data={"query": query},
                    timeout=self.timeout,
                )

                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            wait = float(retry_after)
                        except ValueError:
                            wait = 2 ** attempt
                    else:
                        wait = min(60.0, 2 ** attempt)

                    print(
                        f"[WDQS] HTTP {response.status_code}; "
                        f"retrying in {wait:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                    continue

                response.raise_for_status()

                text = response.text.strip()
                if not text:
                    df = pd.DataFrame()
                else:
                    try:
                        df = pd.read_csv(StringIO(text))
                    except pd.errors.EmptyDataError:
                        df = pd.DataFrame()

                if self.use_cache:
                    with cache_file.open("w", encoding="utf-8") as f:
                        json.dump(
                            df.where(pd.notna(df), None).to_dict(orient="records"),
                            f,
                            ensure_ascii=False,
                        )

                time.sleep(self.sleep_seconds)
                return df

            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                wait = min(60.0, 2 ** attempt)
                print(
                    f"[WDQS] request failed ({exc}); "
                    f"retrying in {wait:.1f}s...",
                    file=sys.stderr,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"WDQS query failed after {self.max_retries} attempts"
        ) from last_error


def uri_to_qid(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value)
    match = QID_RE.search(text)
    if match:
        return match.group(1)
    if re.fullmatch(r"Q\d+", text):
        return text
    return None


def uri_to_statement_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value)
    match = STATEMENT_RE.search(text)
    return match.group(1) if match else text


def qids_to_values(qids: Iterable[str], variable: str) -> str:
    values = " ".join(f"wd:{qid}" for qid in qids)
    return f"VALUES ?{variable} {{ {values} }}"


def chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def first_non_empty(series: pd.Series):
    for value in series:
        if pd.notna(value) and str(value).strip():
            return value
    return None


def add_stable_row_ids(
    df: pd.DataFrame,
    prefix: str,
    sort_columns: list[str],
) -> pd.DataFrame:
    if df.empty:
        out = df.copy()
        out[f"{prefix}_rownum"] = pd.Series(dtype="object")
        return out

    out = (
        df.sort_values(sort_columns, kind="stable", na_position="last")
        .reset_index(drop=True)
        .copy()
    )
    out[f"{prefix}_rownum"] = [f"{prefix}_{i}" for i in range(1, len(out) + 1)]
    return out


def discover_movies_for_year(
    client: WDQSClient,
    year: int,
    per_year_limit: int,
    raw_dir: Path,
) -> pd.DataFrame:
    """
    Fetch movie candidates for one year.

    We use direct instance-of film (Q11424), rather than a transitive subclass
    traversal, to keep the extraction predictable and lighter on WDQS.

    Candidates must have:
      - director
      - cast member
      - genre
      - country of origin
      - English label
    """
    next_year = year + 1

    query = PREFIXES + f"""
SELECT DISTINCT
    ?movie
    ?title
    ?description
    ?releaseDate
    ?duration
WHERE {{
    ?movie wdt:P31 wd:Q11424 ;
           wdt:P577 ?releaseDate ;
           rdfs:label ?title .

    FILTER(LANG(?title) = "en")
    FILTER(
        ?releaseDate >= "{year}-01-01T00:00:00Z"^^xsd:dateTime &&
        ?releaseDate <  "{next_year}-01-01T00:00:00Z"^^xsd:dateTime
    )

    FILTER EXISTS {{ ?movie wdt:P57 ?_director . }}
    FILTER EXISTS {{ ?movie wdt:P161 ?_cast . }}
    FILTER EXISTS {{ ?movie wdt:P136 ?_genre . }}
    FILTER EXISTS {{ ?movie wdt:P495 ?_country . }}

    OPTIONAL {{
        ?movie schema:description ?description .
        FILTER(LANG(?description) = "en")
    }}

    OPTIONAL {{
        ?movie wdt:P2047 ?duration .
    }}
}}
ORDER BY STR(?movie)
LIMIT {per_year_limit}
"""

    print(f"[movies] fetching {year}...")
    df = client.query(query, cache_namespace=f"movies_{year}")

    if df.empty:
        return pd.DataFrame(
            columns=[
                "movie_id",
                "title",
                "description",
                "release_date",
                "duration",
                "year",
            ]
        )

    rename = {
        "movie": "movie_id",
        "releaseDate": "release_date",
    }
    df = df.rename(columns=rename)

    for col in ["movie_id", "title", "description", "release_date", "duration"]:
        if col not in df.columns:
            df[col] = None

    df["movie_id"] = df["movie_id"].map(uri_to_qid)
    df["year"] = year
    df = df[
        [
            "movie_id",
            "title",
            "description",
            "release_date",
            "duration",
            "year",
        ]
    ]
    df = df.dropna(subset=["movie_id"])

    raw_file = raw_dir / f"candidates_{year}.csv"
    df.to_csv(raw_file, index=False)
    return df


def select_balanced_movies(
    candidates: pd.DataFrame,
    max_movies: int,
) -> pd.DataFrame:
    """
    Deterministically spread the final universe across years.

    This avoids taking almost all movies from whichever years happen to have
    the largest number of candidates.
    """
    if candidates.empty:
        return candidates

    candidates = candidates.copy()
    candidates["release_date_sort"] = pd.to_datetime(
        candidates["release_date"], errors="coerce", utc=True
    )
    candidates = (
        candidates.sort_values(
            ["release_date_sort", "movie_id"],
            kind="stable",
            na_position="last",
        )
        .drop_duplicates("movie_id", keep="first")
        .drop(columns=["release_date_sort"])
    )

    if len(candidates) <= max_movies:
        return candidates.reset_index(drop=True)

    years = sorted(candidates["year"].dropna().astype(int).unique().tolist())
    if not years:
        return candidates.head(max_movies).reset_index(drop=True)

    base_quota = max_movies // len(years)
    remainder = max_movies % len(years)

    selected_parts = []
    selected_ids: set[str] = set()

    for i, year in enumerate(years):
        quota = base_quota + (1 if i < remainder else 0)
        group = (
            candidates[candidates["year"] == year]
            .sort_values("movie_id", kind="stable")
            .head(quota)
        )
        selected_parts.append(group)
        selected_ids.update(group["movie_id"].tolist())

    selected = pd.concat(selected_parts, ignore_index=True)

    # If some years had fewer candidates than their quota, fill the remaining
    # slots deterministically from the unselected pool.
    missing = max_movies - len(selected)
    if missing > 0:
        extra = (
            candidates[~candidates["movie_id"].isin(selected_ids)]
            .sort_values(["year", "movie_id"], kind="stable")
            .head(missing)
        )
        selected = pd.concat([selected, extra], ignore_index=True)

    return selected.head(max_movies).reset_index(drop=True)


def batch_query(
    client: WDQSClient,
    qids: list[str],
    batch_size: int,
    query_builder: Callable[[list[str]], str],
    namespace: str,
) -> pd.DataFrame:
    if not qids:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    total_batches = math.ceil(len(qids) / batch_size)

    for idx, batch in enumerate(chunks(qids, batch_size), start=1):
        print(f"[{namespace}] batch {idx}/{total_batches} ({len(batch)} ids)")
        query = query_builder(batch)
        df = client.query(query, cache_namespace=namespace)
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def statement_query(
    subject_var: str,
    qids: list[str],
    property_id: str,
    value_var: str,
) -> str:
    return PREFIXES + f"""
SELECT DISTINCT
    ?{subject_var}
    ?statement
    ?{value_var}
WHERE {{
    {qids_to_values(qids, subject_var)}

    ?{subject_var} p:{property_id} ?statement .
    ?statement ps:{property_id} ?{value_var} ;
               wikibase:rank ?rank .

    FILTER(?rank != wikibase:DeprecatedRank)
}}
"""


def extract_movie_relation(
    client: WDQSClient,
    movie_qids: list[str],
    batch_size: int,
    *,
    property_id: str,
    value_var: str,
    value_column: str,
    namespace: str,
    row_prefix: str,
) -> pd.DataFrame:
    df = batch_query(
        client,
        movie_qids,
        batch_size,
        lambda batch: statement_query("movie", batch, property_id, value_var),
        namespace,
    )

    columns = ["movie_id", value_column, "statement_id"]
    if df.empty:
        return add_stable_row_ids(pd.DataFrame(columns=columns), row_prefix, columns)

    df = df.rename(
        columns={
            "movie": "movie_id",
            value_var: value_column,
            "statement": "statement_id",
        }
    )

    for col in columns:
        if col not in df.columns:
            df[col] = None

    df["movie_id"] = df["movie_id"].map(uri_to_qid)
    df[value_column] = df[value_column].map(uri_to_qid)
    df["statement_id"] = df["statement_id"].map(uri_to_statement_id)

    df = (
        df[columns]
        .dropna(subset=["movie_id", value_column, "statement_id"])
        .drop_duplicates()
    )

    return add_stable_row_ids(
        df,
        row_prefix,
        ["movie_id", value_column, "statement_id"],
    )


def entity_details_query(
    variable: str,
    qids: list[str],
    *,
    include_birth_date: bool = False,
) -> str:
    birth = (
        f"OPTIONAL {{ ?{variable} wdt:P569 ?birthDate . }}"
        if include_birth_date
        else ""
    )

    return PREFIXES + f"""
SELECT DISTINCT
    ?{variable}
    ?label
    ?description
    {"?birthDate" if include_birth_date else ""}
WHERE {{
    {qids_to_values(qids, variable)}

    OPTIONAL {{
        ?{variable} rdfs:label ?label .
        FILTER(LANG(?label) = "en")
    }}

    OPTIONAL {{
        ?{variable} schema:description ?description .
        FILTER(LANG(?description) = "en")
    }}

    {birth}
}}
"""


def extract_people(
    client: WDQSClient,
    person_qids: list[str],
    batch_size: int,
) -> pd.DataFrame:
    df = batch_query(
        client,
        person_qids,
        batch_size,
        lambda batch: entity_details_query(
            "person", batch, include_birth_date=True
        ),
        "people",
    )

    base = pd.DataFrame({"person_id": sorted(set(person_qids))})

    if df.empty:
        base["name"] = base["person_id"]
        base["description"] = None
        base["birth_date"] = None
        return add_stable_row_ids(base, "people", ["person_id"])

    df = df.rename(
        columns={
            "person": "person_id",
            "label": "name",
            "birthDate": "birth_date",
        }
    )
    df["person_id"] = df["person_id"].map(uri_to_qid)

    for col in ["person_id", "name", "description", "birth_date"]:
        if col not in df.columns:
            df[col] = None

    df = (
        df[["person_id", "name", "description", "birth_date"]]
        .dropna(subset=["person_id"])
        .groupby("person_id", as_index=False)
        .agg(
            {
                "name": first_non_empty,
                "description": first_non_empty,
                "birth_date": first_non_empty,
            }
        )
    )

    out = base.merge(df, on="person_id", how="left")
    out["name"] = out["name"].fillna(out["person_id"])

    return add_stable_row_ids(out, "people", ["person_id"])


def extract_simple_entities(
    client: WDQSClient,
    qids: list[str],
    batch_size: int,
    *,
    variable: str,
    id_column: str,
    name_column: str,
    namespace: str,
    row_prefix: str,
    include_description: bool = True,
) -> pd.DataFrame:
    qids = sorted(set(qids))
    base = pd.DataFrame({id_column: qids})

    if not qids:
        columns = [id_column, name_column]
        if include_description:
            columns.append("description")
        return add_stable_row_ids(
            pd.DataFrame(columns=columns),
            row_prefix,
            [id_column],
        )

    df = batch_query(
        client,
        qids,
        batch_size,
        lambda batch: entity_details_query(variable, batch),
        namespace,
    )

    if df.empty:
        base[name_column] = base[id_column]
        if include_description:
            base["description"] = None
        return add_stable_row_ids(base, row_prefix, [id_column])

    df = df.rename(
        columns={
            variable: id_column,
            "label": name_column,
        }
    )
    df[id_column] = df[id_column].map(uri_to_qid)

    wanted = [id_column, name_column]
    if include_description:
        wanted.append("description")

    for col in wanted:
        if col not in df.columns:
            df[col] = None

    aggregations = {
        name_column: first_non_empty,
    }
    if include_description:
        aggregations["description"] = first_non_empty

    df = (
        df[wanted]
        .dropna(subset=[id_column])
        .groupby(id_column, as_index=False)
        .agg(aggregations)
    )

    out = base.merge(df, on=id_column, how="left")
    out[name_column] = out[name_column].fillna(out[id_column])

    return add_stable_row_ids(out, row_prefix, [id_column])


def extract_person_citizenships(
    client: WDQSClient,
    person_qids: list[str],
    batch_size: int,
) -> pd.DataFrame:
    df = batch_query(
        client,
        person_qids,
        batch_size,
        lambda batch: statement_query("person", batch, "P27", "country"),
        "person_citizenships",
    )

    columns = ["person_id", "country_id", "statement_id"]

    if df.empty:
        return add_stable_row_ids(
            pd.DataFrame(columns=columns),
            "person_citizenships",
            columns,
        )

    df = df.rename(
        columns={
            "person": "person_id",
            "country": "country_id",
            "statement": "statement_id",
        }
    )

    for col in columns:
        if col not in df.columns:
            df[col] = None

    df["person_id"] = df["person_id"].map(uri_to_qid)
    df["country_id"] = df["country_id"].map(uri_to_qid)
    df["statement_id"] = df["statement_id"].map(uri_to_statement_id)

    df = (
        df[columns]
        .dropna(subset=["person_id", "country_id", "statement_id"])
        .drop_duplicates()
    )

    return add_stable_row_ids(
        df,
        "person_citizenships",
        ["person_id", "country_id", "statement_id"],
    )


def write_schema_metadata(metadata_dir: Path) -> None:
    schema = {
        "movies": {
            "primary_key": "movie_id",
            "columns": [
                "movie_id",
                "title",
                "description",
                "release_date",
                "duration",
                "movies_rownum",
            ],
        },
        "people": {
            "primary_key": "person_id",
            "columns": [
                "person_id",
                "name",
                "description",
                "birth_date",
                "people_rownum",
            ],
        },
        "genres": {
            "primary_key": "genre_id",
            "columns": [
                "genre_id",
                "name",
                "description",
                "genres_rownum",
            ],
        },
        "countries": {
            "primary_key": "country_id",
            "columns": [
                "country_id",
                "name",
                "description",
                "countries_rownum",
            ],
        },
        "directors": {
            "primary_key": "directors_rownum",
            "foreign_keys": {
                "movie_id": "movies.movie_id",
                "person_id": "people.person_id",
            },
        },
        "cast": {
            "primary_key": "cast_rownum",
            "foreign_keys": {
                "movie_id": "movies.movie_id",
                "person_id": "people.person_id",
            },
        },
        "movie_genres": {
            "primary_key": "movie_genres_rownum",
            "foreign_keys": {
                "movie_id": "movies.movie_id",
                "genre_id": "genres.genre_id",
            },
        },
        "movie_countries": {
            "primary_key": "movie_countries_rownum",
            "foreign_keys": {
                "movie_id": "movies.movie_id",
                "country_id": "countries.country_id",
            },
        },
        "person_citizenships": {
            "primary_key": "person_citizenships_rownum",
            "foreign_keys": {
                "person_id": "people.person_id",
                "country_id": "countries.country_id",
            },
        },
    }

    with (metadata_dir / "schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)


def write_postgres_schema(path: Path) -> None:
    ddl = r"""-- Generic PostgreSQL schema for datasets/wikidata_movies.
-- Import the entity tables before the relationship tables.
-- statement_id preserves the originating Wikidata statement node.

CREATE TABLE movies (
    movie_id TEXT PRIMARY KEY,
    title TEXT,
    description TEXT,
    release_date TIMESTAMPTZ,
    duration NUMERIC,
    movies_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE people (
    person_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    birth_date TIMESTAMPTZ,
    people_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE genres (
    genre_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    genres_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE countries (
    country_id TEXT PRIMARY KEY,
    name TEXT,
    description TEXT,
    countries_rownum TEXT UNIQUE NOT NULL
);

CREATE TABLE directors (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    person_id TEXT NOT NULL REFERENCES people(person_id),
    statement_id TEXT NOT NULL,
    directors_rownum TEXT PRIMARY KEY
);

CREATE TABLE cast (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    person_id TEXT NOT NULL REFERENCES people(person_id),
    statement_id TEXT NOT NULL,
    cast_rownum TEXT PRIMARY KEY
);

CREATE TABLE movie_genres (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    genre_id TEXT NOT NULL REFERENCES genres(genre_id),
    statement_id TEXT NOT NULL,
    movie_genres_rownum TEXT PRIMARY KEY
);

CREATE TABLE movie_countries (
    movie_id TEXT NOT NULL REFERENCES movies(movie_id),
    country_id TEXT NOT NULL REFERENCES countries(country_id),
    statement_id TEXT NOT NULL,
    movie_countries_rownum TEXT PRIMARY KEY
);

CREATE TABLE person_citizenships (
    person_id TEXT NOT NULL REFERENCES people(person_id),
    country_id TEXT NOT NULL REFERENCES countries(country_id),
    statement_id TEXT NOT NULL,
    person_citizenships_rownum TEXT PRIMARY KEY
);

CREATE INDEX idx_directors_movie ON directors(movie_id);
CREATE INDEX idx_directors_person ON directors(person_id);
CREATE INDEX idx_cast_movie ON cast(movie_id);
CREATE INDEX idx_cast_person ON cast(person_id);
CREATE INDEX idx_movie_genres_movie ON movie_genres(movie_id);
CREATE INDEX idx_movie_genres_genre ON movie_genres(genre_id);
CREATE INDEX idx_movie_countries_movie ON movie_countries(movie_id);
CREATE INDEX idx_movie_countries_country ON movie_countries(country_id);
CREATE INDEX idx_person_citizenships_person ON person_citizenships(person_id);
CREATE INDEX idx_person_citizenships_country ON person_citizenships(country_id);
"""
    path.write_text(ddl, encoding="utf-8")


def write_dataset_metadata(
    metadata_dir: Path,
    args: argparse.Namespace,
    counts: dict[str, int],
) -> None:
    metadata = {
        "dataset": "datasets/wikidata_movies",
        "version": "1.0",
        "source": "Wikidata",
        "source_endpoint": WDQS_ENDPOINT,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "language": "en",
        "film_class": "Q11424",
        "start_year": args.start_year,
        "end_year": args.end_year,
        "max_movies": args.max_movies,
        "per_year_limit": args.per_year_limit,
        "batch_size": args.batch_size,
        "selection": (
            "English-labelled direct instances of film (Q11424), with at least "
            "one director, cast member, genre, and country of origin; balanced "
            "deterministically across the requested years."
        ),
        "statement_policy": (
            "Relationship rows use p:/ps: Wikidata statement nodes and exclude "
            "deprecated-rank statements."
        ),
        "counts": counts,
    }

    with (metadata_dir / "dataset.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()

    if args.start_year > args.end_year:
        raise ValueError("--start-year must be <= --end-year")
    if args.max_movies <= 0:
        raise ValueError("--max-movies must be > 0")
    if args.per_year_limit <= 0:
        raise ValueError("--per-year-limit must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")

    root = args.output_dir
    csv_dir = root / "csv"
    raw_dir = root / "raw"
    metadata_dir = root / "metadata"
    cache_dir = root / ".cache"

    for directory in [csv_dir, raw_dir, metadata_dir, cache_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    client = WDQSClient(
        cache_dir,
        sleep_seconds=args.sleep,
        timeout=args.timeout,
        max_retries=args.max_retries,
        use_cache=not args.no_cache,
    )

    # ------------------------------------------------------------------
    # 1) Define the fixed movie universe
    # ------------------------------------------------------------------
    candidate_frames = []

    for year in range(args.start_year, args.end_year + 1):
        df = discover_movies_for_year(
            client,
            year,
            args.per_year_limit,
            raw_dir,
        )
        if not df.empty:
            candidate_frames.append(df)

    if not candidate_frames:
        raise RuntimeError("No movie candidates were returned by WDQS.")

    candidates = pd.concat(candidate_frames, ignore_index=True)
    movies = select_balanced_movies(candidates, args.max_movies)

    movies = movies[
        [
            "movie_id",
            "title",
            "description",
            "release_date",
            "duration",
        ]
    ].drop_duplicates("movie_id")

    movies = add_stable_row_ids(movies, "movies", ["movie_id"])
    movies.to_csv(csv_dir / "movies.csv", index=False)

    movie_qids = movies["movie_id"].tolist()
    print(f"\nSelected fixed movie universe: {len(movie_qids)} movies\n")

    # ------------------------------------------------------------------
    # 2) Movie relations, preserving Wikidata statement IDs
    # ------------------------------------------------------------------
    directors = extract_movie_relation(
        client,
        movie_qids,
        args.batch_size,
        property_id="P57",
        value_var="person",
        value_column="person_id",
        namespace="directors",
        row_prefix="directors",
    )

    cast = extract_movie_relation(
        client,
        movie_qids,
        args.batch_size,
        property_id="P161",
        value_var="person",
        value_column="person_id",
        namespace="cast",
        row_prefix="cast",
    )

    movie_genres = extract_movie_relation(
        client,
        movie_qids,
        args.batch_size,
        property_id="P136",
        value_var="genre",
        value_column="genre_id",
        namespace="movie_genres",
        row_prefix="movie_genres",
    )

    movie_countries = extract_movie_relation(
        client,
        movie_qids,
        args.batch_size,
        property_id="P495",
        value_var="country",
        value_column="country_id",
        namespace="movie_countries",
        row_prefix="movie_countries",
    )

    # ------------------------------------------------------------------
    # 3) People = directors ∪ cast
    # ------------------------------------------------------------------
    person_qids = sorted(
        set(directors.get("person_id", pd.Series(dtype=str)).dropna())
        | set(cast.get("person_id", pd.Series(dtype=str)).dropna())
    )

    people = extract_people(client, person_qids, args.batch_size)

    # ------------------------------------------------------------------
    # 4) Person citizenships
    # ------------------------------------------------------------------
    person_citizenships = extract_person_citizenships(
        client,
        person_qids,
        args.batch_size,
    )

    # ------------------------------------------------------------------
    # 5) Dimension tables
    # ------------------------------------------------------------------
    genre_qids = sorted(
        set(movie_genres.get("genre_id", pd.Series(dtype=str)).dropna())
    )

    country_qids = sorted(
        set(movie_countries.get("country_id", pd.Series(dtype=str)).dropna())
        | set(
            person_citizenships.get(
                "country_id", pd.Series(dtype=str)
            ).dropna()
        )
    )

    genres = extract_simple_entities(
        client,
        genre_qids,
        args.batch_size,
        variable="genre",
        id_column="genre_id",
        name_column="name",
        namespace="genres",
        row_prefix="genres",
    )

    countries = extract_simple_entities(
        client,
        country_qids,
        args.batch_size,
        variable="country",
        id_column="country_id",
        name_column="name",
        namespace="countries",
        row_prefix="countries",
    )

    # ------------------------------------------------------------------
    # 6) Save
    # ------------------------------------------------------------------
    outputs = {
        "movies": movies,
        "people": people,
        "directors": directors,
        "cast": cast,
        "genres": genres,
        "movie_genres": movie_genres,
        "countries": countries,
        "movie_countries": movie_countries,
        "person_citizenships": person_citizenships,
    }

    for name, df in outputs.items():
        path = csv_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"[saved] {path} -> {len(df):,} rows")

    write_schema_metadata(metadata_dir)
    write_postgres_schema(root / "schema.sql")

    counts = {name: len(df) for name, df in outputs.items()}
    write_dataset_metadata(metadata_dir, args, counts)

    print("\nDone.")
    print(f"Dataset directory: {root.resolve()}")
    print(f"CSV directory:     {csv_dir.resolve()}")
    print(f"PostgreSQL DDL:    {(root / 'schema.sql').resolve()}")


if __name__ == "__main__":
    main()
