# rel-arxiv questions and SQL

20 examples checked against the full local CSV export using DuckDB. SQL uses
lower-case table names and quoted original column names; load `paperAuthors.csv`
as `paperauthors` and `paperCategories.csv` as `papercategories`. The SQL also uses
PostgreSQL-compatible syntax, but has not been executed through the Gateway or
ProvSQL. These are query examples, not a claim that every aggregation is supported
by every retrieval pipeline.

Join count means the number of explicit JOIN clauses, including repeated table
aliases. Result ordering is unspecified.  removes duplicate entity or
pair results; removing it changes SQL multiplicities and provenance.

`Category` contains numeric codes in this export; code 42 is not a category name
or a Category_ID. Primary category and assignments in `papercategories` are separate
relationships. A citation points from `Paper_ID` (citing) to `References_Paper_ID`
(cited). Date filters below use the paper's submission date, not the link timestamp.
Counts describe this local snapshot and may differ for another export.

## arxiv_01: 0 joins

Which papers submitted in January 2023 have “neural” in their title? Return paper IDs and titles.

```sql
SELECT p."Paper_ID", p."Title"
FROM papers p
WHERE p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2023-02-01'
  AND LOWER(p."Title") LIKE '%neural%';
```

Validated result rows: 35.

## arxiv_02: 0 joins

How many papers were submitted during 2023?

```sql
SELECT COUNT(*) AS paper_count
FROM papers p
WHERE p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2024-01-01';
```

Validated result rows: 1.

## arxiv_03: 0 joins

Which authors have a recorded, nonempty ORCID? Return author IDs, names, and ORCIDs.

```sql
SELECT a."Author_ID", a."Name", a."ORCID"
FROM authors a
WHERE a."ORCID" IS NOT NULL AND TRIM(a."ORCID") <> '';
```

Validated result rows: 143,691.

## arxiv_04: 1 joins

Which papers submitted in January 2023 have primary category code 42? Return paper IDs, titles, and the category code.

```sql
SELECT p."Paper_ID", p."Title", c."Category"
FROM papers p
JOIN categories c ON p."Primary_Category_ID" = c."Category_ID"
WHERE c."Category" = 42
  AND p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2023-02-01';
```

Validated result rows: 6.

## arxiv_05: 1 joins

How many  papers from 2023 does each primary category contain? Return category IDs, codes, and counts for categories with at least one paper.

```sql
SELECT c."Category_ID", c."Category", COUNT( p."Paper_ID") AS paper_count
FROM papers p
JOIN categories c ON p."Primary_Category_ID" = c."Category_ID"
WHERE p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2024-01-01'
GROUP BY c."Category_ID", c."Category";
```

Validated result rows: 51.

## arxiv_06: 1 joins

Who are the authors linked to paper ID 0? Return each  author ID and name.

```sql
SELECT  a."Author_ID", a."Name"
FROM paperauthors pa
JOIN authors a ON pa."Author_ID" = a."Author_ID"
WHERE pa."Paper_ID" = 0;
```

Validated result rows: 1.

## arxiv_07: 2 joins

Which papers are attributed to author ID 0? Return  paper IDs and titles, together with the author name.

```sql
SELECT  p."Paper_ID", p."Title", a."Name"
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers p ON pa."Paper_ID" = p."Paper_ID"
WHERE a."Author_ID" = 0;
```

Validated result rows: 1.

## arxiv_08: 2 joins

Which  citing–cited paper pairs have a citing paper submitted in January 2023? Return both paper IDs and titles.

```sql
SELECT  src."Paper_ID" AS citing_id, src."Title" AS citing_title,
       dst."Paper_ID" AS cited_id, dst."Title" AS cited_title
FROM citations ci
JOIN papers src ON ci."Paper_ID" = src."Paper_ID"
JOIN papers dst ON ci."References_Paper_ID" = dst."Paper_ID"
WHERE src."Submission_Date" >= '2023-01-01'
  AND src."Submission_Date" < '2023-02-01';
```

Validated result rows: 34,632.

## arxiv_09: 2 joins

Which papers have category code 42 assigned through the paperCategories table? Return  paper IDs and titles.

```sql
SELECT  p."Paper_ID", p."Title"
FROM papers p
JOIN papercategories pc ON p."Paper_ID" = pc."Paper_ID"
JOIN categories c ON pc."Category_ID" = c."Category_ID"
WHERE c."Category" = 42;
```

Validated result rows: 3.

## arxiv_10: 3 joins

Which authors wrote papers submitted in January 2023 with primary category code 42? Return  author IDs and names.

```sql
SELECT  a."Author_ID", a."Name"
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers p ON pa."Paper_ID" = p."Paper_ID"
JOIN categories c ON p."Primary_Category_ID" = c."Category_ID"
WHERE c."Category" = 42
  AND p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2023-02-01';
```

Validated result rows: 4.

## arxiv_11: 3 joins

For each author, how many  papers submitted in 2023 have primary category code 42? Include only authors with at least two such papers.

```sql
SELECT a."Author_ID", a."Name", COUNT( p."Paper_ID") AS paper_count
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers p ON pa."Paper_ID" = p."Paper_ID"
JOIN categories c ON p."Primary_Category_ID" = c."Category_ID"
WHERE c."Category" = 42
  AND p."Submission_Date" >= '2023-01-01'
  AND p."Submission_Date" < '2024-01-01'
GROUP BY a."Author_ID", a."Name"
HAVING COUNT( p."Paper_ID") >= 2;
```

Validated result rows: 7.

## arxiv_12: 4 joins

Which papers are cited by papers written by author ID 4? Return  cited paper IDs and titles.

```sql
SELECT  dst."Paper_ID", dst."Title"
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers src ON pa."Paper_ID" = src."Paper_ID"
JOIN citations ci ON src."Paper_ID" = ci."Paper_ID"
JOIN papers dst ON ci."References_Paper_ID" = dst."Paper_ID"
WHERE a."Author_ID" = 4;
```

Validated result rows: 23.


## Questions using titles and author names

These examples filter on actual titles and names from the CSV export. Exact title
and name matches can refer to multiple records; they are not assumed to be unique.

## arxiv_13: 2 joins

Who wrote “Moving unstable particles and special relativity”? Return the authors’ names.

```sql
SELECT  a."Name"
FROM papers p
JOIN paperauthors pa ON p."Paper_ID" = pa."Paper_ID"
JOIN authors a ON pa."Author_ID" = a."Author_ID"
WHERE p."Title" = 'Moving unstable particles and special relativity';
```

Validated result rows: 1.

## arxiv_14: 2 joins

Which papers were written by Stefanovich Eugene V.? Return their titles.

```sql
SELECT  p."Title"
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers p ON pa."Paper_ID" = p."Paper_ID"
WHERE a."Name" = 'Stefanovich Eugene V.';
```

Validated result rows: 1.

## arxiv_15: 4 joins

Which papers are cited by papers written by Koch Roland J.? Return the cited paper titles.

```sql
SELECT  dst."Title"
FROM authors a
JOIN paperauthors pa ON a."Author_ID" = pa."Author_ID"
JOIN papers src ON pa."Paper_ID" = src."Paper_ID"
JOIN citations ci ON src."Paper_ID" = ci."Paper_ID"
JOIN papers dst ON ci."References_Paper_ID" = dst."Paper_ID"
WHERE a."Name" = 'Koch Roland J.';
```

Validated result rows: 23.

## arxiv_16: 0 joins

When was “Moving unstable particles and special relativity” submitted, and what is its abstract?

```sql
SELECT p."Submission_Date", p."Abstract"
FROM papers p
WHERE p."Title" = 'Moving unstable particles and special relativity';
```

Validated result rows: 1.

## arxiv_17: 2 joins

Which papers cite “Moving unstable particles and special relativity”? Return their titles.

```sql
SELECT  src."Title"
FROM papers dst
JOIN citations ci ON dst."Paper_ID" = ci."References_Paper_ID"
JOIN papers src ON ci."Paper_ID" = src."Paper_ID"
WHERE dst."Title" = 'Moving unstable particles and special relativity';
```

Validated result rows: 0.


## Papers with multiple authors

## arxiv_18: 2 joins

Who wrote “Robust memristors based on layered two-dimensional materials”? Return all  author IDs and names.

```sql
SELECT  a.Author_ID, a.Name
FROM papers p
JOIN paperauthors pa ON p.Paper_ID = pa.Paper_ID
JOIN authors a ON pa.Author_ID = a.Author_ID
WHERE p.Title = 'Robust memristors based on layered two-dimensional materials';
```

Validated result rows: 4.

## arxiv_19: 2 joins

Who wrote “Super-Resolution Quantum Imaging at the Heisenberg Limit”? Return all  author IDs and names.

```sql
SELECT  a."Author_ID", a."Name"
FROM papers p
JOIN paperauthors pa ON p."Paper_ID" = pa."Paper_ID"
JOIN authors a ON pa."Author_ID" = a."Author_ID"
WHERE p."Title" = 'Super-Resolution Quantum Imaging at the Heisenberg Limit';
```

Validated result rows: 4.

## arxiv_20: 2 joins

Who wrote “Comparing standard distribution and its Tsallis form of transverse momenta in high energy collisions”? Return all  author IDs and names.

```sql
SELECT  a."Author_ID", a."Name"
FROM papers p
JOIN paperauthors pa ON p."Paper_ID" = pa."Paper_ID"
JOIN authors a ON pa."Author_ID" = a."Author_ID"
WHERE p."Title" = 'Comparing standard distribution and its Tsallis form of transverse momenta in high energy collisions';
```

Validated result rows: 3.

