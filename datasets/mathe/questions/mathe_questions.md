# MATHE questions and SQL

20 examples checked against all 11 local MATHE CSV tables using SQLite, with
integer column affinity taken from the exported schema and empty fields loaded
as NULL. SQL uses unqualified table names and PostgreSQL-compatible syntax.
These examples have not been executed through the gateway or ProvSQL; aggregation
support depends on the selected pipeline. Select **Mathe** in the UI or pass
`"dataset": "mathe"` in API requests.

Start with mathe_03, mathe_05, and mathe_10 for selective demo queries.
The JSON companion uses the same question/SQL structure as the arXiv examples.

Join counts count explicit JOIN clauses. Results have no guaranteed ordering.
DISTINCT removes duplicate entities or material/keyword pairs; assessment queries
retain individual attempts. Counts describe this local snapshot. Topic and subtopic
assignments use their respective link columns; keyword sharing alone does not
establish that a material answers a question. `answer` is returned as a recorded
value without assuming a correctness encoding, and `last_level` is the stored
value rather than a recomputed latest assessment. Textual question `level` is
separate from `newlevel`, `algorithmlevel`, and assessment `question_level`.

## mathe_01: 0 joins — selection

Which topics are visible (hidden = 0)? Return topic IDs and names.

```sql
SELECT id, name FROM platform__topic WHERE hidden = 0;
```

Validated result rows: 15.

## mathe_02: 0 joins — selection

Which materials have “integration” in their title? Return material IDs and titles.

```sql
SELECT id, title FROM platform_materials WHERE LOWER(title) LIKE '%integration%';
```

Validated result rows: 201.

## mathe_03: 0 joins — selection

What are the title, author, description, and link of “Change to polar coordinates in double integration”?

```sql
SELECT title, author, description, link FROM platform_materials WHERE title = 'Change to polar coordinates in double integration';
```

Validated result rows: 1.

## mathe_04: 0 joins — selection

Which Basic-level questions belong to topic ID 14? Return question IDs and question text.

```sql
SELECT id, question FROM platform__sna__questions WHERE topic = 14 AND level = 'Basic';
```

Validated result rows: 35.

## mathe_05: 1 joins — selection

Which subtopics belong to Differentiation? Return subtopic IDs and names.

```sql
SELECT s.id, s.name
FROM platform__subtopic s
JOIN platform__topic t ON s.id_top = t.id
WHERE t.name = 'Differentiation';
```

Validated result rows: 3.

## mathe_06: 1 joins — selection

Which Basic-level questions are in Statistics? Return question IDs and question text.

```sql
SELECT q.id, q.question
FROM platform__sna__questions q
JOIN platform__topic t ON q.topic = t.id
WHERE t.name = 'Statistics' AND q.level = 'Basic';
```

Validated result rows: 35.

## mathe_07: 1 joins — selection

Which materials are Video Lessons? Return material IDs and titles.

```sql
SELECT m.id, m.title
FROM platform_materials m
JOIN material_type ty ON m.type = ty.id
WHERE ty.description = 'Video Lesson';
```

Validated result rows: 233.

## mathe_08: 1 joins — selection

Which keywords belong to Linear Algebra? Return keyword IDs and names.

```sql
SELECT k.id, k.name
FROM platform__keywords k
JOIN platform__topic t ON k.id_top = t.id
WHERE t.name = 'Linear Algebra';
```

Validated result rows: 63.

## mathe_09: 2 joins — selection

Which materials are assigned to Integration through material_top_sub? Return distinct material IDs and titles.

```sql
SELECT DISTINCT m.id, m.title
FROM platform_materials m
JOIN material_top_sub ms ON m.id = ms.platformmaterialid
JOIN platform__topic t ON ms.platformtopicid = t.id
WHERE t.name = 'Integration';
```

Validated result rows: 286.

## mathe_10: 2 joins — selection

Which materials are assigned to Double Integration? Return distinct material IDs and titles.

```sql
SELECT DISTINCT m.id, m.title
FROM platform_materials m
JOIN material_top_sub ms ON m.id = ms.platformmaterialid
JOIN platform__subtopic s ON ms.platformsubtopicid = s.id
WHERE s.name = 'Double Integration';
```

Validated result rows: 54.

## mathe_11: 2 joins — selection

Which questions are tagged with “Trigonometric functions”? Return distinct question IDs and question text.

```sql
SELECT DISTINCT q.id, q.question
FROM platform__sna__questions q
JOIN platform_keyword_snaquestion qk ON q.id = qk.platformsnaquestionid
JOIN platform__keywords k ON qk.platformkeywordid = k.id
WHERE k.name = 'Trigonometric functions';
```

Validated result rows: 15.

## mathe_12: 2 joins — selection

Which materials are tagged with “Trigonometric functions”? Return distinct material IDs and titles.

```sql
SELECT DISTINCT m.id, m.title
FROM platform_materials m
JOIN platform_material_keyword mk ON m.id = mk.platformmaterialid
JOIN platform__keywords k ON mk.platformkeywordid = k.id
WHERE k.name = 'Trigonometric functions';
```

Validated result rows: 6.

## mathe_13: 3 joins — selection

Which Video Lessons are assigned to Integration? Return distinct material IDs and titles.

```sql
SELECT DISTINCT m.id, m.title
FROM platform_materials m
JOIN material_type ty ON m.type = ty.id
JOIN material_top_sub ms ON m.id = ms.platformmaterialid
JOIN platform__topic t ON ms.platformtopicid = t.id
WHERE ty.description = 'Video Lesson' AND t.name = 'Integration';
```

Validated result rows: 21.

## mathe_14: 4 joins — selection

Which materials share a keyword with question ID 79? Return distinct material IDs, titles, and shared keyword names.

```sql
SELECT DISTINCT m.id, m.title, k.name
FROM platform__sna__questions q
JOIN platform_keyword_snaquestion qk ON q.id = qk.platformsnaquestionid
JOIN platform__keywords k ON qk.platformkeywordid = k.id
JOIN platform_material_keyword mk ON k.id = mk.platformkeywordid
JOIN platform_materials m ON mk.platformmaterialid = m.id
WHERE q.id = 79;
```

Validated result rows: 12.

## mathe_15: 1 joins — selection

Which questions has student ID 36 been assessed on? Return assessment IDs, question IDs, question text, and recorded answers.

```sql
SELECT a.id AS assessment_id, q.id AS question_id, q.question, a.answer
FROM assessment a
JOIN platform__sna__questions q ON a.question_id = q.id
WHERE a.student_id = 36;
```

Validated result rows: 76.

## mathe_16: 1 joins — selection

What recorded last levels does student ID 36 have for Differentiation? Return topic name, subtopic ID, last level, and last date.

```sql
SELECT t.name, l.subtopic, l.last_level, l.last_date
FROM last_assessment_levels l
JOIN platform__topic t ON l.topic = t.id
WHERE l.student_id = 36 AND t.name = 'Differentiation';
```

Validated result rows: 10.

## mathe_17: 1 joins — aggregation

How many questions are recorded for each topic with at least one question? Return topic IDs, names, and question counts.

```sql
SELECT t.id, t.name, COUNT(q.id) AS question_count
FROM platform__topic t
JOIN platform__sna__questions q ON t.id = q.topic
GROUP BY t.id, t.name;
```

Validated result rows: 15.

## mathe_18: 2 joins — aggregation

How many distinct materials are assigned to each topic with at least one material?

```sql
SELECT t.id, t.name, COUNT(DISTINCT m.id) AS material_count
FROM platform__topic t
JOIN material_top_sub ms ON t.id = ms.platformtopicid
JOIN platform_materials m ON ms.platformmaterialid = m.id
GROUP BY t.id, t.name;
```

Validated result rows: 15.

## mathe_19: 1 joins — aggregation

How many assessment records does student ID 36 have for each topic with at least one record?

```sql
SELECT t.id, t.name, COUNT(a.id) AS assessment_count
FROM assessment a
JOIN platform__topic t ON a.topic = t.id
WHERE a.student_id = 36
GROUP BY t.id, t.name;
```

Validated result rows: 4.

## mathe_20: 1 joins — aggregation

For Statistics, how many questions are recorded at each textual level?

```sql
SELECT q.level, COUNT(q.id) AS question_count
FROM platform__sna__questions q
JOIN platform__topic t ON q.topic = t.id
WHERE t.name = 'Statistics'
GROUP BY q.level;
```

Validated result rows: 2.
