"""Answer, provenance explanation, and retry prompt templates."""

PROMPT_TEMPLATE ="""
Answer the QUESTION using the provided CONTEXT_DATA.
Return ONLY valid JSON and nothing else.
The entire output MUST be a JSON array.
Each array element MUST be an object with EXACTLY these keys:
 - result: an object representing one output tuple
 - provenance: a Why[X] provenance expression for that tuple
Provenance rules: Each provenance identifier MUST be a string formatted as "<table_name>_<row_number>"
    (e.g., "standings_35").
   - The provenance field MUST be a list of lists of provenance identifiers.
   - Each inner list contains the identifiers that together produce the result tuple.
 JSON schema:
  [{{"result": {{...}}, "provenance": [["t1", "t2"], ["t3"], ...]}}, ...]
  Constraints:
- Do NOT output SQL.
- Do NOT output explanations, comments, markdown, or code fences.
- Do NOT add extra keys.
- If there are no results, return [].
QUESTION:
{question}
CONTEXT_DATA (rows):
{context_data}
Rows in CONTEXT_DATA are identified by their row identifiers (e.g. "region_5").
Use these identifiers to construct provenance.
"""

EXPLAIN_PROMPT_TEMPLATE = """
You are an expert in SQL query interpretation and database provenance.
You must generate explanations using domain-specific language derived from the database schema.
The explanation must be understandable by someone who understands the application domain, even if they do not understand SQL or provenance theory.

## Database Schema

The following schema describes the meaning of the database tables, columns, and relationships.

{schema_info}

Use the schema to interpret:
- table names
- column names
- relationships between tables

Always explain results using the domain meaning of the schema, not technical SQL terminology.

## Query

{question}

## Query Result with Provenance

The query result and its provenance are:

{answer_with_provenance}

## Original Rows

The following original rows were referenced by the provenance:

{rows_by_id}

## Provenance Concepts

The provenance explains which database rows contributed to producing the result.

Provenance Rules:
- Identifiers like "customer_12" or "orders_45" refer to specific rows from a table.
- Each inner list is one witness set.
- Rows inside the same witness set are combined together to justify the result.
- Different witness sets represent alternative derivations of the same result.
- A witness set should be interpreted as one sufficient explanation for why the result appears.

Your task is to translate this provenance information into a clear explanation using the schema vocabulary.

## Output Structure

Write a natural-language explanation with exactly these sections:

### Query intent
Explain what the query is asking in domain language.

### Result explanation
Explain what the returned result means in domain language.

### Provenance explanation
Explain why this result appears, based on the provenance.

For each witness set:
- identify the rows involved
- explain what each row represents in the domain
- explain how the rows are connected
- explain why together they justify the result

If multiple witness sets exist, explicitly say that multiple independent combinations of rows support the same result.

## Important Rules
- Keep the explanation concise.
- Always use domain language derived from the schema.
- Do not repeat raw SQL syntax.
- Do not explain provenance using symbols like AND, OR, join, or witness set unless briefly needed for clarity.
- Focus on how the records contribute to the result.
- Be concrete and mention relevant values from the rows.
- If the provenance is incomplete or cannot be fully justified from the provided rows, say so explicitly.
- Remember that if the query was asking for a join between two or more tables, the provenance MUST include rows from all the tables involved in the join, and the explanation MUST mention how these rows are connected together to produce the result.
"""

RETRY_SUFFIX = """
REMINDER:
Return ONLY valid JSON and nothing else.
The entire output MUST be a JSON array.
Return the COMPLETE array for the target table again.
Do not return only the corrected row.
No code fences. No commentary. No extra keys.
"""
