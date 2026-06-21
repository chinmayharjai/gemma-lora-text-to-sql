"""
Prompt formatting shared by training, inference and evaluation.

We frame the task as instruction following: the model is given the database
schema and a question, and must return ONLY the SQL query. Using a single,
consistent format everywhere is what lets the fine-tuned adapter generalise.
"""
from __future__ import annotations

SYSTEM = (
    "You are an expert data analyst who writes correct SQLite queries. "
    "Given a database schema and a question, respond with ONLY the SQL query "
    "that answers it, with no explanation and no markdown fences."
)


def user_prompt(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"


def to_messages(schema: str, question: str) -> list[dict]:
    """Chat-format messages; apply the model's chat template on top of this."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(schema, question)},
    ]


def clean_sql(text: str) -> str:
    """Post-process a model completion into a bare SQL string."""
    t = text.strip()
    # Strip common markdown fences if the model adds them.
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("sql"):
            t = t[3:]
    t = t.strip()
    # Keep only up to the first statement terminator if multiple lines of prose follow.
    if ";" in t:
        t = t[: t.index(";") + 1]
    return t.strip()
