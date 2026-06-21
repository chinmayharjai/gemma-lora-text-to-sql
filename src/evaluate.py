"""
Execution-based evaluation for Text-to-SQL.

The right way to score Text-to-SQL is not string match (many correct queries
look different) but **execution accuracy**: run the predicted SQL and the gold
SQL against the same database and compare the result sets. We also report exact
(normalised string) match for reference.

Usage as a library:
    from evaluate import execution_accuracy
    metrics = execution_accuracy(predictions, golds, db_path)

`predictions` and `golds` are lists of SQL strings (same length/order).
"""
from __future__ import annotations

import sqlite3


def _run(con: sqlite3.Connection, sql: str):
    try:
        cur = con.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        # Order-insensitive comparison: sort the rows (results of GROUP BY etc.
        # may differ in order but be equivalent).
        return ("ok", sorted([tuple(str(x) for x in r) for r in rows]))
    except Exception as e:  # noqa: BLE001
        return ("error", str(e))


def _norm(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";")


def execution_accuracy(predictions, golds, db_path: str) -> dict:
    con = sqlite3.connect(db_path)
    n = len(golds)
    exec_correct = 0
    exact = 0
    valid = 0
    details = []
    for pred, gold in zip(predictions, golds):
        gstatus, gres = _run(con, gold)
        pstatus, pres = _run(con, pred)
        is_valid = pstatus == "ok"
        is_exec = is_valid and gstatus == "ok" and pres == gres
        is_exact = _norm(pred) == _norm(gold)
        valid += int(is_valid)
        exec_correct += int(is_exec)
        exact += int(is_exact)
        details.append({"pred": pred, "gold": gold,
                        "valid": is_valid, "exec_match": is_exec, "exact": is_exact})
    con.close()
    return {
        "n": n,
        "execution_accuracy": exec_correct / n if n else 0.0,
        "valid_sql_rate": valid / n if n else 0.0,
        "exact_match": exact / n if n else 0.0,
        "details": details,
    }


if __name__ == "__main__":
    # Self-test: feeding gold as predictions must yield 100% execution accuracy.
    import json
    import os

    from schema import build_sqlite

    here = os.path.dirname(__file__)
    db = build_sqlite(os.path.join(here, "..", "data", "banking.db"))
    test_path = os.path.join(here, "..", "data", "test.jsonl")
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    golds = [r["sql"] for r in rows]
    m = execution_accuracy(golds, golds, db)
    print(f"Self-test on {m['n']} gold queries:")
    print(f"  execution_accuracy = {m['execution_accuracy']:.3f} (expect 1.000)")
    print(f"  valid_sql_rate     = {m['valid_sql_rate']:.3f} (expect 1.000)")
