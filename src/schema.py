"""
Shared banking schema + SQLite database builder.

The schema mirrors the `customer-spending-risk-analytics` project so the fine-tuned
model writes SQL for the exact same database. We expose:
  * SCHEMA_DDL   - the CREATE TABLE text used in the prompt (the model's "context")
  * build_sqlite - create a populated SQLite DB used for execution-accuracy eval
  * VALUES       - the categorical domains used to synthesise diverse questions
"""
from __future__ import annotations

import os
import sqlite3

import numpy as np

# The schema context shown to the model in every prompt.
SCHEMA_DDL = """CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    signup_date  DATE,
    age          INTEGER,
    city         TEXT,
    segment      TEXT   -- one of: retail, affluent, corporate
);
CREATE TABLE transactions (
    txn_id       INTEGER PRIMARY KEY,
    customer_id  INTEGER,
    txn_date     DATE,
    amount       REAL,
    category     TEXT,  -- groceries, travel, dining, shopping, utilities, fuel, healthcare, entertainment
    channel      TEXT,  -- pos, online, atm, upi
    is_flagged   INTEGER, -- 1 if fraud/AML flagged else 0
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);"""

VALUES = {
    "city": ["Mumbai", "Delhi", "Bengaluru", "Pune", "Chennai", "Hyderabad"],
    "segment": ["retail", "affluent", "corporate"],
    "category": ["groceries", "travel", "dining", "shopping", "utilities",
                 "fuel", "healthcare", "entertainment"],
    "channel": ["pos", "online", "atm", "upi"],
}


def build_sqlite(path: str, n_customers: int = 300, seed: int = 11) -> str:
    """Create and populate a SQLite database for execution-based evaluation."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)

    con = sqlite3.connect(path)
    cur = con.cursor()
    for stmt in SCHEMA_DDL.split(";"):
        if stmt.strip():
            cur.execute(stmt)

    seg_scale = {"retail": 1.0, "affluent": 3.0, "corporate": 8.0}
    customers = []
    for cid in range(1, n_customers + 1):
        seg = rng.choice(VALUES["segment"], p=[0.7, 0.22, 0.08])
        signup = f"202{rng.integers(1,5)}-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}"
        customers.append((cid, signup, int(rng.integers(21, 68)),
                          str(rng.choice(VALUES["city"])), str(seg)))
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    txns = []
    tid = 1
    for cid, _signup, _age, _city, seg in customers:
        base = seg_scale[seg]
        for _ in range(int(rng.integers(20, 80))):
            amount = round(float(rng.lognormal(7.0, 0.8) * base), 2)
            month = int(rng.integers(1, 13))
            day = int(rng.integers(1, 29))
            flagged = int(rng.uniform() < 0.01)
            txns.append((tid, cid, f"2024-{month:02d}-{day:02d}", amount,
                         str(rng.choice(VALUES["category"])),
                         str(rng.choice(VALUES["channel"])), flagged))
            tid += 1
    cur.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)", txns)

    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    p = build_sqlite(os.path.join(os.path.dirname(__file__), "..", "data", "banking.db"))
    print("Built SQLite DB at", os.path.abspath(p))
