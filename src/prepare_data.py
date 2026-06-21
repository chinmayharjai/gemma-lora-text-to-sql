"""
Synthesize a banking Text-to-SQL instruction dataset.

Each example is a (question -> SQL) pair grounded in the shared banking schema
(see schema.py). We build many *template families*, each with several natural
paraphrases and randomly sampled values, to produce a diverse dataset. All gold
SQL is valid SQLite that executes against the DB built by `schema.build_sqlite`,
which is what makes execution-accuracy evaluation possible.

Output: data/train.jsonl, data/val.jsonl, data/test.jsonl
Each row: {"question": ..., "sql": ..., "schema": SCHEMA_DDL}
"""
from __future__ import annotations

import json
import os
import random

from schema import SCHEMA_DDL, VALUES

random.seed(7)

CITIES = VALUES["city"]
SEGMENTS = VALUES["segment"]
CATEGORIES = VALUES["category"]
CHANNELS = VALUES["channel"]


def _norm(sql: str) -> str:
    return " ".join(sql.split())


# Each family is a function returning a list of (question, sql) for sampled params.
def fam_count_segment():
    s = random.choice(SEGMENTS)
    sql = f"SELECT COUNT(*) FROM customers WHERE segment = '{s}';"
    qs = [
        f"How many {s} customers are there?",
        f"Count the number of customers in the {s} segment.",
        f"What is the total count of {s} segment customers?",
    ]
    return [(random.choice(qs), sql)]


def fam_count_city():
    c = random.choice(CITIES)
    sql = f"SELECT COUNT(*) FROM customers WHERE city = '{c}';"
    qs = [
        f"How many customers are from {c}?",
        f"Count customers located in {c}.",
        f"Number of customers in the city of {c}?",
    ]
    return [(random.choice(qs), sql)]


def fam_customers_age_city():
    age = random.choice([25, 30, 35, 40, 45, 50, 60])
    c = random.choice(CITIES)
    sql = f"SELECT customer_id FROM customers WHERE age > {age} AND city = '{c}';"
    qs = [
        f"List the customer ids of customers older than {age} in {c}.",
        f"Which customers in {c} are above {age} years old?",
        f"Show customer ids from {c} with age greater than {age}.",
    ]
    return [(random.choice(qs), sql)]


def fam_total_spend_customer():
    cid = random.randint(1, 300)
    sql = f"SELECT SUM(amount) FROM transactions WHERE customer_id = {cid};"
    qs = [
        f"What is the total amount spent by customer {cid}?",
        f"Find the total transaction amount for customer {cid}.",
        f"How much has customer {cid} spent in total?",
    ]
    return [(random.choice(qs), sql)]


def fam_avg_amount_category():
    cat = random.choice(CATEGORIES)
    sql = f"SELECT AVG(amount) FROM transactions WHERE category = '{cat}';"
    qs = [
        f"What is the average transaction amount for {cat}?",
        f"Find the mean spend on {cat}.",
        f"Average amount spent per {cat} transaction?",
    ]
    return [(random.choice(qs), sql)]


def fam_flagged_count():
    sql = "SELECT COUNT(*) FROM transactions WHERE is_flagged = 1;"
    qs = [
        "How many transactions were flagged?",
        "Count the number of flagged transactions.",
        "What is the total number of fraud-flagged transactions?",
    ]
    return [(random.choice(qs), sql)]


def fam_spend_per_segment():
    sql = _norm("""SELECT c.segment, SUM(t.amount) AS total_spend
                   FROM customers c JOIN transactions t
                   ON c.customer_id = t.customer_id
                   GROUP BY c.segment;""")
    qs = [
        "What is the total spend per customer segment?",
        "Show total transaction amount grouped by segment.",
        "Break down total spending by customer segment.",
    ]
    return [(random.choice(qs), sql)]


def fam_top_n_spenders():
    n = random.choice([3, 5, 10])
    sql = _norm(f"""SELECT customer_id, SUM(amount) AS total_spend
                    FROM transactions GROUP BY customer_id
                    ORDER BY total_spend DESC LIMIT {n};""")
    qs = [
        f"Who are the top {n} customers by total spend?",
        f"List the {n} highest-spending customers.",
        f"Show the top {n} customers ranked by total transaction amount.",
    ]
    return [(random.choice(qs), sql)]


def fam_category_by_channel():
    cat = random.choice(CATEGORIES)
    sql = _norm(f"""SELECT channel, SUM(amount) AS total
                    FROM transactions WHERE category = '{cat}'
                    GROUP BY channel;""")
    qs = [
        f"What is the total {cat} spend per channel?",
        f"Break down {cat} spending by channel.",
        f"Show total amount spent on {cat} grouped by channel.",
    ]
    return [(random.choice(qs), sql)]


def fam_amount_threshold_count():
    thr = random.choice([10000, 25000, 50000, 100000])
    sql = f"SELECT COUNT(*) FROM transactions WHERE amount > {thr};"
    qs = [
        f"How many transactions are larger than {thr}?",
        f"Count transactions with an amount above {thr}.",
        f"Number of transactions exceeding {thr}?",
    ]
    return [(random.choice(qs), sql)]


def fam_monthly_spend():
    sql = _norm("""SELECT strftime('%Y-%m', txn_date) AS month, SUM(amount) AS total
                   FROM transactions GROUP BY month ORDER BY month;""")
    qs = [
        "What is the total spend per month?",
        "Show monthly total transaction amounts.",
        "Break down spending by month.",
    ]
    return [(random.choice(qs), sql)]


def fam_count_by_segment_group():
    sql = "SELECT segment, COUNT(*) FROM customers GROUP BY segment;"
    qs = [
        "How many customers are in each segment?",
        "Count customers grouped by segment.",
        "Show the number of customers per segment.",
    ]
    return [(random.choice(qs), sql)]


def fam_avg_age_segment():
    sql = "SELECT segment, AVG(age) FROM customers GROUP BY segment;"
    qs = [
        "What is the average age per segment?",
        "Show the mean customer age for each segment.",
        "Average age of customers grouped by segment?",
    ]
    return [(random.choice(qs), sql)]


def fam_total_spend_city():
    c = random.choice(CITIES)
    sql = _norm(f"""SELECT SUM(t.amount) FROM transactions t
                    JOIN customers c ON t.customer_id = c.customer_id
                    WHERE c.city = '{c}';""")
    qs = [
        f"What is the total spend by customers in {c}?",
        f"Find total transaction amount for customers from {c}.",
        f"How much did customers in {c} spend in total?",
    ]
    return [(random.choice(qs), sql)]


def fam_txn_count_per_category():
    sql = _norm("""SELECT category, COUNT(*) AS n FROM transactions
                   GROUP BY category ORDER BY n DESC;""")
    qs = [
        "How many transactions are there per category?",
        "Count transactions grouped by category, most frequent first.",
        "Show the number of transactions for each category.",
    ]
    return [(random.choice(qs), sql)]


def fam_having_high_spenders():
    thr = random.choice([100000, 250000, 500000])
    sql = _norm(f"""SELECT customer_id FROM transactions
                    GROUP BY customer_id HAVING SUM(amount) > {thr};""")
    qs = [
        f"Which customers have spent more than {thr} in total?",
        f"List customers whose total spend exceeds {thr}.",
        f"Find customer ids with total transaction amount above {thr}.",
    ]
    return [(random.choice(qs), sql)]


def fam_max_amount():
    sql = "SELECT MAX(amount) FROM transactions;"
    qs = [
        "What is the largest transaction amount?",
        "Find the maximum transaction value.",
        "What is the highest single transaction amount?",
    ]
    return [(random.choice(qs), sql)]


def fam_distinct_cities():
    sql = "SELECT DISTINCT city FROM customers;"
    qs = [
        "Which cities do customers come from?",
        "List all distinct customer cities.",
        "Show the unique cities in the customer base.",
    ]
    return [(random.choice(qs), sql)]


def fam_spend_by_channel():
    sql = "SELECT channel, SUM(amount) FROM transactions GROUP BY channel;"
    qs = [
        "What is the total spend per channel?",
        "Break down total transaction amount by channel.",
        "Show spending grouped by channel.",
    ]
    return [(random.choice(qs), sql)]


def fam_flagged_by_segment():
    sql = _norm("""SELECT c.segment, COUNT(*) AS flagged
                   FROM transactions t JOIN customers c
                   ON t.customer_id = c.customer_id
                   WHERE t.is_flagged = 1 GROUP BY c.segment;""")
    qs = [
        "How many flagged transactions are there per segment?",
        "Count flagged transactions grouped by customer segment.",
        "Show the number of fraud-flagged transactions by segment.",
    ]
    return [(random.choice(qs), sql)]


FAMILIES = [
    fam_count_segment, fam_count_city, fam_customers_age_city,
    fam_total_spend_customer, fam_avg_amount_category, fam_flagged_count,
    fam_spend_per_segment, fam_top_n_spenders, fam_category_by_channel,
    fam_amount_threshold_count, fam_monthly_spend, fam_count_by_segment_group,
    fam_avg_age_segment, fam_total_spend_city, fam_txn_count_per_category,
    fam_having_high_spenders, fam_max_amount, fam_distinct_cities,
    fam_spend_by_channel, fam_flagged_by_segment,
]


def generate(n_per_family: int = 120) -> list[dict]:
    rows, seen = [], set()
    for fam in FAMILIES:
        attempts = 0
        made = 0
        while made < n_per_family and attempts < n_per_family * 8:
            attempts += 1
            for q, sql in fam():
                key = q.lower().strip()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"question": q, "sql": _norm(sql), "schema": SCHEMA_DDL})
                made += 1
    random.shuffle(rows)
    return rows


def split(rows, val=0.1, test=0.1):
    n = len(rows)
    n_test = int(n * test)
    n_val = int(n * val)
    return rows[n_test + n_val:], rows[n_test:n_test + n_val], rows[:n_test]


def main():
    here = os.path.dirname(__file__)
    data_dir = os.path.join(here, "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    rows = generate()
    train, valr, test = split(rows)
    for name, part in [("train", train), ("val", valr), ("test", test)]:
        path = os.path.join(data_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} examples "
          f"-> train {len(train)}, val {len(valr)}, test {len(test)}")
    print("Sample:", json.dumps(rows[0], ensure_ascii=False)[:200])


if __name__ == "__main__":
    main()
