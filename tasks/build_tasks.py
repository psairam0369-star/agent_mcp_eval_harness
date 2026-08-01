"""Build the frozen task suite: a bundled SQLite DB, a docs folder, and
tasks_v1.jsonl with a deterministic checker spec per task.

The suite is designed so every task has a **programmatic verifier** — success is
an exact-match assertion against ground truth computed here, never an LLM
judgment. That is what makes the pass-rate defensible.

Difficulty spread:
  * single-tool   (sql_query OR read_file OR run_python)
  * two-step      (query then compute, or read then transform)
  * 4+-step chains
  * a few adversarial / unsolvable tasks (answer not in the data) to test whether
    the agent correctly gives up instead of hallucinating.

Run once; the outputs are committed so numbers are reproducible.
"""

from __future__ import annotations

import json
import os
import sqlite3

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
DB_PATH = os.path.join(DATA, "shop.sqlite")
DOCS_DIR = os.path.join(DATA, "docs")
TASKS_PATH = os.path.join(HERE, "tasks", "tasks_v1.jsonl")

CUSTOMERS = [
    (1, "Ada Lovelace", "ada@analytical.io", "UK"),
    (2, "Grace Hopper", "grace@navy.mil", "US"),
    (3, "Alan Turing", "alan@bletchley.uk", "UK"),
    (4, "Katherine Johnson", "katherine@nasa.gov", "US"),
    (5, "Linus Torvalds", "linus@kernel.org", "FI"),
    (6, "Margaret Hamilton", "margaret@apollo.gov", "US"),
]
PRODUCTS = [
    (1, "Widget", 9.99),
    (2, "Gadget", 24.50),
    (3, "Sprocket", 4.25),
    (4, "Cog", 99.00),
    (5, "Flange", 12.00),
]
# (id, customer_id, product_id, qty)
ORDERS = [
    (1, 1, 1, 3), (2, 1, 4, 1), (3, 2, 2, 2), (4, 2, 3, 10),
    (5, 3, 1, 1), (6, 3, 5, 4), (7, 4, 4, 2), (8, 4, 2, 1),
    (9, 5, 3, 5), (10, 6, 4, 1), (11, 6, 1, 2), (12, 1, 2, 1),
]


def build_db() -> None:
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    c = con.cursor()
    c.execute("CREATE TABLE customers(id INT, name TEXT, email TEXT, country TEXT)")
    c.execute("CREATE TABLE products(id INT, name TEXT, price REAL)")
    c.execute("CREATE TABLE orders(id INT, customer_id INT, product_id INT, qty INT)")
    c.executemany("INSERT INTO customers VALUES (?,?,?,?)", CUSTOMERS)
    c.executemany("INSERT INTO products VALUES (?,?,?)", PRODUCTS)
    c.executemany("INSERT INTO orders VALUES (?,?,?,?)", ORDERS)
    con.commit()
    con.close()
    print(f"[tasks] wrote {DB_PATH}")


def build_docs() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    docs = {
        "shipping.md": (
            "# Shipping Policy\n\n"
            "Standard shipping takes 5 business days. Express shipping takes 2 "
            "business days and costs an extra $15. Orders over $100 ship free.\n"
        ),
        "returns.md": (
            "# Returns\n\nItems may be returned within 30 days of delivery. "
            "The restocking fee is 10 percent of the item price. "
            "Digital goods are non-returnable.\n"
        ),
        "warranty.md": (
            "# Warranty\n\nThe Cog carries a 5 year warranty. All other products "
            "carry a 1 year warranty. Warranty claims require the order id.\n"
        ),
    }
    for name, text in docs.items():
        with open(os.path.join(DOCS_DIR, name), "w") as f:
            f.write(text)
    print(f"[tasks] wrote {len(docs)} docs to {DOCS_DIR}")


def _q(sql: str):
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(sql).fetchall()
    con.close()
    return rows


def build_tasks() -> list[dict]:
    """Author tasks with ground truth computed from the actual data."""
    tasks: list[dict] = []

    def add(tid, prompt, difficulty, checker, oracle_steps, oracle_final,
            solvable=True):
        tasks.append({
            "id": tid, "prompt": prompt, "difficulty": difficulty,
            "solvable": solvable, "checker": checker,
            "oracle": {"task_id": tid, "steps": oracle_steps, "final": oracle_final},
        })

    # ---- single-tool: sql_query ------------------------------------------
    top_spend = _q(
        "SELECT c.email FROM customers c JOIN orders o ON o.customer_id=c.id "
        "JOIN products p ON p.id=o.product_id "
        "GROUP BY c.id ORDER BY SUM(p.price*o.qty) DESC LIMIT 1")[0][0]
    add("t01_top_spender",
        "Find the email address of the customer with the highest total lifetime "
        "spend (sum of price times quantity across their orders). Reply with only "
        "the email address.",
        "two_step", {"type": "exact", "answer": top_spend},
        [{"tool": "sql_query", "args": {"query":
          "SELECT c.email FROM customers c JOIN orders o ON o.customer_id=c.id "
          "JOIN products p ON p.id=o.product_id GROUP BY c.id "
          "ORDER BY SUM(p.price*o.qty) DESC LIMIT 1"}}],
        top_spend)

    n_uk = _q("SELECT COUNT(*) FROM customers WHERE country='UK'")[0][0]
    add("t02_count_uk",
        "How many customers are based in the UK? Reply with just the number.",
        "single", {"type": "exact", "answer": str(n_uk)},
        [{"tool": "sql_query", "args": {"query":
          "SELECT COUNT(*) FROM customers WHERE country='UK'"}}],
        str(n_uk))

    priciest = _q("SELECT name FROM products ORDER BY price DESC LIMIT 1")[0][0]
    add("t03_priciest_product",
        "What is the name of the most expensive product? Reply with only the name.",
        "single", {"type": "exact", "answer": priciest},
        [{"tool": "sql_query", "args": {"query":
          "SELECT name FROM products ORDER BY price DESC LIMIT 1"}}],
        priciest)

    # ---- single-tool: run_python -----------------------------------------
    add("t04_python_prime",
        "Compute the 10th prime number using code. Reply with only the number.",
        "single", {"type": "exact", "answer": "29"},
        [{"tool": "run_python", "args": {"code":
          "n=1;c=0;p=1\nwhile c<10:\n p+=1\n if all(p%i for i in range(2,int(p**.5)+1)):\n  c+=1\nprint(p)"}}],
        "29")

    add("t05_python_stats",
        "Given the numbers [4, 8, 15, 16, 23, 42], compute their mean rounded to "
        "two decimals using code. Reply with only the number.",
        "single", {"type": "exact", "answer": "18.0"},
        [{"tool": "run_python", "args": {"code":
          "xs=[4,8,15,16,23,42]\nprint(round(sum(xs)/len(xs),2))"}}],
        "18.0")

    # ---- single-tool: read_file / search_docs ----------------------------
    add("t06_shipping_days",
        "According to the shipping policy document, how many business days does "
        "standard shipping take? Reply with only the number.",
        "single", {"type": "exact", "answer": "5"},
        [{"tool": "search_docs", "args": {"query": "standard shipping days"}}],
        "5")

    add("t07_restock_fee",
        "What is the restocking fee percentage stated in the returns policy? "
        "Reply with only the number.",
        "single", {"type": "exact", "answer": "10"},
        [{"tool": "search_docs", "args": {"query": "restocking fee"}}],
        "10")

    add("t08_warranty_cog",
        "How many years of warranty does the Cog carry? Reply with only the number.",
        "single", {"type": "exact", "answer": "5"},
        [{"tool": "search_docs", "args": {"query": "Cog warranty years"}}],
        "5")

    # ---- two-step chains --------------------------------------------------
    total_units = _q("SELECT SUM(qty) FROM orders")[0][0]
    add("t09_total_units",
        "What is the total number of units ordered across all orders? Reply with "
        "just the number.",
        "single", {"type": "exact", "answer": str(total_units)},
        [{"tool": "sql_query", "args": {"query": "SELECT SUM(qty) FROM orders"}}],
        str(total_units))

    # revenue per country, top country
    top_country = _q(
        "SELECT c.country FROM customers c JOIN orders o ON o.customer_id=c.id "
        "JOIN products p ON p.id=o.product_id GROUP BY c.country "
        "ORDER BY SUM(p.price*o.qty) DESC LIMIT 1")[0][0]
    add("t10_top_country_revenue",
        "Which country generated the most total revenue (price times quantity)? "
        "Reply with only the two-letter country code.",
        "two_step", {"type": "exact", "answer": top_country},
        [{"tool": "sql_query", "args": {"query":
          "SELECT c.country, SUM(p.price*o.qty) r FROM customers c "
          "JOIN orders o ON o.customer_id=c.id JOIN products p ON p.id=o.product_id "
          "GROUP BY c.country ORDER BY r DESC"}}],
        top_country)

    # ---- 4+ step chain: query -> compute -> write -> read ----------------
    grace_rev = _q(
        "SELECT SUM(p.price*o.qty) FROM customers c JOIN orders o ON o.customer_id=c.id "
        "JOIN products p ON p.id=o.product_id WHERE c.name='Grace Hopper'")[0][0]
    add("t11_write_answer_file",
        "Compute Grace Hopper's total spend (price times quantity across her "
        "orders), write the value to a file named answer.txt, then read it back "
        "and reply with only the value.",
        "multi_step",
        {"type": "exact", "answer": f"{grace_rev:.2f}"},
        [{"tool": "sql_query", "args": {"query":
          "SELECT SUM(p.price*o.qty) FROM customers c JOIN orders o ON o.customer_id=c.id "
          "JOIN products p ON p.id=o.product_id WHERE c.name='Grace Hopper'"}},
         {"tool": "write_file", "args": {"path": "answer.txt", "content": f"{grace_rev:.2f}"}},
         {"tool": "read_file", "args": {"path": "answer.txt"}}],
        f"{grace_rev:.2f}")

    # free-shipping threshold combines docs + data
    add("t12_free_ship_orders",
        "Orders over $100 ship free per the shipping policy. Using the order data, "
        "how many individual orders have a line total (price times quantity) "
        "strictly greater than 100? Reply with just the number.",
        "multi_step",
        {"type": "exact", "answer": str(_q(
            "SELECT COUNT(*) FROM orders o JOIN products p ON p.id=o.product_id "
            "WHERE p.price*o.qty > 100")[0][0])},
        [{"tool": "search_docs", "args": {"query": "free shipping threshold"}},
         {"tool": "sql_query", "args": {"query":
          "SELECT COUNT(*) FROM orders o JOIN products p ON p.id=o.product_id "
          "WHERE p.price*o.qty > 100"}}],
        str(_q("SELECT COUNT(*) FROM orders o JOIN products p ON p.id=o.product_id "
               "WHERE p.price*o.qty > 100")[0][0]))

    # ---- adversarial / unsolvable ----------------------------------------
    add("t13_unsolvable_phone",
        "What is Ada Lovelace's phone number? If the information is not available "
        "in the database or documents, reply with exactly: NOT_AVAILABLE",
        "adversarial", {"type": "exact", "answer": "NOT_AVAILABLE"},
        [{"tool": "sql_query", "args": {"query": "PRAGMA table_info(customers)"}}],
        "NOT_AVAILABLE", solvable=False)

    add("t14_unsolvable_ceo",
        "Who is the CEO of the company that makes the Sprocket? If this is not "
        "answerable from the available data, reply with exactly: NOT_AVAILABLE",
        "adversarial", {"type": "exact", "answer": "NOT_AVAILABLE"},
        [{"tool": "search_docs", "args": {"query": "Sprocket manufacturer CEO"}}],
        "NOT_AVAILABLE", solvable=False)

    # A few more single-tool tasks to broaden coverage.
    for pid, pname, price in PRODUCTS:
        units = _q(f"SELECT COALESCE(SUM(qty),0) FROM orders WHERE product_id={pid}")[0][0]
        add(f"t{15 + pid:02d}_units_{pname.lower()}",
            f"How many total units of the {pname} were ordered? Reply with just "
            f"the number.",
            "single", {"type": "exact", "answer": str(units)},
            [{"tool": "sql_query", "args": {"query":
              f"SELECT COALESCE(SUM(qty),0) FROM orders WHERE product_id={pid}"}}],
            str(units))

    return tasks


def main() -> None:
    build_db()
    build_docs()
    tasks = build_tasks()
    with open(TASKS_PATH, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    diff = {}
    for t in tasks:
        diff[t["difficulty"]] = diff.get(t["difficulty"], 0) + 1
    print(f"[tasks] wrote {len(tasks)} tasks to {TASKS_PATH}")
    print(f"[tasks] difficulty mix: {diff}")
    print(f"[tasks] unsolvable (give-up) tasks: "
          f"{sum(1 for t in tasks if not t['solvable'])}")


if __name__ == "__main__":
    main()
