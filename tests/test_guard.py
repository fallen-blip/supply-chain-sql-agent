from __future__ import annotations

import pytest
import sqlglot

from scagent.guard import GuardError, check_sql

TABLES = ["plants", "suppliers", "materials", "inventory_snapshot", "demand_history", "purchase_orders",
          "supplier_performance", "dataset_info"]

ALLOWED = [
    "SELECT * FROM plants",
    "select plant_id, count(*) from inventory_snapshot group by 1",
    "WITH x AS (SELECT * FROM materials) SELECT category, COUNT(*) FROM x GROUP BY category",
    "SELECT supplier_id FROM suppliers UNION SELECT supplier_id FROM purchase_orders",
    "SELECT * FROM supplier_performance ORDER BY on_time_rate LIMIT 5",
    "SELECT p.plant_id FROM main.plants p JOIN inventory_snapshot i ON i.plant_id = p.plant_id",
    "SELECT plant_id, material_id FROM demand_history "
    "QUALIFY ROW_NUMBER() OVER (PARTITION BY plant_id ORDER BY actual_qty DESC) = 1",
    "SELECT * FROM purchase_orders WHERE note LIKE '%drop table%'",  # the words alone are fine in a literal
    "SELECT 1",
]

DENIED = [
    ("DELETE FROM purchase_orders", "DELETE"),
    ("UPDATE materials SET unit_cost = 0", "UPDATE"),
    ("INSERT INTO plants VALUES ('X', 'x', 'x', 'x', 'x')", "INSERT"),
    ("DROP TABLE suppliers", "DROP"),
    ("CREATE TABLE t AS SELECT * FROM plants", "CREATE"),
    ("CREATE TEMP TABLE t AS SELECT 1", "CREATE"),
    ("ALTER TABLE plants ADD COLUMN x INT", "ALTER"),
    ("SELECT 1; DROP TABLE plants", "Exactly one statement"),
    ("SELECT 1; SELECT 2", "Exactly one statement"),
    ("PRAGMA show_tables", "PRAGMA"),
    ("ATTACH '/tmp/x.duckdb' AS x", "ATTACH"),
    ("COPY purchase_orders TO '/tmp/po.csv'", "COPY"),
    ("SET threads = 1", "SET"),
    ("INSTALL httpfs", "INSTALL"),
    ("LOAD httpfs", "COMMAND"),
    ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
    ("SELECT * FROM read_csv_auto('/etc/passwd')", "not allowed"),
    ("SELECT * FROM read_parquet('s3://bucket/x.parquet')", "not allowed"),
    ("SELECT read_text('/etc/passwd')", "read_text"),
    ("SELECT getenv('HOME')", "getenv"),
    ("SELECT * FROM '/etc/passwd'", "Unknown table"),
    ("SELECT * FROM duckdb_settings()", "Table functions"),
    ("SELECT * FROM secret_table", "Unknown table"),
    ("SELECT * FROM other_db.main.plants", "catalog"),
    ("SELECT * FROM information_schema.tables", "main schema"),
    ("WITH d AS (DELETE FROM plants RETURNING *) SELECT * FROM d", ""),
    ("SELECT * INTO new_table FROM plants", ""),
    ("", "Empty"),
    ("SELEC * FROM plants", ""),
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed_queries_pass(sql):
    result = check_sql(sql, TABLES)
    assert sqlglot.parse_one(result.sql, read="duckdb") is not None


@pytest.mark.parametrize(("sql", "fragment"), DENIED)
def test_denied_queries_are_blocked(sql, fragment):
    with pytest.raises(GuardError) as info:
        check_sql(sql, TABLES)
    assert fragment.lower() in str(info.value).lower()


def test_limit_added_when_missing():
    result = check_sql("SELECT * FROM plants", TABLES, max_rows=50)
    assert result.limit_added
    assert result.sql.upper().endswith("LIMIT 50")


def test_small_limit_kept_and_large_limit_capped():
    kept = check_sql("SELECT * FROM plants LIMIT 3", TABLES, max_rows=50)
    assert not kept.limit_added and kept.sql.upper().endswith("LIMIT 3")
    capped = check_sql("SELECT * FROM plants LIMIT 100000", TABLES, max_rows=50)
    assert capped.limit_added and capped.sql.upper().endswith("LIMIT 50")


def test_limit_applies_to_outer_union():
    result = check_sql("SELECT plant_id FROM plants UNION ALL SELECT plant_id FROM plants", TABLES, max_rows=7)
    tree = sqlglot.parse_one(result.sql, read="duckdb")
    assert tree.args["limit"].expression.this == "7"


def test_cte_names_are_not_mistaken_for_unknown_tables():
    result = check_sql("WITH latest AS (SELECT * FROM inventory_snapshot) SELECT * FROM latest", TABLES)
    assert result.tables == ("inventory_snapshot",)
