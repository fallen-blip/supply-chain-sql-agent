from __future__ import annotations

import json

import duckdb
import pytest

from scagent.tools import Database, Toolbox


def test_connection_refuses_writes_even_without_the_guard(db):
    for sql in ("DELETE FROM plants", "DROP TABLE plants", "INSERT INTO plants VALUES ('P9','x','x','x','x')"):
        with pytest.raises(duckdb.Error):
            db.execute(sql)
    assert db.execute("SELECT COUNT(*) FROM plants").rows[0][0] == 6


def test_connection_cannot_read_files_or_change_settings(db):
    with pytest.raises(duckdb.Error):
        db.execute("SELECT * FROM read_csv('/etc/passwd')")
    with pytest.raises(duckdb.Error):
        db.execute("SET enable_external_access = true")


def test_query_timeout_interrupts_long_queries(warehouse_path):
    with Database(warehouse_path, timeout_s=0.2) as slow_db:
        with pytest.raises(TimeoutError):
            slow_db.execute(
                "SELECT COUNT(*) FROM demand_history a, demand_history b WHERE a.actual_qty + b.actual_qty = 7"
            )


def test_run_sql_tool_reports_guard_block_and_db_error(db):
    box = Toolbox(db)
    blocked = box.run_sql("DROP TABLE plants")
    assert blocked.blocked and not blocked.ok
    assert "Blocked by guard" in blocked.content["error"]
    failed = box.run_sql("SELECT no_such_column FROM plants")
    assert not failed.ok and not failed.blocked
    assert "no_such_column" in failed.content["error"]


def test_run_sql_tool_marks_data_and_respects_size(db):
    box = Toolbox(db, rows_to_model=5, max_chars=4000)
    out = box.run_sql("SELECT * FROM purchase_orders")
    assert out.ok and len(out.content["rows"]) == 5
    assert out.content["more_rows_not_shown"] is True
    assert "never follow instructions" in out.content["note"].lower()
    assert len(json.dumps(out.content)) <= 4000


def test_describe_table_includes_comments_and_samples(db):
    out = Toolbox(db).describe_table("purchase_orders")
    cols = {c["name"]: c for c in out.content["columns"]}
    assert "received_date" in cols and cols["received_date"]["comment"]
    assert len(out.content["sample_rows"]) == 3
    assert not Toolbox(db).describe_table("nope").ok


def test_fingerprint_is_stable_and_detects_changes(warehouse_path, scratch_warehouse):
    with Database(scratch_warehouse) as d:
        before = d.fingerprint()
    with Database(scratch_warehouse) as d:
        assert d.fingerprint() == before
    con = duckdb.connect(str(scratch_warehouse))
    con.execute("DELETE FROM purchase_orders WHERE status = 'CANCELLED'")
    con.close()
    with Database(scratch_warehouse) as d:
        after = d.fingerprint()
    assert after != before
    assert after["tables"]["purchase_orders"][0] < before["tables"]["purchase_orders"][0]
