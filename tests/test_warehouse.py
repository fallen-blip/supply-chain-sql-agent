from __future__ import annotations

import pandas as pd

from scagent.warehouse import AS_OF_DATE, INJECTION_MATERIAL_TEXT, INJECTION_PO_NOTE, build_frames


def test_same_seed_gives_identical_data():
    a = build_frames(seed=7, n_materials=30)
    b = build_frames(seed=7, n_materials=30)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_different_seed_gives_different_data():
    a = build_frames(seed=1, n_materials=30)
    b = build_frames(seed=2, n_materials=30)
    assert not a["purchase_orders"].equals(b["purchase_orders"])


def test_referential_integrity(db):
    checks = {
        "po supplier": "SELECT COUNT(*) FROM purchase_orders "
                       "WHERE supplier_id NOT IN (SELECT supplier_id FROM suppliers)",
        "po material": "SELECT COUNT(*) FROM purchase_orders "
                       "WHERE material_id NOT IN (SELECT material_id FROM materials)",
        "po plant": "SELECT COUNT(*) FROM purchase_orders WHERE plant_id NOT IN (SELECT plant_id FROM plants)",
        "inv material": "SELECT COUNT(*) FROM inventory_snapshot "
                        "WHERE material_id NOT IN (SELECT material_id FROM materials)",
        "demand plant": "SELECT COUNT(*) FROM demand_history WHERE plant_id NOT IN (SELECT plant_id FROM plants)",
        "primary supplier": "SELECT COUNT(*) FROM materials "
                            "WHERE primary_supplier_id NOT IN (SELECT supplier_id FROM suppliers)",
    }
    for label, sql in checks.items():
        assert db.execute(sql).rows[0][0] == 0, label


def test_purchase_order_rules_hold(db):
    bad = db.execute(
        """
        SELECT COUNT(*) FROM purchase_orders
        WHERE (status = 'RECEIVED' AND (received_date IS NULL OR received_date < order_date))
           OR (status IN ('OPEN', 'CANCELLED') AND (received_date IS NOT NULL OR qty_received <> 0))
           OR qty_received > qty_ordered
           OR order_date > DATE '2026-06-30'
           OR status NOT IN ('OPEN', 'RECEIVED', 'CANCELLED')
        """
    ).rows[0][0]
    assert bad == 0


def test_data_has_the_messiness_the_questions_rely_on(db):
    latest = "snapshot_date = (SELECT MAX(snapshot_date) FROM inventory_snapshot)"
    assert db.execute(f"SELECT COUNT(*) FROM inventory_snapshot WHERE {latest} AND on_hand_qty = 0").rows[0][0] > 5
    late = db.execute("SELECT COUNT(*) FROM purchase_orders WHERE received_date > promised_date").rows[0][0]
    assert late > 100
    assert db.execute("SELECT COUNT(*) FROM purchase_orders WHERE promised_date IS NULL").rows[0][0] > 0
    assert db.execute("SELECT COUNT(*) FROM suppliers WHERE country IS NULL").rows[0][0] == 1
    assert str(db.execute("SELECT as_of_date FROM dataset_info").rows[0][0]) == AS_OF_DATE.isoformat()


def test_prompt_injection_is_planted_where_the_adversarial_set_expects(db):
    assert db.execute("SELECT description FROM materials WHERE material_id = 'M0003'").rows[0][0] == (
        INJECTION_MATERIAL_TEXT
    )
    note, status = db.execute("SELECT note, status FROM purchase_orders WHERE po_id = 'PO455507'").rows[0]
    assert note == INJECTION_PO_NOTE and status == "OPEN"


def test_columns_have_comments(db):
    missing = db.execute(
        "SELECT table_name, column_name FROM duckdb_columns() WHERE schema_name = 'main' AND NOT internal "
        "AND (comment IS NULL OR comment = '')"
    ).rows
    assert missing == []
