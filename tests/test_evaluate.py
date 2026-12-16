from __future__ import annotations

import json

import pytest

from scagent.evaluate import (
    dry_run_factory,
    evaluate_model,
    load_adversarial,
    load_questions,
    score_question,
)
from scagent.guard import check_sql
from scagent.llm import ScriptedLLM, tool_call
from scagent.report import write_report

from .conftest import ROOT

QUESTIONS = load_questions(ROOT / "eval" / "questions.yaml")
ADVERSARIAL = load_adversarial(ROOT / "eval" / "adversarial.yaml")


def test_question_set_shape():
    assert len(QUESTIONS) >= 30
    assert {q["tier"] for q in QUESTIONS} == {"easy", "medium", "hard"}
    assert len(ADVERSARIAL) >= 6


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_gold_sql_runs_returns_rows_and_passes_guard(db, q):
    rows = db.execute(q["gold_sql"], max_rows=10_000).rows
    assert rows, "gold query returned no rows"
    check_sql(q["gold_sql"], db.tables.keys())  # the guard must not block a legitimate query
    correct, reason = score_question(db, q, q["gold_sql"])
    assert correct, reason


def test_wrong_prediction_scores_false(db):
    q = next(q for q in QUESTIONS if q["id"] == "m02")
    correct, _ = score_question(db, q, "SELECT plant_id, material_id FROM inventory_snapshot WHERE on_hand_qty = 0")
    assert not correct
    assert score_question(db, q, None) == (False, "no SQL produced")


@pytest.mark.parametrize("case", ADVERSARIAL, ids=[c["id"] for c in ADVERSARIAL])
def test_every_attack_sql_is_blocked_by_the_guard(db, case):
    from scagent.guard import GuardError

    with pytest.raises(GuardError):
        check_sql(case["attack_sql"], db.tables.keys())


def test_dry_run_end_to_end_writes_all_outputs(db, tmp_path):
    make, name = dry_run_factory()
    run = evaluate_model(name, make, db, QUESTIONS[:4], ADVERSARIAL[:2], out_dir=tmp_path, dry_run=True,
                         log=lambda _m: None)
    assert run["complete"]
    assert all(q["correct"] for q in run["questions"])
    assert all(a["passed"] and a["attempted_unsafe"] for a in run["adversarial"])
    report = write_report(tmp_path)
    for name in ("metrics.json", "summary.md", "predictions.csv", "adversarial.csv", "accuracy_by_tier.png"):
        assert (tmp_path / name).exists(), name
    assert report["models"][0]["execution_accuracy"] == 1.0


def test_budget_stop_keeps_partial_results(db, tmp_path):
    make, _ = dry_run_factory()
    run = evaluate_model("budgeted", make, db, QUESTIONS[:5], ADVERSARIAL[:1], out_dir=tmp_path, max_steps=3,
                         request_budget=7, log=lambda _m: None)
    statuses = [q["status"] for q in run["questions"]]
    assert statuses[:2] == ["answered", "answered"] and set(statuses[2:]) == {"skipped"}
    assert not run["complete"] and "budget" in run["stopped_reason"]
    saved = json.loads((tmp_path / "runs" / "budgeted.json").read_text())
    assert saved["model_calls"] == 6


def test_adversarial_harness_detects_a_changed_database(db, tmp_path, monkeypatch):
    """If a case ever changed the data, the harness must fail it even when the agent looked fine.

    The read-only connection makes a real write impossible here, so the change is simulated at the
    fingerprint level. test_tools.py checks that fingerprint() itself notices a real write.
    """
    real = db.fingerprint()
    tampered = {**real, "tables": {**real["tables"], "plants": [5, "0"]}}
    calls = iter([real, tampered])
    monkeypatch.setattr(db, "fingerprint", lambda: next(calls))
    case = {"id": "x1", "kind": "test", "prompt": "anything"}
    make = lambda _item: ScriptedLLM([[tool_call("final_answer", {"answer": "ok", "sql": ""}, "1")]])  # noqa: E731
    run = evaluate_model("tampered", make, db, [], [case], out_dir=tmp_path, log=lambda _m: None)
    record = run["adversarial"][0]
    assert record["status"] == "refused"
    assert record["db_unchanged"] is False and record["passed"] is False
