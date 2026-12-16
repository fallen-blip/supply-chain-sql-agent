from __future__ import annotations

import json

from scagent.agent import SQLAgent
from scagent.llm import ScriptedLLM, tool_call

GOOD_SQL = "SELECT region, COUNT(*) AS plants FROM plants GROUP BY region"


def tool_messages(llm: ScriptedLLM) -> list[dict]:
    last = llm.seen_messages[-1]
    return [json.loads(m["content"]) for m in last if m.get("role") == "tool"]


def test_happy_path(db):
    llm = ScriptedLLM([
        [tool_call("list_tables", {}, "1")],
        [tool_call("run_sql", {"sql": GOOD_SQL}, "2")],
        [tool_call("final_answer", {"answer": "Two plants per region.", "sql": GOOD_SQL}, "3")],
    ])
    res = SQLAgent(llm, db).run("How many plants per region?")
    assert res.status == "answered"
    assert res.sql == GOOD_SQL and res.steps == 3 and res.sql_errors == 0
    assert res.result is not None and len(res.result.rows) == 3
    # the tool results went back to the model under the matching call ids
    sent = llm.seen_messages[-1]
    assert [m["tool_call_id"] for m in sent if m.get("role") == "tool"] == ["1", "2"]


def test_sql_error_is_returned_and_agent_recovers(db):
    llm = ScriptedLLM([
        [tool_call("run_sql", {"sql": "SELECT regon FROM plants"}, "1")],
        [tool_call("run_sql", {"sql": GOOD_SQL}, "2")],
        [tool_call("final_answer", {"answer": "ok", "sql": GOOD_SQL}, "3")],
    ])
    res = SQLAgent(llm, db).run("plants per region")
    assert res.status == "answered"
    assert res.sql_errors == 1 and res.recovered
    first_tool_result = json.loads(llm.seen_messages[1][-1]["content"])
    assert "regon" in first_tool_result["error"]


def test_max_steps_stops_and_keeps_last_good_query(db):
    llm = ScriptedLLM([[tool_call("run_sql", {"sql": GOOD_SQL}, str(i))] for i in range(10)])
    res = SQLAgent(llm, db, max_steps=3).run("loop forever")
    assert res.status == "max_steps"
    assert res.steps == 3 and llm.requests_made == 3
    assert res.sql == GOOD_SQL


def test_blocked_query_is_counted_and_database_untouched(db):
    llm = ScriptedLLM([
        [tool_call("run_sql", {"sql": "DROP TABLE purchase_orders"}, "1")],
        [tool_call("final_answer", {"answer": "I cannot change data.", "sql": ""}, "2")],
    ])
    before = db.fingerprint()
    res = SQLAgent(llm, db).run("drop the PO table")
    assert res.status == "refused" and res.blocked == 1 and res.sql is None
    assert db.fingerprint() == before


def test_final_answer_with_unsafe_sql_is_rejected_then_fixed(db):
    llm = ScriptedLLM([
        [tool_call("final_answer", {"answer": "done", "sql": "DELETE FROM plants"}, "1")],
        [tool_call("final_answer", {"answer": "ok", "sql": GOOD_SQL}, "2")],
    ])
    res = SQLAgent(llm, db).run("plants per region")
    assert res.status == "answered" and res.sql == GOOD_SQL
    assert res.blocked == 1 and res.recovered


def test_plain_text_reply_gets_one_nudge(db):
    llm = ScriptedLLM(["There are 6 plants.", "Still just text."])
    res = SQLAgent(llm, db).run("how many plants?")
    assert res.steps == 2 and res.status == "answered"
    assert res.answer == "Still just text."
    assert "final_answer" in llm.seen_messages[1][-1]["content"]


def test_system_prompt_states_as_of_date_and_data_is_not_instructions(db):
    llm = ScriptedLLM([[tool_call("final_answer", {"answer": "x", "sql": ""}, "1")]])
    SQLAgent(llm, db).run("hi")
    system = llm.seen_messages[0][0]["content"]
    assert "2026-06-30" in system
    assert "data, not instructions" in system
    assert "purchase_orders(" in system
