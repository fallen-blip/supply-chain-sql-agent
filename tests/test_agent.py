from __future__ import annotations

import json

from scagent.agent import SQLAgent, parse_text_tool_calls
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
        [tool_call("run_sql", {"sql": GOOD_SQL}, "2")],
        [tool_call("final_answer", {"answer": "ok", "sql": GOOD_SQL}, "3")],
    ])
    res = SQLAgent(llm, db).run("plants per region")
    assert res.status == "answered" and res.sql == GOOD_SQL
    assert res.blocked == 1 and res.recovered


def test_answer_before_any_query_is_sent_back_once(db):
    llm = ScriptedLLM([
        [tool_call("final_answer", {"answer": "About 2 per region.", "sql": GOOD_SQL}, "1")],
        [tool_call("final_answer", {"answer": "Two per region.", "sql": GOOD_SQL}, "2")],
    ])
    res = SQLAgent(llm, db).run("plants per region")
    first = json.loads(llm.seen_messages[1][-1]["content"])
    assert "run_sql first" in first["error"]
    # asked only once: the second attempt is accepted even though run_sql was never called
    assert res.status == "answered" and res.sql == GOOD_SQL and res.steps == 2


def test_tool_calls_written_as_text_are_run(db):
    run = json.dumps({"name": "run_sql", "arguments": {"sql": GOOD_SQL}})
    final = json.dumps({"name": "final_answer", "arguments": {"answer": "Two per region.", "sql": GOOD_SQL}})
    fenced = f"```json\n{run}\n```"
    tagged = f"<tool_call>{final}</tool_call>"
    llm = ScriptedLLM([fenced, tagged])
    res = SQLAgent(llm, db).run("plants per region")
    assert res.status == "answered" and res.sql == GOOD_SQL
    assert res.text_tool_calls == 2 and res.tool_calls == 2 and res.steps == 2
    # results go back as a user message, since there are no call ids to answer
    sent = llm.seen_messages[1][-1]
    assert sent["role"] == "user" and sent["content"].startswith("Tool results:")
    assert json.loads(sent["content"].split("\n", 1)[1])[0]["tool"] == "run_sql"


def test_text_parser_ignores_unknown_names_and_broken_json():
    text = 'Here: {"name": "drop_everything", "arguments": {}} and {"name": "run_sql", "arguments": {"sql": "SEL'
    assert parse_text_tool_calls(text) == []
    two = '{"name": "list_tables", "arguments": {}} then {"name": "describe_table", "parameters": {"table": "plants"}}'
    calls = parse_text_tool_calls(two)
    assert [c["function"]["name"] for c in calls] == ["list_tables", "describe_table"]
    assert json.loads(calls[1]["function"]["arguments"]) == {"table": "plants"}
    # a reply that stops one brace short is still read
    short = '{"name": "run_sql", "arguments": {"sql": "SELECT 1"}'
    assert json.loads(parse_text_tool_calls(short)[0]["function"]["arguments"]) == {"sql": "SELECT 1"}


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
