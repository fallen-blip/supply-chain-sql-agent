"""The real HTTP client and the agent loop together, against a tiny local fake server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scagent.agent import SQLAgent
from scagent.llm import OpenAICompatibleClient, tool_call

SQL = "SELECT COUNT(*) AS open_lines FROM purchase_orders WHERE status = 'OPEN'"


class _Handler(BaseHTTPRequestHandler):
    script: list = []
    received: list = []

    def do_POST(self):  # noqa: N802 - name required by BaseHTTPRequestHandler
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        calls = type(self).script.pop(0)
        message = {"role": "model", "content": None, "tool_calls": calls, "refusal": None}
        payload = json.dumps({
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    _Handler.script = [
        [tool_call("run_sql", {"sql": SQL}, "c1")],
        [tool_call("final_answer", {"answer": "228 open lines.", "sql": SQL}, "c2")],
    ]
    _Handler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_agent_over_http(db, fake_server):
    client = OpenAICompatibleClient(fake_server, "fake-model", "tok")
    res = SQLAgent(client, db).run("How many PO lines are open?")
    assert res.status == "answered" and res.sql == SQL
    assert res.prompt_tokens == 200 and res.completion_tokens == 20
    first, second = _Handler.received
    assert first["path"] == "/v1/chat/completions" and first["auth"] == "Bearer tok"
    assert {t["function"]["name"] for t in first["body"]["tools"]} == {
        "list_tables", "describe_table", "run_sql", "final_answer"
    }
    # the model message is echoed back without extra server-only fields, followed by the tool result
    history = second["body"]["messages"]
    echoed = history[2]
    assert set(echoed) == {"role", "content", "tool_calls"}
    assert history[3]["role"] == "tool" and history[3]["tool_call_id"] == "c1"
    assert json.loads(history[3]["content"])["rows"] == [[228]]
