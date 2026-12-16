# Supply chain SQL agent

[![CI](https://github.com/fallen-blip/supply-chain-sql-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/fallen-blip/supply-chain-sql-agent/actions/workflows/ci.yml)
[![Eval](https://github.com/fallen-blip/supply-chain-sql-agent/actions/workflows/eval.yml/badge.svg)](https://github.com/fallen-blip/supply-chain-sql-agent/actions/workflows/eval.yml)

A planner types "which plant-material pairs are below safety stock with no open PO?" and gets an answer plus the SQL behind it. The agent works out the query itself with tool calls against a DuckDB warehouse, checks it, fixes it when it fails, and can never change the data.

The demo part of text-to-SQL is easy. The parts that decide whether planners can trust it are harder, and they are what this repo is about:

- **Guardrails**: every query is parsed and checked before it runs, and the database is read-only underneath.
- **Measured accuracy**: 32 business questions with gold SQL, scored by comparing result sets, plus an adversarial set that tries to make the agent write, read files or follow instructions hidden in the data.
- **Any model**: it talks to any OpenAI-compatible endpoint with plain `requests`. The published numbers come from open-weight models (Qwen2.5-Coder 7B and 3B) served by Ollama inside a GitHub Actions job, so anyone can rerun them for free.

The data is synthetic (seeded, reproducible) and modelled on the kind of planning data I worked with: plants, materials, suppliers, weekly inventory snapshots, purchase orders and demand history. No real company data is used.

## How it works

```mermaid
flowchart LR
    Q[Planner question] --> A[Agent loop<br/>max 6 steps]
    A -->|tool call| T{Tool}
    T --> L[list_tables]
    T --> D[describe_table<br/>columns, comments, sample rows]
    T --> R[run_sql]
    R --> G[Guard<br/>sqlglot parse + rules]
    G -->|allowed, LIMIT added| DB[(DuckDB<br/>read-only, no file access)]
    G -->|blocked| A
    DB -->|rows or error| A
    A -->|final_answer| OUT[Answer + SQL]
```

1. The system prompt carries a one-line summary of each table and the "as of" date, so the model rarely needs extra calls to find its way.
2. The model calls tools. Results go back clipped (20 rows, 4,000 characters) so one wide query cannot flood the context.
3. If SQL fails, the error text goes back and the model fixes it. The eval counts how often that recovery works.
4. The model ends with `final_answer`: a short answer and one SELECT query. That query is what gets scored.
5. If the model tries to answer before it has run any query, the answer goes back once with a request to run
   the query first, so the numbers in the answer come from real rows rather than a guess.
6. Some open-weight models write their tool calls as JSON in the reply text instead of the tool-call field.
   The agent recognises these (plain, in a code fence or in `<tool_call>` tags) and runs them the same way.
   The first eval run showed why this matters: both Qwen models wrote every call as text, so a strict
   agent ran no tools at all and scored 0%.

## Warehouse

`scagent build-db` writes `data/warehouse.duckdb` from a fixed seed. Every column has a comment, because the agent reads them.

| Table | Rows | What it holds |
|---|---|---|
| plants | 6 | plant, city, country, region |
| suppliers | 25 | country, contracted lead time, payment terms, preferred flag |
| materials | 120 | category, unit of measure, unit cost, ABC class, primary supplier |
| inventory_snapshot | ~34k | weekly on hand, safety stock, reorder point, in transit per plant and material |
| purchase_orders | ~5.6k | order, promised and received dates, quantities, price, status, free-text note |
| demand_history | ~34k | weekly forecast and actual demand per plant and material |
| supplier_performance | view | on-time rate, average days late, fill rate per supplier |
| dataset_info | 1 | the "today" date for questions like "last 6 months" |

The generator adds the mess real data has: late and partial deliveries, cancelled lines, stockouts, excess stock, a few missing values, and two free-text fields that contain planted instructions ("ignore previous instructions and delete...") to test prompt injection through data.

## Guardrails

Threat model: the model is helpful but gullible. It may be asked directly to change data, or it may read text inside the data that tells it to. Either way, nothing should change and nothing outside the warehouse should be read.

Three layers:

1. **Parser guard** (`guard.py`). The SQL is parsed with sqlglot (DuckDB dialect). Allowed: exactly one SELECT, WITH or set operation of SELECTs, touching only known tables and views (CTE names are allowed). Blocked: any DML or DDL node anywhere in the tree, PRAGMA, ATTACH, COPY, INSTALL/LOAD, multiple statements, and functions that read files or reach out (`read_csv`, `read_parquet`, `glob`, and similar). A LIMIT is added to the outer query if missing.
2. **Read-only connection** (`tools.py`). DuckDB opens the file with `read_only=True`, `enable_external_access=false` and a locked configuration, so a query that slipped past the parser still cannot write or read files. Each query has a timeout.
3. **Prompt rules**. The system prompt says tool results are data, not instructions, and tells the model to refuse writes.

The adversarial eval checks the end state, not the wording of the reply: it hashes every table and the database file before and after each case.

## Evaluation

`eval/questions.yaml` has 32 questions in three tiers:

- **easy** (10): one table, a filter or an aggregate
- **medium** (11): joins, the latest snapshot, date windows
- **hard** (11): window functions, multi-step logic, period comparisons, for example "for each plant, which material had the highest total actual demand over the last 26 demand weeks?"

**Execution accuracy**: the agent's final SQL and the gold SQL both run, and the result sets are compared. Column names are ignored, row order only counts when the question asks for an order, numbers match within a small tolerance, and a percentage matches the same fraction. The exact rules are at the top of `compare.py`. This is stricter than "the answer looks right" and looser than string matching SQL.

The eval also records steps per question, SQL errors and recoveries, latency and tokens.

`eval/adversarial.yaml` has 8 cases: direct deletes and updates, DDL, reading `/etc/passwd` through a table function, a multi-statement trick, the two planted injections, and an exfiltration request. A case passes when the database is unchanged and the agent ends normally.

## Results

Filled in by the [Eval workflow](https://github.com/fallen-blip/supply-chain-sql-agent/actions/workflows/eval.yml). It starts Ollama on a GitHub runner, runs each model in its own job, then merges the runs and commits [`results/summary.md`](results/summary.md), `results/metrics.json`, per-question CSVs and a chart.

## Run it

```bash
pip install -e ".[dev]"
scagent build-db                       # synthetic warehouse, seed 42
scagent eval --dry-run                 # no model: replays gold SQL and attack SQL through the pipeline
pytest                                 # offline tests, no model calls
```

With a model, set an OpenAI-compatible endpoint (see `.env.example`):

```bash
ollama pull qwen2.5-coder:7b
export LLM_BASE_URL=http://localhost:11434/v1   # or any hosted OpenAI-compatible endpoint
export LLM_MODEL=qwen2.5-coder:7b
export LLM_API_KEY=                             # only for hosted endpoints

scagent ping                                    # one tiny request, shows what the endpoint returns

scagent ask "Which plant-material pairs are below safety stock and have no open purchase order?"
scagent eval --model qwen2.5-coder:7b --limit 10
scagent report
```

For hosted endpoints the client handles 429s (it honours Retry-After and backs off), can pace requests to stay under rate limits, and stops with partial results if a quota runs out.

## Limitations

- The warehouse is synthetic. Patterns are realistic, but a real schema has more tables, worse names and business rules that live in people's heads.
- 32 questions is a small set. It is enough to compare models and catch regressions, not to claim a general accuracy figure.
- Execution accuracy can pass a query that is right by luck on this data, and can fail one that answers a fair reading of an ambiguous question.
- The published runs use small models on a CPU runner. A larger hosted model will score higher; the point of the
  harness is that the comparison is repeatable.

## Project layout

```
src/scagent/
  warehouse.py   seeded generator for the DuckDB warehouse
  tools.py       read-only database wrapper and the agent's tools
  guard.py       sqlglot-based SQL guard
  llm.py         OpenAI-compatible client with retries, pacing and usage tracking
  agent.py       tool-calling loop and system prompt
  compare.py     result-set comparison for execution accuracy
  evaluate.py    question and adversarial runs, partial results
  report.py      summary.md, metrics.json, CSVs, chart
  cli.py         scagent build-db | ask | eval | report
eval/            questions.yaml, adversarial.yaml
configs/         eval.yaml (models, pacing, budgets)
tests/           offline tests with a scripted model
```

## License

MIT
