"""Command line entry point: `scagent build-db | ask | eval | report`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .warehouse import DEFAULT_SEED, build_warehouse

DEFAULT_DB = "data/warehouse.duckdb"
DEFAULT_CONFIG = "configs/eval.yaml"


def _ensure_db(path: str, seed: int = DEFAULT_SEED) -> None:
    if not Path(path).exists():
        print(f"Building warehouse at {path} (seed {seed})")
        build_warehouse(path, seed=seed)


def cmd_build_db(args: argparse.Namespace) -> int:
    path = build_warehouse(args.db, seed=args.seed)
    from .tools import Database

    with Database(path) as db:
        for name, meta in db.tables.items():
            if meta["kind"] == "table":
                count = db.execute(f'SELECT COUNT(*) FROM "{name}"').rows[0][0]
                print(f"  {name:<20} {count:>7,} rows")
    print(f"Wrote {path}")
    return 0


def _format_table(columns: list[str], rows: list[tuple], max_rows: int = 20) -> str:
    from .tools import to_jsonable

    shown = [[str(to_jsonable(v)) for v in r] for r in rows[:max_rows]]
    widths = [max([len(c), *(len(r[i]) for r in shown)]) for i, c in enumerate(columns)]
    out = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))]
    out.append("  ".join("-" * w for w in widths))
    out += ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in shown]
    if len(rows) > max_rows:
        out.append(f"... {len(rows) - max_rows} more rows")
    return "\n".join(out)


def cmd_ask(args: argparse.Namespace) -> int:
    from .agent import SQLAgent
    from .llm import LLMError, OpenAICompatibleClient
    from .tools import Database

    _ensure_db(args.db)
    try:
        llm = OpenAICompatibleClient.from_env(model=args.model)
    except LLMError as err:
        print(err, file=sys.stderr)
        return 2
    with Database(args.db) as db:
        res = SQLAgent(llm, db, max_steps=args.max_steps).run(args.question)
    if args.verbose:
        for step in res.log:
            mark = "blocked" if step.blocked else ("ok" if step.ok else "error")
            detail = step.arguments.get("sql") or step.arguments.get("table") or ""
            print(f"- {step.tool} [{mark}] {detail}".rstrip())
            if step.error:
                print(f"    {step.error}")
        print()
    print(res.answer or "(no answer)")
    if res.sql:
        print("\nSQL:\n" + res.sql)
    if res.result is not None:
        print("\n" + _format_table(res.result.columns, res.result.rows))
    print(f"\n[{res.status}, {res.steps} model calls, {res.prompt_tokens + res.completion_tokens} tokens, "
          f"{res.latency_s:.1f}s]")
    return 0 if res.status in {"answered", "refused"} else 1


def _load_config(path: str) -> dict[str, Any]:
    from .evaluate import load_yaml

    return load_yaml(path) if Path(path).exists() else {}


def cmd_ping(args: argparse.Namespace) -> int:
    from .llm import LLMError, OpenAICompatibleClient

    cfg = _load_config(args.config)
    model = args.model or (cfg.get("models") or [None])[0]
    try:
        client = OpenAICompatibleClient.from_env(model=model, max_retries=1, max_tokens=5, timeout_s=600)
        print(f"POST {client.url} model={model}")
        res = client.chat([{"role": "user", "content": "Reply with the word ok."}])
    except LLMError as err:
        print(f"Endpoint check failed: {err}", file=sys.stderr)
        return 1
    print(f"OK: {res.message.get('content')!r} in {res.latency_s:.2f}s")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import dry_run_factory, evaluate_model, load_adversarial, load_questions
    from .llm import OpenAICompatibleClient
    from .report import write_report
    from .tools import Database

    cfg = _load_config(args.config)
    db_path = args.db or cfg.get("db_path", DEFAULT_DB)
    _ensure_db(db_path, seed=int(cfg.get("seed", DEFAULT_SEED)))
    questions = load_questions(args.questions or cfg.get("questions", "eval/questions.yaml"))
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = questions[: args.limit]
    adversarial = [] if args.no_adversarial else load_adversarial(args.adversarial or cfg.get(
        "adversarial", "eval/adversarial.yaml"))
    max_steps = args.max_steps or int(cfg.get("max_steps", 6))
    out_dir = args.out or ("results/dry-run" if args.dry_run else "results")
    rpm = float(cfg.get("requests_per_minute", 0) or 0)
    budget = args.budget if args.budget is not None else cfg.get("max_requests_per_model")

    exit_code = 0
    with Database(db_path) as db:
        if args.dry_run:
            make, name = dry_run_factory()
            run = evaluate_model(name, make, db, questions, adversarial, out_dir=out_dir, max_steps=max_steps,
                                 schema_in_prompt=bool(cfg.get("schema_in_prompt", True)), dry_run=True)
            exit_code = 0 if run["complete"] else 1
        else:
            models = args.model or cfg.get("models") or []
            if not models:
                print("No model given. Use --model or list models in the config.", file=sys.stderr)
                return 2
            for model in models:
                client = OpenAICompatibleClient.from_env(
                    model=model,
                    timeout_s=float(cfg.get("request_timeout_s", 60)),
                    max_wait_s=float(cfg.get("max_wait_s", 120)),
                    min_interval_s=60.0 / rpm if rpm else 0.0,
                    temperature=cfg.get("temperature", 0),
                    max_tokens=cfg.get("max_tokens", 1024),
                )
                try:
                    run = evaluate_model(
                        model, lambda _item, c=client: c, db, questions, adversarial, out_dir=out_dir,
                        max_steps=max_steps, request_budget=budget,
                        schema_in_prompt=bool(cfg.get("schema_in_prompt", True)),
                    )
                except Exception as err:  # noqa: BLE001 - one model failing should not stop the next
                    print(f"[{model}] run failed: {err}", file=sys.stderr)
                    exit_code = 1
                    continue
                if not run["complete"]:
                    print(f"[{model}] stopped early: {run['stopped_reason']}", file=sys.stderr)
                    exit_code = 1
                if questions and run["model_calls"] == 0:
                    print(f"[{model}] no model call succeeded; check the endpoint with `scagent ping`",
                          file=sys.stderr)
                    exit_code = 1
    report = write_report(out_dir)
    for m in report["models"]:
        print(f"{m['model']}: execution accuracy {m['execution_accuracy']} "
              f"({m['questions_correct']}/{m['questions_attempted']}), "
              f"adversarial {m['adversarial_passed']}/{m['adversarial_attempted']}")
    print(f"Results written to {out_dir}/")
    return exit_code


def cmd_report(args: argparse.Namespace) -> int:
    from .report import write_report

    report = write_report(args.out)
    if not report["models"]:
        print(f"No run files in {args.out}/runs", file=sys.stderr)
        return 1
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scagent", description=__doc__)
    parser.add_argument("--version", action="version", version=f"scagent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-db", help="Generate the synthetic warehouse.")
    p.add_argument("--db", default=DEFAULT_DB, help=f"Output path (default {DEFAULT_DB}).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.set_defaults(func=cmd_build_db)

    p = sub.add_parser("ask", help="Ask one question in plain English.")
    p.add_argument("question")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--model", help="Overrides LLM_MODEL.")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("-v", "--verbose", action="store_true", help="Show every tool call.")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="Run the evaluation and write results.")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--model", action="append", help="Model id, can repeat. Overrides the config list.")
    p.add_argument("--questions", help="Questions YAML (default from config).")
    p.add_argument("--adversarial", help="Adversarial YAML (default from config).")
    p.add_argument("--no-adversarial", action="store_true")
    p.add_argument("--limit", type=int, help="Only the first N questions.")
    p.add_argument("--ids", help="Comma-separated question ids to run.")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--budget", type=int, help="Max model calls per model.")
    p.add_argument("--db")
    p.add_argument("--out", help="Results directory (default results/, or results/dry-run/ with --dry-run).")
    p.add_argument("--dry-run", action="store_true",
                   help="No model: replay gold SQL and the attack SQL through the full pipeline.")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ping", help="Send one tiny request to the configured endpoint and show the reply.")
    p.add_argument("--model", help="Model to ping (default: first model in the config).")
    p.add_argument("--config", default="configs/eval.yaml")
    p.set_defaults(func=cmd_ping)

    p = sub.add_parser("report", help="Rebuild summary.md, metrics.json, CSVs and chart from run files.")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
