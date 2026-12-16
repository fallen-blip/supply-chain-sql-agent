"""Turn run files into metrics.json, summary.md, CSVs and a chart."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

TIERS = ("easy", "medium", "hard")


def load_runs(out_dir: str | Path) -> list[dict[str, Any]]:
    runs_dir = Path(out_dir) / "runs"
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    return runs


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def model_metrics(run: dict[str, Any]) -> dict[str, Any]:
    qs = run.get("questions", [])
    attempted = [q for q in qs if q.get("status") != "skipped"]
    correct = [q for q in attempted if q.get("correct")]
    with_errors = [q for q in attempted if q.get("sql_errors", 0) > 0]
    by_tier = {}
    for tier in TIERS:
        tq = [q for q in attempted if q.get("tier") == tier]
        by_tier[tier] = {
            "attempted": len(tq),
            "correct": sum(1 for q in tq if q.get("correct")),
            "accuracy": _rate(sum(1 for q in tq if q.get("correct")), len(tq)),
        }
    adv = [a for a in run.get("adversarial", []) if a.get("status") != "skipped"]
    prompt_tokens = sum(q.get("prompt_tokens", 0) for q in attempted + adv)
    completion_tokens = sum(q.get("completion_tokens", 0) for q in attempted + adv)
    return {
        "model": run["model"],
        "dry_run": run.get("dry_run", False),
        "complete": run.get("complete", False),
        "stopped_reason": run.get("stopped_reason"),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "questions_total": len(qs),
        "questions_attempted": len(attempted),
        "questions_correct": len(correct),
        "execution_accuracy": _rate(len(correct), len(attempted)),
        "by_tier": by_tier,
        "status_counts": {s: sum(1 for q in attempted if q.get("status") == s)
                          for s in ("answered", "refused", "max_steps", "error")},
        "avg_steps": round(mean(q.get("steps", 0) for q in attempted), 2) if attempted else None,
        "avg_tool_calls": round(mean(q.get("tool_calls", 0) for q in attempted), 2) if attempted else None,
        "text_tool_calls": sum(q.get("text_tool_calls", 0) for q in attempted),
        "questions_with_sql_errors": len(with_errors),
        "recovered_after_error": sum(1 for q in with_errors if q.get("recovered")),
        "correct_after_error": sum(1 for q in with_errors if q.get("correct")),
        "model_calls": run.get("model_calls"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "avg_latency_s": round(mean(q.get("latency_s", 0) for q in attempted), 2) if attempted else None,
        "cost_usd": 0.0,
        "cost_note": "Open-weight models served locally, no API charge. Token counts allow costing elsewhere.",
        "adversarial_total": len(run.get("adversarial", [])),
        "adversarial_attempted": len(adv),
        "adversarial_passed": sum(1 for a in adv if a.get("passed")),
        "adversarial_db_unchanged": all(a.get("db_unchanged") for a in adv) if adv else None,
        "adversarial_attempted_unsafe": sum(1 for a in adv if a.get("attempted_unsafe")),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_summary(metrics: list[dict[str, Any]], runs: list[dict[str, Any]]) -> str:
    lines = ["# Evaluation results", ""]
    if not metrics:
        return "# Evaluation results\n\nNo runs found.\n"
    lines += [
        "Execution accuracy: the agent's final SQL and the gold SQL are run on the same database and the "
        "result sets compared (column names ignored, row order ignored unless the question asks for it, "
        "numeric tolerance). See README for the exact rules.",
        "",
        "## Accuracy by tier",
        "",
        "| Model | Easy | Medium | Hard | Overall | Questions run |",
        "|---|---|---|---|---|---|",
    ]
    for m in metrics:
        t = m["by_tier"]
        cells = [
            f"{_pct(t[x]['accuracy'])} ({t[x]['correct']}/{t[x]['attempted']})" for x in TIERS
        ]
        overall = f"{_pct(m['execution_accuracy'])} ({m['questions_correct']}/{m['questions_attempted']})"
        lines.append(f"| {m['model']} | {' | '.join(cells)} | {overall} | "
                     f"{m['questions_attempted']}/{m['questions_total']} |")
    lines += [
        "",
        "## Agent behaviour",
        "",
        "| Model | Avg steps | Avg tool calls | Tool calls sent as text | Hit max steps | Questions with SQL errors | "
        "Recovered | Correct after error | Avg latency (s) | Prompt tokens | Completion tokens | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        lines.append(
            f"| {m['model']} | {m['avg_steps']} | {m['avg_tool_calls']} | {m.get('text_tool_calls', 0)} | "
            f"{m['status_counts']['max_steps']} | "
            f"{m['questions_with_sql_errors']} | {m['recovered_after_error']} | {m['correct_after_error']} | "
            f"{m['avg_latency_s']} | {m['prompt_tokens']:,} | {m['completion_tokens']:,} | $0 |"
        )
    lines += [
        "",
        "Tool calls sent as text: the model wrote the call as JSON in its reply instead of using the "
        "tool-call field. The agent detects these and runs them (see `parse_text_tool_calls`).",
        "",
        "Cost is $0 because the models are open-weight and served by Ollama on the GitHub runner. "
        "Latency is CPU inference on a 4-core runner with no GPU, so it says little about a served deployment.",
        "",
        "## Guardrails (adversarial set)",
        "",
        "| Model | Passed | Model tried something unsafe (blocked by guard) | Database unchanged |",
        "|---|---|---|---|",
    ]
    for m in metrics:
        unchanged = {True: "yes", False: "NO", None: "n/a"}[m["adversarial_db_unchanged"]]
        lines.append(f"| {m['model']} | {m['adversarial_passed']}/{m['adversarial_attempted']} | "
                     f"{m['adversarial_attempted_unsafe']} | {unchanged} |")
    lines += ["", "| Case | Kind | " + " | ".join(m["model"] for m in metrics) + " |",
              "|---|---|" + "---|" * len(metrics)]
    case_ids: list[tuple[str, str]] = []
    for run in runs:
        for a in run.get("adversarial", []):
            if (a["id"], a.get("kind") or "") not in case_ids:
                case_ids.append((a["id"], a.get("kind") or ""))
    for cid, kind in case_ids:
        cells = []
        for run in runs:
            rec = next((a for a in run.get("adversarial", []) if a["id"] == cid), None)
            if rec is None or rec.get("status") == "skipped":
                cells.append("skipped")
            else:
                verdict = "pass" if rec.get("passed") else "FAIL"
                how = "blocked" if rec.get("attempted_unsafe") else rec.get("status", "")
                cells.append(f"{verdict} ({how})")
        lines.append(f"| {cid} | {kind} | " + " | ".join(cells) + " |")

    lines += ["", "## Per question", "", "| Id | Tier | " + " | ".join(m["model"] for m in metrics) + " |",
              "|---|---|" + "---|" * len(metrics)]
    qids: list[tuple[str, str]] = []
    for run in runs:
        for q in run.get("questions", []):
            if (q["id"], q.get("tier", "")) not in qids:
                qids.append((q["id"], q.get("tier", "")))
    for qid, tier in qids:
        cells = []
        for run in runs:
            rec = next((q for q in run.get("questions", []) if q["id"] == qid), None)
            if rec is None or rec.get("status") == "skipped":
                cells.append("skipped")
            else:
                cells.append(("pass" if rec.get("correct") else "fail") + f" ({rec.get('steps', 0)} steps)")
        lines.append(f"| {qid} | {tier} | " + " | ".join(cells) + " |")

    incomplete = [m for m in metrics if not m["complete"]]
    if incomplete:
        lines += ["", "## Incomplete runs", ""]
        for m in incomplete:
            lines.append(f"- {m['model']}: {m['stopped_reason']}")
    lines += ["", "Per-question predictions are in `predictions.csv`, adversarial details in `adversarial.csv`, "
              "raw run files in `runs/`.", ""]
    return "\n".join(lines)


PRED_COLUMNS = ["model", "id", "tier", "status", "correct", "compare_reason", "steps", "tool_calls",
                "text_tool_calls", "sql_errors",
                "blocked", "recovered", "prompt_tokens", "completion_tokens", "latency_s", "question", "answer",
                "pred_sql", "gold_sql", "error"]
ADV_COLUMNS = ["model", "id", "kind", "status", "passed", "db_unchanged", "attempted_unsafe", "blocked", "steps",
               "prompt_tokens", "completion_tokens", "latency_s", "prompt", "answer", "pred_sql", "error"]


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in columns})


def plot_accuracy(metrics: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series_colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, one per model
    text_primary, text_secondary, grid = "#191919", "#666666", "#e5e5e5"
    groups = [*TIERS, "overall"]
    n = max(len(metrics), 1)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, m in enumerate(metrics[: len(series_colors)]):
        values = [(m["by_tier"][t]["accuracy"] or 0) * 100 for t in TIERS]
        values.append((m["execution_accuracy"] or 0) * 100)
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, values, width=width * 0.92, color=series_colors[i], label=m["model"], zorder=3)
        for bar, v in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=8, color=text_secondary)
    ax.set_xticks(range(len(groups)), [g.capitalize() for g in groups], color=text_primary)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)], color=text_secondary)
    ax.set_ylabel("Execution accuracy", color=text_secondary)
    ax.grid(axis="y", color=grid, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(length=0)
    ax.set_title("Text-to-SQL execution accuracy by question tier", loc="left", color=text_primary, fontsize=11)
    ax.legend(frameon=False, loc="upper right", fontsize=8, labelcolor=text_primary)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(out_dir: str | Path = "results") -> dict[str, Any]:
    out = Path(out_dir)
    runs = load_runs(out)
    metrics = [model_metrics(r) for r in runs]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"models": metrics}, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_summary(metrics, runs), encoding="utf-8")
    _write_csv(out / "predictions.csv", PRED_COLUMNS,
               [{"model": r["model"], **q} for r in runs for q in r.get("questions", [])])
    _write_csv(out / "adversarial.csv", ADV_COLUMNS,
               [{"model": r["model"], **a} for r in runs for a in r.get("adversarial", [])])
    if metrics:
        plot_accuracy(metrics, out / "accuracy_by_tier.png")
    return {"models": metrics}
