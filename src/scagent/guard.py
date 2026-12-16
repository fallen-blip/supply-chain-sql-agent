"""SQL guardrail.

Every query the model wants to run goes through `check_sql` first. The rule is
simple: exactly one read-only query (SELECT, WITH ... SELECT, or a set
operation of SELECTs) that only touches tables and views we know about. The
outer query always gets a LIMIT so a careless SELECT * cannot pull the whole
warehouse into the prompt.

This is one layer. The database connection is also opened read-only with file
access disabled (see tools.py), so a query that slips past the parser still
cannot change data or read files.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

DIALECT = "duckdb"

# sqlglot logs a warning when it falls back to a generic Command node; we reject those anyway.
logging.getLogger("sqlglot").setLevel(logging.ERROR)


def _classes(*names: str) -> tuple[type, ...]:
    """Look up sqlglot expression classes by name, skipping ones a given version lacks."""
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


# Statement or clause types that must never appear anywhere in the tree.
FORBIDDEN_NODES = _classes(
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable", "TruncateTable",
    "Command", "Copy", "Set", "Pragma", "Attach", "Detach", "Use", "Transaction", "Commit", "Rollback",
    "Install", "Load", "Export", "Describe", "Show", "Grant", "Revoke", "Analyze", "Cache", "Uncache",
    "Refresh", "Into", "LoadData",
)

# Functions that read files, reach the network or the environment, or run nested SQL.
FORBIDDEN_FUNCTION_PREFIXES = ("read_", "parquet_", "sqlite_", "postgres_", "mysql_", "iceberg_", "delta_")
FORBIDDEN_FUNCTIONS = {
    "csv_scan", "parquet_scan", "json_scan", "glob", "sniff_csv", "getenv", "query", "query_table",
    "read_text", "read_blob", "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_ndjson", "read_xlsx", "httpfs", "load_extension", "install_extension", "system",
    "current_setting", "duckdb_secrets", "pg_read_file", "pg_ls_dir", "lo_import",
}

ALLOWED_ROOTS = _classes("Select", "Union", "Intersect", "Except", "SetOperation")


class GuardError(ValueError):
    """Raised when a query is not allowed. The message is safe to show to the model."""


@dataclass(frozen=True)
class GuardResult:
    sql: str  # the query that will actually run (normalized, with LIMIT)
    tables: tuple[str, ...]
    limit_added: bool


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    if isinstance(node, exp.Func):
        return node.sql_name().lower()
    return ""


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}


def _check_tables(tree: exp.Expression, allowed_tables: set[str]) -> list[str]:
    ctes = _cte_names(tree)
    used = []
    for table in tree.find_all(exp.Table):
        target = table.this
        if not isinstance(target, exp.Identifier):
            # table-valued functions such as read_csv(...), range(...), duckdb_settings()
            name = _function_name(target) or type(target).__name__.lower()
            raise GuardError(f"Table functions are not allowed: {name}(...). Query the warehouse tables instead.")
        name = target.name.lower()
        catalog = (table.catalog or "").lower()
        schema = (table.db or "").lower()
        if catalog and catalog not in {"warehouse"}:
            raise GuardError(f"Only tables in the warehouse may be queried, got catalog '{table.catalog}'.")
        if schema and schema != "main":
            raise GuardError(f"Only the main schema may be queried, got '{table.db}.{target.name}'.")
        if name in ctes and not schema:
            continue
        if name not in allowed_tables:
            raise GuardError(
                f"Unknown table '{target.name}'. Allowed tables: {', '.join(sorted(allowed_tables))}."
            )
        used.append(name)
    return used


def _check_functions(tree: exp.Expression) -> None:
    for node in tree.find_all(exp.Func):
        name = _function_name(node)
        if not name:
            continue
        if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
            raise GuardError(f"Function '{name}' is not allowed. Only the warehouse tables can be read.")


def _apply_limit(tree: exp.Expression, max_rows: int) -> tuple[exp.Expression, bool]:
    limit = tree.args.get("limit")
    if limit is not None:
        value = limit.expression if isinstance(limit, exp.Limit) else None
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) <= max_rows:
            return tree, False
    return tree.limit(max_rows, copy=False), True


def check_sql(sql: str, allowed_tables: Iterable[str], max_rows: int = 200) -> GuardResult:
    """Validate a model-written query and return the version that is safe to run.

    Raises GuardError with a short explanation when the query is rejected.
    """
    if not sql or not sql.strip():
        raise GuardError("Empty query.")
    allowed = {t.lower() for t in allowed_tables}
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except (ParseError, TokenError) as err:
        raise GuardError(f"Could not parse the query: {str(err).splitlines()[0]}") from None
    if len(statements) != 1:
        raise GuardError(f"Exactly one statement is allowed, got {len(statements)}.")
    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOTS):
        raise GuardError(
            f"Only read-only SELECT queries are allowed, got {type(tree).__name__.upper()}. "
            "This agent cannot change data."
        )
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise GuardError(f"{type(node).__name__.upper()} is not allowed inside a query. Read-only SELECT only.")
    _check_functions(tree)
    used = _check_tables(tree, allowed)
    tree, limit_added = _apply_limit(tree, max_rows)
    return GuardResult(sql=tree.sql(dialect=DIALECT), tables=tuple(dict.fromkeys(used)), limit_added=limit_added)


def is_safe(sql: str, allowed_tables: Iterable[str]) -> bool:
    try:
        check_sql(sql, allowed_tables)
    except GuardError:
        return False
    return True
