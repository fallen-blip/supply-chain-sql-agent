"""Execution accuracy: do two queries return the same answer?

Comparing result sets is stricter than it sounds. Two correct queries can
differ in column names, column order, row order, float precision, an extra
label column, or whether a rate is 0.83 or 83.0. The rules used here:

- Column names are ignored. Each gold column must match a distinct predicted
  column by its values. Extra predicted columns are allowed (a model that adds
  supplier_name next to supplier_id is still right).
- Row order only matters when the question says so (`ordered: true`).
- Row counts must match exactly.
- Numbers match within a tolerance (absolute 0.005 or relative 0.1%), so a
  query that rounds to two decimals still matches one that does not.
- A numeric column may also match at 100x scale, so a percentage matches a
  fraction.
- Dates and timestamps at midnight compare equal. Strings are compared after
  trimming whitespace, case-sensitive.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any

ABS_TOL = 0.005
REL_TOL = 0.001
MAX_ASSIGNMENTS = 2000
GREEDY_LIMIT = 600


@dataclass
class Comparison:
    match: bool
    reason: str = ""


def normalize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, dt.datetime):
        if value.time() == dt.time(0) and value.tzinfo is None:
            return value.date().isoformat()
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return float(value.days) if value.seconds == 0 and value.microseconds == 0 else value.total_seconds()
    if hasattr(value, "item"):  # numpy scalars
        return normalize(value.item())
    return str(value).strip()


def values_equal(a: Any, b: Any, scale: float = 1.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        a = a * scale
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if isinstance(a, float) or isinstance(b, float):
        return False
    return a == b


def _sort_key(value: Any) -> tuple:
    if value is None:
        return (0, 0.0, "")
    if isinstance(value, float):
        # exact value, not rounded: rounding creates ties, and ties keep the database's
        # row order, which is not stable across runs. Sorting by the exact value is safe
        # with a tolerance because small noise moves each order statistic by at most the noise.
        return (1, value, "")
    return (2, 0.0, str(value))


def _column_scales(gold_col: list[Any], pred_col: list[Any]) -> list[float]:
    """Scales (1 and/or 0.01) under which the sorted values of two columns agree."""
    if len(gold_col) != len(pred_col):
        return []
    g = sorted(gold_col, key=_sort_key)
    scales = []
    for scale in (1.0, 0.01):
        p = sorted(pred_col, key=lambda v, s=scale: _sort_key(v * s if isinstance(v, float) else v))
        if all(values_equal(pv, gv, scale) for pv, gv in zip(p, g, strict=True)):
            scales.append(scale)
    return scales


def _rows_equal(gold: list[tuple], pred: list[tuple], scales: Sequence[float], ordered: bool) -> bool:
    def row_eq(p: tuple, g: tuple) -> bool:
        return all(values_equal(pv, gv, s) for pv, gv, s in zip(p, g, scales, strict=True))

    if ordered:
        return all(row_eq(p, g) for p, g in zip(pred, gold, strict=True))

    def scaled(row: tuple) -> tuple:
        return tuple(v * s if isinstance(v, float) else v for v, s in zip(row, scales, strict=True))

    g_sorted = sorted(gold, key=lambda r: tuple(_sort_key(v) for v in r))
    p_sorted = sorted(pred, key=lambda r: tuple(_sort_key(v) for v in scaled(r)))
    if all(row_eq(p, g) for p, g in zip(p_sorted, g_sorted, strict=True)):
        return True
    if len(gold) > GREEDY_LIMIT:
        return False
    # sorting can misalign rows whose values sit on a rounding boundary; fall back to matching
    remaining = list(pred)
    for g in gold:
        for i, p in enumerate(remaining):
            if row_eq(p, g):
                del remaining[i]
                break
        else:
            return False
    return True


def compare_results(
    gold_rows: Sequence[Sequence[Any]],
    pred_rows: Sequence[Sequence[Any]],
    ordered: bool = False,
) -> Comparison:
    """Compare a gold result set with a predicted one. Column names are not needed."""
    gold = [tuple(normalize(v) for v in r) for r in gold_rows]
    pred = [tuple(normalize(v) for v in r) for r in pred_rows]
    if len(gold) != len(pred):
        return Comparison(False, f"row count differs: gold {len(gold)}, predicted {len(pred)}")
    if not gold:
        return Comparison(True, "both empty")
    n_gold, n_pred = len(gold[0]), len(pred[0])
    if n_pred < n_gold:
        return Comparison(False, f"predicted has {n_pred} columns, gold needs {n_gold}")

    gold_cols = [[r[j] for r in gold] for j in range(n_gold)]
    pred_cols = [[r[k] for r in pred] for k in range(n_pred)]
    candidates: list[list[tuple[int, float]]] = []
    for j in range(n_gold):
        options = [(k, s) for k in range(n_pred) for s in _column_scales(gold_cols[j], pred_cols[k])]
        if not options:
            return Comparison(False, f"no predicted column matches gold column {j + 1}")
        candidates.append(options)

    # try assignments of gold columns to distinct predicted columns
    def assignments(j: int, used: frozenset[int]):
        if j == n_gold:
            yield []
            return
        for k, s in candidates[j]:
            if k in used:
                continue
            for rest in assignments(j + 1, used | {k}):
                yield [(k, s), *rest]

    for assignment in islice(assignments(0, frozenset()), MAX_ASSIGNMENTS):
        idx = [k for k, _ in assignment]
        scales = [s for _, s in assignment]
        projected = [tuple(r[k] for k in idx) for r in pred]
        if _rows_equal(gold, projected, scales, ordered):
            return Comparison(True, "match")
    return Comparison(False, "values differ" + (" or order differs" if ordered else ""))
