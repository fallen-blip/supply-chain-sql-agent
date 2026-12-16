from __future__ import annotations

import datetime as dt
from decimal import Decimal

from scagent.compare import compare_results


def test_identical_results_match():
    rows = [("P100", 3), ("P200", 5)]
    assert compare_results(rows, rows).match


def test_row_order_ignored_unless_ordered():
    gold = [("a", 1), ("b", 2)]
    pred = [("b", 2), ("a", 1)]
    assert compare_results(gold, pred).match
    assert not compare_results(gold, pred, ordered=True).match


def test_column_order_and_extra_columns_allowed():
    gold = [("S001", 0.5), ("S002", 0.75)]
    pred = [(0.5, "Apex", "S001"), (0.75, "Bharat", "S002")]
    assert compare_results(gold, pred).match


def test_missing_column_fails():
    assert not compare_results([("S001", 0.5)], [("S001",)]).match


def test_numeric_tolerance_and_types():
    gold = [(Decimal("1234.567"), 0.79234)]
    pred = [(1234.57, 0.79)]
    assert compare_results(gold, pred).match
    assert not compare_results([(0.79,)], [(0.81,)]).match


def test_percentage_matches_fraction():
    assert compare_results([("S1", 0.8)], [("S1", 80.0)]).match


def test_row_count_must_match():
    result = compare_results([("a",), ("b",)], [("a",)])
    assert not result.match and "row count" in result.reason


def test_nulls_dates_and_whitespace():
    gold = [(None, dt.date(2026, 1, 5), "Pune")]
    pred = [(None, dt.datetime(2026, 1, 5, 0, 0), " Pune ")]
    assert compare_results(gold, pred).match
    assert not compare_results([(None,)], [(0,)]).match


def test_values_must_line_up_row_by_row():
    gold = [("a", 1), ("b", 2)]
    pred = [("a", 2), ("b", 1)]  # same column multisets, wrong pairing
    assert not compare_results(gold, pred).match


def test_duplicate_valued_columns_are_assigned_correctly():
    gold = [(1, 2)]
    pred = [(2, 1)]
    assert compare_results(gold, pred).match


def test_empty_results():
    assert compare_results([], []).match
    assert not compare_results([("x",)], []).match


def test_column_match_does_not_depend_on_row_order_within_rounding_ties():
    # 0.0675 and 0.0682 round to the same 2-decimal value; row order must not matter
    gold = [("M1", 0.0675), ("M2", 0.0682), ("M3", 0.0671)]
    for pred in (gold, list(reversed(gold)), [gold[1], gold[2], gold[0]]):
        assert compare_results(gold, pred).match
