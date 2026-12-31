"""Check the look-back and look-ahead windows on 14 made-up days, worked out by hand.

The share trades every day except day 9.
Looking back 5 days, today included: unknown on days 1 to 4, no on 5 to 8, yes on 9 to 13, no on 14.
Looking ahead 5 days, today left out: no on days 1 to 3, yes on 4 to 8, no on 9, unknown on 10 to 14.
"""
import sys
from pathlib import Path

import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "sql"))
from template import render  # noqa: E402

# Rendered the same way sql/run_sql.py renders it, so this test runs the exact text the
# pipeline actually executes, not a hand-copied approximation of it.
LABELS_SQL = render((PROJECT_DIR / "sql" / "04_labels.sql").read_text(encoding="utf-8"))

EXPECTED_TRAILING = {1: None, 2: None, 3: None, 4: None,
                     5: 0, 6: 0, 7: 0, 8: 0,
                     9: 1, 10: 1, 11: 1, 12: 1, 13: 1,
                     14: 0}
EXPECTED_FORWARD = {1: 0, 2: 0, 3: 0,
                    4: 1, 5: 1, 6: 1, 7: 1, 8: 1,
                    9: 0,
                    10: None, 11: None, 12: None, 13: None, 14: None}


def build_labels_table():
    """Run the project's own 04_labels.sql on the 14 days."""
    connection = duckdb.connect(":memory:")
    connection.execute("""
        CREATE TABLE features_final (stock_code VARCHAR, session_no INTEGER, is_untraded INTEGER)
    """)
    untraded_session = 9
    for session_no in range(1, 15):
        is_untraded = 1 if session_no == untraded_session else 0
        connection.execute(
            "INSERT INTO features_final VALUES ('TEST', ?, ?)", [session_no, is_untraded]
        )
    connection.execute(LABELS_SQL)
    return connection


def test_trailing_illiquid_5_matches_hand_worked_example():
    connection = build_labels_table()
    rows = connection.execute(
        "SELECT session_no, trailing_illiquid_5 FROM labels ORDER BY session_no"
    ).fetchall()
    connection.close()
    actual = {session_no: value for session_no, value in rows}
    assert actual == EXPECTED_TRAILING


def test_forward_label_matches_hand_worked_example():
    connection = build_labels_table()
    rows = connection.execute(
        "SELECT session_no, is_illiquid_next_5d FROM labels ORDER BY session_no"
    ).fetchall()
    connection.close()
    actual = {session_no: value for session_no, value in rows}
    assert actual == EXPECTED_FORWARD


def test_currently_liquid_is_the_opposite_of_trailing_illiquid_5():
    connection = build_labels_table()
    rows = connection.execute(
        "SELECT trailing_illiquid_5, currently_liquid FROM labels WHERE trailing_illiquid_5 IS NOT NULL"
    ).fetchall()
    connection.close()
    for trailing_illiquid_5, currently_liquid in rows:
        assert currently_liquid == 1 - trailing_illiquid_5
