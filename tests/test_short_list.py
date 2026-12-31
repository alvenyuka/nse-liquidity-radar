"""Tests for the daily list, on a small table worked out by hand."""
import pandas as pd
import pytest

from short_list import pick_list, pr_auc_table, score_list, score_random_list


@pytest.fixture
def two_days():
    return pd.DataFrame({
        "stock_code": ["AAA", "BBB", "CCC", "AAA", "BBB", "CCC"],
        "session_no": [1, 1, 1, 2, 2, 2],
        "days_missed": [0.10, 0.10, 0.00, 0.00, 0.05, 0.20],
        "avg_volume_20d": [500.0, 100.0, 50.0, 500.0, 100.0, 50.0],
        "is_illiquid_next_5d": [0, 1, 1, 0, 0, 1],
    })


def test_list_takes_the_most_missed_days_on_each_day(two_days):
    picks = pick_list(two_days, "days_missed", 1)
    assert picks[["session_no", "stock_code"]].values.tolist() == [[1, "BBB"], [2, "CCC"]]


def test_ties_go_to_the_share_that_trades_less(two_days):
    """AAA and BBB both missed 10% of days; BBB has the lower volume."""
    first_day = pick_list(two_days, "days_missed", 2).query("session_no == 1")
    assert first_day["stock_code"].tolist() == ["BBB", "AAA"]


def test_right_and_caught(two_days):
    """One pick a day: both went quiet, out of three quiet cases."""
    score = score_list(two_days, pick_list(two_days, "days_missed", 1))
    assert score["right"] == 1.0
    assert score["caught"] == pytest.approx(2 / 3)


def test_random_list(two_days):
    """One of three shares a day: 2 of 3 are quiet on day 1 and 1 of 3 on day 2, so 1 expected hit in 2 picks."""
    score = score_random_list(two_days, 1)
    assert score["right"] == pytest.approx(1 / 2)
    assert score["caught"] == pytest.approx(1 / 3)


def test_tie_break_changes_the_overall_ranking_score(two_days):
    two_days["logistic_regression"] = two_days["days_missed"]
    two_days["boosted_trees"] = two_days["days_missed"]
    two_days["last_year"] = two_days["days_missed"]
    scores = pr_auc_table(two_days)
    # Order with the tie-break: CCC (quiet), BBB (quiet), AAA, BBB, CCC (quiet), AAA
    assert scores["days_missed_then_volume"] == pytest.approx((1 + 1 + 3 / 5) / 3)
    assert scores["days_missed_alone"] < scores["days_missed_then_volume"]
