"""The figures in the README and the technical notes must match the saved results."""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((REPO / "outputs" / name).read_text(encoding="utf-8"))


def assert_says(page, phrases):
    text = (REPO / page).read_text(encoding="utf-8")
    for phrase in phrases:
        assert phrase in text, f"{page} does not say: {phrase}"


@pytest.fixture
def lists():
    return load("short_list_results.json")


def test_readme_list_results(lists):
    five = lists["all_years"]["5"]
    ten = lists["all_years"]["10"]["days_missed"]
    scores = lists["pr_auc_all_years"]
    caught_five, caught_ten = [], []
    for row in lists["by_year"]:
        caught_five.append(row["5"]["days_missed"]["caught"])
        caught_ten.append(row["10"]["days_missed"]["caught"])

    assert 0.495 < five["days_missed"]["right"] < 0.515  # "Half of the names on it did"
    assert 0.32 < ten["right"] < 0.37                    # "about a third"
    assert 4 < lists["quiet_per_day"] < 5                # "4 or 5 of them"
    assert_says("README.md", [
        f"held **{five['days_missed']['caught']:.0%}** of the shares",
        f"a list of 5 held between {min(caught_five) * 100:.0f} and {max(caught_five) * 100:.0f}",
        f"a list of 10 held between {min(caught_ten) * 100:.0f} and {max(caught_ten) * 100:.0f}",
        f"there are {lists['healthy_shares_per_day']:.0f} healthy shares",
        f"catches more, {ten['caught']:.0%},",
        f"ties left in | {scores['days_missed_alone']:.3f} |",
        f"ties broken by volume | {scores['days_missed_then_volume']:.3f} | {five['days_missed']['caught']:.0%} |",
        f"| Logistic regression | {scores['logistic_regression']:.3f} | {five['logistic_regression']['caught']:.0%} |",
        f"| Boosted trees | {scores['boosted_trees']:.3f} | {five['boosted_trees']['caught']:.0%} |",
    ])


def test_yearly_claims(lists):
    beats_logistic = 0
    beats_trees = 0
    for row in lists["by_year"]:
        score = row["pr_auc"]
        assert min(score["logistic_regression"], score["boosted_trees"]) > score["days_missed_alone"]
        beats_logistic += score["days_missed_then_volume"] > score["logistic_regression"]
        beats_trees += score["days_missed_then_volume"] > score["boosted_trees"]
    assert len(lists["by_year"]) == 9
    assert_says("docs/TECHNICAL_NOTES.md", [
        f"beats the logistic regression in {beats_logistic} of 9 years and the boosted trees in {beats_trees} of 9",
    ])


def test_technical_notes_tables(lists):
    phrases = [f"{lists['days_tested']:,} trading days", f"of which {lists['base_rate']:.1%} went quiet"]
    names = {"days_missed": "Count of missed days, then volume", "logistic_regression": "Logistic regression",
             "boosted_trees": "Boosted trees"}
    for method, name in names.items():
        five = lists["all_years"]["5"][method]
        ten = lists["all_years"]["10"][method]
        phrases.append(f"| {name} | {five['right']:.1%} | {five['caught']:.1%} | {ten['right']:.1%} | {ten['caught']:.1%} |")

    base = load("baseline_results.json")
    model = load("model_results.json")["single_split"]
    trees = load("challenger_results.json")["single_split"]
    for name, everyone, healthy in [
        ("Same as last week", base["full"]["persistence"], base["transition"]["persistence"]),
        ("Count of missed days, ties left in", base["full"]["zeros_rule"], base["transition"]["zeros_rule"]),
        ("Logistic regression", model["full"], model["transition"]),
        ("Boosted trees", trees["full"], trees["transition"]),
    ]:
        phrases.append(f"| {name} | {everyone['pr_auc']:.3f} | {healthy['pr_auc']:.3f} |")
    rule = base["transition"]["zeros_rule"]
    phrases.append(f"gave only {rule['flagged']} warnings on healthy shares. It was right "
                   f"{rule['flagged'] * rule['precision']:.0f} times but caught {rule['recall']:.1%}")
    phrases.append(f"({model['train_rows']:,} rows) and tested on 2023 and 2024 ({model['full']['rows_scored']:,} rows, "
                   f"{model['transition']['rows_scored']:,} of them healthy)")
    assert_says("docs/TECHNICAL_NOTES.md", phrases)
