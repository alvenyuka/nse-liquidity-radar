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
    caught_five, caught_ten = [], []
    for row in lists["by_year"]:
        caught_five.append(row["5"]["days_missed"]["caught"])
        caught_ten.append(row["10"]["days_missed"]["caught"])

    assert 0.495 < five["days_missed"]["right"] < 0.515  # "Half of the names on it did"
    assert 0.32 < ten["right"] < 0.37                    # "about a third"
    assert 4 < lists["quiet_per_day"] < 5                # "4 or 5 of them"
    phrases = [
        f"held **{five['days_missed']['caught']:.0%}** of the cases",
        f"picked at random would hold {five['random']['caught']:.0%}",
        f"a list of 5 held between {min(caught_five) * 100:.0f} and {max(caught_five) * 100:.0f}",
        f"a list of 10 held between {min(caught_ten) * 100:.0f} and {max(caught_ten) * 100:.0f}",
        f"there are {lists['healthy_shares_per_day']:.0f} healthy shares",
        f"catches more, {ten['caught']:.0%},",
        f"Made the list for {lists['days_tested']:,} days",
        f"| **Most missed days in the last 20** | **{five['days_missed']['caught']:.0%}** | **{ten['caught']:.0%}** |",
    ]
    names = {"random": "At random", "last_year": "Most missed days last year",
             "logistic_regression": "Logistic regression", "boosted_trees": "Boosted trees"}
    for method, name in names.items():
        caught = lists["all_years"]["10"][method]["caught"]
        phrases.append(f"| {name} | {five[method]['caught']:.0%} | {caught:.0%} |")
    assert_says("README.md", phrases)


def test_yearly_claims(lists):
    beats_logistic = 0
    beats_trees = 0
    for row in lists["by_year"]:
        score = row["pr_auc"]
        assert min(score["logistic_regression"], score["boosted_trees"]) > score["days_missed_alone"]
        assert score["days_missed_random_ties"] < score["days_missed_then_volume"]
        beats_logistic += score["days_missed_then_volume"] > score["logistic_regression"]
        beats_trees += score["days_missed_then_volume"] > score["boosted_trees"]
    assert len(lists["by_year"]) == 9
    assert_says("docs/TECHNICAL_NOTES.md", [
        f"beats the logistic regression in {beats_logistic} of 9 years and the boosted trees in {beats_trees} of 9",
    ])


def test_technical_notes_tables(lists):
    phrases = [f"{lists['days_tested']:,} trading days", f"of which {lists['base_rate']:.1%} went quiet"]
    score_names = {"days_missed_alone": "Count, ties left in", "last_year": "Missed days in the year before",
                   "days_missed_random_ties": "Count, ties broken at random", "logistic_regression": "Logistic regression",
                   "boosted_trees": "Boosted trees", "days_missed_then_volume": "Count, ties broken by volume"}
    for method, name in score_names.items():
        phrases.append(f"| {name} | {lists['pr_auc_all_years'][method]:.3f} |")
    names = {"random": "Random pick", "last_year": "Missed days in the year before",
             "days_missed": "Count of missed days, then volume", "logistic_regression": "Logistic regression",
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


def test_readme_counts_the_checks():
    assert len(list((REPO / "checks").glob("*.sql"))) == 8  # "Eight SQL checks"
