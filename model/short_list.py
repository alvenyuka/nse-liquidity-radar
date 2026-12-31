"""Test a short daily list: which 5 (or 10) shares would I have watched, and how many went quiet?

For every trading day from 2016 to 2024, take the shares that traded on each of the last 5 days
and pick the ones most likely to miss a day soon. Five ways of picking are compared:

  days_missed          most days without a trade in the last 20; ties go to the lower average volume
  last_year            most days without a trade in the calendar year before, so the order never changes in a year
  logistic_regression  highest probability from the model, trained only on earlier years
  boosted_trees        the same, for the second model
  random               any 5 (or 10) healthy shares, worked out exactly rather than drawn

"right" is the share of picks that went quiet. "caught" is the share of quiet cases that were picked.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "report"))

from rounding import round_numbers  # noqa: E402
from settings import (  # noqa: E402
    EMBARGO_DAYS, FEATURE_COLUMNS, LIST_SIZES, WALKFORWARD_FIRST_TEST_YEAR, WALKFORWARD_LAST_TEST_YEAR,
)
from train_challenger import build_model as build_boosted_trees  # noqa: E402
from train_model import DB_PATH, build_model, load_population, predict_probability  # noqa: E402

OUTPUT_PATH = PROJECT_DIR / "outputs" / "short_list_results.json"
METHODS = ["days_missed", "last_year", "logistic_regression", "boosted_trees"]
TIE_DRAWS = 10


def missed_last_year():
    """Share of days without a trade for each share and calendar year, moved on to the next year."""
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    table = connection.execute(
        """
        SELECT stock_code, trade_year + 1 AS trade_year, AVG(is_untraded) AS last_year
        FROM mart_features_labels
        GROUP BY stock_code, trade_year
        """
    ).df()
    connection.close()
    return table


def score_each_year(population):
    """Healthy shares of every test year, scored by models that saw only earlier years."""
    tables = []
    for year in range(WALKFORWARD_FIRST_TEST_YEAR, WALKFORWARD_LAST_TEST_YEAR + 1):
        this_year = population[population["trade_year"] == year]
        last_training_day = this_year["session_no"].min() - EMBARGO_DAYS - 1
        train = population[population["session_no"] <= last_training_day]
        healthy = this_year[this_year["currently_liquid"] == 1].copy()

        healthy["days_missed"] = healthy["zeros_share_20d"]
        for name, model in [("logistic_regression", build_model()), ("boosted_trees", build_boosted_trees())]:
            model.fit(train[FEATURE_COLUMNS], train["is_illiquid_next_5d"])
            healthy[name] = predict_probability(model, healthy)
        tables.append(healthy)
    healthy = pd.concat(tables, ignore_index=True)
    healthy = healthy.merge(missed_last_year(), on=["stock_code", "trade_year"], how="left")
    healthy["last_year"] = healthy["last_year"].fillna(0)  # not listed the year before
    return healthy


def pick_list(healthy, method, size):
    """The top shares of each day. Ties go to the share that usually trades less."""
    ordered = healthy.sort_values(["session_no", method, "avg_volume_20d", "stock_code"],
                                  ascending=[True, False, True, True])
    return ordered.groupby("session_no").head(size)


def score_list(healthy, picks):
    quiet_picks = picks["is_illiquid_next_5d"].sum()
    return {
        "right": float(quiet_picks / len(picks)),
        "caught": float(quiet_picks / healthy["is_illiquid_next_5d"].sum()),
    }


def score_random_list(healthy, size):
    """What picking healthy shares at random would give on average."""
    days = healthy.groupby("session_no")["is_illiquid_next_5d"].agg(["size", "sum"])
    picked = days["size"].clip(upper=size)
    expected_quiet = (picked * days["sum"] / days["size"]).sum()
    return {"right": float(expected_quiet / picked.sum()), "caught": float(expected_quiet / days["sum"].sum())}


def pr_auc_random_ties(healthy):
    """The score when ties are broken at random, averaged over ten tries. Leaving ties in lowers the score."""
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(TIE_DRAWS):
        order = np.lexsort((rng.random(len(healthy)), healthy["days_missed"]))
        position = np.empty(len(healthy))
        position[order] = np.arange(len(healthy))
        scores.append(average_precision_score(healthy["is_illiquid_next_5d"], position))
    return float(np.mean(scores))


def pr_auc_table(healthy):
    """Overall ranking scores. Many shares tie on days missed, so the tie-break is shown separately."""
    actual = healthy["is_illiquid_next_5d"]
    ordered = healthy.sort_values(["days_missed", "avg_volume_20d"], ascending=[True, False])
    position = pd.Series(range(len(ordered)), index=ordered.index).sort_index()
    return {
        "days_missed_alone": float(average_precision_score(actual, healthy["days_missed"])),
        "days_missed_random_ties": pr_auc_random_ties(healthy),
        "days_missed_then_volume": float(average_precision_score(actual, position)),
        "last_year": float(average_precision_score(actual, healthy["last_year"])),
        "logistic_regression": float(average_precision_score(actual, healthy["logistic_regression"])),
        "boosted_trees": float(average_precision_score(actual, healthy["boosted_trees"])),
    }


def main():
    healthy = score_each_year(load_population())
    days = healthy["session_no"].nunique()
    results = {
        "days_tested": int(days),
        "healthy_shares_per_day": len(healthy) / days,
        "quiet_per_day": float(healthy["is_illiquid_next_5d"].sum() / days),
        "base_rate": float(healthy["is_illiquid_next_5d"].mean()),
        "all_years": {},
        "by_year": [],
    }
    for size in LIST_SIZES:
        results["all_years"][str(size)] = {}
        for method in METHODS:
            results["all_years"][str(size)][method] = score_list(healthy, pick_list(healthy, method, size))
        results["all_years"][str(size)]["random"] = score_random_list(healthy, size)

    for year, rows in healthy.groupby("trade_year"):
        entry = {"year": int(year), "base_rate": float(rows["is_illiquid_next_5d"].mean())}
        for size in LIST_SIZES:
            entry[str(size)] = {}
            for method in METHODS:
                entry[str(size)][method] = score_list(rows, pick_list(rows, method, size))
        entry["pr_auc"] = pr_auc_table(rows)
        results["by_year"].append(entry)

    results["pr_auc_all_years"] = pr_auc_table(healthy)

    OUTPUT_PATH.write_text(json.dumps(round_numbers(results), indent=2))
    print(json.dumps(round_numbers(results), indent=2))


if __name__ == "__main__":
    main()
