"""Test a short daily list: which 5 (or 10) shares would I have watched, and how many went quiet?

For every trading day from 2016 to 2024, take the shares that traded on each of the last 5 days
and pick the ones most likely to miss a day soon. Three ways of picking are compared:

  days_missed          most days without a trade in the last 20; ties go to the lower average volume
  logistic_regression  highest probability from the model, trained only on earlier years
  boosted_trees        the same, for the second model

"right" is the share of picks that went quiet. "caught" is the share of quiet cases that were picked.
"""
import json
import sys
from pathlib import Path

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
from train_model import build_model, load_population, predict_probability  # noqa: E402

OUTPUT_PATH = PROJECT_DIR / "outputs" / "short_list_results.json"
METHODS = ["days_missed", "logistic_regression", "boosted_trees"]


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
    return pd.concat(tables, ignore_index=True)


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


def pr_auc_table(healthy):
    """Overall ranking scores. Many shares tie on days missed, so it is scored with and without the tie-break."""
    actual = healthy["is_illiquid_next_5d"]
    ordered = healthy.sort_values(["days_missed", "avg_volume_20d"], ascending=[True, False])
    position = pd.Series(range(len(ordered)), index=ordered.index).sort_index()
    return {
        "days_missed_alone": float(average_precision_score(actual, healthy["days_missed"])),
        "days_missed_then_volume": float(average_precision_score(actual, position)),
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
