"""Stage 7: a logistic regression, scored on the same rows as the simple guesses.

It trains on the years before 2023 and is tested on 2023 to 2024, then again for each year from 2016.
The 5 days before each test period are left out of training, because their answers fall inside it.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "report"))

from rounding import round_numbers  # noqa: E402
from settings import (  # noqa: E402
    EMBARGO_DAYS, FEATURE_COLUMNS, RULE_ZEROS_SHARE_THRESHOLD, SPLIT_TEST_START_YEAR,
    WALKFORWARD_FIRST_TEST_YEAR, WALKFORWARD_LAST_TEST_YEAR,
)

DB_PATH = PROJECT_DIR / "data" / "nse_liquidity.duckdb"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "model_results.json"


def load_population():
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    population = connection.execute(
        """
        SELECT stock_code, session_no, trade_year, avg_volume_20d, volatility_20d,
               zeros_share_20d, volume_zscore_60d, trailing_illiquid_5, currently_liquid,
               is_illiquid_next_5d
        FROM mart_features_labels
        WHERE is_illiquid_next_5d IS NOT NULL
          AND avg_volume_20d IS NOT NULL
          AND volatility_20d IS NOT NULL
          AND zeros_share_20d IS NOT NULL
          AND volume_zscore_60d IS NOT NULL
          AND trailing_illiquid_5 IS NOT NULL
        ORDER BY stock_code, session_no
        """
    ).df()
    connection.close()
    return population


def build_model():
    """Scale the clues, then fit a logistic regression."""
    return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])


def predict_probability(model, rows):
    return model.predict_proba(rows[FEATURE_COLUMNS])[:, 1]


def logistic_regression_diagnostics(model):
    """The weight of each clue. Not comparable between clues; permutation_importance_by_feature is."""
    coefficients = {}
    for name, value in zip(FEATURE_COLUMNS, model.named_steps["model"].coef_[0]):
        coefficients[name] = float(value)
    return {"coefficients_standardised": coefficients}


def permutation_importance_by_feature(model, transition_test):
    """How far PR-AUC falls on healthy shares when one clue is shuffled (average of 20 shuffles)."""
    outcome = permutation_importance(
        model, transition_test[FEATURE_COLUMNS], transition_test["is_illiquid_next_5d"],
        scoring="average_precision", n_repeats=20, random_state=42,
    )
    importances = {}
    for name, value in zip(FEATURE_COLUMNS, outcome.importances_mean):
        importances[name] = float(value)
    return importances


def flag_top_n(probability, n):
    """Mark the n rows with the highest probability."""
    flags = np.zeros(len(probability), dtype=bool)
    if n > 0:
        top_indices = np.argsort(-probability)[:n]
        flags[top_indices] = True
    return flags


def score_flags(actual, flagged):
    true_positive = int((flagged & (actual == 1)).sum())
    predicted_positive = int(flagged.sum())
    actual_positive = int((actual == 1).sum())
    precision = true_positive / predicted_positive if predicted_positive > 0 else 0.0
    recall = true_positive / actual_positive if actual_positive > 0 else 0.0
    return {"flagged": predicted_positive, "precision": precision, "recall": recall}


def score_population(test_rows, probability):
    actual = test_rows["is_illiquid_next_5d"]
    persistence_count = int((test_rows["trailing_illiquid_5"] == 1).sum())
    rule_count = int((test_rows["zeros_share_20d"] >= RULE_ZEROS_SHARE_THRESHOLD).sum())
    return {
        "rows_scored": int(len(test_rows)),
        "base_rate": float(actual.mean()),
        "pr_auc": float(average_precision_score(actual, probability)),
        "same_flags_as_persistence": score_flags(actual, flag_top_n(probability, persistence_count)),
        "same_flags_as_rule": score_flags(actual, flag_top_n(probability, rule_count)),
    }


def run_single_split(population, build_model_fn=build_model, extra_diagnostics_fn=logistic_regression_diagnostics):
    """Train before 2023, test on 2023 to 2024. train_challenger.py passes in its own model."""
    test_rows_all_years = population.loc[population["trade_year"] >= SPLIT_TEST_START_YEAR]
    cutoff_session = int(test_rows_all_years["session_no"].min())
    embargo_end = cutoff_session - EMBARGO_DAYS - 1

    train = population.loc[population["session_no"] <= embargo_end]
    test = population.loc[population["session_no"] >= cutoff_session]

    model = build_model_fn()
    model.fit(train[FEATURE_COLUMNS], train["is_illiquid_next_5d"])
    test_probability = predict_probability(model, test)
    transition_test = test.loc[test["currently_liquid"] == 1]
    transition_probability = test_probability[test["currently_liquid"].values == 1]

    result = {
        "cutoff_session_no": cutoff_session,
        "embargo_days": EMBARGO_DAYS,
        "train_rows": int(len(train)),
        "train_base_rate": float(train["is_illiquid_next_5d"].mean()),
        "features": FEATURE_COLUMNS,
    }
    if extra_diagnostics_fn is not None:
        result.update(extra_diagnostics_fn(model))
    result["permutation_importance_pr_auc_drop"] = permutation_importance_by_feature(model, transition_test)
    result["full"] = score_population(test, test_probability)
    result["transition"] = score_population(transition_test, transition_probability)
    return result


def run_walkforward(population, build_model_fn=build_model):
    """One row for each test year, trained only on earlier years and scored on healthy shares."""
    rows = []
    for test_year in range(WALKFORWARD_FIRST_TEST_YEAR, WALKFORWARD_LAST_TEST_YEAR + 1):
        test_year_rows = population.loc[population["trade_year"] == test_year]
        if len(test_year_rows) == 0:
            continue
        cutoff_session = int(test_year_rows["session_no"].min())
        embargo_end = cutoff_session - EMBARGO_DAYS - 1
        train = population.loc[population["session_no"] <= embargo_end]
        if train["is_illiquid_next_5d"].nunique() < 2:
            continue  # not enough history yet to fit both classes

        transition_test = test_year_rows.loc[test_year_rows["currently_liquid"] == 1]
        if len(transition_test) == 0:
            continue

        model = build_model_fn()
        model.fit(train[FEATURE_COLUMNS], train["is_illiquid_next_5d"])
        probability = predict_probability(model, transition_test)
        persistence_count = int((transition_test["trailing_illiquid_5"] == 1).sum())  # always 0
        rule_count = int((transition_test["zeros_share_20d"] >= RULE_ZEROS_SHARE_THRESHOLD).sum())
        actual = transition_test["is_illiquid_next_5d"]

        rows.append({
            "test_year": test_year,
            "rows_scored": int(len(transition_test)),
            "base_rate": float(actual.mean()),
            "model_pr_auc": float(average_precision_score(actual, probability)),
            "rule_pr_auc": float(average_precision_score(actual, transition_test["zeros_share_20d"])),
            "persistence_pr_auc": float(actual.mean()),  # persistence never flags here; its PR-AUC is the base rate
            "rule_flags": rule_count,
            "model_same_flags_as_rule": score_flags(actual, flag_top_n(probability, rule_count)),
        })
    return rows


def train_years_feature_correlation(population):
    """Correlation between average volume and days missed, before 2023."""
    train_rows = population.loc[population["trade_year"] < SPLIT_TEST_START_YEAR]
    return float(train_rows["avg_volume_20d"].corr(train_rows["zeros_share_20d"]))


def main():
    population = load_population()
    results = {
        "split_test_start_year": SPLIT_TEST_START_YEAR,
        "single_split": run_single_split(population),
        "walkforward_by_year_transition_only": run_walkforward(population),
        "train_years_feature_correlation_avg_volume_zeros_share": train_years_feature_correlation(population),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = round_numbers(results)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
