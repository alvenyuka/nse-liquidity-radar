"""Stage 9: draw the charts used in the README, the notebook and the technical notes.

short_list_chart.png    how many of the shares that went quiet were on the daily list, by year
missed_days_chart.png   how often a healthy share goes quiet, by days missed in the last 20 (before 2023)
walkforward_chart.png   ranking score of the simple sort and both models, by year
permutation_chart.png   how much each model's score falls when one clue is shuffled
"""
import json
import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from settings import SPLIT_TEST_START_YEAR  # noqa: E402

DB_PATH = PROJECT_DIR / "data" / "nse_liquidity.duckdb"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = PROJECT_DIR / "figures"

BLUE, LIGHT_BLUE, ORANGE, GREY = "#1f5f8b", "#9dbdd3", "#b3541e", "#8a949c"


def read_json(name):
    return json.loads((OUTPUT_DIR / name).read_text())


def save(figure, name):
    figure.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(figure)
    print(f"wrote figures/{name}")


def make_short_list_chart():
    results = read_json("short_list_results.json")
    years, five, ten = [], [], []
    for row in results["by_year"]:
        years.append(row["year"])
        five.append(row["5"]["days_missed"]["caught"] * 100)
        ten.append(row["10"]["days_missed"]["caught"] * 100)

    figure, axis = plt.subplots(figsize=(9, 4.4))
    positions = np.arange(len(years))
    axis.bar(positions - 0.2, five, 0.38, color=BLUE, label="List of 5")
    axis.bar(positions + 0.2, ten, 0.38, color=LIGHT_BLUE, label="List of 10")
    for position, low, high in zip(positions, five, ten):
        axis.text(position - 0.2, low + 1.5, f"{low:.0f}", ha="center", fontsize=9)
        axis.text(position + 0.2, high + 1.5, f"{high:.0f}", ha="center", fontsize=9)
    axis.set_xticks(positions, years)
    axis.set_yticks([])
    axis.set_ylim(0, 108)
    axis.set_title("Out of every 100 cases of a healthy share going quiet, how many were on my list?", loc="left", fontsize=11.5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    save(figure, "short_list_chart.png")


def missed_days_table():
    """Healthy shares before the final test years, grouped by days missed in the last 20."""
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    table = connection.execute(
        f"""
        SELECT LEAST(CAST(ROUND(zeros_share_20d * 20) AS INTEGER), 6) AS days_missed,
               COUNT(*) AS cases,
               AVG(is_illiquid_next_5d) AS went_quiet
        FROM mart_features_labels
        WHERE trade_year < {SPLIT_TEST_START_YEAR}
          AND currently_liquid = 1
          AND zeros_share_20d IS NOT NULL
          AND is_illiquid_next_5d IS NOT NULL
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    connection.close()
    return table


def make_missed_days_chart():
    table = missed_days_table()
    labels = []
    for days in table["days_missed"]:
        labels.append("6 or more" if days == 6 else str(int(days)))

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(labels, table["went_quiet"] * 100, color=BLUE, width=0.7)
    for i, value in enumerate(table["went_quiet"] * 100):
        axis.text(i, value + 1.5, f"{value:.0f}%", ha="center", fontsize=10)
    axis.set_xlabel("Days without a trade in the last 20")
    axis.set_yticks([])
    axis.set_ylim(0, 84)
    axis.set_title("How often a healthy share misses a day in the next 5", loc="left", fontsize=11.5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    save(figure, "missed_days_chart.png")


def make_walkforward_chart():
    rows = read_json("short_list_results.json")["by_year"]
    lines = [
        ("days_missed_then_volume", "Simple sort, ties broken by volume", BLUE, "o", "-"),
        ("logistic_regression", "Logistic regression", ORANGE, "s", "--"),
        ("boosted_trees", "Boosted trees", GREY, "^", "--"),
        ("days_missed_alone", "Simple sort, ties left in", LIGHT_BLUE, "o", ":"),
    ]
    years = []
    for row in rows:
        years.append(row["year"])

    figure, axis = plt.subplots(figsize=(9, 4.6))
    for key, label, color, marker, style in lines:
        scores = []
        for row in rows:
            scores.append(row["pr_auc"][key])
        axis.plot(years, scores, marker=marker, linestyle=style, color=color, label=label)
    axis.set_ylabel("Ranking score (PR-AUC)")
    axis.set_ylim(0.3, 0.7)
    axis.set_title("The simple sort keeps up with both models", loc="left", fontsize=11.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(figure, "walkforward_chart.png")


def make_permutation_chart():
    drops = {}
    for name, file_name in [("Logistic regression", "model_results.json"), ("Boosted trees", "challenger_results.json")]:
        drops[name] = read_json(file_name)["single_split"]["permutation_importance_pr_auc_drop"]

    order = ["zeros_share_20d", "avg_volume_20d", "volatility_20d", "volume_zscore_60d"]
    labels = ["Days without\na trade", "Average\nvolume", "Price\nswings", "Unusual\nvolume today"]
    positions = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(8, 4.2))
    for shift, (name, values), color in zip([-0.19, 0.19], drops.items(), [ORANGE, GREY]):
        heights = []
        for feature in order:
            heights.append(values[feature])
        axis.bar(positions + shift, heights, 0.36, label=name, color=color)
        for position, height in zip(positions, heights):
            axis.text(position + shift, max(height, 0) + 0.006, f"{abs(height):.2f}", ha="center", fontsize=9)
    axis.set_xticks(positions, labels)
    axis.set_yticks([])
    axis.set_ylim(0, 0.42)
    axis.set_title("How far the score falls when one clue is shuffled (2023 to 2024)", loc="left", fontsize=11.5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False)
    save(figure, "permutation_chart.png")


def main():
    plt.switch_backend("Agg")  # save the charts without opening a window
    make_short_list_chart()
    make_missed_days_chart()
    make_walkforward_chart()
    make_permutation_chart()


if __name__ == "__main__":
    main()
