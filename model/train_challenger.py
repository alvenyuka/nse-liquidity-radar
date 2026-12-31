"""Stage 7b: boosted trees, scored exactly like the logistic regression in train_model.py.

scikit-learn's default settings, with no tuning.
"""
import json
import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "report"))
sys.path.insert(0, str(PROJECT_DIR / "model"))

from rounding import round_numbers  # noqa: E402
from settings import SPLIT_TEST_START_YEAR  # noqa: E402
from train_model import load_population, run_single_split, run_walkforward  # noqa: E402

OUTPUT_PATH = PROJECT_DIR / "outputs" / "challenger_results.json"


def build_model():
    """Early stopping is off, because it would hold back random rows that overlap in time with the rest."""
    return HistGradientBoostingClassifier(random_state=42, early_stopping=False)


def main():
    population = load_population()
    results = {
        "split_test_start_year": SPLIT_TEST_START_YEAR,
        "single_split": run_single_split(population, build_model_fn=build_model, extra_diagnostics_fn=None),
        "walkforward_by_year_transition_only": run_walkforward(population, build_model_fn=build_model),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = round_numbers(results)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
