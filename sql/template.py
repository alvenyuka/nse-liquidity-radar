"""Fill the {{TOKEN}} placeholders in a .sql file with values from settings.py."""
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from settings import EARLIEST_VALID_DATE, EMBARGO_DAYS, FORWARD_WINDOW_DAYS, LONG_WINDOW_DAYS, LATEST_VALID_DATE, SHORT_WINDOW_DAYS  # noqa: E402


def template_values():
    """Every placeholder and its value."""
    return {
        "SHORT_WINDOW_DAYS": SHORT_WINDOW_DAYS,
        "LONG_WINDOW_DAYS": LONG_WINDOW_DAYS,
        "SHORT_WINDOW_MINUS_1": SHORT_WINDOW_DAYS - 1,  # a 20-day window's ROWS BETWEEN n PRECEDING
        "LONG_WINDOW_MINUS_1": LONG_WINDOW_DAYS - 1,
        # The trailing "currently illiquid" window looks back the same number of sessions the
        # forward label looks ahead, by design (sql/04_labels.sql explains why).
        "TRAILING_WINDOW_MINUS_1": FORWARD_WINDOW_DAYS - 1,
        "FORWARD_WINDOW_DAYS": FORWARD_WINDOW_DAYS,
        "EMBARGO_DAYS": EMBARGO_DAYS,
        "EARLIEST_VALID_DATE": EARLIEST_VALID_DATE.isoformat(),
        "LATEST_VALID_DATE": LATEST_VALID_DATE.isoformat(),
    }


def render(sql_text):
    """Replace every placeholder. An unknown one raises an error."""
    values = template_values()
    rendered = sql_text
    for token_name, value in values.items():
        rendered = rendered.replace("{{" + token_name + "}}", str(value))
    if "{{" in rendered:
        unresolved_start = rendered.index("{{")
        raise ValueError(f"unresolved template token near: {rendered[unresolved_start:unresolved_start + 40]!r}")
    return rendered
