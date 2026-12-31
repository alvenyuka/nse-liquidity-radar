"""Settings shared by every stage.

A day counts as "no trade" when volume is missing or 0.
Clues use the last 20 or 60 trading days, today included. The answer looks at the next 5, today left out.
"""
from datetime import date

FIRST_YEAR = 2013
LAST_FILE_MONTH = (2024, 10)  # the 2024 file stops at the end of October

SHORT_WINDOW_DAYS = 20
LONG_WINDOW_DAYS = 60
FORWARD_WINDOW_DAYS = 5
EMBARGO_DAYS = FORWARD_WINDOW_DAYS

ILLIQUID_VOLUME_THRESHOLD = 0  # a session is illiquid if traded volume is this or less

# A plain time split: everything before this year trains, this year and after tests.
SPLIT_TEST_START_YEAR = 2023

# The walk-forward table re-tests one extra year at a time, starting once there is a full
# LONG_WINDOW_DAYS of history behind the first test year.
WALKFORWARD_FIRST_TEST_YEAR = 2016
WALKFORWARD_LAST_TEST_YEAR = 2024

EARLIEST_VALID_DATE = date(FIRST_YEAR, 1, 1)
LATEST_VALID_DATE = date(LAST_FILE_MONTH[0], LAST_FILE_MONTH[1], 31)

FEATURE_COLUMNS = ["avg_volume_20d", "volatility_20d", "zeros_share_20d", "volume_zscore_60d"]

# The fixed rule: warn when at least half of the last 20 days had no trade
RULE_ZEROS_SHARE_THRESHOLD = 0.5

# How many shares the daily list holds: 5 for a quick look, 10 to catch more
LIST_SIZES = [5, 10]
