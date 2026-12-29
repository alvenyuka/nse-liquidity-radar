"""Generate NSE_Liquidity_Radar.ipynb.

This script is the source of the notebook: edit it, regenerate, and execute the notebook.
Never edit the .ipynb by hand.

    py -3 build_notebook.py
    py -3 -m jupyter nbconvert --to notebook --execute NSE_Liquidity_Radar.ipynb \
        --output NSE_Liquidity_Radar.ipynb --ExecutePreprocessor.timeout=1800

The notebook has four parts: Prepare Data, Build the Engine, Build Model and Communicate Results.

The figures come from this project's own scripts: ingest/fetch_mendeley.py, clean/*.py, warehouse/build_db.py, sql/*.sql (via
sql/template.py and sql/run_sql.py), checks/run_checks.py, baseline/rule_of_thumb.py,
model/train_model.py, model/train_challenger.py, report/make_results.py and
report/make_figures.py are imported and called, so the notebook holds no second copy of their logic.
"""
import nbformat as nbf

NOTEBOOK = "NSE_Liquidity_Radar.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    # Two markdown blocks in a row become one cell: the reading of a result and the next step's heading
    if cells and cells[-1]["cell_type"] == "markdown":
        cells[-1]["source"] = cells[-1]["source"] + "\n\n" + text.strip()
    else:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# NSE Liquidity Radar: which shares are about to get hard to sell?

**The question.** If you own shares on the Nairobi Securities Exchange (NSE), can you sell them when you need to? Some shares
trade every day. Others go days or weeks without a single trade, and selling those means waiting or accepting a much
lower price. I want to know, from how a share traded over the last 20 to 60 trading days, whether it will go at least one of
the next 5 without a trade. I call that "hard to sell".

**Who would use it.** Someone managing NSE shares cannot study 68 companies every morning. A ranked list tells them which few
to look at first.

**The data.** Daily prices and volumes for 68 NSE shares, 2 January 2013 to 31 October 2024. Barack Wanjawa of the University of
Nairobi published them on Mendeley Data under CC BY 4.0. This is history, not a live feed.

**What I found.**

- Most shares that are hard to sell today were already hard to sell yesterday. Guessing "same as today" scores 0.721 out of 1
  on all shares, and tells you nothing new.
- So the test that matters uses only healthy shares: ones that traded on every one of the last 5 days. There, guessing scores 0.116. Ranking by how many of the last 20
  days had no trade scores 0.517. My two models score 0.588 and 0.594.
- I tested nine separate years, 2016 to 2024. Both models beat the simple ranking every year. Neither beats the other for long: one
  wins 5 years, the other 4.
- The most useful clue is how often a share recently went without a trade. It matters about three times as much as how much of it
  usually trades.

The scores are PR-AUC, which runs from 0 to 1 and rewards putting the true cases at the top of the list. I use it because the cases
are rare, and plain accuracy would look good even for a model that finds none.

---
# Part 1: Prepare Data

### Step 1.1: Load the libraries and settings

Everything the notebook uses. The cleaning, SQL and model code lives in this project's own folders, where it is tested.
""")

code('''
# json: reading the pipeline's own results files back into Python
import json
# sys: lets Python find this project's own stage scripts
import sys
# Path: builds file paths that work on Windows, macOS and Linux
from pathlib import Path

# DuckDB: the warehouse this whole project is built on
import duckdb
# Matplotlib: the charts
import matplotlib.pyplot as plt
# NumPy: arrays and maths
import numpy as np
# pandas: tables
import pandas as pd
# Image and display: show a saved PNG as a picture, which GitHub can render
from IPython.display import Image, display

# The gradient-boosted challenger
from sklearn.ensemble import HistGradientBoostingClassifier
# The logistic regression, the default model
from sklearn.linear_model import LogisticRegression
# The headline metric, used everywhere a model or baseline is scored
from sklearn.metrics import average_precision_score
# permutation_importance: the scale-invariant "which feature matters" tool used in Part 3C
from sklearn.inspection import permutation_importance
# Pipeline: bundles the scaler and the logistic regression into one object
from sklearn.pipeline import Pipeline
# StandardScaler: puts every feature on the same scale before the logistic regression
from sklearn.preprocessing import StandardScaler

# Let printed tables run 160 characters wide before wrapping
pd.set_option("display.width", 160)
# Show up to 20 columns before abbreviating
pd.set_option("display.max_columns", 20)
# A plain, readable look for every chart below
plt.rcParams["figure.figsize"] = (7, 4.5)

# The project's root folder, where this notebook is saved
PROJECT_DIR = Path.cwd()
# Every stage's own folder, so "import fetch_mendeley" etc. resolve
for folder in ["ingest", "clean", "warehouse", "sql", "checks", "baseline", "model", "report"]:
    sys.path.insert(0, str(PROJECT_DIR / folder))
# The project root itself, so "import settings" resolves too
sys.path.insert(0, str(PROJECT_DIR))

# Every constant this project shares across its stages
import settings
''')


md("""
## 1A. Inspect and clean the raw data

### Inspect: what is in the files, and what is wrong with them?

### Step 1.2: Get the four archives

The data comes as four downloads, one for each group of years. The script keeps a fingerprint of every file, so I can tell if one
ever changes.
""")

code("""
# The ingest stage, run as run_all.py's stage 1 runs it
import fetch_mendeley
# Downloads each dataset's zip (or reuses a cached one) and writes manifest.json
fetch_mendeley.main()

# The manifest it just wrote: one entry per dataset, each with a source URL and sha256
manifest = json.loads((PROJECT_DIR / "data" / "raw" / "manifest.json").read_text())
# How many datasets it recorded, and under what licence
print(len(manifest["datasets"]), "datasets | licence:", manifest["licence"])
""")


md("""
### Step 1.3: Look at a 2013 price file

The first rows, exactly as they were published.
""")

code("""
# The first five rows of a 2013 file, as stored
price_peek_2013 = pd.read_csv("data/raw/73rb78pmzw/NSE_data_all_stocks_2013.csv", nrows=5)

# Its raw column names, as the 2013 file spells them
print("columns:", list(price_peek_2013.columns))
# The first three rows
price_peek_2013.head(3)
""")


md("""
### Step 1.4: Look at a 2024 price file

Do the columns still have the same names eleven years later?
""")

code("""
# The first five rows of the 2024 file, same plain read
price_peek_2024 = pd.read_csv("data/raw/ss5pfw8xnk/NSE_data_all_stocks_2024_jan_to_oct.csv", nrows=5)

# Its raw column names, to compare against 2013's
print("columns:", list(price_peek_2024.columns))
# The first three rows
price_peek_2024.head(3)
""")


md("""
They do not. `DATE` became `Date` and `Adjust` became `Adjusted Price`.

### Step 1.5: Look at the sector files

These say which industry each company belongs to. Do they change over time too?
""")

code("""
# One sector file from each era, five rows each
sector_peek_2013 = pd.read_csv("data/raw/73rb78pmzw/NSE_data_stock_market_sectors_2013.csv", nrows=5)
# The matching 2023-2024 sector file
sector_peek_2024 = pd.read_csv("data/raw/ss5pfw8xnk/NSE_data_stock_market_sectors_2023_2024.csv", nrows=5)

# The 2013 era's own column spelling
print("2013 sector columns:", list(sector_peek_2013.columns))
# The 2023-2024 era's column spelling, to compare
print("2023-2024 sector columns:", list(sector_peek_2024.columns))
""")


md("""
They do: `CODE` became `Stock_code`.

### Step 1.6: Give both years the same column names

The function ignores capital letters. I try it on the two small samples before using it on everything.
""")

code("""
# The project's own cleaning module for the price files
import clean_prices

# Rename both era peeks the same way clean_prices.py renames the full file
renamed_2013 = clean_prices.rename_columns_case_insensitive(price_peek_2013, clean_prices.NORMALISED_COLUMN_TO_INTERNAL)
# The 2024-era peek, renamed the same way
renamed_2024 = clean_prices.rename_columns_case_insensitive(price_peek_2024, clean_prices.NORMALISED_COLUMN_TO_INTERNAL)

# The renamed columns that exist in both tables now share the same internal names
shared_internal_columns = sorted(set(renamed_2013.columns) & set(renamed_2024.columns))
# The columns both eras now share
print("shared internal columns:", shared_internal_columns)
""")


md("""
### Step 1.7: List every file

Have I got a price file for every year?
""")

code("""
# The project's shared parsing and lookup helpers
import common

# Every price file found under data/raw/, each tagged with its one year
price_files = common.find_price_files()
# Every sector file found, each tagged with the latest year it describes
sector_files = common.find_sector_files()

# How many of each kind of file were found
print("price files:", len(price_files), "| sector files:", len(sector_files))
# Every price file's name and the one year it was tagged with
for file_path, year in price_files:
    print(" ", file_path.name, "->", year)
""")


md("""
### Step 1.8: Put all the prices in one table
""")

code("""
# The shared cleaning-rule log, printed by every rule below as it runs
import rule_log
# Start this run's log empty, so a re-run of this notebook does not duplicate entries
rule_log.clear_log()
# Every price file stacked into one table, columns renamed, nothing dropped yet
prices_combined = clean_prices.concatenate_all_years(price_files)

# The combined table's size
print("rows and columns, all years together:", prices_combined.shape)
# Its ten columns: eight renamed plus source_file and intended_year
print("columns:", list(prices_combined.columns))
""")


md("""
### Step 1.9: Turn text into dates and numbers

Everything arrives as text, and a dash stands for "nothing here". No row is removed yet.
""")

code("""
# Dates and numbers parsed; the raw text columns are kept alongside the new parsed ones
prices_parsed = clean_prices.parse_columns(prices_combined)

# The new dtype of four parsed columns
print(prices_parsed[["trade_date", "stock_code", "close_price", "volume"]].dtypes)
""")


md("""
### Step 1.10: Count what is wrong

All the prices are in one table and nothing has been removed.
""")

code("""
is_index = prices_parsed["stock_code"].str.startswith("^", na=False)
unusable = prices_parsed["stock_code"].isna() | prices_parsed["trade_date"].isna()
repeated = prices_parsed.duplicated(subset=["stock_code", "trade_date"], keep="first")
wrong_year = prices_parsed["trade_date"].notna() & (prices_parsed["trade_date"].dt.year != prices_parsed["intended_year"])
print("rows:                                ", f"{len(prices_parsed):,}")
print("no stock code or no date:            ", int(unusable.sum()))
print("market indices, not companies:       ", f"{int(is_index.sum()):,}")
print("same share and same day more than once:", int((repeated & ~is_index & ~unusable).sum()))
print("date is not in the file's own year:   ", int(wrong_year.sum()))
print("no closing price:                    ", int(prices_parsed["close_price"].isna().sum()))
print("closing price of zero or less:       ", int((prices_parsed["close_price"] <= 0).sum()))
print("negative volume:                     ", int((prices_parsed["volume"] < 0).sum()))
no_volume = prices_parsed["volume"].isna() & ~is_index
price_moved = prices_parsed["close_price"] != prices_parsed["previous_price"]
print("shares with no volume that day:      ", f"{int(no_volume.sum()):,}")
print("  of those, the price still moved:   ", int((no_volume & price_moved).sum()))
""")


md("""
70 rows have a date from the wrong year. I look at where they sit in the file.
""")

code("""
print("the wrong dates:", list(prices_parsed.loc[wrong_year, "trade_date_raw"].unique()))
first_wrong = prices_parsed.index[wrong_year].min()
last_wrong = prices_parsed.index[wrong_year].max()
print("row before:", prices_parsed.loc[first_wrong - 1, "trade_date_raw"],
      "| row after:", prices_parsed.loc[last_wrong + 1, "trade_date_raw"])
nearby_days = pd.to_datetime(["2015-05-08", "2015-05-09", "2017-05-08", "2017-05-10"])
is_absa = prices_parsed["stock_code"] == "ABSA"
prices_parsed.loc[is_absa & prices_parsed["trade_date"].isin(nearby_days), ["trade_date_raw", "close_price", "previous_price", "source_file"]]
""")


md("""
The day is really 9 May 2017, typed with the wrong year. It sits between 8 and 10 May 2017, and ABSA's price follows on from 2017
(8.00, then 7.95), not from 2015 (15.95). It looks tiny, but left alone it would make four shares appear to start in May 2015,
and invent 1,196 days on which they "did not trade".
""")


md("""
### What I found, and what I did about it

| What I found | What I do | Why |
|---|---|---|
| Column names change between years | Match them ignoring capital letters | Same facts, different spelling |
| 15,416 rows are market indices | Remove | An index is an average of shares. Nobody can buy or sell it directly |
| 70 rows (one trading day) are dated 2015 in the 2017 file | Change the year to 2017 | The days around them and the prices are from 2017 |
| 64 rows repeat a share on the same day | Keep the first | The 2017 file holds 24 March 2017 twice, with the same prices |
| 3 rows have no closing price | Keep | Two are the unusable rows. The third is Mumias Sugar on 16 October 2019, which I come back to in Step 2.9 |
| 2 rows have no share code or no date | Remove | They cannot be placed on any share's history |
| 45,410 share rows have no volume | Keep, and count the day as no trading | The file writes "-" when a share did not trade. That is the very thing this project measures |

The last row is an assumption, and it is not perfect. On 155 of those days the price moved even though no volume was
written, so some dashes may be recording gaps. That is about 3 in every 1,000 of the no-volume rows, and at least that many, because a gap on a day when the price
stood still cannot be seen. I kept the rule, but a share could look slightly harder to sell than it was.

### Clean: one rule at a time

Each rule is a small function in `clean/`, and each one records how many rows it removed.

### Step 1.11: Remove the unusable rows and correct the wrong year
""")

code("""
# Rows with a usable stock code and date only
prices_keyed = clean_prices.drop_unusable_rows(prices_parsed)

# The table's size after dropping the 2 unusable rows
print("rows and columns left:", prices_keyed.shape)
# Dates typed with the wrong year, moved to the year of their file
prices_dated = clean_prices.correct_wrong_years(prices_keyed)
""")


md("""
### Step 1.12: Do the published price changes add up?

The files give yesterday's price, today's price and the percentage change. I work out the change myself and compare.
""")

code("""
# A sanity print only: the naive signed comparison, then the comparison once the sign bug is allowed for
prices_checked = clean_prices.check_reported_change_matches_computed(prices_dated)

# The table's size, unchanged by this check
print(prices_checked.shape, "(unchanged by this step)")
""")


md("""
At first 59,413 of 126,054 rows disagreed, which looked serious. Then I read a few by eye: the price fell by 4.5, but the
percentage was written as `6.25%` with no minus sign. Once I ignore the sign, every row agrees. The prices are fine, and I
use my own percentages.

### Step 1.13: Remove the market indices

Their codes start with `^`.
""")

code("""
# Every row whose stock code is a market index, removed
prices_no_indices = clean_prices.drop_index_codes(prices_dated)

# The table's size with the 9 index codes removed
print("rows and columns left:", prices_no_indices.shape)
""")


md("""
### Step 1.14: Remove the repeated rows

One day, 24 March 2017, is in its file twice. I keep the first copy.
""")

code("""
# One row per share and day
prices_deduplicated = clean_prices.drop_duplicate_stock_dates(prices_no_indices)

# The table's size with the 64 repeated rows removed
print("rows and columns left:", prices_deduplicated.shape)
""")


md("""
### Step 1.15: Save the clean tables

This runs the same rules in one go and saves the result with a log of every rule. It also cleans the list of industries. In the
latest list, three headings (such as "Energy and Petroleum") were typed in the column for share codes, so the companies under them
kept the industry above. KenGen and Kenya Power appeared as construction companies. I give each one the heading it sits under.
""")

code("""
# The stage-2 script: cleans both tables and writes the parquet files and rule_log.csv
import run_clean
# Runs clean_prices() and clean_sectors(), writes the parquet files and the rule log
run_clean.main()
""")


md("""
### Step 1.16: Read the clean tables back
""")

code("""
# The cleaned prices and sectors, read back as written
clean_prices_table = pd.read_parquet("data/clean/prices.parquet")
# The cleaned sector lookup
clean_sectors_table = pd.read_parquet("data/clean/sectors.parquet")

# The cleaned prices table's size and distinct stock count
print("prices:", clean_prices_table.shape, "| distinct stock codes:", clean_prices_table["stock_code"].nunique())
# The cleaned sector table's size
print("sectors:", clean_sectors_table.shape)
# The first three cleaned price rows
clean_prices_table.head(3)
""")


md("""
### Step 1.17: Load them into a database

The next steps look back and forward over many days for each share. SQL does that well, so I load the tables into DuckDB, a small
database that lives in one file.
""")

code("""
# The stage-3 script: loads the two parquet files into DuckDB as raw_prices/raw_sectors
import build_db
# The one path every later cell in this notebook connects to
db_path = PROJECT_DIR / "data" / "nse_liquidity.duckdb"
# Loads the two cleaned parquet files into raw_prices and raw_sectors
build_db.main()
""")


md("""
## 1B. Explore

### Step 1.18: How many shares, and how many trading days?
""")

code("""
# One connection, one query, closed immediately after
connection = duckdb.connect(str(db_path), read_only=True)
# The distinct stock count, date range and session count
universe = connection.execute('''
    SELECT COUNT(DISTINCT stock_code) AS stock_codes,
           MIN(trade_date) AS first_date,
           MAX(trade_date) AS last_date,
           COUNT(DISTINCT trade_date) AS total_sessions
    FROM raw_prices
''').df()
# Done with this connection
connection.close()

# The one summary row
universe
""")


md("""
### Step 1.19: Which industries are they in?
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# Stocks per sector, largest first
sector_counts = connection.execute('''
    SELECT sector, COUNT(*) AS stock_codes
    FROM raw_sectors
    GROUP BY sector
    ORDER BY stock_codes DESC, sector
''').df()
# Done with this connection
connection.close()

# One row per sector, largest first
sector_counts
""")

code("""
# An empty chart for the sector counts
figure, axis = plt.subplots()
# One bar per sector, smallest first so the largest ends up at the top
axis.barh(sector_counts["sector"][::-1], sector_counts["stock_codes"][::-1], color="#3d5a00")
# Name the chart and its axes
axis.set(title="NSE listed equities by sector", xlabel="Number of stocks", ylabel="Sector")
# Keep the sector names inside the figure
plt.tight_layout()
# Draw the sector bars
plt.show()
""")


md("""
Commercial and Services (13), Banking (12) and Manufacturing and Allied (8) make up about half of the 68 shares. Four sectors have
only one.

### Step 1.20: Are any days missing altogether?

A dash means "did not trade". But what if the row is not there at all? I check one share, Mumias Sugar (MSC).
""")

code("""
# MSC's own recorded rows, and the whole archive's session count
msc_rows = clean_prices_table.loc[clean_prices_table["stock_code"] == "MSC"]
# MSC's own first and last recorded date
msc_first_date = msc_rows["trade_date"].min()
# Its last recorded date
msc_last_date = msc_rows["trade_date"].max()
# How many sessions MSC actually has a row for
msc_sessions_recorded = len(msc_rows)
# How many distinct sessions the whole archive has
total_sessions_in_archive = clean_prices_table["trade_date"].nunique()
# The gap between the two
msc_sessions_missing = total_sessions_in_archive - msc_sessions_recorded

# MSC's own span, and how many of the archive's sessions it is missing
print(f"MSC: {msc_first_date.date()} to {msc_last_date.date()}, {msc_sessions_recorded} of "
      f"{total_sessions_in_archive} possible sessions recorded ({msc_sessions_missing} missing)")
""")


md("""
Mumias Sugar has no row at all for 552 of its 2,941 trading days. If I took "the last 20 rows", I could be reaching back months
instead of 20 days. So in Part 2 I give every share one row for every trading day, and mark the empty ones.

## 1C. Split

Before building the answer column on 186,596 rows, I check the logic on 14 made-up days where I can work out the answer by hand. If
it is wrong by even one day, the model would be learning from the future.

### Step 1.21: Make up 14 days with one missed trade

One share, 14 days, and no trade on day 9.
""")

code("""
# sql/template.py, used below to render the SQL text
import template

# A fresh in-memory DuckDB holding only the 14-row example
example_connection = duckdb.connect(":memory:")
# A table with the one column sql/04_labels.sql actually reads
example_connection.execute('''
    CREATE TABLE features_final (stock_code VARCHAR, session_no INTEGER, is_untraded INTEGER)
''')
# Session 9 is the only untraded session; every other session trades normally
untraded_session_number = 9
# Insert all 14 sessions, one row at a time
for session_no in range(1, 15):
    # 1 on the untraded session, 0 on every other
    is_untraded_flag = 1 if session_no == untraded_session_number else 0
    example_connection.execute(
        "INSERT INTO features_final VALUES ('TEST', ?, ?)", [session_no, is_untraded_flag]
    )

# Read the 14 rows back, in session order
example_rows = example_connection.execute("SELECT * FROM features_final ORDER BY session_no").df()
# All 14 rows
example_rows
""")


md("""
### Step 1.22: Run the project's SQL on the example
""")

code("""
# The text sql/run_sql.py would execute for this one file
labels_sql_text = template.render((PROJECT_DIR / "sql" / "04_labels.sql").read_text(encoding="utf-8"))
# Run it against the 14-row example, building the "labels" table
example_connection.execute(labels_sql_text)

# Read the three label columns back, in session order
example_labels = example_connection.execute(
    "SELECT session_no, trailing_illiquid_5, currently_liquid, is_illiquid_next_5d FROM labels ORDER BY session_no"
).df()
# All 14 labelled rows
example_labels
""")


md("""
### Step 1.23: Is the look-back right?

`trailing_illiquid_5` asks: was there a day without trading among today and the 4 days before? By hand: unknown for days 1 to 4, no for
days 5 to 8, yes for days 9 to 13, and no on day 14.
""")

code("""
# The hand-worked expectation, written out before looking at the SQL's own answer
expected_trailing = {1: None, 2: None, 3: None, 4: None,
                     5: 0, 6: 0, 7: 0, 8: 0,
                     9: 1, 10: 1, 11: 1, 12: 1, 13: 1,
                     14: 0}

# The SQL's actual answer, as a plain dict keyed by session_no
actual_trailing = {}
# Walk every labelled row by hand, one session at a time
for _, row in example_labels.iterrows():
    # This row's session number
    session_number = int(row["session_no"])
    # This row's trailing value, possibly NULL
    trailing_value = row["trailing_illiquid_5"]
    if pd.isna(trailing_value):
        # A NULL stays None
        actual_trailing[session_number] = None
    else:
        # A real value becomes a plain int
        actual_trailing[session_number] = int(trailing_value)

# Whether the SQL's own answer matches the hand-worked one exactly
print("hand-worked and SQL trailing windows agree:", actual_trailing == expected_trailing)
# The SQL's answer, session by session
print(actual_trailing)
""")


md("""
### Step 1.24: Is the look-ahead right?

`is_illiquid_next_5d` asks the same about the next 5 days, not counting today. This is what I want to predict. By hand: no for days 1 to
3, yes for days 4 to 8, no on day 9, and unknown from day 10 because the days run out.
""")

code("""
# The hand-worked expectation for the forward label
expected_forward = {1: 0, 2: 0, 3: 0,
                    4: 1, 5: 1, 6: 1, 7: 1, 8: 1,
                    9: 0,
                    10: None, 11: None, 12: None, 13: None, 14: None}

# The SQL's actual answer, as a plain dict keyed by session_no
actual_forward = {}
# Walk every labelled row by hand, one session at a time
for _, row in example_labels.iterrows():
    # This row's session number
    session_number = int(row["session_no"])
    # This row's forward value, possibly NULL
    forward_value = row["is_illiquid_next_5d"]
    if pd.isna(forward_value):
        # A NULL stays None
        actual_forward[session_number] = None
    else:
        # A real value becomes a plain int
        actual_forward[session_number] = int(forward_value)

# Whether the SQL's own answer matches the hand-worked one exactly
print("hand-worked and SQL forward windows agree:", actual_forward == expected_forward)
# The SQL's answer, session by session
print(actual_forward)
""")


md("""
### Step 1.25: Mark the healthy shares

`currently_liquid` marks a share that traded on every one of the last 5 days. It is the opposite of the look-back. It picks out the shares where a warning would be news.
""")

code("""
# Rows where the trailing window is known
known_trailing = example_labels.dropna(subset=["trailing_illiquid_5"])
# currently_liquid should be the exact opposite, row by row
opposite_matches = (known_trailing["currently_liquid"] == 1 - known_trailing["trailing_illiquid_5"]).all()

# Whether the opposite relationship holds on every known row
print("currently_liquid is the exact opposite of trailing_illiquid_5 on every known row:", opposite_matches)
# This toy connection is done; the warehouse connection opens fresh in Part 2
example_connection.close()
""")


md("""
All three columns match what I worked out by hand.

### Step 1.26: Leave a gap before the test period

Say the test starts on day 10. The answer for day 9 depends on days 10 to 14, which are in the test. Training on day 9 would leak the test
into the training, so I leave out the last 5 days before it.
""")

code("""
# A toy test period starting at session 10, just to show the embargo arithmetic on 14 rows
toy_test_start_session = 10
# The last training session allowed: the embargo removes EMBARGO_DAYS sessions before the cutoff
toy_embargo_end_session = toy_test_start_session - settings.EMBARGO_DAYS - 1
# The rows this toy embargo would keep for training
toy_kept_for_training = example_labels.loc[example_labels["session_no"] <= toy_embargo_end_session]
# The rows the embargo removes: after the embargo end, but still before the test start
toy_removed_by_embargo = example_labels.loc[
    (example_labels["session_no"] > toy_embargo_end_session) & (example_labels["session_no"] < toy_test_start_session)
]

# The last session this toy embargo allows into training
print("toy embargo end session:", toy_embargo_end_session)
# The sessions kept for training
print("kept for training:", list(toy_kept_for_training["session_no"]))
# The sessions the embargo removes
print("removed by the embargo:", list(toy_removed_by_embargo["session_no"]))
""")


md("""
Days 1 to 4 stay, because day 4 only looks ahead to day 9. Days 5 to 9 go, because they all look into day 10 or later. In the
full data the test starts at trading day 2,489, so I leave out days 2,484 to 2,488.

### Step 1.27: Choose the training and test years

I train on everything before 2023 and test on 2023 and 2024. Later I repeat this for nine separate years.
""")

code("""
# The single headline split
print(f"train: before {settings.SPLIT_TEST_START_YEAR}, with the last {settings.EMBARGO_DAYS} "
      f"sessions before the cutoff removed | test: {settings.SPLIT_TEST_START_YEAR} onward")
# The walk-forward table repeats this with an expanding window, one year at a time
walkforward_years = list(range(settings.WALKFORWARD_FIRST_TEST_YEAR, settings.WALKFORWARD_LAST_TEST_YEAR + 1))
# The 9 years the walk-forward table tests
print(f"walk-forward test years: {walkforward_years}")
""")


md("""
---
# Part 2: Build the Engine

## 2A. Build the tables in SQL

Five short SQL files turn the clean prices into the table the models learn from.

### Step 2.1: List every trading day
""")

code("""
# A fresh connection to the warehouse, in write mode so the SQL file can create tables
connection = duckdb.connect(str(db_path))
# The SQL file, rendered through settings.py's constants, executed on the warehouse
connection.execute(template.render((PROJECT_DIR / "sql" / "01_sessions.sql").read_text(encoding="utf-8")))
# How many sessions it built
sessions_count = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
# Done with this connection
connection.close()

# The session count just built
print("sessions table rows:", sessions_count)
""")


md("""
### Step 2.2: Give every share a row for every trading day

From the share's first recorded day to its last. Days with no record get an empty row, so a gap can be seen and counted.
""")

code("""
# A fresh write connection
connection = duckdb.connect(str(db_path))
# Builds stock_bounds and the dense session_grid
connection.execute(template.render((PROJECT_DIR / "sql" / "02_session_grid.sql").read_text(encoding="utf-8")))
# MSC's own bounds, and how many of its bounded sessions actually have a row
msc_bounds = connection.execute("SELECT * FROM stock_bounds WHERE stock_code = 'MSC'").df()
# The whole grid's row count
session_grid_count = connection.execute("SELECT COUNT(*) FROM session_grid").fetchone()[0]
# MSC's own rows where no close price came through the LEFT JOIN
msc_missing_in_grid = connection.execute(
    "SELECT COUNT(*) FROM session_grid WHERE stock_code = 'MSC' AND close_price IS NULL"
).fetchone()[0]
# Done with this connection
connection.close()

# The grid's own row count
print("session_grid rows:", session_grid_count)
# MSC's bounds and its missing-row count
print("MSC bounds:", msc_bounds.loc[0, "first_date"].date(), "to", msc_bounds.loc[0, "last_date"].date(),
      "| sessions with close_price NULL:", msc_missing_in_grid)
""")


md("""
### Step 2.3: What if the volume never changes?

One of my clues compares today's volume with the last 60 days. If all 60 are the same, the sum divides zero by zero. I try that on a
small table first.
""")

code("""
# A toy table: one stock, settings.LONG_WINDOW_DAYS sessions of identical volume
toy_connection = duckdb.connect(":memory:")
# The window length the 60-day feature uses
toy_rows = settings.LONG_WINDOW_DAYS
# A table of that many identical-volume rows
toy_connection.execute(f"CREATE TABLE toy_volume AS SELECT 0.0 AS volume_or_zero FROM range({toy_rows})")

# The plain division: 0 / 0 comes back as NaN, which "IS NOT NULL" does not catch
toy_naive = toy_connection.execute('''
    SELECT (volume_or_zero - AVG(volume_or_zero) OVER ()) / STDDEV_SAMP(volume_or_zero) OVER () AS naive_zscore
    FROM toy_volume LIMIT 1
''').fetchone()[0]
# The guarded division: NULLIF turns a zero standard deviation into NULL first
toy_guarded = toy_connection.execute('''
    SELECT (volume_or_zero - AVG(volume_or_zero) OVER ()) / NULLIF(STDDEV_SAMP(volume_or_zero) OVER (), 0) AS guarded_zscore
    FROM toy_volume LIMIT 1
''').fetchone()[0]
# Done with this toy connection
toy_connection.close()

# Whether the naive result is a NaN that "IS NOT NULL" would miss
naive_is_nan = pd.isna(toy_naive)
# The naive result and whether it is such a NaN
print("naive 0/0 result:", toy_naive, "| is it a NaN that IS NOT NULL would miss?", naive_is_nan)
# Whether the guarded result is a real SQL NULL
print("NULLIF-guarded result:", toy_guarded, "| is this a real NULL?", toy_guarded is None)
""")


md("""
Plain division gives `nan`, which SQL treats as a real value and lets through. The safe version gives an empty value, which I can find
and filter out.

### Step 2.4: Build the four clues

For each share and day, using only that day and earlier ones:

- `zeros_share_20d`: the share of the last 20 days with no trade
- `avg_volume_20d`: the average number of shares traded
- `volatility_20d`: how much the price jumped around
- `volume_zscore_60d`: how unusual today's volume is
""")

code("""
# A fresh write connection
connection = duckdb.connect(str(db_path))
# Builds features_final: the four rolling features, warmup-gated
connection.execute(template.render((PROJECT_DIR / "sql" / "03_features.sql").read_text(encoding="utf-8")))
# The whole table's row count
features_final_count = connection.execute("SELECT COUNT(*) FROM features_final").fetchone()[0]
# One stock's own warm-up: avg_volume_20d should be NULL until trailing_count_20d reaches 20
absa_warmup = connection.execute('''
    SELECT session_no, trailing_count_20d, avg_volume_20d
    FROM features_final WHERE stock_code = 'ABSA' ORDER BY session_no LIMIT 25
''').df()
# Done with this connection
connection.close()

# The feature table's row count
print("features_final rows:", features_final_count)
# ABSA's own rows around where the 20-day window first fills
absa_warmup.tail(6)
""")


md("""
### Step 2.5: Build the answer column

The same SQL I checked by hand on 14 days, now on all 186,596 rows.
""")

code("""
# A fresh write connection
connection = duckdb.connect(str(db_path))
# Builds the labels table: trailing_illiquid_5, currently_liquid, is_illiquid_next_5d
connection.execute(template.render((PROJECT_DIR / "sql" / "04_labels.sql").read_text(encoding="utf-8")))
# The full-population and transition-population base rates
label_distribution = connection.execute('''
    SELECT
        COUNT(*) AS rows_with_a_label,
        AVG(is_illiquid_next_5d) AS base_rate_full,
        AVG(CASE WHEN currently_liquid = 1 THEN is_illiquid_next_5d END) AS base_rate_transition,
        SUM(CASE WHEN currently_liquid = 1 THEN 1 ELSE 0 END) AS currently_liquid_rows
    FROM labels AS l
    JOIN features_final AS f ON f.stock_code = l.stock_code AND f.session_no = l.session_no
    WHERE is_illiquid_next_5d IS NOT NULL
''').df()
# Done with this connection
connection.close()

# The one summary row
label_distribution
""")


md("""
Across all rows, 40.4% are followed by a day without trading. Among healthy shares, only 11.3% are. That gap is why I
report the two groups separately from here on.

### Step 2.6: Join everything into one table

One row for each share and day, plus a short watchlist with each share's latest row.
""")

code("""
# A fresh write connection
connection = duckdb.connect(str(db_path))
# Builds mart_features_labels and mart_latest_watchlist
connection.execute(template.render((PROJECT_DIR / "sql" / "05_marts.sql").read_text(encoding="utf-8")))
# The mart's own row count
mart_count = connection.execute("SELECT COUNT(*) FROM mart_features_labels").fetchone()[0]
# Each stock's single most recent row
watchlist_preview = connection.execute('''
    SELECT stock_code, stock_name, sector, trade_date, zeros_share_20d, trailing_illiquid_5
    FROM mart_latest_watchlist
''').df()
# Done with this connection
connection.close()

# The mart's and watchlist's row counts
print("mart_features_labels rows:", mart_count, "| mart_latest_watchlist rows:", watchlist_preview.shape[0])
# The 5 most untraded stocks right now
watchlist_preview.sort_values(["zeros_share_20d", "stock_code"], ascending=[False, True]).head(5)
""")


md("""
## 2B. Check the tables

### Step 2.7: Run eight checks

Each check is a query that should return nothing. They look for repeated rows, negative volumes, dates out of range, shares without a
sector, and answers filled in where the future is not known.
""")

code("""
# The checks stage
import run_checks

# Every checks/*.sql file, run against the warehouse
check_results = run_checks.run_checks(db_path)
# One PASS or FAIL line per check
for check_name, offending_rows in check_results:
    status = "PASS" if offending_rows == 0 else "FAIL"
    print(f"{status}  {check_name}: {offending_rows} offending rows")
""")

code("""
assert len(check_results) == 8, f"expected 8 checks, got {len(check_results)}"
total_offending_rows = 0
for check_name, offending_rows in check_results:
    total_offending_rows = total_offending_rows + offending_rows
assert total_offending_rows == 0, f"{total_offending_rows} offending rows across the 8 checks"
""")


md("""
## 2C. How much trading is missing?

### Step 2.8: On how many days did nothing trade?
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# The whole grid's row count, untraded-row count and untraded share
untraded_summary = connection.execute('''
    SELECT COUNT(*) AS grid_rows, SUM(is_untraded) AS untraded_rows, AVG(CAST(is_untraded AS DOUBLE)) AS untraded_share
    FROM features_final
''').df()
# Done with this connection
connection.close()

# The one summary row
untraded_summary
""")


md("""
### Step 2.9: Do the three kinds of day add up?

A day has a volume, or it is marked as not traded, or it is not in the files. The three should add up to the total.
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# The three coverage buckets report/make_results.py computes
coverage_buckets = connection.execute('''
    SELECT
        SUM(CASE WHEN volume IS NOT NULL THEN 1 ELSE 0 END) AS rows_with_a_volume_figure,
        SUM(CASE WHEN close_price IS NULL THEN 1 ELSE 0 END) AS rows_absent_from_source_entirely,
        SUM(CASE WHEN volume IS NULL AND close_price IS NOT NULL THEN 1 ELSE 0 END) AS rows_present_but_marked_not_traded
    FROM features_final
''').df()
# The three buckets added together, as a plain scalar (there is only one row)
bucket_total = int(coverage_buckets.sum(axis=1).item())
# The grid's real row count, from Step 2.8
grid_rows = int(untraded_summary.loc[0, "grid_rows"])

# The one row that is counted in both "has a volume figure" and "absent entirely"
double_counted_row = connection.execute('''
    SELECT stock_code, trade_date, volume, close_price
    FROM features_final WHERE volume IS NOT NULL AND close_price IS NULL
''').df()
# Done with this connection
connection.close()

# The bucket total against the row count, and the gap between them
print("bucket total:", bucket_total, "| grid rows:", grid_rows, "| difference:", bucket_total - grid_rows)
# The one row causing that gap
double_counted_row
""")


md("""
They are out by one. On 16 October 2019 Mumias Sugar has a volume but its closing price cannot be read, so it is counted twice. It
is one row in 186,596 and changes no result, so I list it in the limits rather than hide it.

### Step 2.10: Which five shares are missing the most days?
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# Every stock's bounded session count against its actually-recorded count, worst 5 first
most_incomplete_stocks = connection.execute('''
    WITH counted AS (
        SELECT b.stock_code, b.first_date, b.last_date,
               (SELECT COUNT(*) FROM session_grid g WHERE g.stock_code = b.stock_code) AS sessions_in_bounds,
               (SELECT COUNT(*) FROM raw_prices p WHERE p.stock_code = b.stock_code) AS sessions_actually_recorded
        FROM stock_bounds AS b
    )
    SELECT *, sessions_in_bounds - sessions_actually_recorded AS sessions_missing
    FROM counted ORDER BY sessions_missing DESC, stock_code LIMIT 5
''').df()
# Done with this connection
connection.close()

# The 5 stocks missing the most sessions
most_incomplete_stocks
""")


md("""
Only one share has a real gap. Mumias Sugar is missing 552 days between October 2019 and January 2022, and I count them as days it did not
trade. Every other share has a row for every day.
""")


md("""
---
# Part 3: Build Model

## 3A. Start with simple guesses

A model is only useful if it beats something simple. I score two simple methods first.

### Step 3.1: Load the rows

I keep the rows where all four clues and the answer are known.
""")

code("""
# The baseline stage script
import rule_of_thumb
# The same rounding every stage script applies before writing its JSON, needed from here on
import rounding

# Every (stock, session) row with a complete feature set and a known forward label
baseline_population = rule_of_thumb.load_population()
# The table's size and base rate
print(baseline_population.shape,
      "| base rate:", round(float(baseline_population['is_illiquid_next_5d'].mean()), 6))
# The first three rows
baseline_population.head(3)
""")


md("""
### Step 3.2: Score the two simple methods

- **Same as today:** a share that is hard to sell now stays that way.
- **A fixed rule:** warn when at least half of the last 20 days had no trade.
""")

code("""
# The first session_no of the test period
baseline_cutoff = rule_of_thumb.test_cutoff_session(baseline_population)
# Every row from the cutoff onward
baseline_test_rows = baseline_population.loc[baseline_population["session_no"] >= baseline_cutoff]
# Of those, only the ones not already illiquid today
baseline_transition_rows = baseline_test_rows.loc[baseline_test_rows["currently_liquid"] == 1]

# Score both baselines on each population
baseline_full = rule_of_thumb.score_population(baseline_test_rows)
# Score the same two baselines on the harder transition population
baseline_transition = rule_of_thumb.score_population(baseline_transition_rows)

# The cutoff session this split actually used
print("cutoff session:", baseline_cutoff)
# Both baselines' scores on the full population
print("full population:", json.dumps(baseline_full, indent=2))
# Both baselines' scores on the transition population
print("transition population:", json.dumps(baseline_transition, indent=2))
""")

code("""
assert baseline_cutoff == 2_489, f"expected cutoff session 2,489, got {baseline_cutoff}"
assert baseline_full["rows_scored"] == 25_418, baseline_full["rows_scored"]
assert abs(baseline_full["persistence"]["pr_auc"] - 0.721267) < 1e-5, baseline_full["persistence"]["pr_auc"]
assert abs(baseline_full["zeros_rule"]["pr_auc"] - 0.897749) < 1e-5, baseline_full["zeros_rule"]["pr_auc"]
assert baseline_transition["rows_scored"] == 15_881, baseline_transition["rows_scored"]
# Persistence on the transition population collapses to exactly the base rate: it flags nothing
assert baseline_transition["persistence"]["flagged"] == 0, baseline_transition["persistence"]["flagged"]
assert abs(baseline_transition["persistence"]["pr_auc"] - baseline_transition["base_rate"]) < 1e-9
assert abs(baseline_transition["zeros_rule"]["pr_auc"] - 0.517413) < 1e-5, baseline_transition["zeros_rule"]["pr_auc"]
assert baseline_transition["zeros_rule"]["flagged"] == 25, baseline_transition["zeros_rule"]["flagged"]
# The same numbers, rounded the same way, as the committed outputs/baseline_results.json
committed_baseline_results = json.loads((PROJECT_DIR / "outputs" / "baseline_results.json").read_text())
assert rounding.round_numbers(baseline_full) == committed_baseline_results["full"], "full-population baseline should match the committed file"
assert rounding.round_numbers(baseline_transition) == committed_baseline_results["transition"], "transition-population baseline should match the committed file"
""")


md("""
### Step 3.3: What does the rule's 0.517 measure?

I check whether the score comes from the yes-or-no warning or from ranking the shares by days without a trade.
""")

code("""
# The rule's PR-AUC, recomputed by hand the same way score_population does it
transition_actual = baseline_transition_rows["is_illiquid_next_5d"]
# Rank every row by its raw zeros_share_20d value, the scoring rule_of_thumb.py uses
ranking_pr_auc = average_precision_score(transition_actual, baseline_transition_rows["zeros_share_20d"])

# What the 50%-threshold flag alone would score, if it were used as the ranking instead
thresholded_flag = (baseline_transition_rows["zeros_share_20d"] >= settings.RULE_ZEROS_SHARE_THRESHOLD).astype(int)
# Score that binary flag the same way, for comparison
flag_only_pr_auc = average_precision_score(transition_actual, thresholded_flag)

# The ranking score (what the rule is actually scored on) against the flag-only score
print("ranking by the raw feature:", round(ranking_pr_auc, 6), "| the 50%-threshold flag alone:", round(flag_only_pr_auc, 6))
""")


md("""
It comes from the ranking. Guessing "same as today" looks good on all shares (0.721), but it is only repeating what is
already known. On healthy shares it scores 0.116, no better than chance. The simple ranking scores 0.517, so that is the
number my models have to beat.

## 3B. Train two models

I try a logistic regression, which is easy to explain, and gradient-boosted trees, which can pick up more complicated patterns. Both
use the same rows, the same split and the same scoring.

### Step 3.4: Load the rows for the models
""")

code("""
# The stage-7 module: the logistic regression and the split/scoring logic it shares
import train_model

# The same five-filter population as the baseline's
model_population = train_model.load_population()
# The table's size and year range
print(model_population.shape,
      "| years:", model_population['trade_year'].min(), "to", model_population['trade_year'].max())
""")


md("""
### Step 3.5: Why are 19,164 rows left out?

Of 186,256 rows with a known answer, 19,164 are missing at least one clue. Which ones, and why?
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# How many labelled rows are missing each feature, and the real-vs-warmup split for the z-score
feature_gap_summary = connection.execute(f'''
    SELECT
        COUNT(*) AS rows_with_a_label,
        SUM(CASE WHEN m.avg_volume_20d IS NULL THEN 1 ELSE 0 END) AS avg_volume_20d_null,
        SUM(CASE WHEN m.volatility_20d IS NULL THEN 1 ELSE 0 END) AS volatility_20d_null,
        SUM(CASE WHEN m.volume_zscore_60d IS NULL THEN 1 ELSE 0 END) AS volume_zscore_60d_null,
        SUM(CASE WHEN m.volume_zscore_60d IS NULL AND f.trailing_count_60d >= {settings.LONG_WINDOW_DAYS} THEN 1 ELSE 0 END) AS zscore_real_zero_stddev_case
    FROM mart_features_labels AS m
    JOIN features_final AS f ON f.stock_code = m.stock_code AND f.session_no = m.session_no
    WHERE m.is_illiquid_next_5d IS NOT NULL
''').df()
# The same five-filter count Step 3.4 loaded, recomputed here for the comparison
rows_usable_by_model = connection.execute('''
    SELECT COUNT(*) FROM mart_features_labels
    WHERE is_illiquid_next_5d IS NOT NULL AND avg_volume_20d IS NOT NULL AND volatility_20d IS NOT NULL
      AND zeros_share_20d IS NOT NULL AND volume_zscore_60d IS NOT NULL AND trailing_illiquid_5 IS NOT NULL
''').fetchone()[0]
# Done with this connection
connection.close()

# The gap between Step 2.5's labelled rows and the model's own usable population
rows_dropped = int(feature_gap_summary.loc[0, "rows_with_a_label"]) - rows_usable_by_model
# The usable count and the dropped count
print("rows usable by the model:", rows_usable_by_model, "| rows dropped:", rows_dropped)
# The per-feature breakdown
feature_gap_summary
""")


md("""
- `avg_volume_20d` is missing for the first 19 days of each of the 68 shares: 1,292 rows. That is expected.
- `volume_zscore_60d` is missing for 19,122 rows. In 4,012 the share does not have 60 days of history yet. In the other 15,110 the volume was
  identical for 60 days, the case from Step 2.3.
- `volatility_20d` is missing for 537 more rows than I expected.

### Step 3.6: Where do those 537 rows come from?
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# For every row, how many sessions in its own trailing 20-session window have no close price
nulls_in_window = connection.execute(f'''
    SELECT stock_code, session_no,
           SUM(CASE WHEN close_price IS NULL THEN 1 ELSE 0 END) OVER (
               PARTITION BY stock_code ORDER BY session_no
               ROWS BETWEEN {settings.SHORT_WINDOW_DAYS - 1} PRECEDING AND CURRENT ROW
           ) AS nulls_in_window
    FROM features_final
''').df()
# The extra-null rows themselves
extra_null_rows = connection.execute('''
    SELECT stock_code, session_no FROM features_final
    WHERE volatility_20d IS NULL AND avg_volume_20d IS NOT NULL
''').df()
# Done with this connection
connection.close()

# Join the two in pandas, on the named key columns
extra_null_with_window = extra_null_rows.merge(nulls_in_window, on=["stock_code", "session_no"])
# How many of the 20 window sessions have no close price, for each of those rows
window_null_counts = extra_null_with_window["nulls_in_window"].value_counts().sort_index()
# Show the bucketed counts
window_null_counts
""")


md("""
From the long gap in Mumias Sugar's records. In 534 of them, none of the 20 days is in the files at all, and in the other three 18 or
19 are missing. That leaves 167,092 rows for the models. The shares left out are the ones that trade least, which I come back to in the limits.

### Step 3.7: Set up the two models
""")

code("""
# The stage-7b module: the gradient-boosted challenger
import train_challenger

# Two unfitted models, built as the stage scripts build them
logistic_regression_model = train_model.build_model()
# The challenger's own unfitted classifier
challenger_model = train_challenger.build_model()

# The logistic regression's own pipeline
print(logistic_regression_model)
# The challenger's own classifier
print(challenger_model)
""")


md("""
### Step 3.8: Train the logistic regression

Train on everything before 2023, minus the 5-day gap, and test on 2023 and 2024.
""")

code("""
# The default build_model_fn and extra_diagnostics_fn are the logistic regression's own
lr_single_split = train_model.run_single_split(model_population)

# How many rows it trained on, and their base rate
print("train rows:", lr_single_split["train_rows"], "| train base rate:", round(lr_single_split["train_base_rate"], 6))
# The fitted logistic regression's own standardised coefficients
print("standardised coefficients:", lr_single_split["coefficients_standardised"])
# Its PR-AUC on both populations
print("full PR-AUC:", lr_single_split["full"]["pr_auc"], "| transition PR-AUC:", lr_single_split["transition"]["pr_auc"])
""")


md("""
### Step 3.9: Train the boosted trees

Same rows and same split.
""")

code("""
# Same population, same split, same scoring, only build_model_fn changes
challenger_single_split = train_model.run_single_split(
    model_population, build_model_fn=train_challenger.build_model, extra_diagnostics_fn=None
)

# The challenger's own PR-AUC on both populations
print("full PR-AUC:", challenger_single_split["full"]["pr_auc"], "| transition PR-AUC:", challenger_single_split["transition"]["pr_auc"])
# Its own permutation importance, scale-invariant so it is comparable to the logistic regression's
print("permutation importance:", challenger_single_split["permutation_importance_pr_auc_drop"])
""")


md("""
### Step 3.10: Compare them

The table also shows what each model finds if it may only give 25 warnings, the number the fixed rule gave.
""")

code("""
# One row per model, read from each one's own single-split result
comparison_rows = []
# The logistic regression's row
comparison_rows.append({
    "model": "logistic regression",
    "full_pr_auc": lr_single_split["full"]["pr_auc"],
    "transition_pr_auc": lr_single_split["transition"]["pr_auc"],
    "same_flags_as_rule_precision": lr_single_split["transition"]["same_flags_as_rule"]["precision"],
    "same_flags_as_rule_recall": lr_single_split["transition"]["same_flags_as_rule"]["recall"],
})
# The challenger's row
comparison_rows.append({
    "model": "challenger (gradient-boosted trees)",
    "full_pr_auc": challenger_single_split["full"]["pr_auc"],
    "transition_pr_auc": challenger_single_split["transition"]["pr_auc"],
    "same_flags_as_rule_precision": challenger_single_split["transition"]["same_flags_as_rule"]["precision"],
    "same_flags_as_rule_recall": challenger_single_split["transition"]["same_flags_as_rule"]["recall"],
})
# Both rows together as one small table
single_split_comparison = pd.DataFrame(comparison_rows)
# Show the table
single_split_comparison
""")


md("""
On healthy shares, the boosted trees score 0.594 and the logistic regression 0.588. With 25 warnings, the trees get 23 right,
and the logistic regression and the fixed rule each get 21. These are small differences from one test period, so I do not
pick a winner yet.

### Step 3.11: Do these match the saved results?

The project also runs as scripts. The notebook and the scripts should give the same numbers.
""")

code("""
# rounding was already imported in Step 3.1; the same rounding the stage scripts apply before writing JSON
rounded_lr_single = rounding.round_numbers(lr_single_split)
# The challenger's single-split result, rounded the same way
rounded_challenger_single = rounding.round_numbers(challenger_single_split)

# The committed logistic-regression output file
committed_model_results = json.loads((PROJECT_DIR / "outputs" / "model_results.json").read_text())
# The committed challenger output file
committed_challenger_results = json.loads((PROJECT_DIR / "outputs" / "challenger_results.json").read_text())

# Whether this notebook's own fit matches the committed file exactly
lr_matches_committed = rounded_lr_single == committed_model_results["single_split"]
# Same check for the challenger
challenger_matches_committed = rounded_challenger_single == committed_challenger_results["single_split"]
# The logistic regression's match result
print("logistic regression matches outputs/model_results.json:", lr_matches_committed)
# The challenger's match result
print("challenger matches outputs/challenger_results.json:", challenger_matches_committed)
""")


md("""
## 3C. Test it on more years

One test period could be luck, so I repeat the test for each year from 2016 to
2024, each time training only on the years before it.

### Step 3.12: Nine years of the logistic regression
""")

code("""
# One row per test year, 2016-2024, transition population only
lr_walkforward_rows = train_model.run_walkforward(model_population)
# The same rows as a table
lr_walkforward = pd.DataFrame(lr_walkforward_rows)
# The columns that matter for reading the table
lr_walkforward[["test_year", "rows_scored", "base_rate", "model_pr_auc", "rule_pr_auc", "persistence_pr_auc"]]
""")


md("""
### Step 3.13: Nine years of the boosted trees
""")

code("""
# The same 9 years, now with the challenger as the build_model_fn
challenger_walkforward_rows = train_model.run_walkforward(model_population, build_model_fn=train_challenger.build_model)
# The same rows as a table
challenger_walkforward = pd.DataFrame(challenger_walkforward_rows)
# The columns that matter for reading the table
challenger_walkforward[["test_year", "rows_scored", "base_rate", "model_pr_auc", "rule_pr_auc", "persistence_pr_auc"]]
""")


md("""
### Step 3.14: Do these match the saved results too?
""")

code("""
# The same rounding, now applied to both 9-row walk-forward tables
rounded_lr_walkforward = rounding.round_numbers(lr_walkforward_rows)
# The challenger's walk-forward rows, rounded the same way
rounded_challenger_walkforward = rounding.round_numbers(challenger_walkforward_rows)

# Whether the logistic regression's walk-forward table matches the committed file
lr_walkforward_matches_committed = rounded_lr_walkforward == committed_model_results["walkforward_by_year_transition_only"]
# Same check for the challenger
challenger_walkforward_matches_committed = rounded_challenger_walkforward == committed_challenger_results["walkforward_by_year_transition_only"]
# The logistic regression's match result
print("logistic regression walk-forward matches outputs/model_results.json:", lr_walkforward_matches_committed)
# The challenger's match result
print("challenger walk-forward matches outputs/challenger_results.json:", challenger_walkforward_matches_committed)
""")


md("""
### Step 3.15: Which model wins each year?
""")

code("""
# Walk through the 9 years by hand, naming every intermediate so nothing is hidden in a one-liner
lr_wins = 0
# How many years the challenger wins
challenger_wins = 0
# Whether the logistic regression has beaten the rule in every year seen so far
lr_beat_rule_every_year = True
# Same tracker for the challenger
challenger_beat_rule_every_year = True
# One pass per walk-forward year
for row_number in range(len(lr_walkforward)):
    # Which test year this row covers
    test_year = int(lr_walkforward.loc[row_number, "test_year"])
    # The logistic regression's PR-AUC for that year
    lr_pr_auc = lr_walkforward.loc[row_number, "model_pr_auc"]
    # The challenger's PR-AUC for the same year
    challenger_pr_auc = challenger_walkforward.loc[row_number, "model_pr_auc"]
    # The rule's PR-AUC for the same year (both models' tables agree on this, read from either)
    rule_pr_auc = lr_walkforward.loc[row_number, "rule_pr_auc"]

    if lr_pr_auc > challenger_pr_auc:
        lr_wins = lr_wins + 1
        winner = "logistic regression"
    else:
        challenger_wins = challenger_wins + 1
        winner = "challenger"
    if lr_pr_auc <= rule_pr_auc:
        lr_beat_rule_every_year = False
    if challenger_pr_auc <= rule_pr_auc:
        challenger_beat_rule_every_year = False
    print(f"{test_year}: logistic regression {lr_pr_auc:.4f} | challenger {challenger_pr_auc:.4f} | rule {rule_pr_auc:.4f} -> {winner}")

# The final tally across all 9 years
print(f"\\nlogistic regression wins {lr_wins} of 9 years, challenger wins {challenger_wins} of 9 years")
# Whether the logistic regression beat the rule in every year
print("logistic regression beat the rule every year:", lr_beat_rule_every_year)
# Whether the challenger beat the rule in every year
print("challenger beat the rule every year:", challenger_beat_rule_every_year)
""")


md("""
The logistic regression wins 5 years (2016, 2019, 2020, 2022 and 2023) and the boosted trees win 4 (2017, 2018, 2021 and 2024). Two of the
nine, 2020 and 2023, are almost ties. If I had stopped at the 2023 to 2024 test, I would have picked the trees for no good reason. Both beat the simple
ranking in all nine years.

### Step 3.16: Which clue matters most?

I shuffle one clue at a time so it carries no information, and see how far the score falls. A big fall means the model relied on it.
""")

code("""
# One row per feature, both models' permutation-importance PR-AUC drop side by side
lr_importance_by_feature = lr_single_split["permutation_importance_pr_auc_drop"]
# The challenger's own importances, same dict shape
challenger_importance_by_feature = challenger_single_split["permutation_importance_pr_auc_drop"]

# Built one feature at a time, so each row names both models' numbers together
permutation_rows = []
# One row per feature
for feature_name in settings.FEATURE_COLUMNS:
    permutation_rows.append({
        "feature": feature_name,
        "logistic_regression": lr_importance_by_feature[feature_name],
        "challenger": challenger_importance_by_feature[feature_name],
    })
# All four features as one small table
permutation_comparison = pd.DataFrame(permutation_rows)
# Show the table
permutation_comparison
""")


md("""
Shuffling `zeros_share_20d` costs the logistic regression 0.363 and the boosted trees 0.328. Shuffling `avg_volume_20d` costs 0.110 and 0.126.
The other two clues hardly matter.

This corrected a mistake I could have made. The logistic regression gives its largest weight to `avg_volume_20d`, so reading the weights alone
would have pointed me to the wrong clue. Both models learned from the same data, so their agreement is not separate proof.

---
# Part 4: Communicate Results

### Step 4.1: Save the results

Everything goes into `outputs/results.json`, which the README reads from.
""")

code("""
# The stage-8 script
import make_results
# Reads the warehouse, the rule log and the three model JSON files, writes results.json
make_results.main()

# The file just written, read back
results = json.loads((PROJECT_DIR / "outputs" / "results.json").read_text())
# Its how many top-level sections it has
print(len(results), "top-level keys")
# The section names themselves
print(sorted(results.keys()))
""")


md("""
### Step 4.2: Read the main numbers back from the file
""")

code("""
# One row per method, both populations' PR-AUC, read straight from results.json
headline = pd.DataFrame([
    {"method": "persistence", "full_pr_auc": results["baseline"]["full"]["persistence"]["pr_auc"],
     "transition_pr_auc": results["baseline"]["transition"]["persistence"]["pr_auc"]},
    {"method": "rule (ranking by zeros_share_20d)", "full_pr_auc": results["baseline"]["full"]["zeros_rule"]["pr_auc"],
     "transition_pr_auc": results["baseline"]["transition"]["zeros_rule"]["pr_auc"]},
    {"method": "logistic regression", "full_pr_auc": results["model"]["single_split"]["full"]["pr_auc"],
     "transition_pr_auc": results["model"]["single_split"]["transition"]["pr_auc"]},
    {"method": "challenger (gradient-boosted trees)", "full_pr_auc": results["challenger"]["single_split"]["full"]["pr_auc"],
     "transition_pr_auc": results["challenger"]["single_split"]["transition"]["pr_auc"]},
])
# All four rows together
headline
""")


md("""
### Step 4.3: Do shares with more missed days get harder to sell?

I sort the rows from before 2023 into five equal groups, from fewest days without a trade to most, and look at what happened in the
next 5 days.
""")

code("""
# The figure-building stage; matplotlib.use("Agg") from here on, so later charts are
# shown only through saved PNGs and Image(), never a direct plt.show()
import make_figures
# Buckets train-year rows into 5 zeros_share_20d quintiles and saves the chart
make_figures.make_quintile_chart()

# Show the saved PNG inline
display(Image(filename=str(PROJECT_DIR / "figures" / "quintile_chart.png")))
""")


md("""
### Step 4.4: Read the exact figures behind the chart
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# The same train-year rows the chart itself uses
quintile_source_rows = connection.execute(f'''
    SELECT zeros_share_20d, is_illiquid_next_5d
    FROM mart_features_labels
    WHERE trade_year < {settings.SPLIT_TEST_START_YEAR}
      AND zeros_share_20d IS NOT NULL AND is_illiquid_next_5d IS NOT NULL
''').df()
# Done with this connection
connection.close()

# The share of train-year rows tied at exactly zero, the tie pd_qcut_rank has to split
exact_zero_share = float((quintile_source_rows["zeros_share_20d"] == 0).mean())
# make_figures.py's own ranking function, not re-implemented here
quintile_source_rows["quintile"] = make_figures.pd_qcut_rank(quintile_source_rows["zeros_share_20d"])
# The forward illiquidity rate within each of the 5 quintiles
forward_rate_by_quintile = quintile_source_rows.groupby("quintile")["is_illiquid_next_5d"].mean()
# The tie share, printed before the five rates
print(f"rows tied at zeros_share_20d exactly 0: {exact_zero_share:.1%}")
# Show the five rates
forward_rate_by_quintile
""")


md("""
Yes, clearly. In the two lowest groups, about 3% went a day without a trade in the next 5. Then it climbs to 21.4%, 71.3% and 98.3%. The small difference
between the first two groups means nothing: 47.9% of the rows have no missed days at all, so they are split between those groups almost
at random.

### Step 4.5: Draw the nine years
""")

code("""
# Both models' and both baselines' transition PR-AUC, one point per test year
make_figures.make_walkforward_chart()

# Show the saved PNG inline
display(Image(filename=str(PROJECT_DIR / "figures" / "walkforward_chart.png")))
""")


md("""
### Step 4.6: Draw which clue matters most
""")

code("""
# Both models' PR-AUC drop per feature, side by side
make_figures.make_permutation_chart()

# Show the saved PNG inline
display(Image(filename=str(PROJECT_DIR / "figures" / "permutation_chart.png")))
""")


md("""
## What this means

- **Past gaps are the warning.** If a share went without a trade on several of its last 20 days, expect more of the same. How much it usually
  trades matters far less.
- **A model helps, but only somewhat.** Counting the missed days scores 0.517. The models score 0.588 and 0.594.
- **Either model will do.** They won 5 and 4 of the nine years. I would use the logistic regression, because it is easier to explain.

### Step 4.7: Look at the latest watchlist

Each share's most recent row, sorted by days without a trade. This is where things stand now, not a prediction.
""")

code("""
# Every stock's own most recent reading
watchlist = pd.DataFrame(results["watchlist"])

# Every stock currently fully untraded over its last 20 sessions, sorted by stock_code so the
# group shown here is the same on every run (several of these tie at zeros_share_20d = 1.0,
# and that tie order is not guaranteed stable run to run)
fully_untraded_now = watchlist.loc[watchlist["zeros_share_20d"] == 1.0].sort_values("stock_code")

# The watchlist's own size, and how many of those stocks are currently fully untraded
print("rows on the watchlist:", watchlist.shape[0], "| currently fully untraded:", fully_untraded_now.shape[0])
# The fully-untraded group itself
fully_untraded_now[["stock_code", "stock_name", "sector", "trade_date", "zeros_share_20d", "days_to_liquidate_5m"]]
""")


md("""
### Step 4.8: Check two old rows

Two names on the list looked out of date to me, so I look them up.
""")

code("""
# The two stocks the text below makes a claim about
caveat_codes = ["KENO", "FAHR"]
# Those two rows, in a fixed order
caveat_rows = watchlist.loc[watchlist["stock_code"].isin(caveat_codes)].sort_values("stock_code")

# The columns the prose below actually cites
caveat_rows[["stock_code", "stock_name", "sector", "trade_date", "zeros_share_20d"]]
""")


md("""
Two things to know before using the list:

1. **The top 12 have already stopped trading.** None of them traded in their last 20 days, so there is no way to say how long selling would
   take.
2. **Some rows are old.** The last record for KENO is from 11 October 2019, and for FAHR from 31 May 2022. Both stopped being recorded long
   before the data ends.

### Step 4.9: Which shares should someone watch now?

The useful names traded on each of the last 5 days but have started to miss days before that.
""")

code("""
# Stocks on the watchlist that are not already illiquid today
not_yet_illiquid = watchlist.loc[watchlist["trailing_illiquid_5"] == 0]
# Of those, the ones with the highest zeros_share_20d, the ones drifting toward illiquid
watching_closely = not_yet_illiquid.sort_values(["zeros_share_20d", "stock_code"], ascending=[False, True]).head(8)

# How many of the 68 stocks are not already illiquid
print("stocks not already illiquid:", not_yet_illiquid.shape[0], "of", watchlist.shape[0])
# The 8 drifting closest to illiquid
watching_closely[["stock_code", "stock_name", "zeros_share_20d", "avg_kes_value_traded_20d", "days_to_liquidate_5m"]]
""")


md("""
BKG, OCH and LBTY. They are below the 50% rule, so it gives no warning, but they missed more of their last 20 days than any other share that
traded all of last week. The rule is strict: in the test it gave only 25 warnings in 15,881 rows.

The days-to-sell column is for a holding of KES 5 million, selling no more than 20% of the usual daily value. It is a rough guide, not a forecast of the price.

### Step 4.10: Check two of the limits below

Two of the limits are about the data itself, so I count them.
""")

code("""
# A fresh read-only connection
connection = duckdb.connect(str(db_path), read_only=True)
# Among untraded sessions with a known return, how many have a return of exactly 0?
echoed_close_check = connection.execute('''
    SELECT COUNT(*) AS untraded_with_a_return, SUM(CASE WHEN daily_return = 0 THEN 1 ELSE 0 END) AS zero_return
    FROM features_final WHERE is_untraded = 1 AND daily_return IS NOT NULL
''').df()
# Rows with a full 60-session window, but still a NULL z-score: the 0/0 case from Step 2.3
real_zero_stddev_rows = connection.execute(f'''
    SELECT COUNT(*) FROM features_final WHERE trailing_count_60d >= {settings.LONG_WINDOW_DAYS} AND volume_zscore_60d IS NULL
''').fetchone()[0]
# Done with this connection
connection.close()

# The share of untraded-with-a-return sessions whose return is exactly 0
echoed_close_share = float(echoed_close_check.loc[0, "zero_return"] / echoed_close_check.loc[0, "untraded_with_a_return"])
# That share, printed as a percentage
print(f"untraded sessions with a 0% return: {echoed_close_check.loc[0, 'zero_return']:.0f} of "
      f"{echoed_close_check.loc[0, 'untraded_with_a_return']:.0f} ({echoed_close_share:.1%})")
# The count of genuinely undefined 60-day z-scores
print("rows with a full 60-session window but a genuinely undefined z-score:", real_zero_stddev_rows)
""")


md("""
Step 3.5 counted 15,110 rows for the second one and this counts 15,168. The difference is 58 rows from the last days of the data,
where the answer is not known yet.

## Limits

- **The models have not scored today's watchlist.** The list is ranked by missed days only.
- **The shares that trade least are left out of the models.** If the volume did not change for 60 days, one clue cannot be worked out. That is
  15,168 rows. None of them are healthy shares, so this affects the all-shares score and not the main test.
- **A day without trading is recorded as a price change of 0%.** This is true for 99.54% of such days where the change is known. It
  makes rarely traded shares look calmer than they are.
- **Some missing volumes may be recording gaps,** as the cleaning step showed.
- **The clues go along with the outcome.** That does not prove they cause it.
- **One row is counted twice** in the summary of missing days (Step 2.9).
- **Two Kenya Power preference shares** (KPLC-P4 and KPLC-P7) are counted as separate shares.
- **The data ends on 31 October 2024.** It says nothing about the market since then.

## Next steps

- Add newer years, to see if one model pulls ahead.
- Try a model with only the two clues that matter.
- Score the watchlist with a trained model, and decide what to do about the 12 shares with a missing clue.
- Correct the row that is counted twice.
""")

nb["cells"] = cells
nbf.write(nb, NOTEBOOK)
print(f"wrote {len(cells)} cells to {NOTEBOOK} (all 4 parts)")
