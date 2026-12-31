"""Write NSE_Liquidity_Radar.ipynb. Edit this file, not the notebook, then run:

    py -3 build_notebook.py
    py -3 -m jupyter nbconvert --to notebook --execute --inplace NSE_Liquidity_Radar.ipynb

The raw files must be in data/raw first (py -3 ingest/fetch_mendeley.py).
"""
import nbformat as nbf

NOTEBOOK = "NSE_Liquidity_Radar.ipynb"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Which Kenyan shares are about to get hard to sell?

Some shares on the Nairobi Securities Exchange (NSE) go days without a single trade. If you own one, you may want to sell and find
nobody buying. I use daily prices from 2013 to October 2024 to see whether recent trading gives a warning.

**Healthy** means the share traded on each of the last 5 trading days. **Going quiet** means it misses at least one of the next 5.
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Look at the raw files

There is one price file for each year. I read them as plain text first, so nothing gets changed before I have seen it.
""")
code("""
import json
import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT_DIR = Path.cwd()
for folder in ["", "clean", "sql", "warehouse", "checks", "model", "report"]:
    sys.path.insert(0, str(PROJECT_DIR / folder))

import clean_prices
import common
import run_checks
import run_clean
import short_list
import template
from settings import FEATURE_COLUMNS

price_files = common.find_price_files()
print(len(price_files), "price files,", price_files[0][1], "to", price_files[-1][1])

first = pd.read_csv(price_files[0][0], dtype=str)
last = pd.read_csv(price_files[-1][0], dtype=str)
print("2013 columns:", list(first.columns))
print("2024 columns:", list(last.columns))
first.head(4)
""")
code("""
last.head(4)
""")
md("""
The column names change between years (`DATE` and `Date`, `Adjust` and `Adjusted Price`), and so does the date format. A dash means no
trade. I match the names, put all the years in one table and turn the text into dates and numbers. Then I count what is wrong.
""")
code("""
prices = clean_prices.concatenate_all_years(price_files)
prices = clean_prices.parse_columns(prices)

is_index = prices["stock_code"].str.startswith("^").fillna(False)
wrong_year = prices["trade_date"].notna() & (prices["trade_date"].dt.year != prices["intended_year"])
print("Rows:", len(prices))
print("No code or no date:", (prices["stock_code"].isna() | prices["trade_date"].isna()).sum())
print("Rows for market indices:", is_index.sum())
print("Same share, same day, twice:", prices[~is_index].dropna(subset=["trade_date"]).duplicated(["stock_code", "trade_date"]).sum())
print("Date outside the file's own year:", wrong_year.sum())
print("Volume written as 0:", (prices["volume"] == 0).sum())
print("No volume (a dash):", prices.loc[~is_index, "volume"].isna().sum())
""")
md("""
70 dates belong to the wrong year. I look at one share around that point in the file.
""")
code("""
print("Wrong dates:", prices.loc[wrong_year, "trade_date_raw"].unique())
absa = prices[prices["stock_code"] == "ABSA"]
spot = absa.index.get_loc(absa.index[absa["trade_date_raw"] == "09-May-15"][0])
absa.iloc[spot - 1:spot + 2][["trade_date_raw", "close_price", "previous_price", "source_file"]]
""")
md("""
The row sits between 8 and 10 May 2017 and its price follows on from the day before, so the year was mistyped.

## 2. Clean the data

| Problem | What I do |
|---|---|
| 2 rows with no code or date | Remove them |
| 70 rows dated 2015 in the 2017 file | Change the year to 2017 |
| Rows for market indices, such as `^NASI` | Remove them, because an index cannot be bought or sold like a share |
| 24 March 2017 appears twice | Keep the first copy |
| Sector headings typed into the share code column | Move them, so each company gets the right sector |

The rules are in `clean/`, each with a test. This runs them all and saves a log.
""")
code("""
run_clean.main()
""")

# ---------------------------------------------------------------- 3
md("""
## 3. Find the days with no trade

A day with no trade is usually a dash. But is a row always there? I load the clean table into DuckDB, a small database in one file, and
compare each share's rows with the exchange's trading days.
""")
code("""
import build_db

build_db.main()
connection = duckdb.connect(str(PROJECT_DIR / "data" / "nse_liquidity.duckdb"))


def run_sql(name):
    text = (PROJECT_DIR / "sql" / name).read_text(encoding="utf-8")
    connection.execute(template.render(text))


run_sql("01_sessions.sql")
run_sql("02_session_grid.sql")
connection.execute(\"\"\"
    SELECT g.stock_code, COUNT(*) AS trading_days, COUNT(p.stock_code) AS days_in_files,
           COUNT(*) - COUNT(p.stock_code) AS missing_rows
    FROM session_grid AS g
    LEFT JOIN raw_prices AS p ON p.stock_code = g.stock_code AND p.trade_date = g.trade_date
    GROUP BY g.stock_code
    ORDER BY missing_rows DESC, g.stock_code
    LIMIT 3
\"\"\").df()
""")
md("""
Mumias Sugar (MSC) has no row at all for 552 trading days. If I took its "last 20 rows", I could be reaching back months. So
`02_session_grid.sql` gives every share one row for every trading day between its first and last, and a missing row counts as no trade.

The next files calculate four clues for each day, using only that day and earlier ones, and then the answer: does the share miss any of
the next 5 days?
""")
code("""
run_sql("03_features.sql")
run_sql("04_labels.sql")
run_sql("05_marts.sql")

connection.execute(\"\"\"
    SELECT stock_code, trade_date, volume, zeros_share_20d, avg_volume_20d, currently_liquid, is_illiquid_next_5d
    FROM mart_features_labels
    WHERE stock_code = 'LBTY' AND trade_date BETWEEN '2024-09-02' AND '2024-09-30'
    ORDER BY trade_date
\"\"\").df()
""")
md("""
I check the answer column by eye, down to 23 September. `is_illiquid_next_5d` should be 1 when any of the 5 rows below it has no volume. The same rule is
tested on 14 made-up days in `tests/test_label_logic.py`, because one day out would let the future leak in.
""")
code("""
connection.close()
for name, bad_rows in run_checks.run_checks(PROJECT_DIR / "data" / "nse_liquidity.duckdb"):
    print("PASS" if bad_rows == 0 else "FAIL", name)
""")

# ---------------------------------------------------------------- 4
md("""
## 4. What does a share look like before it goes quiet?

Most shares that are quiet today were quiet yesterday, and pointing that out helps nobody. So I only look at healthy shares. I explore the
years before 2023 and leave the rest for later.
""")
code("""
import make_figures

connection = duckdb.connect(str(PROJECT_DIR / "data" / "nse_liquidity.duckdb"), read_only=True)
table = connection.execute("SELECT * FROM mart_features_labels WHERE is_illiquid_next_5d IS NOT NULL").df()
healthy_early = table[(table["trade_year"] < 2023) & (table["currently_liquid"] == 1)]

print(f"All shares that miss a day in the next 5: {table['is_illiquid_next_5d'].mean():.1%}")
print(f"Healthy shares that do, before 2023: {healthy_early['is_illiquid_next_5d'].mean():.1%}")
make_figures.missed_days_table().round(3)
""")
code("""
missed = make_figures.missed_days_table()
labels = ["0", "1", "2", "3", "4", "5", "6 or more"]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(labels, missed["went_quiet"] * 100, color="#1f5f8b")
ax.set_xlabel("Days without a trade in the last 20")
ax.set_ylabel("Went quiet, %")
ax.set_title("How often a healthy share misses a day in the next 5", loc="left")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
""")
md("""
One missed day in the last month raises the risk from about 4% to 25%. After six or more it is 75%. That suggests a very simple method:
**count the missed days and put the highest first.** Many shares tie, so I put the ones that usually trade less first.
""")

# ---------------------------------------------------------------- 5
md("""
## 5. Does a model beat the count?

I try a logistic regression, which adds up the four clues with a weight for each, and boosted trees, which can pick up more complicated
patterns. For each year from 2016 to 2024, they learn only from earlier years. I also leave out the 5 days before each test year, because
their answers fall inside it.

The score is PR-AUC. It goes up when the shares that went quiet are near the top of the ranking. A perfect ranking scores 1, and a random
one scores about 0.12 here. I also score each share's missed days in the calendar year before, to see whether recent days matter at all.
""")
code("""
population = short_list.load_population()
print("Rows with all four clues and a known answer:", len(population))
healthy = short_list.score_each_year(population)
print("Healthy rows tested, 2016 to 2024:", len(healthy))
print(f"Went quiet: {healthy['is_illiquid_next_5d'].mean():.1%}")

scores = {}
for year, rows in healthy.groupby("trade_year"):
    scores[int(year)] = short_list.pr_auc_table(rows)
scores["All years"] = short_list.pr_auc_table(healthy)
scores = pd.DataFrame(scores).T
scores.columns = ["Count, ties left in", "Count, ties at random", "Count, ties by volume", "Last year's count",
                  "Logistic regression", "Boosted trees"]
scores.round(3)
""")
code("""
yearly = scores.drop(index="All years")
count_score = yearly["Count, ties by volume"]
print("Years the count beats the logistic regression:", (count_score > yearly["Logistic regression"]).sum(), "of 9")
print("Years the count beats the boosted trees:", (count_score > yearly["Boosted trees"]).sum(), "of 9")
print("Years both models beat the count with ties left in:",
      (yearly[["Logistic regression", "Boosted trees"]].min(axis=1) > yearly["Count, ties left in"]).sum(), "of 9")
""")
md("""
I first compared the models with the count in the first column, and thought they had won every year. But PR-AUC marks tied shares down.
Breaking the ties at random closes part of the gap, and breaking them by volume closes the rest. The count then does as well as either
model, with nothing to train.

One caution: the idea of counting came from the 2013 to 2022 chart above, and I chose volume for the ties after an earlier test on 2023
and 2024. Those years are in this table too. So the count's small lead is not proof that it is better, only that the models add nothing I
can see.
""")

# ---------------------------------------------------------------- 6
md("""
## 6. Would a short list have helped?

A ranking score is hard to picture. Someone managing shares would ask: if I watch 5 names, how many of the shares that go quiet will I
have? So I make a list at the end of every trading day and count.
""")
code("""
days = healthy["session_no"].nunique()
print(f"{days:,} days tested")
print(f"On a typical day: {len(healthy) / days:.0f} healthy shares, {healthy['is_illiquid_next_5d'].sum() / days:.1f} about to go quiet")

names = {"days_missed": "Count of missed days", "last_year": "Last year's count",
         "logistic_regression": "Logistic regression", "boosted_trees": "Boosted trees"}
rows = []
for size in [5, 10]:
    score = short_list.score_random_list(healthy, size)
    rows.append({"List of": size, "Method": "Random pick", "On the list and went quiet, %": score["right"] * 100,
                 "Of all that went quiet, on the list, %": score["caught"] * 100})
    for method, name in names.items():
        score = short_list.score_list(healthy, short_list.pick_list(healthy, method, size))
        rows.append({"List of": size, "Method": name, "On the list and went quiet, %": score["right"] * 100,
                     "Of all that went quiet, on the list, %": score["caught"] * 100})
lists = pd.DataFrame(rows)
lists.round(1)
""")
code("""
by_year = []
for year, rows in healthy.groupby("trade_year"):
    entry = {"Year": int(year)}
    for size in [5, 10]:
        entry[f"List of {size}"] = short_list.score_list(rows, short_list.pick_list(rows, "days_missed", size))["caught"] * 100
    by_year.append(entry)
by_year = pd.DataFrame(by_year).set_index("Year")

ax = by_year.plot.bar(figsize=(9, 3.8), color=["#1f5f8b", "#9dbdd3"], width=0.8, rot=0)
ax.set_xlabel("")
ax.set_ylabel("Caught, %")
ax.set_ylim(0, 100)
ax.set_title("Share of quiet cases that were on the list", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2, loc="upper left")
plt.show()
by_year.round(1).T
""")
md("""
A list of 5 catches 57% of the cases and is right half the time, against 14% for a random pick. A list of 10 catches 81%, but only about a
third of its names go quiet.

Last year's count does almost as well, and slightly better for a list of 10. So much of the warning is simply knowing which shares are
always thin. Recent days add a little for a list of 5, and nothing for a list of 10.

The result holds up over time: in the worst year, 2017, a list of 5 still catches 48%.

What does it miss, and how bad is "quiet"?
""")
code("""
picks = short_list.pick_list(healthy, "days_missed", 5)
quiet = healthy[healthy["is_illiquid_next_5d"] == 1].copy()
quiet["on_list"] = quiet.index.isin(picks.index)
print("Quiet cases with no missed day in the last 20:", f"{(quiet['days_missed'] == 0).mean():.0%}")
print("Of those, on the list of 5:", f"{quiet.loc[quiet['days_missed'] == 0, 'on_list'].mean():.0%}")
ten_picks = short_list.pick_list(healthy, "days_missed", 10)
no_warning = quiet[quiet["days_missed"] == 0]
print("Of those, on the list of 10:", f"{no_warning.index.isin(ten_picks.index).mean():.0%}")

# Count how many of the next 5 days had no trade
every_day = connection.execute("SELECT stock_code, session_no, is_untraded FROM mart_features_labels ORDER BY 1, 2").df()
every_day["missed_next_5"] = 0
for step in range(1, 6):
    every_day["missed_next_5"] += every_day.groupby("stock_code")["is_untraded"].shift(-step)
quiet = quiet.merge(every_day[["stock_code", "session_no", "missed_next_5"]], on=["stock_code", "session_no"])
print("Missed only one of the next 5 days:", f"{(quiet['missed_next_5'] == 1).mean():.0%}")
print("Missed three or more:", f"{(quiet['missed_next_5'] >= 3).mean():.0%}")
""")

# ---------------------------------------------------------------- 7
md("""
## 7. The list on the last day of the data

This is the list I would have written on 31 October 2024. The archive stops there, so I cannot say what happened next.
""")
code("""
latest = connection.execute(\"\"\"
    SELECT session_no, trade_date, stock_code, stock_name, zeros_share_20d AS days_missed, avg_volume_20d
    FROM mart_features_labels
    WHERE trade_date = (SELECT MAX(trade_date) FROM sessions) AND currently_liquid = 1
\"\"\").df()
connection.close()

today = short_list.pick_list(latest, "days_missed", 5).copy()
today["days_missed"] = (today["days_missed"] * 20).round().astype(int)
print("Healthy shares that day:", len(latest))
today[["stock_code", "stock_name", "days_missed", "avg_volume_20d"]].reset_index(drop=True)
""")
md("""
## 8. What I conclude

Counting missed days is enough. It needs no model, anyone can check it by hand, and it gives a useful list of 5 or 10 shares to watch.

What to keep in mind:

- "Quiet" is a low bar. Most cases are a single day without a trade, not weeks.
- Shares with no missed day in the last 20 give no warning, and the list of 5 almost never has them.
- It does not say what price you would get, or why a share stops trading.
- The same few thin shares come up again and again, so 2,187 daily lists are not 2,187 separate tests. Last year's record finds most of them.
""")
code("""
saved = json.loads((PROJECT_DIR / "outputs" / "short_list_results.json").read_text())
for size in ["5", "10"]:
    fresh = short_list.score_list(healthy, short_list.pick_list(healthy, "days_missed", int(size)))
    assert abs(fresh["caught"] - saved["all_years"][size]["days_missed"]["caught"]) < 1e-5
print("The notebook and the saved results agree")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for i, cell in enumerate(nb["cells"]):
    cell["id"] = f"cell-{i:02d}"
nbf.write(nb, NOTEBOOK)
print(f"wrote {NOTEBOOK} with {len(cells)} cells")
