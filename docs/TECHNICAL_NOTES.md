# Technical notes: NSE Liquidity Radar

The full write-up, with every step, table and caveat. The short version is the [README](../README.md).

A data pipeline and early-warning model that flags Nairobi Securities Exchange shares likely to stop trading in the next five sessions, built on real daily prices for 68 listed companies from 2013 to October 2024.

[![tests](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml/badge.svg)](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../LICENSE)

![Line chart of PR-AUC by test year, 2016 to 2024, on stocks that traded every day of the last week: both models sit above the simple rule and far above the persistence guess in every year](../figures/walkforward_chart.png)

## What this project does

Many shares on the NSE trade only now and then. A fund holding one of them has to know, before it needs to sell, whether there will be buyers at all. A share that goes days without a single trade can trap a position, and a forced sale into a thin market moves the price against the seller.

So I built the warning from the raw price files, through a checked SQL database, to a model. A share counts as **illiquid ahead** on a given day if at least one of its next 5 trading sessions has no trade at all.

The data is a public archive of NSE daily prices and volumes compiled at the University of Nairobi: 68 companies, January 2013 to October 2024. Details are in "Data". The notebook runs the same build with every output visible ([nbviewer](https://nbviewer.org/github/alvenyuka/nse-liquidity-radar/blob/master/NSE_Liquidity_Radar.ipynb)).

## The questions and what I found

Models are trained on 2013 to 2022 and scored on 2023 to 2024, with a 5-session gap before the split so no training row's label looks into the test period. 25,418 stock-days are scored. All figures come from `outputs/results.json`.

**1. Can we see a share going quiet before it happens?** Partly. 37.4% of test stock-days are illiquid ahead, and most of them are shares that were already not trading, so guessing "the last week repeats" (the persistence guess) already scores a PR-AUC of 0.721. PR-AUC rewards a ranking that puts the true cases first, and a list in random order scores about the share of true cases. The useful question is the harder one: among the 15,881 stock-days where the share traded every day of the last week, which go quiet in the next five? Only 11.6% do. There the logistic regression scores 0.588, about five times the 0.116 of the persistence guess (which by definition cannot flag any of them), and above 0.517 for a simple rule. No cut-off is tested that catches most of them. Steps 4, 6 and 7.

**2. Does a model beat a simple rule?** At ranking, yes; at the rule's own cut-off, no. The rule flags a share when it went untraded on at least half of its last 20 sessions. In every one of 9 test years, 2016 to 2024 (each refit on all earlier years), both models rank the quiet-turning shares better than the rule, as the chart above shows. But at the rule's own 25 flags in 2023 to 2024, the logistic regression is right 21 times (84%), the same as the rule, and both catch only 1.1% of the shares that go quiet. The model's gain is all in ranking below that cut-off. Step 7.

**3. Which signal matters most?** The share of the last 20 sessions with no trade (`zeros_share_20d`). Shuffling it drops the logistic regression's PR-AUC by 0.3628, against 0.1099 for shuffling average volume, and by 0.3284 against 0.1263 in the second model. Volatility and the volume z-score add almost nothing. Step 7 and the chart below.

**4. Does a more flexible model help?** Not reliably. A gradient-boosted tree model (`HistGradientBoostingClassifier`) scores 0.594 against the logistic regression's 0.588 on the 2023 to 2024 test, and at the rule's 25 flags it is right 23 times (92%). Across the 9 test years, though, it wins only 4 (2017, 2018, 2021, 2024) and the logistic regression wins the other 5, so there is no consistent winner. Step 7.

| Method | PR-AUC, all stock-days | PR-AUC, traded every day last week |
|---|---:|---:|
| Persistence (last 5 sessions repeat) | 0.721 | 0.116 |
| Rule: ranked by `zeros_share_20d` | 0.898 | 0.517 |
| Logistic regression (4 features built in SQL) | 0.915 | 0.588 |
| Gradient-boosted trees (same 4 features, same split) | 0.917 | 0.594 |

The rule's PR-AUC ranks the raw `zeros_share_20d` value; the 50% cut-off only sets the flag count used in question 2. The 9 test years overlap (each model is refit on a growing window of the same market), so they show stability across years, not nine independent trials.

![Bar chart of the drop in PR-AUC when each feature is shuffled, for both models: zeros_share_20d drops most, average volume second, volatility and volume z-score near zero](../figures/permutation_chart.png)

*Shuffling one feature at a time and measuring the fall in PR-AUC (`sklearn.inspection.permutation_importance`, 20 repeats) does not depend on each feature's scale, so it is the fairer measure of which one matters.*

The logistic regression's standardised coefficients point the other way: `avg_volume_20d` -7.48 against `zeros_share_20d` +2.76 (`volatility_20d` +0.008, `volume_zscore_60d` -0.003). That is a scale effect. Average volume is heavily skewed, with a long tail of very large values, while the untraded share sits between 0 and 1, and the two are only weakly correlated (-0.16 on the training years, `outputs/model_results.json`).

![Bar chart of the share of stock-days illiquid ahead by quintile of zeros_share_20d, near zero in the two lowest quintiles and rising sharply through the top three](../figures/quintile_chart.png)

*Computed on the training years only, so it is a check on the feature, not held-out evidence: the more often a share went untraded last month, the more likely it goes quiet next week.*

## Choices I made

Each line is a decision I made, the option I turned down, and why.

- **Shares that traded every day of the last week reported first, not all stock-days.** On all stock-days the persistence guess already scores high, so a headline there would prove little.
- **A full calendar per share before any rolling window, not windows over the raw rows.** An untraded session is often a missing row, so a window over raw rows would stretch across the gaps.
- **A fixed threshold for "illiquid" chosen in advance, not a percentile of the whole sample.** A percentile over all years would use later data to label earlier rows.
- **Models compared with the rule at the same number of flags, not at a fixed cut-off.** Positives are a minority of rows, so a fixed cut-off says little about which ranking is better.
- **Market indices dropped, not modelled as shares.** An index has no trading volume of its own.

## How I built it

1. **Look at the raw data.** Four public datasets by one author (Barack Wanjawa, University of Nairobi), one 13-column layout, CC BY 4.0, downloaded without a login from Mendeley Data: 2013 to 2020, 2021, 2022, and 2023 to October 2024 (`ingest/fetch_mendeley.py`).
2. **Clean it.** The price files hold 201,526 rows. Cleaning removes 15,416 market-index rows, 64 duplicate share-days and 2 rows with no code or date, and corrects 70 rows typed with the wrong year (`data/clean/rule_log.csv`). The column names change between files (`DATE` becomes `Date`, `Adjust` becomes `Adjusted Price`), the date format changes mid-series (`2-Jan-13` against `03-Jan-2023`), volume carries thousands commas, and market indices (`^NASI`, `^N20I` and others) sit in the same files as company shares. Indices are dropped (`clean/`, see Choices I made).
3. **Load a database.** The cleaned files go into DuckDB, a database held in one file (`warehouse/build_db.py`).
4. **Build a full calendar per share before any rolling window.** The source never writes a volume of 0: an untraded day is almost always a row with volume `-`. The exception is Mumias Sugar (MSC), which is missing 552 of its 2,941 sessions, so `sql/` first builds one row per share per trading session, from that share's first to its last trading date (so a delisted share does not read as illiquid forever), then computes the features and the label with row-based windows.
5. **Check the tables.** Eight SQL queries in `checks/` must return zero rows: no duplicate share-session rows, no row outside a share's listed life, the forward label empty in exactly a share's last 5 sessions, and so on. `tests/test_label_logic.py` works out both label windows by hand on a 14-row example and checks the SQL gives the same answer.
6. **Try the simple answers first.** The persistence guess and the 50%-untraded rule, scored on the test period only (`baseline/rule_of_thumb.py`).
7. **Fit the models.** A logistic regression (a model that adds up weighted inputs and turns the total into a probability), scaled and fitted on training years only, then the gradient-boosted challenger on the same features and split (`model/`). They are compared with the rule at the same number of flags (see Choices I made). Then the walk-forward test refits both on each year's history and scores the next year.
8. **Write the results.** `report/` writes `outputs/results.json` and the charts; every figure in these notes and on the results page reads from the files in `outputs/`. `site/build_page.py` builds a results page from it, not yet deployed to a live address.

## Problems I hit

- **A model that only learned "a quiet share stays quiet".** On all stock-days, persistence alone scores 0.721, so a high headline number proved little. I split out the shares that traded every day of the last week and report that population first (`docs/METHODOLOGY.md`, "Decisions").
- **`0/0` came back as `NaN`, not `NULL`.** A share with 60 sessions of zero volume has a standard deviation of 0, and DuckDB returns `NaN` for the z-score, which passes every `IS NOT NULL` filter. scikit-learn refused to fit, which is how I found it. The fix is `NULLIF(stddev, 0)`.
- **`Change%` has no minus sign.** Compared with a percentage I computed from prices, it disagreed on 59,413 of the 126,054 rows that carry both columns. Reading a few rows by eye showed why: `Change` was -4.5 and `Change%` "6.25%". Once the sign is taken from `Change`, there are 0 mismatches.
- **77 codes, not 68.** Nine of the codes in the price files are market indices. Eight are listed under "Indices" in the sector files, the ninth (`^NBDI`) shares their `^` prefix, and all are dropped (77 - 9 = 68).
- **Sector labels in the wrong column.** Seven rows had no company name: four blank rows at the end of two older files, and three in the 2023 to 2024 file where a section heading sat in the `Stock_code` column. I found them by reading the raw file. The companies under a misplaced heading had kept the sector above it (KenGen and Kenya Power were listed under Construction and Allied), so `clean/clean_sectors.py` gives each the heading it sits under, then drops the seven rows.
- **One trading day with the wrong year.** The 2017 file dates 70 rows `09-May-15`, between 8 and 10 May 2017. Left alone, that made four shares appear to start in May 2015 and added 1,196 days on which they "did not trade". A review of the finished project caught it. The year is now corrected and every figure here comes from the corrected run; the logistic regression moved from 0.584 to 0.588.

## Data

| Source | Terms | Size | Period |
|---|---|---|---|
| [Nairobi Securities Exchange All Stocks Prices](https://data.mendeley.com/datasets/73rb78pmzw/2), Barack Wanjawa, University of Nairobi, via Mendeley Data (four linked datasets) | CC BY 4.0 | 68 companies, daily price and volume | January 2013 to October 2024 |

The data was scraped from live.mystocks.co.ke, licensed by the NSE. It is not stored here: `ingest/fetch_mendeley.py` downloads it into a gitignored `data/`, and `data/raw/manifest.json` records each file's source URL and sha256. The archive was last updated in November 2024, so there is no scheduled refresh.

## Limits

- **Returns on untraded days.** The source repeats the last close on a day with no trade, so 20-day volatility is understated for the thinnest shares. A day without a trade is a missing return, not a zero one.
- **The volume z-score is undefined** for a share with no volume for 60 straight sessions, a real state in this market. It is left empty, not filled in. None of those rows belong to a share that traded every day of the last week, so this affects only the all-shares score.
- **Sector is not a model feature.** It is fixed per share and would mostly memorise which names are already thin.
- **Coefficients show association in this sample**, not cause.
- **The challenger is untuned.** It runs on scikit-learn's defaults (`random_state=42`, no search), so "no consistent winner" describes this model, not gradient boosting in general.
- **"Days to exit" on the results page** assumes selling at 20% of each day's volume. It is an illustration, not a market-impact model.
- **Kenya Power preference shares** (`KPLC-P4`, `KPLC-P7`) are kept as separate shares, not merged with `KPLC`.

## How to run

Tested on Python 3.13 (the version CI runs). Main libraries: pandas, DuckDB, scikit-learn, matplotlib (pinned in `requirements.txt`).

```bash
pip install -r requirements.txt
python run_all.py            # every stage in order, about 100 seconds once the data is downloaded
python -m pytest -q          # 24 tests, no download needed
python checks/run_checks.py  # the 8 SQL checks on their own
```

Each stage also runs on its own (`python clean/run_clean.py`, `python sql/run_sql.py` and so on); the docstring at the top of each script says what it does.

## Project structure

```
ingest/      fetch_mendeley.py: downloads the four price sets and sector files, writes manifest.json
clean/       one cleaning step per function, each logged by rule_log.py
warehouse/   build_db.py: loads the cleaned data into DuckDB
sql/         01 to 05: sessions, full calendar, features, labels, results tables;
             template.py fills in the window sizes from settings.py
checks/      01 to 08: each a query that must return zero rows
baseline/    rule_of_thumb.py: persistence and the 50%-untraded rule
model/       train_model.py (logistic regression, walk-forward, permutation importance),
             train_challenger.py (gradient-boosted trees, scored the same way)
report/      make_results.py, make_figures.py
site/        build_page.py: the results page, from outputs/results.json
tests/       24 tests, including the hand-worked label check
settings.py  every window size, threshold and the split year in one place
run_all.py   runs every stage in order
build_notebook.py  generates NSE_Liquidity_Radar.ipynb
```

## License

MIT for the code. The NSE price data is CC BY 4.0, credited above.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
