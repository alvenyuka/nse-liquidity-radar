# Technical notes

Definitions, scores and data details behind the [README](../README.md).

## Data

Four linked datasets by Barack Wanjawa, University of Nairobi, on Mendeley Data: [2013 to 2020](https://data.mendeley.com/datasets/73rb78pmzw/2), [2021](https://data.mendeley.com/datasets/97hkwn5y3x/4), [2022](https://data.mendeley.com/datasets/jmcdmnyh2s/2), and [2023 to October 2024](https://data.mendeley.com/datasets/ss5pfw8xnk/1). The licence is CC BY 4.0 and no login is needed. The author collected the prices from live.mystocks.co.ke. `ingest/fetch_mendeley.py` downloads them to `data/`, which is not in this repo, and records where each file came from and its SHA-256.

## Definitions

| Term | Meaning |
|---|---|
| No trade | Volume is a dash, or the share has no row that day. The files never use 0 |
| Healthy (`currently_liquid`) | Traded on each of the last 5 trading days, today included |
| Goes quiet (`is_illiquid_next_5d`) | No trade on at least one of the next 5 trading days, today not included |
| `zeros_share_20d` | Share of the last 20 trading days with no trade |
| `avg_volume_20d` | Average daily volume over 20 days, counting no trade as 0 |
| `volatility_20d` | Standard deviation of the daily price change over 20 days |
| `volume_zscore_60d` | Today's volume against its 60-day average, in standard deviations |

Every share gets one row for each trading day between its first and last date (`sql/02_session_grid.sql`). A share that left the exchange is not counted as quiet afterwards.

## Cleaning

| Step | Rows in | Rows out |
|---|---:|---:|
| Read 12 yearly files | | 201,526 |
| Remove rows with no code or date | 201,526 | 201,524 |
| Move 70 rows dated 9 May 2015 to 2017 | 201,524 | 201,524 |
| Remove 9 market indices | 201,524 | 186,108 |
| Remove the second copy of 24 March 2017 | 186,108 | 186,044 |

Two smaller problems:

- **Missing minus signs.** The percentage change is written without one, so 59,413 of 126,054 rows seemed to disagree with the prices. With the sign ignored, all of them agree. I calculate my own changes.
- **Sector headings in the wrong column.** Three headings in the latest list were typed as share codes, so KenGen and Kenya Power were listed under construction. Each company now has the heading it sits under.

After building the tables, eight queries in `checks/` look for repeated rows, dates out of range, answers filled in too early and similar mistakes. All return nothing.

## The daily list, 2016 to 2024

2,187 trading days and 79,425 rows of healthy shares, of which 12.3% went quiet. "Right" is the share of listed names that went quiet. "Caught" is the share of quiet cases that were listed.

| Method | List of 5: right | caught | List of 10: right | caught |
|---|---:|---:|---:|---:|
| Random pick | 12.1% | 13.6% | 12.1% | 27.2% |
| Missed days in the year before | 49.2% | 55.2% | 36.8% | 82.6% |
| Count of missed days, then volume | 50.5% | 56.6% | 35.9% | 80.5% |
| Logistic regression | 49.9% | 56.0% | 35.8% | 80.2% |
| Boosted trees | 49.6% | 55.7% | 35.5% | 79.6% |

The random row is worked out exactly, not drawn. "The year before" means the last calendar year, so that order never changes within a year.

One missed day can count as a quiet case on up to five days in a row, and the same thin shares keep coming back. The year-by-year results are a better guide to how steady this is than the number of days.

## Ranking scores by year

![Line chart of the ranking score by year: the count with ties broken by volume and both models stay close together, and the count with ties broken at random is lower every year](../figures/walkforward_chart.png)

The models train on all shares from earlier years and are scored on healthy shares only. The 5 trading days before each test year are left out of training, because their answers fall inside it. The count, with ties broken by volume, beats the logistic regression in 8 of 9 years and the boosted trees in 4 of 9.

| Method, all nine years | PR-AUC |
|---|---:|
| Count, ties left in | 0.478 |
| Missed days in the year before | 0.502 |
| Count, ties broken at random | 0.518 |
| Logistic regression | 0.543 |
| Boosted trees | 0.548 |
| Count, ties broken by volume | 0.552 |

PR-AUC is 1 for a perfect ranking and about 0.12 for a random one. It marks tied shares down, so part of the models' early lead came from the score itself. The rest came from volume, which the models could see and my first count could not.

## The single test on 2023 and 2024

Before the yearly test, I trained on 2013 to 2022 (141,394 rows) and tested on 2023 and 2024 (25,418 rows, 15,881 of them healthy).

| Method | PR-AUC, all shares | PR-AUC, healthy shares |
|---|---:|---:|
| Same as last week | 0.721 | 0.116 |
| Count of missed days, ties left in | 0.898 | 0.517 |
| Logistic regression | 0.915 | 0.588 |
| Boosted trees | 0.917 | 0.594 |

The first column looks impressive because most quiet shares were already quiet. That is why the README only reports healthy ones.

A fixed rule, "warn when half of the last 20 days had no trade", gave only 25 warnings on healthy shares. It was right 21 times but caught 1.1% of the cases. That is what led me to test a list of fixed length instead.

## Which clue matters

![Bar chart: shuffling the days without a trade lowers the score most, then average volume. The other two clues make almost no difference](../figures/permutation_chart.png)

I shuffle one clue at a time and see how far the score falls. The logistic regression gives its biggest weight to average volume (-7.48, against 2.76 for missed days), but that reflects how unevenly volume is spread, not its importance.

## Model settings

- **Logistic regression:** scikit-learn defaults with 1,000 iterations, on scaled clues.
- **Boosted trees:** `HistGradientBoostingClassifier` with default settings, `random_state=42` and early stopping off. A tuned version might do better.
- **Left out:** sector, because it hardly changes and would mostly tell the model which shares are already thin.
- **Rows left out:** 19,164 of 186,256 have an empty clue. Most are shares whose volume did not change for 60 days, so `volume_zscore_60d` cannot be calculated. From 2016, only 48 rows of healthy shares are affected.

## Other limits

- On a day with no trade the files repeat the last price, so `volatility_20d` is too low for thin shares.
- Mumias Sugar on 16 October 2019 has a volume but no readable price. It is one row and I left it in.
- The 68 codes include two lines of Kenya Power preference shares (`KPLC-P4` and `KPLC-P7`), a gold fund (`GLD`) and two property funds (`FAHR` and `LAPR`). Each counts as a share of its own.
- The watchlist in `outputs/results.json` estimates how many days a sale would take at 20% of normal volume. That is a rough guide only.
