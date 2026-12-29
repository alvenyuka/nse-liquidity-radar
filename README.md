# NSE Liquidity Radar

Some shares on the Nairobi Securities Exchange go days without a single trade. This project warns when a share is likely to go quiet within the next five trading days.

[![tests](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml/badge.svg)](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml)

![Line chart by year, 2016 to 2024: both models rank shares better than the simple rule every year](figures/walkforward_chart.png)

## The problem

Owning a share is only useful if you can sell it when you need the money. On the NSE, you may want to sell and find nobody buying.

I wanted to know if past trading could give an early warning. I count a share as "going quiet" if at least one of its next 5 trading days has no trade at all.

## What I found

I trained on 2013 to 2022 and tested on 2023 to 2024. The hard cases are shares that traded every day last week and look fine. 11.6% of the time, such a share went quiet soon after.

**1. Can we see it coming?** Partly. The model scored 0.588 at putting these shares near the top of its list. Guessing would score about 0.116. (The measure is called PR-AUC, and a perfect list scores 1.)

**2. Is the model better than a simple rule?** At ranking shares, yes: the rule scored 0.517. At raising a short list of alarms, hardly. With 25 alarms each, the simpler model and the rule were both right 21 times, and the more complex model 23. Those alarms caught only 1.1% of the cases, so most were missed.

**3. What is the best warning sign?** How often the share went untraded over the past 20 trading days.

**4. Does a more complex model help?** Not reliably. It beat the simpler one in 4 of 9 test years and lost in the other 5.

![Bar chart: the more often a share went untraded in the past month, the more likely it goes quiet next week](figures/quintile_chart.png)

*Shares grouped by how often they went untraded last month, from least to most (training years only).*

## How I built it

1. I downloaded daily prices for 68 companies, from January 2013 to October 2024, from a public archive compiled at the University of Nairobi.
2. I inspected the files. The column names and date formats change between years, the lists mix market indices in with real companies, and one trading day in 2017 is typed as 2015.
3. I cleaned them. Of 201,526 rows, I removed 15,416 index rows, 64 duplicates and 2 with no code or date, corrected the mistyped day, then loaded the rest into DuckDB, a small database in one file.
4. I filled in the missing days. A share that does not trade usually has a dash, but one had no rows at all for 552 days.
5. I used SQL to calculate each share's recent trading habits, with eight checks to catch mistakes.
6. I compared two simple guesses with two models, and repeated the test for every year from 2016 to 2024.

The [notebook](https://nbviewer.org/github/alvenyuka/nse-liquidity-radar/blob/master/NSE_Liquidity_Radar.ipynb) shows each step with its output.

## Choices I made

- **The main test uses shares that looked healthy instead of all shares.** Predicting that a quiet share stays quiet is easy and tells an investor nothing new.
- **I do not skip missing days.** Every share gets a row for every trading day, because the gaps are the very thing I am measuring.
- **I report the simple rule next to the models rather than leaving it out.** It shows where a model helps and where it does not.

## Limits

- At 25 alarms it misses most of the shares that go quiet, and I have not tested a cut-off that catches most of them.
- It describes past patterns. It does not explain why a share stops trading.
- The data ends in October 2024 and does not update.

## How to run it

```bash
pip install -r requirements.txt
python run_all.py       # downloads the data and runs every step
python -m pytest -q     # runs the tests
```

## Where things are

Start with `NSE_Liquidity_Radar.ipynb`. The calculations are in `sql/`, the models are in `model/`, and the checks are in `checks/`. For all the scores, definitions and data problems I fixed, see the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT for the code, see [LICENSE](LICENSE). Data: [NSE All Stocks Prices](https://data.mendeley.com/datasets/73rb78pmzw/2) by Barack Wanjawa, CC BY 4.0.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
