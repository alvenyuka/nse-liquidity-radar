# Which Kenyan shares are about to get hard to sell?

Some shares on the Nairobi Securities Exchange go days without a single trade. If you own one, you may want your money back and find nobody buying. I used 12 years of daily prices to see whether a share gives a warning before that happens.

It does, and you can spot it by counting. A list of just 5 shares, made at the end of each trading day, held **57%** of the shares that were about to miss a day of trading. Half of the names on it went on to do so.

[![tests](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml/badge.svg)](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml)

![Bar chart by year, 2016 to 2024. Out of every 100 cases of a healthy share going quiet, a list of 5 held between 48 and 70, and a list of 10 held between 72 and 94](figures/short_list_chart.png)

## How the list works

1. Take the shares that look healthy: they traded on each of the last 5 days.
2. Count how many of the last 20 trading days each one missed.
3. Put the most missed days at the top. Where shares tie, put the one that usually trades less first.

On a typical day there are 36 healthy shares, and 4 or 5 of them will miss at least one of the next 5 days. Even one missed day in the past month is a warning:

![Bar chart. A healthy share with no missed day in the last 20 misses one in the next 5 about 4% of the time. With one missed day it is 25%, and with six or more it is 75%](figures/missed_days_chart.png)

A longer list of 10 catches more, 81%, but only about a third of its names go quiet.

## The model I did not need

I trained two machine learning models on four clues, testing each year from 2016 to 2024 with only earlier years to learn from. Both beat my simple count in all nine years, and I first reported that as a win.

Then I looked closer. Many shares have the same number of missed days, and I had left those ties unbroken. Once I broke them by trading volume, the count did as well as the models:

| Method | Ranking score | Caught by a list of 5 |
|---|---:|---:|
| Count of missed days, ties left in | 0.478 | |
| Count of missed days, ties broken by volume | 0.552 | 57% |
| Logistic regression | 0.543 | 56% |
| Boosted trees | 0.548 | 56% |

*The ranking score is PR-AUC. A perfect ranking scores 1, and a random one about 0.12.*

So I would use the count. Anyone can check it by hand, and there is nothing to retrain.

## Problems in the data

The files hold 201,526 rows for 68 companies. Before using them I found and fixed:

- **A mistyped year.** 70 rows from 9 May 2017 were dated 2015. Left alone, four shares that joined later seemed to start in 2015 and then miss 1,196 days.
- **Missing days.** Mumias Sugar has no row at all for 552 trading days. I added them back as days with no trade.
- **Things that are not shares.** 15,416 rows were market indices, which nobody can buy or sell directly.
- **Small slips.** 24 March 2017 appears twice, and two rows have no share code or date.

The [notebook](https://nbviewer.org/github/alvenyuka/nse-liquidity-radar/blob/master/NSE_Liquidity_Radar.ipynb) shows each one and how I found it.

## Choices I made

- **I tested healthy shares, not all shares.** A share that is quiet today is usually quiet tomorrow, and pointing that out helps nobody.
- **I counted hits on a short list instead of stopping at a score.** Someone managing shares can use "5 names, half of them right".
- **I kept the simple count rather than the models.** They were no better at the job.

## Limits

- "Quiet" is a low bar. In two thirds of the cases the share missed just one of the next 5 days.
- A share with no missed day in the last 20 gives no warning. That is about a quarter of the cases, and the list almost never has them.
- I chose volume to break ties after seeing an earlier test that included 2023 and 2024, so the count's small lead over the models could be luck.
- The data stops on 31 October 2024. This is a study of the past, not a live service or investment advice.

## Run it yourself

```bash
pip install -r requirements.txt
python run_all.py       # downloads the data and runs every step
python -m pytest -q     # runs the tests
```

Start with `NSE_Liquidity_Radar.ipynb`. The clues are calculated in `sql/`, and the list is tested in `model/short_list.py`. Definitions, every score and the smaller data problems are in the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT for the code, see [LICENSE](LICENSE). The data is [NSE All Stocks Prices](https://data.mendeley.com/datasets/73rb78pmzw/2) by Barack Wanjawa, University of Nairobi, under CC BY 4.0.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
