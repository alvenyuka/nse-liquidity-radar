# Which Kenyan shares are about to get hard to sell?

Some shares on the Nairobi Securities Exchange go days without a single trade. If you own one, you may want your money back and find nobody buying. I used 12 years of daily prices to see whether a share gives a warning before that happens.

It does, and you can spot it by counting. I looked at shares that had traded every day that week, and made a list of just 5 at the end of each day. The list held **57%** of the cases where one was about to miss a day. Five names picked at random would hold 14%.

[![tests](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml/badge.svg)](https://github.com/alvenyuka/nse-liquidity-radar/actions/workflows/test.yml)

![Bar chart by year, 2016 to 2024. Out of every 100 cases of a healthy share going quiet, a list of 5 held between 48 and 70, and a list of 10 held between 72 and 94](figures/short_list_chart.png)

## How the list works

1. Take the shares that look healthy: they traded on each of the last 5 days.
2. Count how many of the last 20 trading days each one missed.
3. Put the most missed days at the top. Where shares tie, put the one that usually trades less first.

On a typical day there are 36 healthy shares, and 4 or 5 of them will miss at least one of the next 5 days. Even one missed day in the past month is a warning. This chart uses 2013 to 2022:

![Bar chart. A healthy share with no missed day in the last 20 misses one in the next 5 about 4% of the time. With one missed day it is 25%, and with six or more it is 75%](figures/missed_days_chart.png)

Half of the names on the list of 5 went quiet. A longer list of 10 catches more, 81%, but only about a third of its names go quiet.

## The models I did not need

I trained two machine learning models on four clues, testing each year from 2016 to 2024 with only earlier years to learn from. Logistic regression adds up the clues with a weight for each. Boosted trees combine many small decision trees and can pick up more complicated patterns. I also checked two easier ways of picking the names:

| How the names are picked | Caught by a list of 5 | Caught by a list of 10 |
|---|---:|---:|
| At random | 14% | 27% |
| Most missed days last year | 55% | 83% |
| **Most missed days in the last 20** | **57%** | **81%** |
| Logistic regression | 56% | 80% |
| Boosted trees | 56% | 80% |

**The models add nothing.** At first I thought they did, because both beat my count in all nine years on a ranking score. But many shares have the same number of missed days, and I had left those ties unbroken, which lowers the score. Once I broke them by trading volume, the lead was gone.

**Much of the warning is old news.** Last year's record does almost as well, because the same few shares trade thinly year after year. The recent count catches slightly more with a list of 5, and slightly less with a list of 10.

So I would use the count. Anyone can check it by hand, and there is nothing to retrain.

## Problems in the data

The files hold 201,526 rows, covering 68 shares and funds plus 9 market indices. Before using them I found and fixed:

- **A mistyped year.** 70 rows from 9 May 2017 were dated 2015. Left alone, four listings that joined later seemed to start in 2015 and then miss 1,196 days between them.
- **Missing days.** Mumias Sugar has no row at all for 552 trading days. I added them back as days with no trade.
- **Things that are not shares.** 15,416 rows were market indices, which nobody can buy or sell directly.
- **Small slips.** 24 March 2017 appears twice, and two rows have no share code or date.

## From price files to a tested list

1. **Lined up the days.** Every share gets one row for each trading day between its first and last, so "the last 20 days" always means the same thing. I did this in SQL, with DuckDB, a small database in one file.
2. **Built four clues for each day:** the share of the last 20 days with no trade, the average volume, how much the price moves, and how today's volume compares with the last 60 days. Each uses only that day and earlier ones.
3. **Marked the answer.** Did the share miss any of the next 5 days? Being one day out here would let the future leak in, so I tested the rule on made-up days where I knew the answer.
4. **Checked the tables.** Eight SQL checks look for repeated rows, wrong dates and answers filled in too early. All pass.
5. **Tested one year at a time.** The models learned only from earlier years, without the 5 days just before each test year, because their answers fall inside it. They learned from all shares, not only the healthy ones, and I kept the default settings. A tuned version might do better.
6. **Made the list for 2,187 days** and counted how many of the healthy shares that went quiet were on it.

The [notebook](https://nbviewer.org/github/alvenyuka/nse-liquidity-radar/blob/master/NSE_Liquidity_Radar.ipynb) shows each step, and how I found the problems above.

## Choices I made

- **I tested healthy shares, not all shares.** A share that is quiet today is usually quiet tomorrow, and pointing that out helps nobody.
- **I counted hits on a short list instead of stopping at a score.** Someone managing shares can use "5 names, half of them right".
- **I kept the simple count rather than the models.** They were no better at the job.
- **I compared the list with last year's record, not only with luck.** Beating a random pick is easy when the same shares are thin every year.

## Limits

- "Quiet" is a low bar. In two thirds of the cases the share missed just one of the next 5 days.
- A share with no missed day in the last 20 gives no warning. That is about a quarter of the cases. The list of 5 almost never has them, and the list of 10 has about a quarter of them.
- I got the idea of counting from a chart of 2013 to 2022, and chose volume for the ties after an earlier test on 2023 and 2024. Those years are also in the results above, so the count's small lead over the models could be luck.
- One missed day can count as a case on up to five days in a row, so the cases are not all separate events.
- The data stops on 31 October 2024. This is a study of the past, not a live service or investment advice.

## Run it yourself

```bash
pip install -r requirements.txt
python run_all.py       # downloads the data and runs every step
python -m pytest -q     # runs the tests
```

Start with `NSE_Liquidity_Radar.ipynb`. The clues are calculated in `sql/`, and the list is tested in `model/short_list.py`. Definitions, every score and the smaller data problems are in the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT for the code, see [LICENSE](LICENSE). The prices are by Barack Wanjawa, University of Nairobi, under CC BY 4.0: [2013 to 2020](https://data.mendeley.com/datasets/73rb78pmzw/2), [2021](https://data.mendeley.com/datasets/97hkwn5y3x/4), [2022](https://data.mendeley.com/datasets/jmcdmnyh2s/2) and [2023 to 2024](https://data.mendeley.com/datasets/ss5pfw8xnk/1).

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
