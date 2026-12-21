# Backtest overfitting

Try enough trading rules on the same data and one of them will look brilliant by chance. This project
measures how often that happens, checks which statistical tests catch it, and applies them to 126
textbook timing rules on the S&P 500.

![Results](results/overfitting.png)

## How reliable are the tests?

1,000 simulations of 5 years of daily returns for each line. **No strategy has any skill**, so a good test
should cry wolf 5% of the time:

| Strategies tried | Naive t-test on the best | Deflated Sharpe ratio | Reality Check | SPA |
|---|---|---|---|---|
| 2 | 10% | 3% | 6% | 6% |
| 10 | 39% | 0% | 5% | 5% |
| 30 | 79% | 0% | 4% | 4% |
| 100 | **99%** | 0% | 5% | 5% |

Now **one strategy out of 30 is genuine**. How often is a discovery announced?

| True annual Sharpe ratio | Deflated Sharpe ratio | Reality Check | SPA |
|---|---|---|---|
| 0.5 | 0% | 8% | 8% |
| 1.0 | 3% | 29% | 29% |
| 1.5 | 19% | 68% | 68% |
| 2.0 | 61% | 94% | 95% |

- **The naive test is useless after a search.** With 100 attempts, it finds a "significant" strategy in
  pure noise 99% of the time.
- **The Deflated Sharpe ratio is very strict in this setting.** It almost never raises a false alarm,
  but it misses most real edges. The bootstrap tests keep the promised 5% and detect more.
- **Five years is short.** Even a true Sharpe ratio of 1 is confirmed less than a third of the time.

## Application to the S&P 500

126 rules (moving averages, momentum, breakout, reversal), February 1991 to December 2022, traded one day
after the signal with 2 bps of costs.

| Measure | Value |
|---|---|
| Best rule | 10/200-day moving average, long or flat: Sharpe ratio 0.68 |
| Buy and hold | Sharpe ratio 0.49 |
| Naive p-value of the best rule | below 0.001 |
| Deflated Sharpe ratio | 0.72 (0.95 needed) |
| Probability of overfitting | 31% |
| SPA p-value against cash | 0.001 |
| SPA p-value against buy and hold, same volatility | 0.54 |
| Best rule of the past 5 years, traded the next year | Sharpe ratio 0.07, against 0.44 for buy and hold |

**The choice of benchmark decides everything.** Against cash, the rules look highly significant, because most
of them simply hold a rising market. Against buy and hold at equal risk, there is no evidence of any
timing skill. Choosing the past winner each year does much worse than doing nothing.

## Method

| Tool | Question it answers | Reference |
|---|---|---|
| Deflated Sharpe ratio | Is the best result better than the luck expected from this many trials? | Bailey, Lopez de Prado (2014) |
| Probability of backtest overfitting | How often does the in-sample winner end below the median out of sample? | Bailey, Borwein, Lopez de Prado, Zhu (2017) |
| Reality Check | Does any strategy beat the benchmark, given all those tried? | White (2000) |
| SPA | Same question, without being distorted by very bad strategies | Hansen (2005) |

Implementation notes:

- The bootstrap stores how often each date is drawn, so all strategies are resampled in one matrix
  product.
- Cross-validation works on block sums, which makes the 12,870 splits almost instantaneous.
- The number of independent trials is estimated from the average correlation between strategies (83 out
  of 126 here).

## Limits

- The simulations use independent, normal returns. Real strategies are correlated and fat-tailed.
- The tests only correct for the strategies listed here. These rules became famous because they worked in
  the past, a selection that no test can see.
- The index has no dividends, and cash earns nothing. Both assumptions affect the comparison between long
  and flat rules.
- Volatility matching uses the full sample.

## Run it

```bash
pip install -e ".[dev]"
pytest
overfit --out results
```

The simulations take about two minutes. Use `--runs 100` for a quick look.

## Data

S&P 500 closes from the [skfolio](https://github.com/skfolio/skfolio) example datasets (BSD 3-Clause),
downloaded on first run and not stored here.
