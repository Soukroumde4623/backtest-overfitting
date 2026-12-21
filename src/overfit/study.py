"""Simulation of the tests, then an application to the S&P 500: `overfit --out results`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import inference as inf
from .data import load_index
from .strategies import strategy_returns

YEAR = np.sqrt(252)


def simulate(
    trials: int, skill: float, runs: int, seed: int, years: int = 5
) -> dict[str, float]:
    """Share of simulations where each method declares the best strategy genuine at 5%.

    All strategies are independent noise, except one with an annual Sharpe ratio of `skill`.
    """

    rng = np.random.default_rng(seed)
    found = np.zeros((runs, 4))
    overfit = np.empty(runs)

    for r in range(runs):
        x = rng.standard_normal((252 * years, trials)) * 0.01
        x[:, 0] += skill / YEAR * 0.01
        best = x[:, int(np.argmax(inf.sharpe(x)))]
        snooping = inf.data_snooping_test(x, draws=300, mean_block=2, seed=r)

        found[r] = [
            inf.probabilistic_sharpe(best) > 0.95,
            inf.deflated_sharpe(x) > 0.95,
            snooping.reality_check < 0.05,
            snooping.spa < 0.05,
        ]

        overfit[r] = inf.probability_of_overfitting(x, blocks=10).probability

    names = ["Naive t-test", "Deflated Sharpe", "Reality Check", "SPA"]

    return dict(zip(names, found.mean(axis=0), strict=True)) | {
        "Average PBO": overfit.mean()
    }


def walk_forward(returns: pd.DataFrame, years: int = 5) -> pd.Series:
    """Every January, trade for one year the rule with the best Sharpe ratio of the past years."""

    pieces = []

    for year in range(returns.index[0].year + years, returns.index[-1].year + 1):
        past = returns.loc[str(year - years) : str(year - 1)]
        pieces.append(
            returns.loc[str(year), returns.columns[np.argmax(inf.sharpe(past))]]
        )

    return pd.concat(pieces)


def plot(table: pd.DataFrame, pbo: inf.Overfitting, path: Path) -> None:
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), constrained_layout=True
    )

    colors = {
        "Naive t-test": "#dc2626",
        "Deflated Sharpe": "#2563eb",
        "Reality Check": "#d97706",
        "SPA": "#059669",
    }

    for name, color in colors.items():
        left.plot(
            table.index, table[name] * 100, "o-", ms=4, lw=1.6, color=color, label=name
        )

    left.axhline(5, color="#6b7280", lw=1, ls="--")
    left.set_xscale("log")
    left.set_xticks(table.index, table.index)
    left.minorticks_off()
    left.set_xlabel("Number of strategies tried, none with any skill")
    left.set_title("False discoveries (%), 5% expected", loc="left", fontweight="bold")
    left.legend(frameon=False)

    pick = np.random.default_rng(0).choice(len(pbo.in_sample), 2500, replace=False)

    right.scatter(
        pbo.in_sample[pick] * YEAR,
        pbo.out_of_sample[pick] * YEAR,
        s=5,
        alpha=0.35,
        color="#2563eb",
        linewidths=0,
    )

    right.axhline(0, color="#6b7280", lw=0.8)
    right.set_xlabel("Sharpe ratio of the winner, in sample")

    right.set_title(
        "Same rule on the other half of the data (S&P 500)",
        loc="left",
        fontweight="bold",
    )

    for ax in (left, right):
        ax.grid(axis="y", color="#e5e7eb", lw=0.7)
        ax.set_axisbelow(True)

    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--out", default="results")
    parser.add_argument(
        "--runs", type=int, default=1000, help="simulations per setting"
    )

    args = parser.parse_args()
    out = Path(args.out)

    out.mkdir(parents=True, exist_ok=True)

    sizes = [2, 5, 10, 30, 100]
    noise = pd.DataFrame({n: simulate(n, 0.0, args.runs, seed=n) for n in sizes}).T
    power = pd.DataFrame(
        {s: simulate(30, s, args.runs, seed=int(100 * s)) for s in (0.5, 1.0, 1.5, 2.0)}
    ).T
    noise.index.name, power.index.name = "strategies", "true_sharpe"

    noise.to_csv(out / "false_discoveries.csv", float_format="%.4f")
    power.to_csv(out / "power.csv", float_format="%.4f")
    print("False discoveries, no skill\n" + noise.round(3).to_string(), "\n")
    print(
        "Detection, one skilled strategy among 30\n" + power.round(3).to_string(), "\n"
    )

    prices = load_index()
    returns = strategy_returns(prices)
    hold = prices.pct_change().reindex(returns.index)
    x = returns.to_numpy()
    ratios = pd.Series(inf.sharpe(x) * YEAR, index=returns.columns)
    best = ratios.idxmax()
    pbo = inf.probability_of_overfitting(x)
    against_cash = inf.data_snooping_test(x)
    against_index = inf.data_snooping_test(returns.sub(hold, axis=0).to_numpy())
    # Many rules are often out of the market. Scaling them to the volatility of the index turns
    # the test into a comparison of Sharpe ratios.
    scaled = returns * float(hold.std()) / returns.std()
    same_risk = inf.data_snooping_test(scaled.sub(hold, axis=0).to_numpy())
    wf = walk_forward(returns)
    trials = inf.effective_trials(x)
    hurdle = (
        inf.expected_maximum_sharpe(trials, float(np.var(inf.sharpe(x), ddof=1))) * YEAR
    )

    summary = pd.Series(
        {
            "Strategies tried": len(ratios),
            "Effective number of trials": trials,
            "Best Sharpe ratio": ratios.max(),
            "Median Sharpe ratio": ratios.median(),
            "Buy and hold Sharpe ratio": float(inf.sharpe(hold)) * YEAR,
            "Naive p-value of the best": 1 - inf.probabilistic_sharpe(returns[best]),
            "Sharpe ratio expected from luck": hurdle,
            "Deflated Sharpe ratio": inf.deflated_sharpe(x),
            "Probability of overfitting": pbo.probability,
            "Reality Check p-value, vs cash": against_cash.reality_check,
            "SPA p-value, vs cash": against_cash.spa,
            "Reality Check p-value, vs buy and hold": against_index.reality_check,
            "SPA p-value, vs buy and hold": against_index.spa,
            "Reality Check p-value, same volatility": same_risk.reality_check,
            "SPA p-value, same volatility": same_risk.spa,
            "Walk-forward Sharpe ratio": float(inf.sharpe(wf)) * YEAR,
            "Buy and hold, same years": float(inf.sharpe(hold.reindex(wf.index)))
            * YEAR,
        },
        name="value",
    )

    summary.to_csv(out / "sp500.csv", float_format="%.4f")
    ratios.sort_values(ascending=False).rename("sharpe").to_csv(
        out / "strategies.csv", float_format="%.4f"
    )
    print(
        f"S&P 500, {returns.index[0].date()} to {returns.index[-1].date()}, best rule: {best}"
    )
    print(summary.round(3).to_string())
    print(ratios.sort_values(ascending=False).head(5).round(3).to_string())
    plot(noise, pbo, out / "overfitting.png")


if __name__ == "__main__":
    main()
