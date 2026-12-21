"""S&P 500 closes, downloaded on first use and not redistributed here."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/skfolio/skfolio/main/"
    "src/skfolio/datasets/data/sp500_index.csv.gz"
)


def load_index(cache_dir: str | Path = "data") -> pd.Series:
    """Daily closes of the S&P 500 price index, 1990 to 2022."""

    path = Path(cache_dir) / "spx.csv.gz"

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)

    prices = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]

    if (
        prices.isna().any()
        or (prices <= 0).any()
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("unexpected content in the downloaded data")

    return prices
