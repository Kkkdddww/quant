"""시점 기준(point-in-time) S&P500 구성종목.

출처: github.com/fja05680/sp500 의 "S&P 500 Historical Components & Changes (Updated).csv"
(날짜별 구성종목 목록, 1996~). 한계: Yahoo는 상장폐지 종목 가격이 거의 없어 생존편향이 남는다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant.config import ROOT

SRC_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
CACHE = ROOT / "data" / "cache" / "universe" / "sp500_hist.csv"


def load_membership_changes(path: Path = CACHE) -> pd.Series:
    """날짜 → 구성종목 집합 (변경이 있었던 날짜만)."""
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SRC_URL, path)
    df = pd.read_csv(path, parse_dates=["date"])
    s = df.set_index("date")["tickers"].map(lambda x: frozenset(t.strip() for t in str(x).split(",") if t.strip()))
    return s.sort_index()


def yahoo_symbol(t: str) -> str:
    return t.replace(".", "-")


def membership_matrix(index: pd.DatetimeIndex, changes: pd.Series | None = None) -> pd.DataFrame:
    """거래일 × 종목 bool 행렬. 각 거래일에 S&P500 구성종목이었는지."""
    changes = load_membership_changes() if changes is None else changes
    all_t = sorted({yahoo_symbol(t) for s in changes for t in s})
    snap = changes.reindex(changes.index.union(index)).ffill().reindex(index)
    rows = [[yahoo_symbol(t) for t in (s if isinstance(s, frozenset) else frozenset())] for s in snap]
    col_pos = {t: i for i, t in enumerate(all_t)}
    arr = np.zeros((len(index), len(all_t)), dtype=bool)
    for i, members in enumerate(rows):
        for t in members:
            arr[i, col_pos[t]] = True
    return pd.DataFrame(arr, index=index, columns=all_t)


def all_tickers(changes: pd.Series | None = None, since: str = "2000-01-01") -> list[str]:
    changes = load_membership_changes() if changes is None else changes
    changes = changes[changes.index >= pd.Timestamp(since) - pd.Timedelta(days=400)]
    return sorted({yahoo_symbol(t) for s in changes for t in s})
