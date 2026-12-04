"""내부자 매수 신호 (Cohen, Malloy, Pomorski 2012).

routine: 직전 3개 연도 각각의 같은 달에 거래 기록이 있는 내부자.
opportunistic: 직전 3개 연도에 거래 기록은 있으나 routine이 아닌 내부자.
기록이 부족하면 'unclassified'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def classify_insiders(trades: pd.DataFrame) -> pd.Series:
    """각 거래 행의 내부자 유형: 'routine' / 'opportunistic' / 'unclassified'."""
    y = trades["trans_date"].dt.year.values
    m = trades["trans_date"].dt.month.values
    owner = trades["owner_cik"].astype(str).values
    month_set = set(zip(owner, y, m))
    year_set = set(zip(owner, y))
    out = np.empty(len(trades), dtype=object)
    for i in range(len(trades)):
        o, yy, mm = owner[i], y[i], m[i]
        hist = any((o, yy - k) in year_set for k in (1, 2, 3))
        if not hist:
            out[i] = "unclassified"
        elif all((o, yy - k, mm) in month_set for k in (1, 2, 3)):
            out[i] = "routine"
        else:
            out[i] = "opportunistic"
    return pd.Series(out, index=trades.index)


def monthly_signal(trades: pd.DataFrame, me: pd.DatetimeIndex, adv: pd.DataFrame, kind: str,
                   lookback_days: int = 91) -> tuple[pd.DataFrame, pd.DataFrame]:
    """월말 d 기준, 공시일이 (d - lookback, d] 인 매수로 종목별 강도(매수금액 / 60일 평균 거래대금)와 매수자 수.

    kind: 'opportunistic' (I1), 'all' (I2), 'cluster' (I3: 서로 다른 매수자 2명 이상)
    """
    buys = trades[trades["code"] == "P"].copy()
    if kind == "opportunistic":
        buys = buys[buys["insider_type"] == "opportunistic"]
    cols = adv.columns
    strength = pd.DataFrame(0.0, index=me, columns=cols)
    n_buyers = pd.DataFrame(0, index=me, columns=cols)
    fd = buys["filing_date"].values
    for d in me:
        lo = d - pd.Timedelta(days=lookback_days)
        win = buys[(fd > np.datetime64(lo)) & (fd <= np.datetime64(d))]
        if win.empty:
            continue
        g = win.groupby("ticker").agg(value=("value", "sum"), n=("owner_cik", "nunique"))
        g = g[g.index.isin(cols)]
        if g.empty:
            continue
        a = adv.loc[d, g.index].replace(0, np.nan)
        strength.loc[d, g.index] = (g["value"] / a).fillna(0.0).values
        n_buyers.loc[d, g.index] = g["n"].values
    if kind == "cluster":
        strength = strength.where(n_buyers >= 2, 0.0)
    return strength, n_buyers


def slot_targets(index: pd.DatetimeIndex, strength: pd.DataFrame, mask: pd.DataFrame, core: str, cash: str,
                 max_names: int = 30) -> pd.DataFrame:
    """신호 종목마다 1/max_names 씩, 나머지는 core(SPY). 월말 행만 채운다."""
    cols = list(strength.columns) + [core, cash]
    tgt = pd.DataFrame(np.nan, index=index, columns=cols)
    slot = 1.0 / max_names
    for d in strength.index:
        s = strength.loc[d].where(mask.loc[d].reindex(strength.columns, fill_value=False)).dropna()
        s = s[s > 0].sort_values(ascending=False).head(max_names)
        row = pd.Series(0.0, index=cols)
        row[s.index] = slot
        row[core] = 1.0 - slot * len(s)
        tgt.loc[d] = row.values
    return tgt
