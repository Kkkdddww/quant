"""일 단위 백테스트 엔진.

타이밍: t일 종가로 결정한 목표 비중은 t+1일 종가에 체결된다 (1일 지연).
targets의 행이 전부 NaN이면 그날은 거래하지 않는다(보유 비중이 수익률에 따라 흘러감).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    nav: pd.Series            # 순자산 (시작 = 1.0)
    returns: pd.Series        # 일간 수익률 (비용 차감 후)
    weights: pd.DataFrame     # 체결 직후 비중
    turnover: pd.Series       # 일간 편도 거래 비중 합계 (현금 제외)
    costs: pd.Series          # 일간 비용 (NAV 대비)
    cash: str

    @property
    def gross(self) -> pd.Series:
        return self.weights.drop(columns=[self.cash]).sum(axis=1)


def run_backtest(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    cost_one_way: float,
    cash: str,
    bands: pd.DataFrame | None = None,
    max_gross: float = 1.0,
    start: str | pd.Timestamp | None = None,
    capital: float | None = None,
) -> BacktestResult:
    """capital(달러)을 주면 위험자산을 정수 주식 수로만 보유한다 (현실의 최소 거래 단위)."""
    cols = list(targets.columns)
    if cash not in cols:
        raise ValueError("targets must include the cash column")
    px = prices.reindex(index=targets.index, columns=cols)
    rets = px.pct_change(fill_method=None).fillna(0.0).values
    pxv = px.ffill().values
    live = px.notna().values
    tgt = targets.values
    has_tgt = ~np.all(np.isnan(tgt), axis=1)
    bnd = bands.reindex(index=targets.index, columns=cols).fillna(0.0).values if bands is not None else None
    ci = cols.index(cash)
    risky = np.array([i != ci for i in range(len(cols))])

    idx = targets.index
    first = int(np.argmax(has_tgt))
    if start is not None:
        first = max(first, int(idx.searchsorted(pd.Timestamp(start))))
    n, k = len(idx), len(cols)

    h = np.zeros(k)
    h[ci] = 1.0
    nav_arr = np.full(n, np.nan)
    w_arr = np.full((n, k), np.nan)
    to_arr = np.zeros(n)
    cost_arr = np.zeros(n)
    nav_arr[first] = 1.0
    w_arr[first] = h

    for t in range(first + 1, n):
        h = h * (1.0 + rets[t])
        nav = h.sum()
        if has_tgt[t - 1]:
            cw = h / nav
            tw = np.nan_to_num(tgt[t - 1])
            tw = np.where(live[t], tw, 0.0)
            new = tw.copy()
            if bnd is not None:
                b = bnd[t - 1]
                lo = np.maximum(tw - b, 0.0)
                hi = tw + b
                new[risky] = np.clip(cw[risky], lo[risky], hi[risky])
            new = np.where(live[t] | ~risky, new, 0.0)
            g = new[risky].sum()
            if g > max_gross:
                new[risky] *= max_gross / g
            if capital is not None:
                new = _to_whole_shares(new, cw, nav * capital, pxv[t], risky)
            new[ci] = 1.0 - new[risky].sum()
            trade = np.abs(new[risky] - cw[risky]).sum()
            cost = trade * cost_one_way
            to_arr[t] = trade
            cost_arr[t] = cost
            nav = nav * (1.0 - cost)
            h = new * nav
        nav_arr[t] = h.sum()
        w_arr[t] = h / h.sum()

    nav_s = pd.Series(nav_arr, index=idx).iloc[first:]
    return BacktestResult(
        nav=nav_s,
        returns=nav_s.pct_change().fillna(0.0),
        weights=pd.DataFrame(w_arr, index=idx, columns=cols).iloc[first:],
        turnover=pd.Series(to_arr, index=idx).iloc[first:],
        costs=pd.Series(cost_arr, index=idx).iloc[first:],
        cash=cash,
    )


def _to_whole_shares(new: np.ndarray, cw: np.ndarray, value: float, prices: np.ndarray, risky: np.ndarray) -> np.ndarray:
    """목표 비중을 정수 주식 수로 바꾼다. 주식 수가 그대로면 거래하지 않는다. 현금이 모자라면 내림."""
    out = new.copy()
    p = np.where(np.isfinite(prices) & (prices > 0), prices, np.nan)
    cur_sh = np.where(risky, cw * value / p, 0.0)
    cur_sh = np.nan_to_num(np.round(cur_sh))
    exact = np.nan_to_num(new * value / p)
    tgt_sh = np.where(risky, np.round(exact), 0.0)
    if np.nansum(tgt_sh * np.nan_to_num(p)) > value:
        tgt_sh = np.where(risky, np.floor(exact), 0.0)
    # 1주 미만의 차이는 거래하지 않는다 (반올림 경계에서 매일 사고파는 것 방지)
    keep = (np.abs(exact - cur_sh) < 1.0) | (tgt_sh == cur_sh)
    w_sh = tgt_sh * np.nan_to_num(p) / value
    out[risky] = np.where(keep[risky], cw[risky], w_sh[risky])
    if out[risky].sum() > 1.0 + 1e-12:          # 현금 부족: 새로 사는 종목은 내림
        w_fl = np.floor(exact) * np.nan_to_num(p) / value
        out[risky] = np.where(keep[risky], cw[risky], w_fl[risky])
    s = out[risky].sum()
    if s > 1.0:                                  # 그래도 부족하면 비례 축소 (드묾)
        out[risky] /= s
    return out
