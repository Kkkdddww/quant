"""B-US 종목 선택: 상위 N 동일가중 + 순위 버퍼 + 하락장 비중 조절."""
from __future__ import annotations

import numpy as np
import pandas as pd


def eligible_mask(close: pd.DataFrame, volume: pd.DataFrame, member: pd.DataFrame, me: pd.DatetimeIndex,
                  min_price: float = 5.0, min_days: int = 252, liq_drop_pct: float = 0.10) -> pd.DataFrame:
    """월말 기준 투자 가능 종목: 그날 S&P500 구성종목, 가격 ≥ $5, 데이터 252일 이상, 거래대금 하위 10% 제외."""
    age = close.notna().cumsum()
    dv = (close * volume).rolling(60, min_periods=40).mean()
    m = member.reindex(index=me, columns=close.columns, fill_value=False)
    ok = m & (close.reindex(me) >= min_price) & (age.reindex(me) >= min_days) & dv.reindex(me).notna()
    dvm = dv.reindex(me).where(ok)
    cut = dvm.quantile(liq_drop_pct, axis=1)
    return ok & dvm.ge(cut, axis=0)


def select_top_n(score: pd.DataFrame, mask: pd.DataFrame, n: int, buffer_mult: float = 2.0) -> pd.DataFrame:
    """월말마다 점수 상위 n 종목. 기존 보유 종목은 순위가 n×buffer_mult 안이면 유지."""
    out = pd.DataFrame(False, index=score.index, columns=score.columns)
    held: set[str] = set()
    for d in score.index:
        s = score.loc[d].where(mask.loc[d]).dropna()
        if s.empty:
            out.loc[d] = False
            held = set()
            continue
        rank = s.rank(ascending=False)
        keep = {t for t in held if t in rank.index and rank[t] <= n * buffer_mult}
        need = n - len(keep)
        new = [t for t in rank.sort_values().index if t not in keep][:max(need, 0)]
        held = keep | set(new)
        out.loc[d, list(held)] = True
    return out


def monthly_targets(index: pd.DatetimeIndex, picks: pd.DataFrame, cash: str,
                    exposure: pd.Series | None = None, max_weight: float = 0.06) -> pd.DataFrame:
    """월말 행만 목표 비중을 채운다 (나머지는 NaN = 거래 없음)."""
    cols = list(picks.columns) + [cash]
    tgt = pd.DataFrame(np.nan, index=index, columns=cols)
    for d in picks.index:
        sel = picks.loc[d]
        k = int(sel.sum())
        w = pd.Series(0.0, index=picks.columns)
        if k > 0:
            w[sel] = min(1.0 / k, max_weight)
        e = float(exposure.loc[d]) if exposure is not None else 1.0
        w = w * e
        row = pd.concat([w, pd.Series({cash: 1.0 - w.sum()})])
        tgt.loc[d, row.index] = row.values
    return tgt
