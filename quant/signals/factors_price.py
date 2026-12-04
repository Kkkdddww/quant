"""B-US 가격 기반 팩터. 모든 값은 계산 시점까지의 데이터만 사용한다.

- MOM   : 12-1개월 수익률
- RMOM  : 잔차 모멘텀 (Blitz, Huij, Martens 2011). 36개월 시장 회귀의 잔차로 12-1개월 합 / 잔차 표준편차
- BETA  : 252일 베타, 1 쪽으로 축소 (0.67·β + 0.33)
- IVOL  : 252일 고유변동성 (시장 회귀 잔차 표준편차)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().values)


def momentum_12_1(close: pd.DataFrame, me: pd.DatetimeIndex) -> pd.DataFrame:
    c = close.reindex(close.index)  # daily
    p_lag1 = c.shift(21)
    p_lag12 = c.shift(252)
    mom = p_lag1 / p_lag12 - 1.0
    return mom.reindex(me)


def rolling_beta_ivol(rets: pd.DataFrame, mkt: pd.Series, window: int = 252) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = mkt.reindex(rets.index)
    mp = window // 2
    mean_x = rets.rolling(window, min_periods=mp).mean()
    mean_m = m.rolling(window, min_periods=mp).mean()
    mean_xm = rets.mul(m, axis=0).rolling(window, min_periods=mp).mean()
    var_m = m.rolling(window, min_periods=mp).var(ddof=0)
    var_x = rets.rolling(window, min_periods=mp).var(ddof=0)
    cov = mean_xm.sub(mean_x.mul(mean_m, axis=0))
    beta = cov.div(var_m, axis=0)
    ivar = var_x - beta.pow(2).mul(var_m, axis=0)
    ivol = np.sqrt(ivar.clip(lower=0.0)) * np.sqrt(252)
    return beta, ivol


def residual_momentum(close: pd.DataFrame, mkt_close: pd.Series, me: pd.DatetimeIndex,
                      window: int = 36) -> pd.DataFrame:
    mc = close.reindex(me)
    mr = mc.pct_change(fill_method=None)
    mm = mkt_close.reindex(me).pct_change(fill_method=None)
    out = pd.DataFrame(np.nan, index=me, columns=close.columns)
    R = mr.values
    M = mm.values
    for i in range(window, len(me)):
        y = R[i - window + 1: i + 1]              # window × N
        x = M[i - window + 1: i + 1]
        ok = np.isfinite(y) & np.isfinite(x)[:, None]
        n = ok.sum(0)
        xm = np.where(ok, x[:, None], np.nan)
        ym = np.where(ok, y, np.nan)
        with np.errstate(all="ignore"):
            mx = np.nanmean(xm, 0)
            my = np.nanmean(ym, 0)
            b = np.nansum((xm - mx) * (ym - my), 0) / np.nansum((xm - mx) ** 2, 0)
            a = my - b * mx
            e = ym - (a + b * xm)
            e_mom = np.nansum(e[-12:-1], 0)           # 12-1개월
            sd = np.nanstd(e, 0, ddof=1)
            val = e_mom / sd
        val[n < 24] = np.nan
        out.iloc[i] = val
    return out


def zscore_rank(x: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """대상 종목 안에서 순위 → 표준정규 근사 점수. 극단값 영향 제거."""
    v = x.where(mask)
    r = v.rank(axis=1, pct=True)
    n = v.notna().sum(axis=1)
    # (rank - 0.5/n) 를 표준화
    z = r.sub(0.5 / n.replace(0, np.nan), axis=0)
    mu = z.mean(axis=1)
    sd = z.std(axis=1)
    return z.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
