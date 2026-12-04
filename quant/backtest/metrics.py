"""성과 지표, Deflated Sharpe Ratio, 세후 근사."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cagr(r: pd.Series, periods: int = 252) -> float:
    if len(r) < 2:
        return np.nan
    growth = float((1 + r).prod())
    years = len(r) / periods
    return growth ** (1 / years) - 1


def max_drawdown(r: pd.Series) -> tuple[float, int]:
    nav = (1 + r).cumprod()
    peak = nav.cummax()
    dd = nav / peak - 1
    # 가장 긴 수면 아래 기간(거래일)
    under = dd < 0
    longest = cur = 0
    for u in under.values:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return float(dd.min()), int(longest)


def drawdown_series(r: pd.Series) -> pd.Series:
    nav = (1 + r).cumprod()
    return nav / nav.cummax() - 1


def sharpe(r: pd.Series, rf: pd.Series | None = None, periods: int = 252) -> float:
    ex = r - (rf.reindex(r.index).fillna(0.0) if rf is not None else 0.0)
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(periods)) if sd > 0 else np.nan


def sortino(r: pd.Series, rf: pd.Series | None = None, periods: int = 252) -> float:
    ex = r - (rf.reindex(r.index).fillna(0.0) if rf is not None else 0.0)
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / down * np.sqrt(periods)) if down > 0 else np.nan


def yearly_returns(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def summary(
    r: pd.Series,
    rf: pd.Series | None = None,
    turnover: pd.Series | None = None,
    gross: pd.Series | None = None,
    periods: int = 252,
) -> dict:
    mdd, dd_len = max_drawdown(r)
    yr = yearly_returns(r)
    out = {
        "start": r.index[0].date(),
        "end": r.index[-1].date(),
        "CAGR": cagr(r, periods),
        "Vol": float(r.std() * np.sqrt(periods)),
        "Sharpe": sharpe(r, rf, periods),
        "Sortino": sortino(r, rf, periods),
        "MDD": mdd,
        "MDD_days": dd_len,
        "Worst_year": float(yr.min()),
        "Best_year": float(yr.max()),
        "Pct_pos_years": float((yr > 0).mean()),
        "Skew": float(stats.skew(r)),
        "Kurt": float(stats.kurtosis(r, fisher=False)),
    }
    if turnover is not None:
        out["Turnover_yr"] = float(turnover.sum() / (len(r) / periods))
    if gross is not None:
        out["Avg_gross"] = float(gross.mean())
    return out


def period_return(r: pd.Series, start: str, end: str) -> float:
    sub = r.loc[start:end]
    return float((1 + sub).prod() - 1) if len(sub) else np.nan


# ------------------------------------------------------------ Deflated Sharpe Ratio
def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Bailey & López de Prado (2014): N회 시도 중 최대 Sharpe의 기대값 (귀무가설: 진짜 SR = 0)."""
    if n_trials < 2:
        return 0.0
    g = 0.5772156649
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1 - g) * z1 + g * z2))


def deflated_sharpe(r: pd.Series, trial_srs: list[float], rf: pd.Series | None = None) -> dict:
    """r: 평가 대상 일간 수익률. trial_srs: 모든 시도의 (일간, 비연율) Sharpe.

    반환 DSR = P(진짜 SR > 시도 횟수를 감안한 기대 최대 SR).
    """
    ex = r - (rf.reindex(r.index).fillna(0.0) if rf is not None else 0.0)
    sr = float(ex.mean() / ex.std())
    t = len(ex)
    skew = float(stats.skew(ex))
    kurt = float(stats.kurtosis(ex, fisher=False))
    n = len(trial_srs)
    var_sr = float(np.var(trial_srs, ddof=1)) if n > 1 else 0.0
    sr0 = expected_max_sharpe(n, var_sr)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    z = (sr - sr0) * np.sqrt(t - 1) / denom
    psr0 = (sr - 0.0) * np.sqrt(t - 1) / denom
    return {
        "n_trials": n,
        "SR_daily": sr,
        "SR0_daily": sr0,
        "DSR": float(stats.norm.cdf(z)),
        "PSR_vs_0": float(stats.norm.cdf(psr0)),
    }


def daily_sharpe(r: pd.Series, rf: pd.Series | None = None) -> float:
    ex = r - (rf.reindex(r.index).fillna(0.0) if rf is not None else 0.0)
    return float(ex.mean() / ex.std())


# ------------------------------------------------------------ 세후 근사
def after_tax_returns(r: pd.Series, capital: float, exemption: float, rate: float) -> pd.Series:
    """연말에 (연간 수익 − 공제) × 세율을 차감하는 보수적 근사.

    실제는 실현 손익 기준이지만, 매년 전부 실현한다고 가정해 세금을 크게 잡는다.
    자본은 매년 초 capital × NAV로 가정.
    """
    out = r.copy()
    nav = capital
    for _, grp in r.groupby(r.index.year):
        gain = nav * (float((1 + grp).prod()) - 1)
        tax = max(gain - exemption, 0.0) * rate
        end_nav = nav + gain - tax
        last = grp.index[-1]
        pre_last = nav * float((1 + grp.iloc[:-1]).prod())
        out.loc[last] = end_nav / pre_last - 1 if pre_last > 0 else grp.iloc[-1]
        nav = end_nav
    return out
