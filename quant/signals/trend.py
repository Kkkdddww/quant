"""A 바구니 Trend 신호: EWMAC + Breakout → 정규화된 연속 forecast (-20 ~ +20).

모든 추정치(scalar, FDM)는 그 시점까지의 데이터만 사용한다 (look-ahead 금지).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- raw rules
def price_vol(px: pd.DataFrame, span: int) -> pd.DataFrame:
    """가격 단위 변동성: 일간 가격 변화의 EWMA 표준편차."""
    return px.diff().ewm(span=span, min_periods=span).std()


def ewmac_raw(px: pd.DataFrame, fast: int, slow: int, pvol: pd.DataFrame) -> pd.DataFrame:
    fast_ma = px.ewm(span=fast, min_periods=fast).mean()
    slow_ma = px.ewm(span=slow, min_periods=slow).mean()
    return (fast_ma - slow_ma) / pvol.replace(0.0, np.nan)


def breakout_raw(px: pd.DataFrame, lookback: int) -> pd.DataFrame:
    hi = px.rolling(lookback, min_periods=lookback).max()
    lo = px.rolling(lookback, min_periods=lookback).min()
    mid = (hi + lo) / 2.0
    pos = (px - mid) / (hi - lo).replace(0.0, np.nan)  # -0.5 ~ +0.5
    smooth = max(int(lookback / 4), 1)
    return pos.ewm(span=smooth, min_periods=smooth).mean()


def raw_rules(px: pd.DataFrame, sig_cfg: dict) -> dict[str, pd.DataFrame]:
    pvol = price_vol(px, sig_cfg["price_vol_span"])
    rules: dict[str, pd.DataFrame] = {}
    ratio = sig_cfg["ewmac_ratio"]
    for f in sig_cfg["ewmac_fast"]:
        rules[f"ewmac{f}_{f * ratio}"] = ewmac_raw(px, f, f * ratio, pvol)
    for lb in sig_cfg["breakout"]:
        rules[f"breakout{lb}"] = breakout_raw(px, lb)
    return rules


# ---------------------------------------------------------------- scaling
def forecast_scalar(raw: pd.DataFrame, target: float, min_days: int = 252) -> pd.Series:
    """모든 자산을 묶은 |raw|의 확장 윈도우 평균으로 scalar 추정. 하루 지연."""
    cs = raw.abs().mean(axis=1, skipna=True)          # 날짜별 횡단면 평균
    exp_mean = cs.expanding(min_periods=min_days).mean()
    return (target / exp_mean).shift(1)


def scaled_forecasts(rules: dict[str, pd.DataFrame], target: float, cap: float) -> dict[str, pd.DataFrame]:
    out = {}
    for name, raw in rules.items():
        sc = forecast_scalar(raw, target)
        out[name] = raw.mul(sc, axis=0).clip(-cap, cap)
    return out


# ---------------------------------------------------------------- diversification multipliers
def div_multiplier(corr: np.ndarray, w: np.ndarray, cap: float) -> float:
    c = np.nan_to_num(np.asarray(corr, dtype=float), nan=0.0)
    c = np.clip(c, 0.0, 1.0)                       # 음의 상관은 0으로 (보수적)
    np.fill_diagonal(c, 1.0)
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    var = float(w @ c @ w)
    return float(min(1.0 / np.sqrt(var), cap)) if var > 0 else 1.0


def yearly_schedule(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """각 연도의 마지막 거래일."""
    s = pd.Series(index, index=index)
    return list(s.groupby(index.year).max())


def fdm_series(forecasts: dict[str, pd.DataFrame], cap: float, min_rows: int = 252 * 3) -> pd.Series:
    """규칙 간 forecast 상관으로 FDM 추정. 연말마다 갱신(확장 윈도우), 다음 날부터 적용."""
    names = list(forecasts)
    index = next(iter(forecasts.values())).index
    stacked = pd.concat({n: f.stack(future_stack=True) for n, f in forecasts.items()}, axis=1)
    values = pd.Series(np.nan, index=index)
    for ye in yearly_schedule(index):
        sub = stacked[stacked.index.get_level_values(0) <= ye].dropna()
        if len(sub) < min_rows:
            continue
        fdm = div_multiplier(sub[names].corr().values, np.ones(len(names)), cap)
        nxt = index[index > ye]
        if len(nxt):
            values.loc[nxt[0]] = fdm
    return values.ffill().fillna(1.0)


# ---------------------------------------------------------------- combined
def instrument_age(px: pd.DataFrame) -> pd.DataFrame:
    return px.notna().cumsum()


def combined_forecast(px: pd.DataFrame, sig_cfg: dict, min_history: int) -> tuple[pd.DataFrame, dict]:
    rules = raw_rules(px, sig_cfg)
    fc = scaled_forecasts(rules, sig_cfg["forecast_target"], sig_cfg["forecast_cap"])
    fdm = fdm_series(fc, sig_cfg["fdm_cap"])
    stacked = np.stack([f.values for f in fc.values()])          # rules × T × N
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_fc = np.nanmean(stacked, axis=0)
    comb = pd.DataFrame(mean_fc, index=px.index, columns=px.columns)
    comb = comb.mul(fdm, axis=0).clip(-sig_cfg["forecast_cap"], sig_cfg["forecast_cap"])
    eligible = instrument_age(px) >= min_history
    comb = comb.where(eligible).fillna(0.0)
    return comb, {"rules": fc, "fdm": fdm}


# ---------------------------------------------------------------- v1 baseline signal (A0)
def sign_momentum_score(px: pd.DataFrame, lookbacks: list[int]) -> pd.DataFrame:
    """v1: mean(sign(r_k)), -1 ~ +1."""
    parts = [np.sign(px / px.shift(k) - 1.0) for k in lookbacks]
    return sum(parts) / len(parts)
