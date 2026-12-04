"""A 바구니 비중 계산: 변동성 목표 + 자산군 위험 배분 + IDM + 인버스 옵션 + 상한."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.signals.trend import div_multiplier, instrument_age, yearly_schedule


def ewma_vol(px: pd.DataFrame, span: int, floor: float, periods: int) -> pd.DataFrame:
    r = px.pct_change(fill_method=None)
    return (r.ewm(span=span, min_periods=span).std() * np.sqrt(periods)).clip(lower=floor)


def instrument_weights(
    px: pd.DataFrame, cls_of: dict[str, str], budgets: dict[str, float], min_history: int
) -> pd.DataFrame:
    """날짜별 자산 위험 배분. 편입된 자산만 대상, 비어 있는 자산군의 몫은 나머지에 비례 재분배."""
    eligible = (instrument_age(px) >= min_history) & px.notna()
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    for cls, budget in budgets.items():
        cols = [c for c in px.columns if cls_of.get(c) == cls]
        if not cols:
            continue
        n = eligible[cols].sum(axis=1).replace(0, np.nan)
        w[cols] = eligible[cols].astype(float).mul(budget / n, axis=0).fillna(0.0)
    total = w.sum(axis=1).replace(0.0, np.nan)
    return w.div(total, axis=0).fillna(0.0)


def idm_series(px: pd.DataFrame, inst_w: pd.DataFrame, cap: float, min_weeks: int = 104) -> pd.Series:
    """자산 간 주간 수익률 상관으로 IDM 추정. 연말 갱신, 확장 윈도우."""
    weekly = px.resample("W-FRI").last().pct_change(fill_method=None)
    index = px.index
    values = pd.Series(np.nan, index=index)
    for ye in yearly_schedule(index):
        w = inst_w.loc[ye]
        cols = list(w[w > 0].index)
        if len(cols) < 2:
            continue
        sub = weekly.loc[:ye, cols]
        if sub.dropna(how="all").shape[0] < min_weeks:
            continue
        corr = sub.corr(min_periods=52).values
        idm = div_multiplier(corr, w[cols].values, cap)
        nxt = index[index > ye]
        if len(nxt):
            values.loc[nxt[0]] = idm
    return values.ffill().fillna(1.0)


def trend_targets(
    px: pd.DataFrame,
    forecast: pd.DataFrame,
    cls_of: dict[str, str],
    budgets: dict[str, float],
    sizing: dict,
    min_history: int,
    periods: int,
    cash: str,
    inverse: dict[str, str] | None = None,
    all_px: pd.DataFrame | None = None,
    lever_2x: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """목표 비중(날짜 × 종목, 현금 포함)과 no-trade band 폭을 반환.

    px: 기초 22개 자산 가격. all_px: 인버스·현금까지 포함한 가격(인버스 상장 여부 확인용).
    """
    vol = ewma_vol(px, sizing["vol_span"], sizing["vol_floor"], periods)
    iw = instrument_weights(px, cls_of, budgets, min_history)
    idm = idm_series(px, iw, sizing["idm_cap"])
    tau = sizing["target_vol"]

    base = iw.mul(idm, axis=0) * tau / vol            # forecast = 10일 때의 비중
    base = base.where(iw > 0).fillna(0.0)
    raw_w = (forecast / 10.0) * base

    cols = list(px.columns)
    inv_cols: list[str] = []
    if inverse:
        inv_cols = [v for v in inverse.values() if all_px is not None and v in all_px.columns]
    lev_cols: list[str] = []
    if lever_2x:
        lev_cols = [v for v in lever_2x.values() if all_px is not None and v in all_px.columns]
    out_cols = cols + inv_cols + lev_cols + [cash]
    w = pd.DataFrame(0.0, index=px.index, columns=out_cols)
    band = pd.DataFrame(0.0, index=px.index, columns=out_cols)

    w[cols] = raw_w.clip(lower=0.0)
    band[cols] = base * sizing["buffer"]
    if inverse:
        for under, inv in inverse.items():
            if inv not in inv_cols or under not in cols:
                continue
            inv_live = all_px[inv].notna()
            short = (-raw_w[under]).clip(lower=0.0).where(inv_live, 0.0)
            w[inv] = short
            band[inv] = band[under]

    risky = cols + inv_cols + lev_cols
    w[risky] = w[risky].clip(upper=sizing["max_weight"])   # 노출 기준 상한 (2배 치환 전)
    if lever_2x:
        # 2배 ETF가 상장돼 있으면 노출을 그대로 두고 자본은 절반만 쓴다
        for under, lev in lever_2x.items():
            if lev not in lev_cols or under not in cols:
                continue
            live = all_px[lev].notna() & (all_px[lev].notna().cumsum() >= 2)
            w[lev] = (w[under] / 2.0).where(live, 0.0)
            band[lev] = (band[under] / 2.0).where(live, 0.0)
            w[under] = w[under].where(~live, 0.0)
            band[under] = band[under].where(~live, 0.0)
    gross = w[risky].sum(axis=1)
    scale = (sizing["max_gross"] / gross).clip(upper=1.0).fillna(1.0)
    w[risky] = w[risky].mul(scale, axis=0)
    band[risky] = band[risky].mul(scale, axis=0)
    w[cash] = 1.0 - w[risky].sum(axis=1)

    diag = {"vol": vol, "inst_w": iw, "idm": idm, "base": base}
    return w, band, diag


def v1_targets(
    px: pd.DataFrame,
    score: pd.DataFrame,
    cash: str,
    target_vol: float,
    max_weight: float,
    min_history: int,
    periods: int,
) -> pd.DataFrame:
    """A0 (v1 방식): 월말에만 목표 계산, 나머지 날은 NaN(거래 없음)."""
    rets = px.pct_change(fill_method=None)
    vol = rets.rolling(60, min_periods=60).std() * np.sqrt(periods)
    eligible = (instrument_age(px) >= min_history)
    month_end = px.index.to_series().groupby([px.index.year, px.index.month]).max().values
    out = pd.DataFrame(np.nan, index=px.index, columns=list(px.columns) + [cash])
    for d in month_end:
        pos = score.loc[d].clip(lower=0.0).where(eligible.loc[d], 0.0).fillna(0.0)
        raw = (pos / vol.loc[d]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        w = pd.Series(0.0, index=px.columns)
        if raw.sum() > 0:
            w = raw / raw.sum()
            names = list(w[w > 0].index)
            cov = rets.loc[:d, names].tail(126).cov().values * periods
            sv = float(np.sqrt(max(w[names].values @ cov @ w[names].values, 1e-12)))
            w = w * min(target_vol / sv, 1.0)
            w = w.clip(upper=max_weight)
        out.loc[d, px.columns] = w.values
        out.loc[d, cash] = 1.0 - w.sum()
    return out


def static_targets(index: pd.DatetimeIndex, weights: dict[str, float], monthly: bool = True) -> pd.DataFrame:
    """벤치마크용 고정 비중 (월말 리밸런싱)."""
    out = pd.DataFrame(np.nan, index=index, columns=list(weights))
    s = index.to_series()
    days = s.groupby([index.year, index.month]).max().values if monthly else index
    for d in days:
        out.loc[d] = list(weights.values())
    return out
