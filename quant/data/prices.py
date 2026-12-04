"""가격 데이터: Yahoo Finance 수정주가(분배금·분할 반영) 다운로드, parquet 캐시, 품질 검사."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from quant.config import ROOT

log = logging.getLogger(__name__)


def _cache_path(cache_dir: str | Path, ticker: str) -> Path:
    p = Path(cache_dir)
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{ticker}.parquet"


def download_one(ticker: str, start: str) -> pd.Series:
    import yfinance as yf

    df = yf.download(ticker, start=start, auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError(f"no data for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance가 MultiIndex 컬럼을 줄 때
        close = close.iloc[:, 0]
    close = close.astype(float).dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.name = ticker
    return close


def load_prices(tickers: list[str], start: str, cache_dir: str | Path, refresh: bool = False) -> pd.DataFrame:
    """종목별로 캐시를 쓰고, 없으면 내려받는다. 반환: 날짜 × 종목 수정종가 (상장 전은 NaN)."""
    series = []
    for t in tickers:
        path = _cache_path(cache_dir, t)
        if path.exists() and not refresh:
            s = pd.read_parquet(path).iloc[:, 0]
        else:
            log.info("downloading %s", t)
            s = download_one(t, start)
            s.to_frame().to_parquet(path)
        s.name = t
        series.append(s)
    px = pd.concat(series, axis=1).sort_index()
    px = px[px.index >= pd.Timestamp(start)]
    # 상장 이후의 휴장 불일치만 메운다 (최대 5일). 상장 전 NaN은 유지.
    px = px.ffill(limit=5).where(px.bfill().notna())
    return px


def quality_report(px: pd.DataFrame, max_abs_daily: float = 0.25) -> pd.DataFrame:
    """종목별 시작일, 관측 수, 상장 후 결측, 극단 수익률 일수."""
    rows = []
    rets = px.pct_change(fill_method=None)
    for t in px.columns:
        s = px[t]
        first = s.first_valid_index()
        live = s.loc[first:] if first is not None else s.iloc[0:0]
        r = rets[t].loc[first:] if first is not None else rets[t].iloc[0:0]
        rows.append(
            {
                "ticker": t,
                "start": first.date() if first is not None else None,
                "end": live.last_valid_index().date() if len(live) else None,
                "obs": int(live.notna().sum()),
                "missing_after_start": int(live.isna().sum()),
                "extreme_days": int((r.abs() > max_abs_daily).sum()),
                "max_abs_ret": float(np.nanmax(np.abs(r.values))) if len(r) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def splice_cash(px: pd.DataFrame, cash: str, start: str, cache_dir: str | Path) -> pd.DataFrame:
    """현금 ETF 상장 전 기간을 13주 국채금리(^IRX)로 채운 합성 현금 지수로 이어 붙인다."""
    irx = load_prices(["^IRX"], start, cache_dir)["^IRX"].reindex(px.index).ffill()
    daily = (irx / 100.0 / 252.0).fillna(0.0)
    synth = (1.0 + daily).cumprod()
    real = px[cash]
    first = real.first_valid_index()
    out = px.copy()
    if first is None:
        out[cash] = synth
        return out
    scale = real.loc[first] / synth.loc[first]
    out[cash] = real.where(real.index >= first, synth * scale)
    return out


def load_stock_panel(tickers: list[str], start: str, cache_dir: str | Path, refresh: bool = False,
                     chunk: int = 80) -> tuple[pd.DataFrame, pd.DataFrame]:
    """다수 종목의 수정종가·거래량을 한 번에 받아 parquet 하나로 캐시. 반환 (close, volume)."""
    import yfinance as yf

    base = Path(cache_dir)
    if not base.is_absolute():
        base = ROOT / base
    base.mkdir(parents=True, exist_ok=True)
    cpath, vpath = base / "stocks_close.parquet", base / "stocks_volume.parquet"
    if cpath.exists() and vpath.exists() and not refresh:
        close, vol = pd.read_parquet(cpath), pd.read_parquet(vpath)
        missing = [t for t in tickers if t not in close.columns]
        if not missing:
            return close[tickers], vol[tickers]
        todo = missing
    else:
        close, vol, todo = pd.DataFrame(), pd.DataFrame(), list(tickers)
    parts_c, parts_v = [close], [vol]
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        df = yf.download(batch, start=start, auto_adjust=True, progress=False, threads=True, group_by="column")
        if df is None or df.empty:
            continue
        c = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].set_axis(batch, axis=1)
        v = df["Volume"] if isinstance(df.columns, pd.MultiIndex) else df[["Volume"]].set_axis(batch, axis=1)
        parts_c.append(c.reindex(columns=batch))
        parts_v.append(v.reindex(columns=batch))
        log.info("downloaded %d/%d", min(i + chunk, len(todo)), len(todo))
    close = pd.concat([p for p in parts_c if not p.empty], axis=1)
    vol = pd.concat([p for p in parts_v if not p.empty], axis=1)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    vol.index = pd.to_datetime(vol.index).tz_localize(None)
    close = close.loc[:, ~close.columns.duplicated()].sort_index()
    vol = vol.loc[:, ~vol.columns.duplicated()].sort_index()
    close.to_parquet(cpath)
    vol.to_parquet(vpath)
    return close.reindex(columns=tickers), vol.reindex(columns=tickers)
