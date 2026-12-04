"""B-US 1차 실험 (사양서 B-6): 가격 기반 팩터, S&P500 시점 기준 구성종목 → reports/b_us/.

    python3 scripts/run_b_backtest.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.disable(logging.CRITICAL)

from quant.backtest import metrics as M  # noqa: E402
from quant.backtest.engine import run_backtest  # noqa: E402
from quant.config import ROOT, load_config, trend_universe  # noqa: E402
from quant.data.prices import load_prices, load_stock_panel, splice_cash  # noqa: E402
from quant.data.universe import all_tickers, load_membership_changes, membership_matrix  # noqa: E402
from quant.portfolio.stock_select import eligible_mask, monthly_targets, select_top_n  # noqa: E402
from quant.signals import factors_price as F  # noqa: E402
from quant.signals.trend import combined_forecast  # noqa: E402

EVAL_START = "2005-01-01"
N = 30
CRISES = {
    "GFC 2007-10~2009-03": ("2007-10-09", "2009-03-09"),
    "COVID 2020-02~03": ("2020-02-19", "2020-03-23"),
    "2022 금리 급등": ("2022-01-01", "2022-12-31"),
}


def main() -> None:
    cfg = load_config()
    out = ROOT / "reports" / "b_us"
    out.mkdir(parents=True, exist_ok=True)
    cash = cfg["trend"]["cash"]

    # ---- 데이터
    ch = load_membership_changes()
    tickers = all_tickers(ch, "2000-01-01")
    close, vol = load_stock_panel(tickers, "1999-01-01", cfg["data"]["cache_dir"])
    keep = close.columns[close.notna().any()]
    close, vol = close[keep], vol[keep]
    etf_t, _, _ = trend_universe(cfg)
    etf = load_prices(etf_t + [cash], cfg["data"]["start"], cfg["data"]["cache_dir"])
    etf = splice_cash(etf, cash, cfg["data"]["start"], cfg["data"]["cache_dir"])
    idx = close.index.intersection(etf.index)
    close, vol, etf = close.loc[idx], vol.loc[idx], etf.loc[idx]
    spy = etf["SPY"]
    rf = etf[cash].pct_change(fill_method=None).fillna(0.0)

    member = membership_matrix(idx, ch).reindex(columns=close.columns, fill_value=False)
    coverage = ((member & close.notna()).sum(axis=1) / member.sum(axis=1)).resample("YE").mean()

    me = F.month_ends(idx)
    me = me[me >= pd.Timestamp("2003-01-01")]
    mask = eligible_mask(close, vol, member, me)

    # ---- 팩터
    rets = close.pct_change(fill_method=None)
    mret = spy.pct_change(fill_method=None)
    mom = F.momentum_12_1(close, me)
    rmom = F.residual_momentum(close, spy, me)
    beta, ivol = F.rolling_beta_ivol(rets, mret)
    beta_s = (0.67 * beta + 0.33).reindex(me)
    ivol_m = ivol.reindex(me)

    z = {
        "mom": F.zscore_rank(mom, mask),
        "rmom": F.zscore_rank(rmom, mask),
        "lowbeta": F.zscore_rank(-beta_s, mask),
        "lowivol": F.zscore_rank(-ivol_m, mask),
    }
    g_mom = pd.concat([z["mom"], z["rmom"]]).groupby(level=0).mean()
    g_low = pd.concat([z["lowbeta"], z["lowivol"]]).groupby(level=0).mean()
    comp = pd.concat([g_mom, g_low]).groupby(level=0).mean()
    mask_s = mask & comp.notna()

    # ---- 하락장 조절: A 바구니 방식의 SPY forecast
    fc, _ = combined_forecast(etf[etf_t], cfg["trend"]["signals"], cfg["trend"]["min_history"])
    expo = (0.5 + 0.5 * (fc["SPY"] / 10.0).clip(0, 1)).reindex(me)

    prices = pd.concat([close, etf[[cash]]], axis=1)
    cost = cfg["costs"]["stock_one_way"]

    def run(score: pd.DataFrame, use_regime: bool):
        picks = select_top_n(score, mask_s & score.notna(), N)
        tgt = monthly_targets(idx, picks, cash, expo if use_regime else None)
        return run_backtest(prices, tgt, cost, cash), picks

    results, picks_main = {}, None
    results["B1 종합 + 하락장 조절 (본안)"], picks_main = run(comp, True)
    results["B2 종합, 조절 없음"], _ = run(comp, False)
    results["B3 Momentum만"], _ = run(g_mom, True)
    results["B4 Low risk만"], _ = run(g_low, True)

    # B0: 투자 가능 종목 전체 동일가중
    ew = pd.DataFrame(np.nan, index=idx, columns=list(close.columns) + [cash])
    for d in me:
        sel = mask_s.loc[d]
        k = int(sel.sum())
        if k:
            w = sel.astype(float) / k
            ew.loc[d, close.columns] = w.values
            ew.loc[d, cash] = 0.0
    results["B0 전체 동일가중"] = run_backtest(prices, ew, cost, cash)
    bm = pd.DataFrame(np.nan, index=idx, columns=["SPY", cash])
    bm.loc[me] = [1.0, 0.0]
    results["BM SPY"] = run_backtest(pd.concat([etf[["SPY"]], etf[[cash]]], axis=1), bm, 0.0025, cash)

    # ---- 지표
    oos = cfg["evaluation"]["oos_start"]
    rows, rows_oos = {}, {}
    for k, res in results.items():
        r = res.returns.loc[EVAL_START:]
        rows[k] = M.summary(r, rf, res.turnover.loc[EVAL_START:], res.gross.loc[EVAL_START:])
        rows_oos[k] = M.summary(r.loc[oos:], rf)
        for c, (a, b) in CRISES.items():
            rows[k][c] = M.period_return(res.returns, a, b)
        rows[k]["Corr_SPY"] = float(r.corr(results["BM SPY"].returns.loc[EVAL_START:]))
    full = pd.DataFrame(rows).T
    oos_df = pd.DataFrame(rows_oos).T
    trials = [k for k in results if k.startswith(("B1", "B2", "B3", "B4"))]
    dsr = {k: {"full": M.deflated_sharpe(results[k].returns.loc[EVAL_START:],
                                         [M.daily_sharpe(results[t].returns.loc[EVAL_START:], rf) for t in trials], rf)["DSR"],
               "oos": M.deflated_sharpe(results[k].returns.loc[oos:],
                                        [M.daily_sharpe(results[t].returns.loc[oos:], rf) for t in trials], rf)["DSR"]}
           for k in trials}

    # 초과수익(B1 - SPY) 연도별
    yr = pd.DataFrame({k: M.yearly_returns(v.returns.loc[EVAL_START:]) for k, v in results.items()})
    last = picks_main.index[-1]
    latest = sorted(picks_main.columns[picks_main.loc[last]])

    full.to_csv(out / "summary_full.csv")
    oos_df.to_csv(out / "summary_oos.csv")
    yr.to_csv(out / "yearly.csv")
    coverage.to_csv(out / "coverage.csv")
    pd.DataFrame({k: (1 + v.returns.loc[EVAL_START:]).cumprod() for k, v in results.items()}).to_csv(out / "nav.csv")
    (out / "meta.json").write_text(json.dumps({"dsr": dsr, "latest_date": str(last.date()), "latest_picks": latest,
                                               "n_tickers_with_data": int(close.shape[1]),
                                               "n_tickers_total": len(tickers)}, ensure_ascii=False, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
