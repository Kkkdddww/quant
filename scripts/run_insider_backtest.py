"""내부자 매수 신호 실험 (사양서 B-7) → reports/b_insider/.

먼저 SEC_USER_AGENT 를 설정해야 한다 (quant/data/sec_insider.py 참고).
    python3 scripts/run_insider_backtest.py
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

from quant.backtest import metrics as M  # noqa: E402
from quant.backtest.engine import run_backtest  # noqa: E402
from quant.config import ROOT, load_config  # noqa: E402
from quant.data.prices import load_prices, load_stock_panel, splice_cash  # noqa: E402
from quant.data.sec_insider import load_insider_trades  # noqa: E402
from quant.data.universe import all_tickers, load_membership_changes, membership_matrix  # noqa: E402
from quant.portfolio.stock_select import eligible_mask  # noqa: E402
from quant.signals import factors_price as F  # noqa: E402
from quant.signals.insider import classify_insiders, monthly_signal, slot_targets  # noqa: E402

EVAL_START = "2009-01-01"
CRISES = {
    "GFC 후반 2009-01~03": ("2009-01-02", "2009-03-09"),
    "COVID 2020-02~03": ("2020-02-19", "2020-03-23"),
    "2022 금리 급등": ("2022-01-01", "2022-12-31"),
}


def event_study(strength: pd.DataFrame, close: pd.DataFrame, mask: pd.DataFrame, me: pd.DatetimeIndex) -> pd.DataFrame:
    """신호 종목의 1·3·6개월 후 수익률 − 같은 기간 대상 종목 동일가중 수익률 (월말 다음 거래일부터)."""
    idx = close.index
    start_pos = {d: min(idx.searchsorted(d) + 1, len(idx) - 1) for d in me}
    rows = []
    for i, d in enumerate(me):
        names = strength.columns[(strength.loc[d] > 0) & mask.loc[d].reindex(strength.columns, fill_value=False)]
        if len(names) == 0:
            continue
        a = idx[start_pos[d]]
        rec = {"date": d, "n": len(names)}
        for h in (1, 3, 6):
            if i + h >= len(me):
                rec[f"ex_{h}m"] = np.nan
                continue
            b = idx[start_pos[me[i + h]]]
            r = close.loc[b] / close.loc[a] - 1
            univ = r[mask.loc[d].reindex(r.index, fill_value=False)].mean()
            rec[f"ex_{h}m"] = float(r[names].mean() - univ)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("date")


def main() -> None:
    cfg = load_config()
    out = ROOT / "reports" / "b_insider"
    out.mkdir(parents=True, exist_ok=True)
    cash = cfg["trend"]["cash"]

    trades = load_insider_trades()
    trades = trades.sort_values("trans_date").reset_index(drop=True)
    trades["insider_type"] = classify_insiders(trades)

    ch = load_membership_changes()
    tickers = all_tickers(ch, "2000-01-01")
    close, vol = load_stock_panel(tickers, "1999-01-01", cfg["data"]["cache_dir"])
    keep = close.columns[close.notna().any()]
    close, vol = close[keep], vol[keep]
    etf = splice_cash(load_prices(["SPY", cash], cfg["data"]["start"], cfg["data"]["cache_dir"]),
                      cash, cfg["data"]["start"], cfg["data"]["cache_dir"])
    idx = close.index.intersection(etf.index)
    close, vol, etf = close.loc[idx], vol.loc[idx], etf.loc[idx]
    rf = etf[cash].pct_change(fill_method=None).fillna(0.0)

    member = membership_matrix(idx, ch).reindex(columns=close.columns, fill_value=False)
    me = F.month_ends(idx)
    me = me[me >= pd.Timestamp("2006-06-01")]
    mask = eligible_mask(close, vol, member, me)
    adv = (close * vol).rolling(60, min_periods=40).mean().reindex(me)

    prices = pd.concat([close, etf[["SPY", cash]]], axis=1)
    cost = cfg["costs"]["stock_one_way"]
    results, signals, events = {}, {}, {}
    for name, kind in [("I1 opportunistic 매수 (본안)", "opportunistic"), ("I2 모든 임원·이사 매수", "all"),
                       ("I3 cluster 매수 (2명 이상)", "cluster")]:
        s, n = monthly_signal(trades, me, adv, kind)
        signals[name] = s
        tgt = slot_targets(idx, s, mask, "SPY", cash)
        results[name] = run_backtest(prices, tgt, cost, cash)
        events[name] = event_study(s, close, mask, me)
    bm = pd.DataFrame(np.nan, index=idx, columns=["SPY", cash])
    bm.loc[me] = [1.0, 0.0]
    results["BM SPY"] = run_backtest(prices, bm, cost, cash)

    oos = cfg["evaluation"]["oos_start"]
    spy_r = results["BM SPY"].returns
    rows, rows_oos = {}, {}
    for k, res in results.items():
        r = res.returns.loc[EVAL_START:]
        rows[k] = M.summary(r, rf, res.turnover.loc[EVAL_START:], res.gross.loc[EVAL_START:])
        rows_oos[k] = M.summary(r.loc[oos:], rf)
        act = (r - spy_r.loc[EVAL_START:])
        rows[k]["Active_ret"] = float(act.mean() * 252)
        rows[k]["Tracking_err"] = float(act.std() * np.sqrt(252))
        rows[k]["Info_ratio"] = float(act.mean() / act.std() * np.sqrt(252)) if act.std() > 0 else np.nan
        act_o = act.loc[oos:]
        rows_oos[k]["Info_ratio"] = float(act_o.mean() / act_o.std() * np.sqrt(252)) if act_o.std() > 0 else np.nan
        rows_oos[k]["Active_ret"] = float(act_o.mean() * 252)
        for c, (a, b) in CRISES.items():
            rows[k][c] = M.period_return(res.returns, a, b)
    full = pd.DataFrame(rows).T
    oos_df = pd.DataFrame(rows_oos).T

    trials = [k for k in results if k.startswith("I")]
    dsr = {k: M.deflated_sharpe(results[k].returns.loc[EVAL_START:] - spy_r.loc[EVAL_START:],
                                [M.daily_sharpe(results[t].returns.loc[EVAL_START:] - spy_r.loc[EVAL_START:])
                                 for t in trials])["DSR"] for k in trials}

    ev_rows = {}
    for k, ev in events.items():
        e = ev.loc[EVAL_START:]
        rec = {"months_with_signal": int(len(e)), "avg_names": float(e["n"].mean())}
        for h in (1, 3, 6):
            col = e[f"ex_{h}m"].dropna()
            rec[f"ex_{h}m"] = float(col.mean())
            rec[f"t_{h}m"] = float(col.mean() / col.std() * np.sqrt(len(col))) if len(col) > 2 else np.nan
            col_o = ev.loc[oos:, f"ex_{h}m"].dropna()
            rec[f"ex_{h}m_oos"] = float(col_o.mean())
        ev_rows[k] = rec
    ev_df = pd.DataFrame(ev_rows).T

    full.to_csv(out / "summary_full.csv")
    oos_df.to_csv(out / "summary_oos.csv")
    ev_df.to_csv(out / "event_study.csv")
    pd.DataFrame({k: (1 + v.returns.loc[EVAL_START:]).cumprod() for k, v in results.items()}).to_csv(out / "nav.csv")
    last = me[-1]
    s1 = signals["I1 opportunistic 매수 (본안)"].loc[last]
    latest = s1[(s1 > 0) & mask.loc[last].reindex(s1.index, fill_value=False)].sort_values(ascending=False).head(30)
    stats = {
        "n_trades": int(len(trades)),
        "n_purchases": int((trades["code"] == "P").sum()),
        "type_share_of_purchases": trades.loc[trades["code"] == "P", "insider_type"].value_counts(normalize=True).round(3).to_dict(),
        "dsr_active": dsr,
        "latest_date": str(last.date()),
        "latest_I1": {k: round(float(v), 4) for k, v in latest.items()},
    }
    (out / "meta.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
