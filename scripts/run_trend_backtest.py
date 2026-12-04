"""A 바구니(Multi-asset Trend) 사전 등록 실험 실행 → reports/a_trend/.

실험 목록은 docs/ENGINE_SPEC.md H절과 같다. 강건성(I절 3단계) 변형도 함께 돌려서
DSR 시도 횟수에 모두 넣는다.

    python3 scripts/run_trend_backtest.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant.backtest import metrics as M  # noqa: E402
from quant.backtest.engine import run_backtest  # noqa: E402
from quant.config import ROOT, load_config, override, trend_universe  # noqa: E402
from quant.data.prices import load_prices, quality_report, splice_cash  # noqa: E402
from quant.portfolio.trend_sizing import static_targets, trend_targets, v1_targets  # noqa: E402
from quant.signals.trend import combined_forecast, sign_momentum_score  # noqa: E402

EVAL_START = "2005-01-01"
CAPITALS_USD = [5_000, 15_000, 40_000]   # A 바구니 자본 ≈ 700만 / 2,100만 / 5,600만 원
CRISES = {
    "GFC 2007-10~2009-03": ("2007-10-09", "2009-03-09"),
    "COVID 2020-02~03": ("2020-02-19", "2020-03-23"),
    "2022 금리 급등": ("2022-01-01", "2022-12-31"),
}


def run_trend(cfg: dict, px_all: pd.DataFrame, use_inverse: bool, use_buffer: bool = True,
              capital: float | None = None, use_2x: bool = False):
    tickers, cls_of, budgets = trend_universe(cfg)
    tc = cfg["trend"]
    px = px_all[tickers]
    fc, diag = combined_forecast(px, tc["signals"], tc["min_history"])
    w, band, sdiag = trend_targets(
        px, fc, cls_of, budgets, tc["sizing"], tc["min_history"], tc["periods_per_year"],
        tc["cash"], inverse=tc["inverse"] if use_inverse else None, all_px=px_all,
        lever_2x=tc["leveraged_2x"] if use_2x else None,
    )
    res = run_backtest(
        px_all, w, cfg["costs"]["etf_one_way"], tc["cash"],
        bands=band if use_buffer else None, max_gross=tc["sizing"]["max_gross"], capital=capital,
    )
    return res, fc, {**diag, **sdiag}


def speed_limit_selection(cfg: dict, px_all: pd.DataFrame, rf: pd.Series, dev_end: str):
    """각 규칙을 단독으로 돌려 개발 기간(~dev_end)의 연간 비용을 Sharpe 단위로 잰다."""
    sig = cfg["trend"]["signals"]
    rows, runs = {}, {}
    singles = [(f"ewmac{f}_{f * sig['ewmac_ratio']}", {"trend.signals.ewmac_fast": [f], "trend.signals.breakout": []})
               for f in sig["ewmac_fast"]]
    singles += [(f"breakout{lb}", {"trend.signals.ewmac_fast": [], "trend.signals.breakout": [lb]})
                for lb in sig["breakout"]]
    for name, ov in singles:
        res, _, _ = run_trend(override(cfg, **ov), px_all, use_inverse=False)
        r = res.returns.loc[EVAL_START:dev_end]
        c = res.costs.loc[EVAL_START:dev_end]
        years = len(r) / 252
        vol = float(r.std() * np.sqrt(252))
        cost_sr = float(c.sum() / years / vol)
        rows[name] = {"pre_cost_SR": M.sharpe(r + c, rf), "post_cost_SR": M.sharpe(r, rf),
                      "turnover_yr": float(res.turnover.loc[EVAL_START:dev_end].sum() / years),
                      "cost_SR": cost_sr, "keep": cost_sr <= cfg["trend"]["speed_limit_sr"]}
        runs[name] = res
    tbl = pd.DataFrame(rows).T
    keep = [n for n in tbl.index if bool(tbl.loc[n, "keep"])]
    ewmac = sorted(int(n[5:].split("_")[0]) for n in keep if n.startswith("ewmac"))
    bo = sorted(int(n[8:]) for n in keep if n.startswith("breakout"))
    return ewmac, bo, tbl, runs


def scaled(lst, f):
    return sorted({max(2, int(round(x * f))) for x in lst})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tc = cfg["trend"]
    tickers, _, _ = trend_universe(cfg)
    cash = tc["cash"]
    all_t = tickers + list(tc["inverse"].values()) + list(tc["leveraged_2x"].values()) + [cash]
    px_all = load_prices(all_t, cfg["data"]["start"], cfg["data"]["cache_dir"], refresh=args.refresh)
    px_all = splice_cash(px_all, cash, cfg["data"]["start"], cfg["data"]["cache_dir"])
    rf = px_all[cash].pct_change(fill_method=None).fillna(0.0)

    out_dir = ROOT / "reports" / "a_trend"
    out_dir.mkdir(parents=True, exist_ok=True)
    quality_report(px_all).to_csv(out_dir / "data_quality.csv")

    results: dict[str, object] = {}
    # ---- 사전 등록 실험
    results["A1 v2 long-only (본안)"], fc_a1, diag_a1 = run_trend(cfg, px_all, use_inverse=False)
    results["A2 v2 + 인버스"], _, _ = run_trend(cfg, px_all, use_inverse=True)
    results["A3 v2 버퍼 없음"], _, _ = run_trend(cfg, px_all, use_inverse=False, use_buffer=False)

    # ---- v2.1 실험: 속도 제한(A4, 개발 기간으로만 선택), 2배 ETF(A5), 둘 다(A6)
    dev_end = str((pd.Timestamp(cfg["evaluation"]["oos_start"]) - pd.Timedelta(days=1)).date())
    sel_ewmac, sel_bo, speed_tbl, single_runs = speed_limit_selection(cfg, px_all, rf, dev_end)
    speed_tbl.to_csv(out_dir / "speed_limit.csv")
    cfg_a4 = override(cfg, **{"trend.signals.ewmac_fast": sel_ewmac, "trend.signals.breakout": sel_bo})
    results["A4 속도 제한"], _, _ = run_trend(cfg_a4, px_all, use_inverse=False)
    results["A5 2배 ETF"], _, _ = run_trend(cfg, px_all, use_inverse=False, use_2x=True)
    results["A6 속도 제한 + 2배 ETF"], _, _ = run_trend(cfg_a4, px_all, use_inverse=False, use_2x=True)

    px = px_all[tickers]
    score = sign_momentum_score(px, [21, 63, 126, 252])
    t0 = v1_targets(px, score, cash, 0.10, 0.25, tc["min_history"], tc["periods_per_year"])
    results["A0 v1 방식"] = run_backtest(px_all, t0, cfg["costs"]["etf_one_way"], cash)

    # ---- 강건성 변형 (±30%)
    sig = tc["signals"]
    sz = tc["sizing"]
    variants = {
        "R1 신호 속도 ×0.7": override(cfg, **{"trend.signals.ewmac_fast": scaled(sig["ewmac_fast"], 0.7),
                                         "trend.signals.breakout": scaled(sig["breakout"], 0.7)}),
        "R2 신호 속도 ×1.3": override(cfg, **{"trend.signals.ewmac_fast": scaled(sig["ewmac_fast"], 1.3),
                                         "trend.signals.breakout": scaled(sig["breakout"], 1.3)}),
        "R3 변동성 span ×0.7": override(cfg, **{"trend.sizing.vol_span": int(sz["vol_span"] * 0.7)}),
        "R4 변동성 span ×1.3": override(cfg, **{"trend.sizing.vol_span": int(sz["vol_span"] * 1.3)}),
        "R5 버퍼 ×0.7": override(cfg, **{"trend.sizing.buffer": sz["buffer"] * 0.7}),
        "R6 버퍼 ×1.3": override(cfg, **{"trend.sizing.buffer": sz["buffer"] * 1.3}),
    }
    for name, vcfg in variants.items():
        results[name], _, _ = run_trend(vcfg, px_all, use_inverse=False)

    # ---- 실행 가능성: 정수 주식 단위, 바구니 자본(달러)별. 전략 선택이 아니므로 DSR 시도에서 제외
    for usd in CAPITALS_USD:
        results[f"X A1 정수주식 ${usd // 1000}k"], _, _ = run_trend(cfg, px_all, use_inverse=False, capital=float(usd))

    # ---- 비용 민감도: 실제 수수료 수준별 (전략 선택 아님, DSR 제외)
    for c in (0.00125, 0.0005):
        ccfg = override(cfg, **{"costs.etf_one_way": c})
        results[f"X A1 비용 {c * 100:.3f}%"], _, _ = run_trend(ccfg, px_all, use_inverse=False)
        results[f"X A4 비용 {c * 100:.3f}%"], _, _ = run_trend(override(cfg_a4, **{"costs.etf_one_way": c}),
                                                             px_all, use_inverse=False)

    # ---- 벤치마크
    bm1 = static_targets(px_all.index, {"SPY": 1.0, cash: 0.0})
    bm2 = static_targets(px_all.index, {"SPY": 0.6, "IEF": 0.4, cash: 0.0})
    bm1 = bm1[bm1.index >= "2002-08-01"]
    bm2 = bm2[bm2.index >= "2002-08-01"]
    results["BM1 SPY"] = run_backtest(px_all, bm1, cfg["costs"]["etf_one_way"], cash)
    results["BM2 60/40"] = run_backtest(px_all, bm2, cfg["costs"]["etf_one_way"], cash)

    # ---- 지표
    def sl(s: pd.Series, a=None, b=None):
        return s.loc[a or EVAL_START: b] if b else s.loc[a or EVAL_START:]

    rows, rows_dev, rows_oos = {}, {}, {}
    oos = cfg["evaluation"]["oos_start"]
    for name, res in results.items():
        r = sl(res.returns)
        rows[name] = M.summary(r, rf, sl(res.turnover), sl(res.gross))
        rows_dev[name] = M.summary(r.loc[: pd.Timestamp(oos) - pd.Timedelta(days=1)], rf)
        rows_oos[name] = M.summary(r.loc[oos:], rf)
        for cname, (a, b) in CRISES.items():
            rows[name][cname] = M.period_return(res.returns, a, b)

    full = pd.DataFrame(rows).T
    dev = pd.DataFrame(rows_dev).T
    oos_df = pd.DataFrame(rows_oos).T

    trials = [k for k in results if not k.startswith(("BM", "X "))]
    # 속도 제한 선택에 쓴 단일 규칙 실행도 시도 횟수에 포함 (보수적)
    trial_srs = [M.daily_sharpe(sl(results[k].returns), rf) for k in trials]
    trial_srs += [M.daily_sharpe(sl(v.returns), rf) for v in single_runs.values()]
    dsr = M.deflated_sharpe(sl(results["A1 v2 long-only (본안)"].returns), trial_srs, rf)
    dsr_oos = M.deflated_sharpe(
        results["A1 v2 long-only (본안)"].returns.loc[oos:],
        [M.daily_sharpe(results[k].returns.loc[oos:], rf) for k in trials]
        + [M.daily_sharpe(v.returns.loc[oos:], rf) for v in single_runs.values()], rf,
    )
    dsr_v21 = {k: {"full": M.deflated_sharpe(sl(results[k].returns), trial_srs, rf)["DSR"],
                   "oos": M.deflated_sharpe(results[k].returns.loc[oos:],
                                            [M.daily_sharpe(results[t].returns.loc[oos:], rf) for t in trials]
                                            + [M.daily_sharpe(v.returns.loc[oos:], rf) for v in single_runs.values()],
                                            rf)["DSR"]}
               for k in ["A1 v2 long-only (본안)", "A4 속도 제한", "A5 2배 ETF", "A6 속도 제한 + 2배 ETF"]}

    tax = cfg["tax"]
    a1 = sl(results["A1 v2 long-only (본안)"].returns)
    a1_tax = M.after_tax_returns(a1, tax["capital_krw"], tax["exemption_krw"], tax["rate"])
    after_tax = {"CAGR_pre_tax": M.cagr(a1), "CAGR_after_tax": M.cagr(a1_tax)}

    yearly = pd.DataFrame({k: M.yearly_returns(sl(results[k].returns))
                           for k in ["A1 v2 long-only (본안)", "A4 속도 제한", "A5 2배 ETF", "A6 속도 제한 + 2배 ETF",
                                     "A2 v2 + 인버스", "A0 v1 방식", "BM1 SPY", "BM2 60/40"]})

    # 현재 목표 비중 (최신일)
    a1_res = results["A1 v2 long-only (본안)"]
    latest_w = a1_res.weights.iloc[-1]
    latest_fc = fc_a1.iloc[-1]

    full.to_csv(out_dir / "summary_full.csv")
    dev.to_csv(out_dir / "summary_dev.csv")
    oos_df.to_csv(out_dir / "summary_oos.csv")
    yearly.to_csv(out_dir / "yearly.csv")
    pd.DataFrame({"forecast": latest_fc, "weight": latest_w.reindex(latest_fc.index)}).to_csv(out_dir / "latest_positions.csv")
    navs = pd.DataFrame({k: (1 + sl(v.returns)).cumprod() for k, v in results.items()})
    navs.to_csv(out_dir / "nav.csv")
    (out_dir / "dsr.json").write_text(json.dumps({"full": dsr, "oos": dsr_oos, "after_tax": after_tax,
                                                  "by_strategy": dsr_v21,
                                                  "speed_limit_kept": {"ewmac": sel_ewmac, "breakout": sel_bo},
                                                  "fdm_last": float(diag_a1["fdm"].iloc[-1]),
                                                  "idm_last": float(diag_a1["idm"].iloc[-1])},
                                                 ensure_ascii=False, indent=2, default=str))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
