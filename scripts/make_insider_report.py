"""reports/b_insider 결과로 report.md 와 equity.png 생성."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant.config import ROOT  # noqa: E402
from scripts.make_trend_report import S1, S2, S3, TXT, _style, pct, table  # noqa: E402

D = ROOT / "reports" / "b_insider"


def main() -> None:
    nav = pd.read_csv(D / "nav.csv", index_col=0, parse_dates=True)
    full = pd.read_csv(D / "summary_full.csv", index_col=0)
    oos = pd.read_csv(D / "summary_oos.csv", index_col=0)
    ev = pd.read_csv(D / "event_study.csv", index_col=0)
    meta = json.loads((D / "meta.json").read_text())

    series = [("I1 opportunistic 매수 (본안)", "I1 opportunistic buys", S1),
              ("I3 cluster 매수 (2명 이상)", "I3 cluster buys", S2), ("BM SPY", "SPY", S3)]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for col, label, c in series:
        s = nav[col]
        ax.plot(s.index, s.values, color=c, lw=2, label=label)
    ax.set_yscale("log")
    ax.set_title("Insider-buying tilt vs SPY: growth of $1 (log, after costs)", color=TXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(D / "equity.png")
    plt.close(fig)

    cols = [("CAGR", "CAGR", "pct"), ("Vol", "변동성", "pct"), ("Sharpe", "Sharpe", "num"), ("MDD", "MDD", "pct"),
            ("Active_ret", "SPY 대비 초과", "pct"), ("Info_ratio", "IR", "num"), ("Turnover_yr", "연 회전율", "num")]
    oos_cols = [("CAGR", "CAGR", "pct"), ("Sharpe", "Sharpe", "num"), ("Active_ret", "SPY 대비 초과", "pct"),
                ("Info_ratio", "IR", "num")]
    ev_lines = "\n".join(
        f"| {k} | {r.avg_names:.0f} | {pct(r.ex_1m, 2)} (t {r.t_1m:.2f}) | {pct(r.ex_3m, 2)} (t {r.t_3m:.2f}) | "
        f"{pct(r.ex_6m, 2)} (t {r.t_6m:.2f}) | {pct(r.ex_3m_oos, 2)} |" for k, r in ev.iterrows())
    dsr = "\n".join(f"| {k} | {v:.2f} |" for k, v in meta["dsr_active"].items())
    share = ", ".join(f"{k} {v:.0%}" for k, v in meta["type_share_of_purchases"].items())

    md = f"""# 내부자 매수 신호 실험 보고서 (사양서 B-7)

자동 생성: `scripts/run_insider_backtest.py` → `scripts/make_insider_report.py`
데이터: SEC Insider Transactions Data Sets 2006~, 임원·이사의 장내 매수(P)·매도(S) {meta['n_trades']:,}건 (매수 {meta['n_purchases']:,}건; {share})
대상: 각 시점 S&P500 · 신호 종목당 1/30, 나머지 SPY · 편도 비용 0.30% · 평가 2009~ · 표본 외 2016~

## 결론
세 변형 모두 **SPY보다 수익과 Sharpe가 낮고**, SPY 대비 초과수익이 음수다(전체 기간 IR −0.05 ~ −0.16, 표본 외 −0.24 ~ −0.32).
매수 공시 후 1~3개월 초과수익은 월 +0.1~0.2%로 방향은 맞지만 통계적으로 유의하지 않고(t < 1.5), 회전율(연 5~8회) × 비용을 넘지 못한다.
대형주(S&P500)에서는 이 신호로 수익을 내기 어렵다. 선행연구에서도 효과는 중소형주에 집중되어 있다.

![equity](equity.png)

## 전체 기간 (2009~)
{table(full, cols)}

## 표본 외 (2016~)
{table(oos, oos_cols)}

## 이벤트 스터디: 매수 공시 다음 거래일부터 대상 종목 동일가중 대비 평균 초과수익
| 실험 | 월 평균 종목 수 | 1개월 | 3개월 | 6개월 | 3개월 (2016~) |
|---|---|---|---|---|---|
{ev_lines}

## DSR (SPY 대비 초과수익 기준, 시도 3회)
| 실험 | DSR |
|---|---|
{dsr}

## 운용상 참고
분기별 데이터셋은 공개가 늦어서 가장 최근 몇 달은 신호가 비어 있다. 실전에 쓰려면 EDGAR의 실시간 Form 4 피드가 필요하다.
"""
    (D / "report.md").write_text(md, encoding="utf-8")
    print("wrote", D / "report.md")


if __name__ == "__main__":
    main()
