"""reports/b_us 결과로 report.md 와 equity.png 생성."""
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
from scripts.make_trend_report import S1, S2, S3, S4, TXT, _style, pct, table  # noqa: E402

D = ROOT / "reports" / "b_us"


def main() -> None:
    nav = pd.read_csv(D / "nav.csv", index_col=0, parse_dates=True)
    full = pd.read_csv(D / "summary_full.csv", index_col=0)
    oos = pd.read_csv(D / "summary_oos.csv", index_col=0)
    meta = json.loads((D / "meta.json").read_text())
    cov = pd.read_csv(D / "coverage.csv", index_col=0, parse_dates=True).iloc[:, 0]
    ic = (D / "factor_ic.txt").read_text()

    series = [("B1 종합 + 하락장 조절 (본안)", "B1 composite", S1), ("B4 Low risk만", "B4 low risk", S2),
              ("BM SPY", "SPY", S3), ("B0 전체 동일가중", "Equal-weight universe", S4)]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    ends = sorted(((nav[col].iloc[-1], col) for col, _, _ in series), reverse=True)
    offs, prev = {}, None
    for v, col in ends:                       # 끝값이 가까우면 라벨을 위아래로 벌림
        offs[col] = 0 if prev is None or prev / v > 1.08 else offs[prev_col] - 10
        prev, prev_col = v, col
    for col, label, c in series:
        s = nav[col]
        ax.plot(s.index, s.values, color=c, lw=2, label=label)
        ax.annotate(f"{label} {s.iloc[-1]:.2f}x", (s.index[-1], s.iloc[-1]), xytext=(6, offs[col]),
                    textcoords="offset points", color=TXT, fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_title("B-US: growth of $1 (log, after costs; survivorship-biased data)", color=TXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(D / "equity.png")
    plt.close(fig)

    cols = [("CAGR", "CAGR", "pct"), ("Vol", "변동성", "pct"), ("Sharpe", "Sharpe", "num"), ("MDD", "MDD", "pct"),
            ("Worst_year", "최악의 해", "pct"), ("Turnover_yr", "연 회전율", "num"), ("Corr_SPY", "SPY 상관", "num")]
    crisis = [("GFC 2007-10~2009-03", "금융위기", "pct"), ("COVID 2020-02~03", "코로나", "pct"), ("2022 금리 급등", "2022년", "pct")]
    split = [("CAGR", "CAGR", "pct"), ("Vol", "변동성", "pct"), ("Sharpe", "Sharpe", "num"), ("MDD", "MDD", "pct")]
    dsr = "\n".join(f"| {k} | {v['full']:.2f} | {v['oos']:.2f} |" for k, v in meta["dsr"].items())
    cov_line = ", ".join(f"{d.year} {pct(v, 0)}" for d, v in cov.items() if d.year in (2005, 2010, 2016, 2020, 2024))

    md = f"""# B-US 1차 백테스트 보고서 (가격 기반 팩터)

자동 생성: `scripts/run_b_backtest.py`, `scripts/b_factor_ic.py` → `scripts/make_b_report.py`
대상: 각 시점의 S&P500 구성종목 · 상위 30종목 · 월 1회 · 편도 비용 0.30% · 평가 2005~ · 표본 외 2016~

> ⚠️ **생존편향 경고:** 해당 시점 구성종목 중 가격 데이터가 있는 비율: {cov_line}.
> 상장폐지·합병 종목이 빠져 있어 결과는 실제보다 좋게 나올 수 있다. 참고용.

![equity](equity.png)

## 전체 기간
{table(full, cols)}

## 위기 구간
{table(full, crisis)}

## 표본 외 (2016~)
{table(oos, split)}

## DSR (B1~B4 시도 4회 반영)
| 실험 | 전체 | 2016~ |
|---|---|---|
{dsr}

## 팩터 진단 (월별 순위 IC, 상·하위 20%의 동일가중 대비 연 초과수익)
```
{ic}```

**해석:** 2005~2026년 S&P500 안에서 네 팩터 모두 다음 달 수익률 예측력이 통계적으로 0과 구분되지 않는다(|t| < 1.1).
저위험 팩터(B4)는 수익을 늘리지 않고 변동성을 줄여 Sharpe만 개선했다.

## 최신 B1 보유 종목 ({meta['latest_date']})
{', '.join(meta['latest_picks'])}
"""
    (D / "report.md").write_text(md, encoding="utf-8")
    print("wrote", D / "report.md")


if __name__ == "__main__":
    main()
