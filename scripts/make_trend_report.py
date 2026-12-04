"""reports/a_trend/ 의 결과로 차트(PNG)와 report.md를 만든다."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant.backtest import metrics as M  # noqa: E402
from quant.config import ROOT  # noqa: E402

D = ROOT / "reports" / "a_trend"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4 (fixed order)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = "A1 v2 long-only (본안)"
SERIES = [(MAIN, "Trend A1", S1), ("BM2 60/40", "60/40", S2), ("BM1 SPY", "SPY", S3),
          ("A4 속도 제한", "Trend A4 (speed limit)", S4)]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(nav: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for col, label, c in SERIES:
        s = nav[col]
        ax.plot(s.index, s.values, color=c, lw=2, label=label)
        ax.annotate(f"{label} {s.iloc[-1]:.2f}x", (s.index[-1], s.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=TXT, fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_title("Growth of $1 (log scale, after costs), 2005-2026", color=TXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(D / "equity.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    for col, label, c in SERIES:
        dd = M.drawdown_series(nav[col].pct_change().fillna(0.0))
        ax.plot(dd.index, dd.values * 100, color=c, lw=2, label=label)
    ax.set_title("Drawdown from peak (%)", color=TXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(D / "drawdown.png")
    plt.close(fig)

    yr = pd.read_csv(D / "yearly.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    x = range(len(yr))
    wbar = 0.38
    ax.bar([i - wbar / 2 - 0.01 for i in x], yr[MAIN] * 100, width=wbar, color=S1, label="Trend A1")
    ax.bar([i + wbar / 2 + 0.01 for i in x], yr["BM1 SPY"] * 100, width=wbar, color=S3, label="SPY")
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(i) for i in yr.index], rotation=90, fontsize=8)
    ax.set_title("Calendar-year return (%)", color=TXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(D / "yearly.png")
    plt.close(fig)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def table(df: pd.DataFrame, cols: list[tuple[str, str, str]]) -> str:
    head = "| 실험 | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [head, sep]
    for name, row in df.iterrows():
        vals = []
        for key, _, fmt in cols:
            v = float(row[key])
            vals.append(pct(v) if fmt == "pct" else f"{v:.2f}")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    nav = pd.read_csv(D / "nav.csv", index_col=0, parse_dates=True)
    charts(nav)
    full = pd.read_csv(D / "summary_full.csv", index_col=0)
    dev = pd.read_csv(D / "summary_dev.csv", index_col=0)
    oos = pd.read_csv(D / "summary_oos.csv", index_col=0)
    dsr = json.loads((D / "dsr.json").read_text())
    pos = pd.read_csv(D / "latest_positions.csv", index_col=0)
    speed = pd.read_csv(D / "speed_limit.csv", index_col=0)
    by = dsr.get("by_strategy", {})
    speed_lines = "\n".join(
        f"| {n} | {float(r.pre_cost_SR):.2f} | {float(r.post_cost_SR):.2f} | {float(r.turnover_yr):.1f} | "
        f"{float(r.cost_SR):.2f} | {'유지' if str(r.keep) == 'True' else '제외'} |"
        for n, r in speed.iterrows())
    dsr_lines = "\n".join(f"| {k} | {v['full']:.2f} | {v['oos']:.2f} |" for k, v in by.items())
    sens = [i for i in full.index if "비용" in i]
    sens_tbl = table(pd.concat([full.loc[sens, ["CAGR", "Sharpe", "MDD"]],
                                oos.loc[sens, ["Sharpe"]].rename(columns={"Sharpe": "OOS_Sharpe"})], axis=1),
                     [("CAGR", "CAGR", "pct"), ("Sharpe", "Sharpe(전체)", "num"), ("OOS_Sharpe", "Sharpe(2016~)", "num"),
                      ("MDD", "MDD", "pct")])

    cols_full = [("CAGR", "CAGR", "pct"), ("Vol", "변동성", "pct"), ("Sharpe", "Sharpe", "num"),
                 ("MDD", "MDD", "pct"), ("Worst_year", "최악의 해", "pct"), ("Turnover_yr", "연 회전율", "num")]
    cols_crisis = [("GFC 2007-10~2009-03", "금융위기", "pct"), ("COVID 2020-02~03", "코로나", "pct"),
                   ("2022 금리 급등", "2022년", "pct")]
    cols_split = [("CAGR", "CAGR", "pct"), ("Vol", "변동성", "pct"), ("Sharpe", "Sharpe", "num"), ("MDD", "MDD", "pct")]

    gate_sharpe = float(oos.loc[MAIN, "Sharpe"])
    gate_mdd = float(full.loc[MAIN, "MDD"])
    top = pos.sort_values("weight", ascending=False)
    pos_lines = "\n".join(f"| {t} | {r.forecast:+.1f} | {pct(r.weight)} |" for t, r in top.iterrows() if r.weight > 0.005)

    md = f"""# A 바구니 (Multi-asset Trend) 백테스트 보고서

자동 생성: `scripts/run_trend_backtest.py` → `scripts/make_trend_report.py`
평가 기간: {full.loc[MAIN, 'start']} ~ {full.loc[MAIN, 'end']} · 비용: 편도 0.25% (실제 예상의 약 2배) · 1일 체결 지연

## 결론

| 관문 (사양서 I절) | 기준 | A1 결과 | 판정 |
|---|---|---|---|
| 표본 외 Sharpe (2016~) | ≥ 0.40 | {gate_sharpe:.2f} | {"통과" if gate_sharpe >= 0.4 else "**미달**"} |
| MDD | ≥ −35% | {pct(gate_mdd)} | {"통과" if gate_mdd >= -0.35 else "미달"} |
| DSR (시도 {dsr['full']['n_trials']}회 반영, 전체 기간) | 보고 | {dsr['full']['DSR']:.2f} | 참고 |

![equity](equity.png)
![drawdown](drawdown.png)
![yearly](yearly.png)

## 전체 기간
{table(full, cols_full)}

## 위기 구간 수익률
{table(full, cols_crisis)}

## 개발 기간 (~2015) vs 표본 외 기간 (2016~)
**개발 기간**
{table(dev, cols_split)}

**표본 외 기간**
{table(oos, cols_split)}

## 실험 설명
- A0: v1 방식 (1·3·6·12개월 방향 점수, 월 1회). A1: 본안. A2: 인버스 ETF 추가. A3: 버퍼 없음.
- R1~R6: 강건성 확인용 파라미터 ±30% 변형. DSR 시도 횟수에 포함.
- X: 정수 주식 단위로 실제 체결을 가정한 실행 가능성 점검. 바구니 자본 $5k/$15k/$40k. 전략 선택용이 아니라 DSR에서 제외.
- BM: 벤치마크 (비용 동일 적용).

## v2.1 실험

### A4: 신호 속도 제한 (개발 기간 2005~2015만으로 선택, 기준: 연간 비용 ≤ 0.13 Sharpe)
| 규칙 | 비용 전 SR | 비용 후 SR | 연 회전율 | 비용(SR 단위) | 판정 |
|---|---|---|---|---|---|
{speed_lines}

### 실험별 DSR (모든 시도 {dsr['full']['n_trials']}회 반영)
| 실험 | DSR 전체 | DSR 2016~ |
|---|---|---|
{dsr_lines}

### 비용 민감도 (실제 수수료 수준별, A4는 2배 비용 기준으로 고른 규칙 그대로)
{sens_tbl}

## 세후 근사 (A1, 자본 5천만 원, 연 250만 원 공제 후 22%)
세전 CAGR {pct(dsr['after_tax']['CAGR_pre_tax'], 2)} → 세후 {pct(dsr['after_tax']['CAGR_after_tax'], 2)}

## 최신 목표 포지션 (A1, 마지막 거래일)
| ETF | forecast | 비중 |
|---|---|---|
{pos_lines}

FDM {dsr['fdm_last']:.2f} · IDM {dsr['idm_last']:.2f}
"""
    (D / "report.md").write_text(md, encoding="utf-8")
    print("wrote", D / "report.md")


if __name__ == "__main__":
    main()
