import numpy as np
import pandas as pd
import pytest

from quant.backtest.engine import run_backtest
from quant.backtest.metrics import deflated_sharpe, max_drawdown


def _prices(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    a = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    b = 50 * np.cumprod(1 + rng.normal(0.0, 0.02, n))
    cash = 100 * np.cumprod(np.full(n, 1.0001))
    return pd.DataFrame({"A": a, "B": b, "CASH": cash}, index=idx)


def test_buy_and_hold_matches_asset_when_targets_start_later():
    """목표 비중 날짜가 가격 데이터보다 늦게 시작해도 날짜가 정확히 맞아야 한다 (회귀 테스트)."""
    px = _prices()
    tgt = pd.DataFrame(np.nan, index=px.index[100:], columns=["A", "CASH"])
    tgt.iloc[0] = [1.0, 0.0]
    res = run_backtest(px, tgt, cost_one_way=0.0, cash="CASH")
    # 첫 날 결정 → 다음 날 체결, 그 다음 날부터 A 수익률을 그대로 따라야 함
    expected = px["A"].iloc[101:] / px["A"].iloc[101]
    got = res.nav.iloc[1:] / res.nav.iloc[1]
    np.testing.assert_allclose(got.values, expected.values, rtol=1e-10)


def test_one_day_execution_lag():
    """t일 결정은 t+1일 종가 체결: t+1일 수익률은 아직 반영되지 않는다."""
    px = _prices()
    tgt = pd.DataFrame(np.nan, index=px.index, columns=["A", "CASH"])
    tgt.iloc[0] = [1.0, 0.0]
    res = run_backtest(px, tgt, cost_one_way=0.0, cash="CASH")
    cash_ret = px["CASH"].iloc[1] / px["CASH"].iloc[0] - 1
    assert res.returns.iloc[1] == pytest.approx(cash_ret)
    a_ret = px["A"].iloc[2] / px["A"].iloc[1] - 1
    assert res.returns.iloc[2] == pytest.approx(a_ret)


def test_costs_charged_on_trades():
    px = _prices()
    tgt = pd.DataFrame(np.nan, index=px.index, columns=["A", "CASH"])
    tgt.iloc[0] = [0.5, 0.5]
    res = run_backtest(px, tgt, cost_one_way=0.01, cash="CASH")
    assert res.turnover.iloc[1] == pytest.approx(0.5)
    assert res.costs.iloc[1] == pytest.approx(0.005)


def test_buffer_prevents_small_trades():
    px = _prices()
    tgt = pd.DataFrame(0.3, index=px.index, columns=["A", "B"])
    tgt["CASH"] = 0.4
    band = pd.DataFrame(0.05, index=px.index, columns=["A", "B", "CASH"])
    res_b = run_backtest(px, tgt, 0.001, "CASH", bands=band)
    res_n = run_backtest(px, tgt, 0.001, "CASH")
    assert res_b.turnover.sum() < res_n.turnover.sum()
    w = res_b.weights[["A", "B"]].iloc[2:]
    assert (w.sub(0.3).abs() <= 0.05 + 0.03).all().all()  # 하루 변동 여유 포함


def test_gross_never_exceeds_one():
    px = _prices()
    tgt = pd.DataFrame(0.8, index=px.index, columns=["A", "B"])
    tgt["CASH"] = 0.0
    res = run_backtest(px, tgt, 0.0, "CASH")
    assert (res.gross <= 1.0 + 1e-9).all()


def test_max_drawdown_simple():
    r = pd.Series([0.1, -0.5, 0.2], index=pd.bdate_range("2020-01-01", periods=3))
    mdd, _ = max_drawdown(r)
    assert mdd == pytest.approx(-0.5)


def test_dsr_penalizes_more_trials():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0004, 0.01, 2000), index=pd.bdate_range("2010-01-01", periods=2000))
    few = deflated_sharpe(r, list(rng.normal(0.0, 0.01, 3)))
    many = deflated_sharpe(r, list(rng.normal(0.0, 0.01, 300)))
    assert many["DSR"] < few["DSR"]


def test_whole_shares_no_tiny_trades():
    px = _prices()
    tgt = pd.DataFrame(0.5, index=px.index, columns=["A", "B"])
    tgt["CASH"] = 0.0
    frac = run_backtest(px, tgt, 0.001, "CASH")
    whole = run_backtest(px, tgt, 0.001, "CASH", capital=2000.0)
    assert whole.turnover.sum() < frac.turnover.sum()
    assert (whole.weights["CASH"] >= -1e-9).all()
