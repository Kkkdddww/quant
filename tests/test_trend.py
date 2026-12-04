import numpy as np
import pandas as pd

from quant.signals.trend import breakout_raw, combined_forecast, div_multiplier


SIG = {
    "ewmac_fast": [8, 16],
    "ewmac_ratio": 4,
    "breakout": [40],
    "price_vol_span": 36,
    "forecast_target": 10.0,
    "forecast_cap": 20.0,
    "fdm_cap": 2.5,
}


def _px(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    data = {f"X{i}": 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n)) for i in range(4)}
    return pd.DataFrame(data, index=idx)


def test_forecast_has_no_lookahead():
    """미래 가격을 바꿔도 과거 forecast는 변하지 않아야 한다."""
    px = _px()
    fc1, _ = combined_forecast(px, SIG, min_history=252)
    px2 = px.copy()
    px2.iloc[700:] *= 1.5
    fc2, _ = combined_forecast(px2, SIG, min_history=252)
    pd.testing.assert_frame_equal(fc1.iloc[:700], fc2.iloc[:700])


def test_forecast_bounded_and_scaled():
    fc, _ = combined_forecast(_px(2000), SIG, min_history=252)
    live = fc.iloc[600:]
    assert live.abs().max().max() <= 20.0
    assert 5.0 < live.abs().mean().mean() < 15.0


def test_uptrend_gives_positive_forecast():
    idx = pd.bdate_range("2010-01-01", periods=800)
    px = pd.DataFrame({"UP": np.linspace(100, 300, 800) * (1 + 0.001 * np.sin(np.arange(800))),
                       "DN": np.linspace(300, 100, 800) * (1 + 0.001 * np.cos(np.arange(800)))}, index=idx)
    fc, _ = combined_forecast(px, SIG, min_history=252)
    assert fc["UP"].iloc[-1] > 5
    assert fc["DN"].iloc[-1] < -5


def test_breakout_range():
    b = breakout_raw(_px()["X0"].to_frame(), 40)
    assert b.dropna().abs().max().max() <= 0.5 + 1e-9


def test_div_multiplier():
    assert div_multiplier(np.eye(4), np.ones(4), cap=10) == 2.0
    assert div_multiplier(np.ones((4, 4)), np.ones(4), cap=10) == 1.0
