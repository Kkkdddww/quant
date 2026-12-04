import numpy as np
import pandas as pd

from quant.portfolio.stock_select import select_top_n
from quant.signals import factors_price as F


def _close(n=700, k=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.015, (n, k)), axis=0),
                        index=idx, columns=[f"S{i}" for i in range(k)])


def test_momentum_no_lookahead():
    c = _close()
    me = F.month_ends(c.index)
    m1 = F.momentum_12_1(c, me)
    c2 = c.copy()
    c2.iloc[500:] *= 3.0
    m2 = F.momentum_12_1(c2, me)
    cut = me[me < c.index[500]]
    pd.testing.assert_frame_equal(m1.loc[cut], m2.loc[cut])


def test_residual_momentum_no_lookahead():
    c = _close(1200)
    mkt = c.mean(axis=1)
    me = F.month_ends(c.index)
    r1 = F.residual_momentum(c, mkt, me)
    c2 = c.copy()
    c2.iloc[900:] *= 2.0
    r2 = F.residual_momentum(c2, mkt, me)
    cut = me[me < c.index[900]]
    pd.testing.assert_frame_equal(r1.loc[cut], r2.loc[cut])


def test_beta_of_market_is_one():
    c = _close()
    r = c.pct_change()
    beta, ivol = F.rolling_beta_ivol(r, r["S0"])
    assert abs(beta["S0"].iloc[-1] - 1.0) < 1e-9
    assert ivol["S0"].iloc[-1] < 1e-6


def test_select_top_n_buffer_keeps_holdings():
    idx = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    score = pd.DataFrame({"A": [3, 2.5], "B": [2, 3], "C": [1, 2.8], "D": [0, 0]}, index=idx, dtype=float)
    mask = score.notna()
    picks = select_top_n(score, mask, n=1, buffer_mult=3.0)
    assert picks.loc["2020-01-31"].sum() == 1 and picks.loc["2020-01-31", "A"]
    # 2월에 A는 3위지만 버퍼(3위 이내) 안이라 유지
    assert picks.loc["2020-02-28", "A"] and picks.loc["2020-02-28"].sum() == 1
