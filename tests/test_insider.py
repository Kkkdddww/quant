import numpy as np
import pandas as pd

from quant.data.sec_insider import normalize
from quant.signals.insider import classify_insiders, monthly_signal, slot_targets


def _trades(rows):
    df = pd.DataFrame(rows, columns=["owner_cik", "trans_date", "filing_date", "ticker", "code", "value"])
    df["trans_date"] = pd.to_datetime(df["trans_date"])
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    return df


def test_routine_vs_opportunistic():
    rows = [
        ("A", "2010-03-05", "2010-03-07", "X", "S", 1), ("A", "2011-03-05", "2011-03-07", "X", "S", 1),
        ("A", "2012-03-05", "2012-03-07", "X", "S", 1), ("A", "2013-03-05", "2013-03-07", "X", "P", 1),
        ("B", "2012-07-01", "2012-07-02", "X", "S", 1), ("B", "2013-03-05", "2013-03-07", "X", "P", 1),
        ("C", "2013-03-05", "2013-03-07", "X", "P", 1),
    ]
    t = _trades(rows)
    k = classify_insiders(t)
    assert k.iloc[3] == "routine"          # A: 3년 연속 3월 거래
    assert k.iloc[5] == "opportunistic"    # B: 기록은 있으나 같은 달 반복 아님
    assert k.iloc[6] == "unclassified"     # C: 기록 없음


def test_signal_uses_filing_date_only():
    rows = [("A", "2013-03-01", "2013-04-02", "X", "P", 1_000_000)]
    t = _trades(rows)
    t["insider_type"] = "opportunistic"
    me = pd.DatetimeIndex(["2013-03-29", "2013-04-30"])
    adv = pd.DataFrame(1_000_000.0, index=me, columns=["X", "Y"])
    s, n = monthly_signal(t, me, adv, "opportunistic")
    assert s.loc["2013-03-29", "X"] == 0.0     # 거래는 3월이지만 공시는 4월 → 3월말엔 모름
    assert s.loc["2013-04-30", "X"] == 1.0


def test_cluster_requires_two_buyers():
    rows = [("A", "2013-04-01", "2013-04-02", "X", "P", 1.0), ("B", "2013-04-03", "2013-04-04", "X", "P", 1.0),
            ("A", "2013-04-01", "2013-04-02", "Y", "P", 1.0)]
    t = _trades(rows)
    t["insider_type"] = "opportunistic"
    me = pd.DatetimeIndex(["2013-04-30"])
    adv = pd.DataFrame(1.0, index=me, columns=["X", "Y"])
    s, _ = monthly_signal(t, me, adv, "cluster")
    assert s.loc["2013-04-30", "X"] > 0 and s.loc["2013-04-30", "Y"] == 0


def test_slot_targets_fill_core():
    me = pd.DatetimeIndex(["2013-04-30"])
    s = pd.DataFrame({"X": [2.0], "Y": [1.0], "Z": [0.0]}, index=me)
    mask = pd.DataFrame(True, index=me, columns=["X", "Y", "Z"])
    t = slot_targets(me, s, mask, "SPY", "BIL", max_names=10)
    row = t.loc["2013-04-30"]
    assert row["X"] == 0.1 and row["Y"] == 0.1 and row["Z"] == 0.0
    assert abs(row["SPY"] - 0.8) < 1e-12 and row["BIL"] == 0.0


def test_normalize_filters_and_value():
    raw = pd.DataFrame({
        "ACCESSION_NUMBER": ["1", "2", "3"],
        "FILING_DATE": ["02-APR-2013", "02-APR-2013", "02-APR-2013"],
        "TRANS_DATE": ["01-APR-2013", "01-APR-2013", "01-APR-2013"],
        "ISSUERTRADINGSYMBOL": ["brk.b", "XYZ", "XYZ"],
        "ISSUERCIK": ["1", "2", "2"],
        "RPTOWNERCIK": ["9", "8", "7"],
        "RPTOWNER_RELATIONSHIP": ["Director", "TenPercentOwner", "Officer"],
        "TRANS_CODE": ["P", "P", "A"],
        "TRANS_SHARES": ["100", "100", "100"],
        "TRANS_PRICEPERSHARE": ["10", "10", "10"],
        "TRANS_ACQUIRED_DISP_CD": ["A", "A", "A"],
    })
    out = normalize(raw)
    assert list(out["ticker"]) == ["BRK-B"]          # 10% 주주와 비매매 코드 제외, 티커 정규화
    assert out["value"].iloc[0] == 1000.0
    assert out["filing_date"].iloc[0] == pd.Timestamp("2013-04-02")
    assert np.isfinite(out["price"]).all()
