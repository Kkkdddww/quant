"""SEC Insider Transactions Data Sets (Form 3/4/5) 다운로드와 정리.

SEC는 자동 다운로드에 연락처가 담긴 User-Agent를 요구한다. 연락처는 사용자가 직접
환경 변수 SEC_USER_AGENT 로 설정한다 (예: "quant-research name@example.com").
config/secrets.env 에 SEC_USER_AGENT="..." 한 줄로 적어도 된다 (git 제외 파일).
"""
from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path

import pandas as pd

from quant.config import ROOT

BASE_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"
CACHE = ROOT / "data" / "cache" / "sec_insider"
SECRETS = ROOT / "config" / "secrets.env"


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua and SECRETS.exists():
        for line in SECRETS.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("SEC_USER_AGENT="):
                ua = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not ua or "@" not in ua:
        raise RuntimeError(
            "SEC_USER_AGENT가 설정되지 않았습니다. 예:\n"
            "  echo 'SEC_USER_AGENT=\"quant-research 이메일주소\"' > config/secrets.env"
        )
    return ua


def quarters(start: str = "2006q1", end: str | None = None) -> list[str]:
    s = pd.Period(start.upper().replace("Q", "Q"), freq="Q")
    e = pd.Period(end, freq="Q") if end else pd.Timestamp.today().to_period("Q") - 1
    return [f"{p.year}q{p.quarter}" for p in pd.period_range(s, e, freq="Q")]


def download_quarter(q: str, refresh: bool = False) -> Path | None:
    import urllib.error
    import urllib.request

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{q}_form345.zip"
    if path.exists() and not refresh:
        return path
    req = urllib.request.Request(BASE_URL.format(q=q), headers={"User-Agent": user_agent()})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    time.sleep(0.3)  # SEC 요청 한도(초당 10회)보다 충분히 느리게
    return path


SUB_COLS = ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"]
OWN_COLS = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]
TRN_COLS = ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
            "TRANS_ACQUIRED_DISP_CD"]


def _read(zf: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    member = next(n for n in zf.namelist() if n.upper().endswith(name))
    with zf.open(member) as f:
        df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), sep="\t", dtype=str,
                         usecols=lambda c: c in cols, quoting=3)
    return df


def parse_quarter(path: Path) -> pd.DataFrame:
    """분기 zip → 비파생 거래 1행 = (공시, 보고자) 조합."""
    with zipfile.ZipFile(path) as zf:
        sub = _read(zf, "SUBMISSION.TSV", SUB_COLS)
        own = _read(zf, "REPORTINGOWNER.TSV", OWN_COLS)
        trn = _read(zf, "NONDERIV_TRANS.TSV", TRN_COLS)
    df = trn.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(own, on="ACCESSION_NUMBER", how="inner")
    return normalize(df)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"],
        "filing_date": pd.to_datetime(df["FILING_DATE"], format="mixed", errors="coerce", dayfirst=True),
        "trans_date": pd.to_datetime(df["TRANS_DATE"], format="mixed", errors="coerce", dayfirst=True),
        "ticker": df["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper().str.replace(".", "-", regex=False),
        "issuer_cik": df["ISSUERCIK"],
        "owner_cik": df["RPTOWNERCIK"],
        "relationship": df["RPTOWNER_RELATIONSHIP"].fillna(""),
        "code": df["TRANS_CODE"].fillna("").str.strip().str.upper(),
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
        "acq_disp": df["TRANS_ACQUIRED_DISP_CD"].fillna("").str.strip().str.upper(),
    })
    out = out.dropna(subset=["filing_date", "trans_date"])
    out = out[out["code"].isin(["P", "S"]) & (out["ticker"] != "")]
    rel = out["relationship"].str.lower()
    out = out[rel.str.contains("director") | rel.str.contains("officer")]
    out["value"] = (out["shares"] * out["price"]).abs()
    return out.drop_duplicates(["accession", "owner_cik", "trans_date", "code", "shares", "price"]).reset_index(drop=True)


def load_insider_trades(start: str = "2006q1", end: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """전체 기간 임원·이사의 장내 매수(P)·매도(S) 거래. parquet 캐시."""
    cache = CACHE / "trades.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    parts = []
    for q in quarters(start, end):
        p = download_quarter(q)
        if p is None:
            continue
        parts.append(parse_quarter(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(
        ["accession", "owner_cik", "trans_date", "code", "shares", "price"])
    df.to_parquet(cache)
    return df
