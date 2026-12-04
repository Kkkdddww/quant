"""engine.yaml 로더."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "engine.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def override(cfg: dict[str, Any], **dotted: Any) -> dict[str, Any]:
    """`override(cfg, **{"trend.sizing.buffer": 0.0})` 처럼 점 경로로 값을 바꾼 사본을 반환."""
    out = copy.deepcopy(cfg)
    for key, value in dotted.items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return out


def trend_universe(cfg: dict[str, Any]) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """(자산 목록, 자산→자산군, 자산군→위험 배분)."""
    classes = cfg["trend"]["asset_classes"]
    tickers: list[str] = []
    cls_of: dict[str, str] = {}
    budgets: dict[str, float] = {}
    for name, spec in classes.items():
        budgets[name] = float(spec["budget"])
        for t in spec["tickers"]:
            tickers.append(t)
            cls_of[t] = name
    return tickers, cls_of, budgets
