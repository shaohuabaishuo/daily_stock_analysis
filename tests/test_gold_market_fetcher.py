# -*- coding: utf-8 -*-
"""Offline tests for the independent gold market fetcher."""

from __future__ import annotations

from datetime import date
import time

import pandas as pd
import pytest

import data_provider.gold_market_fetcher as gold_fetcher
from data_provider.gold_market_fetcher import GoldMarketFetcher

pytestmark = pytest.mark.unit


def _etf_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-09", "2026-12-10", "2026-12-11"],
            "open": [7.60, 7.70, 7.71],
            "high": [7.72, 7.76, 7.75],
            "low": [7.59, 7.65, 7.60],
            "close": [7.70, 7.709, 7.70],
            "volume": [1000, 2000, 3000],
            "amount": [7700, 15400, 23100],
        }
    )


def _foreign_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-09", "2026-12-10", "2026-12-11"],
            "open": [3800.0, 3834.0, 3683.0],
            "high": [3854.0, 3842.0, 3690.0],
            "low": [3717.0, 3681.0, 3641.0],
            "close": [3832.58, 3682.70, 3677.67],
            "volume": [0, 0, 0],
        }
    )


def _sge_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-09", "2026-12-10"],
            "open": [812.1, 811.0],
            "high": [815.97, 818.0],
            "low": [802.6, 806.0],
            "close": [807.40, 811.01],
        }
    )


def _boc_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "日期": ["2026-12-09", "2026-12-10", "2026-12-11"],
            "央行中间价": [670.81, 670.53, 670.88],
            "中行折算价": [670.81, 670.53, 670.88],
        }
    )


class _FakeAk:
    def __init__(self, *, etf_sina_error: bool = False):
        self.etf_sina_error = etf_sina_error

    def fund_etf_hist_sina(self, symbol: str) -> pd.DataFrame:
        if self.etf_sina_error:
            raise RuntimeError("sina down")
        return _etf_frame()

    def fund_etf_hist_em(self, **kwargs) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "日期": ["2026-12-09", "2026-12-10"],
                "开盘": [7.60, 7.70],
                "最高": [7.72, 7.76],
                "最低": [7.59, 7.65],
                "收盘": [7.70, 7.709],
                "成交量": [1000, 2000],
                "成交额": [7700, 15400],
            }
        )

    def futures_foreign_hist(self, symbol: str) -> pd.DataFrame:
        return _foreign_frame()

    def spot_hist_sge(self, symbol: str) -> pd.DataFrame:
        return _sge_frame()

    def spot_golden_benchmark_sge(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "交易时间": ["2026-12-09"],
                "晚盘价": [811.49],
                "早盘价": [807.39],
            }
        )

    def currency_boc_sina(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        return _boc_frame()

    def bond_zh_us_rate(self, start_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "日期": ["2026-12-09", "2026-12-10"],
                "美国国债收益率10年": [4.92, 4.93],
            }
        )

    def macro_cons_gold(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "商品": ["黄金", "黄金"],
                "日期": ["2026-12-08", "2026-12-09"],
                "总库存": [1033.0, 1034.4],
            }
        )

    def index_global_hist_em(self, symbol: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "日期": ["2026-12-09"],
                "开盘": [99.0],
                "最高": [100.0],
                "最低": [98.0],
                "收盘": [99.5],
            }
        )


@pytest.fixture(autouse=True)
def _patch_sources(monkeypatch):
    monkeypatch.setattr(gold_fetcher, "_load_yfinance", lambda: (_ for _ in ()).throw(RuntimeError("no yf")))
    monkeypatch.setattr(gold_fetcher, "_load_akshare", lambda: _FakeAk())
    monkeypatch.setattr(
        GoldMarketFetcher,
        "_fetch_etf_tencent",
        staticmethod(lambda start, end: (_ for _ in ()).throw(RuntimeError("no tencent"))),
    )
    monkeypatch.setattr(
        GoldMarketFetcher,
        "_fetch_etf_efinance",
        staticmethod(lambda start, end: (_ for _ in ()).throw(RuntimeError("no efinance"))),
    )


def test_primary_source_is_used_and_no_volume_is_usable():
    fetcher = GoldMarketFetcher(timeout_seconds=2.0, total_budget_seconds=5.0)
    etf = fetcher.fetch("etf_518880", start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert etf.status == "ok"
    assert etf.source == "akshare_sina"
    assert etf.as_of == date(2026, 12, 10)

    xau = fetcher.fetch("xauusd_spot", start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert xau.status == "ok"
    assert xau.frame["volume"].isna().all()
    assert xau.as_of == date(2026, 12, 9)


def test_primary_failure_falls_back_to_akshare_em(monkeypatch):
    monkeypatch.setattr(gold_fetcher, "_load_akshare", lambda: _FakeAk(etf_sina_error=True))
    fetcher = GoldMarketFetcher(timeout_seconds=2.0, total_budget_seconds=5.0)
    result = fetcher.fetch("etf_518880", start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert result.status == "ok"
    assert result.source == "akshare_em"
    assert result.as_of == date(2026, 12, 10)


def test_timeout_never_raises(monkeypatch):
    def slow(start, end):
        time.sleep(2.0)
        return _etf_frame()

    monkeypatch.setattr(GoldMarketFetcher, "_fetch_etf_sina", staticmethod(slow))
    monkeypatch.setattr(
        GoldMarketFetcher,
        "_fetch_etf_em",
        staticmethod(lambda start, end: (_ for _ in ()).throw(RuntimeError("em down"))),
    )
    fetcher = GoldMarketFetcher(timeout_seconds=0.2, total_budget_seconds=0.8)
    started = time.monotonic()
    result = fetcher.fetch("etf_518880", start=date(2026, 12, 1), end=date(2026, 12, 10))
    elapsed = time.monotonic() - started
    assert result.status == "error"
    assert elapsed < 2.0


def test_asof_end_truncation_rules():
    fetcher = GoldMarketFetcher(timeout_seconds=2.0, total_budget_seconds=5.0)
    xau = fetcher.fetch("xauusd_spot", start=date(2026, 12, 1), end=date(2026, 12, 10))
    fx = fetcher.fetch("usdcny", start=date(2026, 12, 1), end=date(2026, 12, 10))
    sge = fetcher.fetch("sge_au9999", start=date(2026, 12, 1), end=date(2026, 12, 10))

    assert xau.frame["date"].dt.date.max() == date(2026, 12, 9)
    assert fx.frame["date"].dt.date.max() == date(2026, 12, 10)
    assert sge.frame["date"].dt.date.max() == date(2026, 12, 9)
    assert fx.frame["close"].iloc[-1] == pytest.approx(6.7053)


def test_fetch_many_returns_every_requested_key():
    fetcher = GoldMarketFetcher(timeout_seconds=2.0, total_budget_seconds=5.0)
    requests = {
        "etf_518880": (date(2026, 12, 1), date(2026, 12, 10)),
        "xauusd_spot": (date(2026, 12, 1), date(2026, 12, 10)),
        "sge_au9999": (date(2026, 12, 1), date(2026, 12, 10)),
        "usdcny": (date(2026, 12, 1), date(2026, 12, 10)),
    }
    results = fetcher.fetch_many(requests)
    assert set(results) == set(requests)
    assert all(result.status == "ok" for result in results.values())


def test_usdcny_falls_back_to_db_friendly_empty_on_source_failure(monkeypatch):
    monkeypatch.setattr(
        GoldMarketFetcher,
        "_fetch_boc_midrate",
        staticmethod(lambda start, end: (_ for _ in ()).throw(RuntimeError("boc down"))),
    )
    fetcher = GoldMarketFetcher(timeout_seconds=0.5, total_budget_seconds=2.0)
    result = fetcher.fetch("usdcny", start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert result.status == "error"
    assert result.frame.empty


def test_unknown_key_raises_through_fetch(monkeypatch):
    fetcher = GoldMarketFetcher(timeout_seconds=0.5, total_budget_seconds=2.0)
    result = fetcher.fetch("not_a_series", start=date(2026, 12, 1), end=date(2026, 12, 10))
    assert result.status == "error"
    assert "unknown gold series key" in (result.error or "")
