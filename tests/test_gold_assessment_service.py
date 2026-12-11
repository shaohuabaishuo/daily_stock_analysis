# -*- coding: utf-8 -*-
"""Offline service tests: DB persistence, report rendering, outcomes."""

from __future__ import annotations

from datetime import date
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from data_provider.gold_market_fetcher import STRICT_END_KEYS, SERIES_UNITS, SeriesResult
from src.config import Config
from src.repositories.gold_repo import GoldRepository
from src.repositories.stock_repo import StockRepository
from src.services.gold_assessment_service import run_gold_assessment, run_gold_outcomes
from src.services.gold_data_service import GoldDataService
from src.storage import DatabaseManager

pytestmark = pytest.mark.unit


@pytest.fixture()
def isolated_db(tmp_path):
    old_database_path = os.environ.get("DATABASE_PATH")
    os.environ["DATABASE_PATH"] = str(tmp_path / "gold_service.db")
    Config.reset_instance()
    DatabaseManager.reset_instance()
    db = DatabaseManager.get_instance()
    try:
        yield db
    finally:
        DatabaseManager.reset_instance()
        Config.reset_instance()
        if old_database_path is None:
            os.environ.pop("DATABASE_PATH", None)
        else:
            os.environ["DATABASE_PATH"] = old_database_path


class FakeFetcher:
    def __init__(self, frames=None, *, empty=False):
        self.frames = frames or {}
        self.empty = empty
        self.calls = 0

    def fetch_many(self, requests):
        self.calls += 1
        results = {}
        for key, (start, end) in requests.items():
            unit = SERIES_UNITS.get(key, "")
            if self.empty or key not in self.frames:
                results[key] = SeriesResult(
                    key=key,
                    frame=pd.DataFrame(),
                    source="none",
                    as_of=None,
                    status="error",
                    error="test_source_unavailable",
                    unit=unit,
                )
                continue
            frame = self.frames[key].copy()
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            days = frame["date"].dt.date
            mask = days >= start
            if key in STRICT_END_KEYS:
                mask &= days < end
            else:
                mask &= days <= end
            frame = frame.loc[mask].reset_index(drop=True)
            results[key] = SeriesResult(
                key=key,
                frame=frame,
                source="fake",
                as_of=frame["date"].iloc[-1].date() if len(frame) else None,
                status="ok" if len(frame) else "error",
                error=None if len(frame) else "no_data",
                unit=unit,
            )
        return results


class FakeNotifier:
    def __init__(self):
        self.saved = {}
        self.sent = []

    def save_report_to_file(self, content, filename=None):
        self.saved[filename] = content
        return f"/tmp/{filename}"

    def is_available(self):
        return True

    def send(self, content, route_type=None):
        self.sent.append(content)
        return True


def _frames() -> dict:
    dates = pd.bdate_range("2018-01-01", "2026-12-10")
    n = len(dates)
    close = 5.0 * np.exp(np.linspace(0.0, 0.45, n))
    etf = pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.998,
            "high": close * 1.008,
            "low": close * 0.992,
            "close": close,
            "volume": 1_000_000.0,
            "amount": 8_000_000.0,
        }
    )
    xau = pd.DataFrame({"date": dates, "close": close * 200.0})
    sge = pd.DataFrame({"date": dates, "close": close * 150.0})
    fx = pd.DataFrame({"date": dates, "close": 6.80})
    us10y = pd.DataFrame({"date": dates, "close": 4.0})
    spdr = pd.DataFrame({"date": dates, "close": 1000.0})
    return {
        "etf_518880": etf,
        "xauusd_spot": xau,
        "sge_au9999": sge,
        "usdcny": fx,
        "us10y": us10y,
        "spdr_gold_tonnes": spdr,
    }


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        gold_assessment_enabled=True,
        gold_assessment_fetch_timeout_seconds=5,
        gold_assessment_total_budget_seconds=10,
        gold_assessment_history_years=12,
        gold_assessment_cost_bps=8.0,
        gold_assessment_min_hold_days=0,
        gold_assessment_backtest_enabled=True,
    )


def _service(db, fetcher) -> GoldDataService:
    return GoldDataService(
        _config(),
        fetcher=fetcher,
        repo=GoldRepository(db),
        stock_repo=StockRepository(db),
        db=db,
    )


def test_run_assessment_persists_tables_and_report(isolated_db):
    fetcher = FakeFetcher(_frames())
    notifier = FakeNotifier()
    report = run_gold_assessment(
        _config(),
        as_of=date(2026, 12, 10),
        send_notification=False,
        data_service=_service(isolated_db, fetcher),
        notifier=notifier,
        db=isolated_db,
    )

    assessment = report.assessment
    assert assessment.status == "ok"
    assert assessment.score is not None
    assert assessment.price_as_of == date(2026, 12, 10)
    assert "## 1. 结论" in report.markdown
    assert "## 3. 因子评分表" in report.markdown
    assert "## 6. 数据质量与来源" in report.markdown
    assert "## 7. 回测汇总" in report.markdown
    assert "gold_assessment_20261210.md" in notifier.saved
    assert "gold_assessment_20261210.json" in notifier.saved
    assert notifier.sent == []

    payload = report.payload
    assert payload["schema_version"] == "gold-assessment-v1"
    assert payload["as_of"] == "2026-12-10"
    assert payload["assessment"]["action"] == assessment.action
    assert payload["backtest"] is not None
    assert payload["inputs_hash"]

    repo = GoldRepository(isolated_db)
    assert len(repo.list_assessments(engine_version="gold-trend-v1")) == 1
    assert len(repo.list_outcome_rows(engine_version="gold-trend-v1")) == 0
    assert repo.latest_series_date("xauusd_spot") == date(2026, 12, 9)
    assert repo.latest_series_date("usdcny") == date(2026, 12, 10)

    stock = StockRepository(isolated_db)
    etf_rows = stock.get_range("518880", date(2026, 12, 1), date(2026, 12, 10))
    assert len(etf_rows) > 0


def test_same_inputs_produce_identical_json(isolated_db):
    fetcher = FakeFetcher(_frames())
    service = _service(isolated_db, fetcher)
    first = run_gold_assessment(
        _config(), as_of=date(2026, 12, 10), send_notification=False,
        data_service=service, notifier=FakeNotifier(), db=isolated_db,
    )
    second = run_gold_assessment(
        _config(), as_of=date(2026, 12, 10), send_notification=False,
        data_service=service, notifier=FakeNotifier(), db=isolated_db,
    )
    assert json.dumps(first.payload, sort_keys=True, ensure_ascii=False) == json.dumps(
        second.payload, sort_keys=True, ensure_ascii=False
    )


def test_data_insufficient_still_renders_report(isolated_db):
    fetcher = FakeFetcher(empty=True)
    notifier = FakeNotifier()
    report = run_gold_assessment(
        _config(), as_of=date(2026, 12, 10), send_notification=False,
        data_service=_service(isolated_db, fetcher), notifier=notifier, db=isolated_db,
    )
    assert report.assessment.status == "data_insufficient"
    assert report.assessment.action == "watch"
    assert report.assessment.confidence == 0
    assert report.assessment.score is None
    assert "data_insufficient" in report.markdown
    assert "数据不足" in report.markdown

    repo = GoldRepository(isolated_db)
    rows = repo.list_assessments(engine_version="gold-trend-v1")
    assert len(rows) == 1
    assert rows[0].status == "data_insufficient"


def test_outcomes_evaluate_direction_and_attribution(isolated_db):
    repo = GoldRepository(isolated_db)
    stock = StockRepository(isolated_db)

    repo.upsert_assessment(
        {
            "assessment_date": date(2024, 1, 2),
            "instrument": "518880",
            "market": "cn",
            "horizon": "medium",
            "engine_version": "gold-trend-v1",
            "status": "ok",
            "action": "buy",
            "score": 72,
            "confidence": 70,
            "regime": "uptrend",
            "close_price": 100.0,
            "inputs_hash": "x",
        }
    )
    repo.upsert_assessment(
        {
            "assessment_date": date(2024, 3, 1),
            "instrument": "518880",
            "market": "cn",
            "horizon": "medium",
            "engine_version": "gold-trend-v1",
            "status": "ok",
            "action": "watch",
            "score": 52,
            "confidence": 60,
            "regime": "range",
            "close_price": 100.0,
            "inputs_hash": "y",
        }
    )

    forward_dates = pd.bdate_range("2024-01-03", periods=70)
    forward_close = 100.0 * np.cumprod(np.full(70, 1.004))
    stock.save_dataframe(
        pd.DataFrame(
            {
                "date": forward_dates,
                "open": forward_close * 0.999,
                "high": forward_close * 1.005,
                "low": forward_close * 0.995,
                "close": forward_close,
                "volume": 1000.0,
                "amount": 100000.0,
            }
        ),
        "518880",
        "test",
    )
    macro_dates = pd.bdate_range("2023-12-01", "2024-05-01")
    repo.upsert_macro_series(
        "xauusd_spot",
        pd.DataFrame({"date": macro_dates, "close": np.linspace(2000.0, 2200.0, len(macro_dates))}),
        unit="USD/oz",
        source="test",
    )
    repo.upsert_macro_series(
        "usdcny",
        pd.DataFrame({"date": macro_dates, "close": np.linspace(7.10, 7.20, len(macro_dates))}),
        unit="CNY/USD",
        source="test",
    )

    result = run_gold_outcomes(_config(), as_of=date(2024, 5, 1), repo=repo, stock_repo=stock, db=isolated_db)
    assert result["updated"] == 6
    rows = repo.list_outcome_rows(engine_version="gold-trend-v1")
    assert len(rows) == 6
    completed = [row for row in rows if row["eval_status"] == "completed"]
    unable = [row for row in rows if row["eval_status"] == "unable"]
    assert len(completed) == 3
    assert all(row["direction_correct"] is True for row in completed)
    assert all(row["outcome"] == "hit" for row in completed)
    assert all(row["xau_return_pct"] is not None for row in completed)
    assert all(row["fx_return_pct"] is not None for row in completed)
    assert len(unable) == 3
    assert all(row["unable_reason"] == "watch_action_not_evaluable" for row in unable)

    second = run_gold_outcomes(_config(), as_of=date(2024, 5, 1), repo=repo, stock_repo=stock, db=isolated_db)
    assert second["updated"] == 0
    assert second["summary"]["total_completed"] == 3
