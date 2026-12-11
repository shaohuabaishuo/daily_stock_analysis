# -*- coding: utf-8 -*-
"""Offline tests for the gold repository tables."""

from __future__ import annotations

from datetime import date
import os

import pandas as pd
import pytest

from src.config import Config
from src.repositories.gold_repo import GoldRepository
from src.storage import DatabaseManager

pytestmark = pytest.mark.unit


@pytest.fixture()
def isolated_db(tmp_path):
    old_database_path = os.environ.get("DATABASE_PATH")
    os.environ["DATABASE_PATH"] = str(tmp_path / "gold_repo.db")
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


def _series_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-08", "2026-12-09"]),
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.5],
            "volume": [None, None],
            "amount": [None, None],
        }
    )


def _assessment_fields() -> dict:
    return {
        "assessment_date": date(2026, 12, 10),
        "instrument": "518880",
        "market": "cn",
        "horizon": "medium",
        "engine_version": "gold-trend-v1",
        "status": "ok",
        "action": "watch",
        "score": 50,
        "confidence": 60,
        "regime": "range",
        "close_price": 7.709,
        "xauusd": 3832.58,
        "usdcny": 6.7053,
        "cny_per_gram": 826.5,
        "sge_cny_per_gram": 807.40,
        "invalidation_price": 7.3,
        "stop_loss": 7.1,
        "target_price": 8.2,
        "inputs_hash": "abc123",
        "factors_json": "[]",
        "data_quality_json": "{}",
        "backtest_json": "{}",
        "report_path": "reports/gold_assessment_20261210.md",
    }


def test_macro_series_upsert_is_idempotent(isolated_db):
    repo = GoldRepository(isolated_db)
    assert repo.upsert_macro_series("xauusd_spot", _series_frame(), unit="USD/oz", source="test") == 2
    assert repo.upsert_macro_series("xauusd_spot", _series_frame(), unit="USD/oz", source="test") == 2

    frame = repo.get_series("xauusd_spot", date(2026, 12, 1), date(2026, 12, 31))
    assert len(frame) == 2
    assert repo.latest_series_date("xauusd_spot") == date(2026, 12, 9)

    updated = _series_frame()
    updated.loc[updated["date"] == pd.Timestamp("2026-12-09"), "close"] = 999.0
    repo.upsert_macro_series("xauusd_spot", updated, unit="USD/oz", source="test2")
    frame = repo.get_series("xauusd_spot", date(2026, 12, 1), date(2026, 12, 31))
    assert len(frame) == 2
    assert float(frame.iloc[-1]["close"]) == pytest.approx(999.0)


def test_macro_series_range_filter(isolated_db):
    repo = GoldRepository(isolated_db)
    repo.upsert_macro_series("usdcny", _series_frame(), unit="CNY/USD", source="test")
    frame = repo.get_series("usdcny", date(2026, 12, 9), date(2026, 12, 9))
    assert len(frame) == 1
    assert frame.iloc[0]["date"] == pd.Timestamp("2026-12-09")


def test_assessment_upsert_is_unique_by_key(isolated_db):
    repo = GoldRepository(isolated_db)
    first, created = repo.upsert_assessment(_assessment_fields())
    assert created is True

    fields = _assessment_fields()
    fields["score"] = 66
    second, created = repo.upsert_assessment(fields)
    assert created is False
    assert second.id == first.id
    assert second.score == 66
    assert len(repo.list_assessments(engine_version="gold-trend-v1")) == 1
    assert repo.get_assessment(date(2026, 12, 10)) is not None


def test_outcome_upsert_is_unique_by_key(isolated_db):
    repo = GoldRepository(isolated_db)
    assessment, _ = repo.upsert_assessment(_assessment_fields())
    fields = {
        "assessment_id": assessment.id,
        "horizon": "5d",
        "engine_version": "gold-trend-v1",
        "eval_status": "completed",
        "outcome": "hit",
        "direction_expected": "up",
        "direction_correct": True,
        "anchor_date": date(2026, 12, 10),
        "eval_window_days": 5,
        "start_price": 7.709,
        "end_close": 7.9,
        "return_pct": 2.48,
        "xau_return_pct": 1.1,
        "fx_return_pct": -0.2,
    }
    first, created = repo.upsert_outcome(fields)
    assert created is True
    fields["end_close"] = 8.0
    second, created = repo.upsert_outcome(fields)
    assert created is False
    assert second.id == first.id
    assert second.end_close == pytest.approx(8.0)

    rows = repo.list_outcome_rows(engine_version="gold-trend-v1")
    assert len(rows) == 1
    assert rows[0]["action"] == "watch"
    assert rows[0]["horizon"] == "5d"
    assert rows[0]["direction_correct"] is True
