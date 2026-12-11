# -*- coding: utf-8 -*-
"""Offline tests for the deterministic gold assessment engine."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.core.gold_assessment import (
    FACTOR_WEIGHTS,
    GoldParams,
    aggregate_score,
    assess_gold,
    direction_for_action,
    run_gold_backtest,
)

pytestmark = pytest.mark.unit


def _panel(
    *,
    n: int = 900,
    start: str = "2013-01-01",
    daily_return: float = 0.0012,
    regime: str = "up",
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    if regime == "up":
        returns = np.full(n, daily_return)
    elif regime == "down":
        returns = np.full(n, -daily_return)
    else:
        returns = np.tile(np.array([0.006, -0.006, 0.002, -0.002]), n // 4 + 1)[:n]
    close = 100.0 * np.cumprod(1.0 + returns)
    panel = pd.DataFrame(index=dates)
    panel["etf_open"] = close * 0.998
    panel["etf_high"] = close * 1.008
    panel["etf_low"] = close * 0.992
    panel["etf_close"] = close
    panel["xauusd"] = close * 0.50
    panel["sge_cny_g"] = close * 0.40
    panel["usdcny"] = 6.80
    panel["us10y"] = 4.00
    panel["spdr_gold_tonnes"] = 1000.0 * np.exp(np.linspace(0.0, 0.02, n))
    return panel


def _quality(*, stale_keys=()) -> dict:
    keys = ("etf_518880", "xauusd_spot", "usdcny", "sge_au9999")
    return {
        key: {
            "status": "stale" if key in stale_keys else "ok",
            "source": "test",
            "as_of": date(2024, 1, 2),
            "rows": 100,
            "unit": "",
        }
        for key in keys
    }


def test_factor_weights_sum_to_one():
    assert math.isclose(sum(weight for _key, _label, weight in FACTOR_WEIGHTS), 1.0, abs_tol=1e-12)


def test_uptrend_scores_much_higher_than_downtrend():
    up = _panel(regime="up")
    down = _panel(regime="down")
    up_assessment = assess_gold(up, as_of=up.index[-1], series_quality=_quality())
    down_assessment = assess_gold(down, as_of=down.index[-1], series_quality=_quality())

    assert up_assessment.status == "ok"
    assert up_assessment.score is not None and up_assessment.score >= 60
    assert down_assessment.score is not None and down_assessment.score <= 40
    assert up_assessment.score > down_assessment.score
    assert up_assessment.regime == "uptrend"
    assert down_assessment.regime == "downtrend"


def test_range_market_lands_between_trends():
    panel = _panel(regime="range")
    assessment = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    assert assessment.score is not None
    assert 20 <= assessment.score <= 70
    assert assessment.regime in ("range", "uptrend", "downtrend")


def test_missing_optional_factor_renormalizes_without_changing_s():
    panel = _panel(regime="up")
    full = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    without_flow = panel.drop(columns=["spdr_gold_tonnes"])
    trimmed = assess_gold(without_flow, as_of=panel.index[-1], series_quality=_quality())

    flow = next(factor for factor in trimmed.factors if factor["key"] == "institutional_flow")
    assert flow["available"] is False
    assert trimmed.coverage < full.coverage
    # A zero flow score contributes nothing to S; renormalisation can only
    # move the floored score by one point through float rounding at a boundary.
    assert abs(trimmed.score - full.score) <= 1


def test_missing_etf_yields_data_insufficient_watch():
    panel = _panel().drop(columns=["etf_close", "etf_open", "etf_high", "etf_low"])
    assessment = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    assert assessment.status == "data_insufficient"
    assert assessment.action == "watch"
    assert assessment.confidence == 0
    assert assessment.score is None


def test_low_confidence_bullish_is_downgraded_to_watch():
    panel = _panel(regime="up")
    quality = _quality(stale_keys=("xauusd_spot", "sge_au9999"))
    full = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    low = assess_gold(panel, as_of=panel.index[-1], series_quality=quality)

    assert full.score is not None and full.score >= 60
    assert low.confidence < 55
    assert low.action == "watch"
    assert low.guardrail_reason is not None
    assert low.guardrail_reason.startswith("low_confidence_bullish")


def test_invalidation_stop_and_target_ordering():
    panel = _panel(regime="up")
    assessment = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    close = assessment.metrics["close"]
    assert assessment.stop_loss is not None and assessment.stop_loss < close
    assert assessment.target_price is not None and assessment.target_price > close
    assert assessment.invalidation_price is not None
    assert assessment.invalidation_price <= close


def test_no_future_function_after_as_of():
    panel = _panel(regime="up")
    as_of = panel.index[-30]
    baseline = assess_gold(panel, as_of=as_of, series_quality=_quality())

    mutated = panel.copy()
    mutated.loc[mutated.index > as_of, ["etf_open", "etf_high", "etf_low", "etf_close"]] *= 10.0
    mutated.loc[mutated.index > as_of, ["xauusd", "sge_cny_g"]] *= 10.0
    changed = assess_gold(mutated, as_of=as_of, series_quality=_quality())

    assert baseline.to_dict() == changed.to_dict()


def test_deterministic_dict_and_column_order():
    panel = _panel(regime="up")
    first = assess_gold(panel, as_of=panel.index[-1], series_quality=_quality())
    second = assess_gold(panel.copy(), as_of=panel.index[-1], series_quality=_quality())
    shuffled = assess_gold(panel[list(reversed(panel.columns))], as_of=panel.index[-1], series_quality=_quality())

    assert first.to_dict() == second.to_dict() == shuffled.to_dict()


def test_backtest_executes_next_open_and_costs_reduce_equity():
    panel = _panel(n=3600, start="2013-01-01", regime="up")
    backtest = run_gold_backtest(panel, GoldParams(cost_bps=0.0), start_date=date(2017, 1, 1))
    assert backtest.trades, "expected at least one trade"
    assert "out_of_sample_2022_2026" in backtest.windows

    dates = list(panel.index)
    for trade in backtest.trades:
        signal_date = pd.Timestamp(trade["signal_date"])
        exec_date = pd.Timestamp(trade["exec_date"])
        assert exec_date > signal_date
        next_session = dates[dates.index(signal_date) + 1]
        assert exec_date == next_session
        assert trade["price"] == pytest.approx(float(panel.loc[exec_date, "etf_open"]))

    cheap = run_gold_backtest(panel, GoldParams(cost_bps=0.0), start_date=date(2017, 1, 1))
    costly = run_gold_backtest(panel, GoldParams(cost_bps=200.0), start_date=date(2017, 1, 1))
    assert len(cheap.trades) == len(costly.trades)
    assert float(costly.strategy_equity.iloc[-1]) < float(cheap.strategy_equity.iloc[-1])


def test_direction_for_action_mapping():
    assert direction_for_action("buy") == "up"
    assert direction_for_action("add") == "up"
    assert direction_for_action("hold") == "not_down"
    assert direction_for_action("reduce") == "not_up"
    assert direction_for_action("sell") == "not_up"
    assert direction_for_action("avoid") == "not_up"
    assert direction_for_action("watch") is None


def test_aggregate_score_handles_empty_and_zero_factors():
    score, normalized, coverage, agreement = aggregate_score({})
    assert score is None and normalized == 0.0 and coverage == 0.0 and agreement == 0.0

    zero = {key: 0.0 for key, _label, _weight in FACTOR_WEIGHTS}
    score, normalized, coverage, agreement = aggregate_score(zero)
    assert score == 50 and normalized == 0.0
    assert coverage == pytest.approx(1.0)
    assert agreement == 0.0
