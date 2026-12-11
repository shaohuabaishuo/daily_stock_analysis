# -*- coding: utf-8 -*-
"""Deterministic gold trend assessment and rule backtest (pure logic, no I/O).

The engine is deliberately free of network, database, LLM and randomness:
the same input panel must always produce the same assessment and the same
JSON payload.  v1 scoring uses only reproducible price/rate series:

- 518880 daily bars -> trend structure, momentum, trend quality, mean
  reversion, volatility, ATR;
- XAU/USD and Shanghai Gold Au99.99 -> CNY synthetic price and domestic
  premium;
- USD/CNY -> FX conversion and a macro sub-factor;
- US10Y (and optional DXY/VIX) -> opportunity cost / USD strength;
- SPDR gold holdings -> institutional flow.

News and event risk never enter the score.  They are only a checklist in the
human-readable report.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.core.etf_rotation import (
    TRADING_DAYS_PER_YEAR,
    annualized_volatility,
    compute_extended_metrics,
    trend_regression_stats,
)
from src.schemas.decision_scale import action_for_score

ENGINE_VERSION = "gold-trend-v1"
HORIZON = "medium"
INSTRUMENT = "518880"
MARKET = "cn"

TROY_OUNCE_GRAMS = 31.1034768
MIN_COVERAGE = 0.60
LOW_CONFIDENCE_BULLISH = 55
AGREEMENT_PIVOT = 0.45
AGREEMENT_SPAN = 0.55

# v1 weights are frozen: never fitted on the backtest window.
FACTOR_WEIGHTS: Tuple[Tuple[str, str, float], ...] = (
    ("trend_structure", "趋势结构", 0.25),
    ("momentum", "动量", 0.20),
    ("trend_quality", "趋势质量", 0.10),
    ("mean_reversion", "均值回归/超买超卖", 0.10),
    ("macro", "宏观", 0.20),
    ("premium_tracking", "国内溢价/跟踪", 0.10),
    ("institutional_flow", "机构资金流", 0.05),
)
FACTOR_WEIGHT_MAP: Dict[str, float] = {key: weight for key, _label, weight in FACTOR_WEIGHTS}
TOTAL_FACTOR_WEIGHT = sum(FACTOR_WEIGHT_MAP.values())

# Key series that drive the freshness term of the confidence formula.
FRESHNESS_SERIES = ("etf_518880", "xauusd_spot", "usdcny", "sge_au9999")

BACKTEST_HORIZONS = ("5d", "20d", "60d")
DEFAULT_BACKTEST_START = "2017-01-01"
OUT_OF_SAMPLE_START = "2022-01-01"
IN_SAMPLE_END = "2021-12-31"


@dataclass(frozen=True)
class GoldParams:
    """Frozen strategy parameters for one assessment / backtest run."""

    engine_version: str = ENGINE_VERSION
    cost_bps: float = 8.0
    entry_score: int = 60
    entry_confidence: int = 55
    exit_score: int = 40
    min_hold_days: int = 0
    neutral_band_pct: float = 2.0

    def __post_init__(self) -> None:
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be >= 0")
        if not 0 <= self.exit_score < self.entry_score <= 100:
            raise ValueError("exit_score must be < entry_score and both within 0..100")
        if not 0 <= self.entry_confidence <= 100:
            raise ValueError("entry_confidence must be within 0..100")
        if self.min_hold_days < 0:
            raise ValueError("min_hold_days must be >= 0")
        if self.neutral_band_pct < 0:
            raise ValueError("neutral_band_pct must be >= 0")


@dataclass(frozen=True)
class GoldTrade:
    """One round-trip leg of the rule backtest."""

    signal_date: pd.Timestamp
    exec_date: pd.Timestamp
    side: str
    price: float
    turnover: float
    reason: str
    deferred: bool = False


@dataclass
class GoldAssessment:
    """Assessment snapshot for one as-of date."""

    as_of: Any
    price_as_of: Any
    status: str
    action: str
    score: Optional[int]
    confidence: int
    regime: str
    horizon: str
    metrics: Dict[str, Optional[float]]
    factors: List[Dict[str, Any]]
    coverage: float
    agreement: float
    freshness: float
    guardrail_reason: Optional[str]
    invalidation_price: Optional[float]
    stop_loss: Optional[float]
    target_price: Optional[float]
    exit_rule: str
    position_band: Tuple[float, float]
    horizon_scores: Dict[str, Optional[int]]
    warnings: List[str]
    engine_version: str = ENGINE_VERSION

    def to_dict(self, *, digits: int = 6) -> Dict[str, Any]:
        """Return a stable JSON-serialisable payload (fixed rounding)."""

        return {
            "engine_version": self.engine_version,
            "as_of": _iso_date(self.as_of),
            "price_as_of": _iso_date(self.price_as_of),
            "status": self.status,
            "action": self.action,
            "score": self.score,
            "confidence": self.confidence,
            "regime": self.regime,
            "horizon": self.horizon,
            "metrics": {key: _round_opt(value, digits) for key, value in self.metrics.items()},
            "factors": [
                {
                    "key": factor["key"],
                    "label": factor["label"],
                    "weight": _round_opt(factor["weight"], digits),
                    "raw_score": _round_opt(factor["raw_score"], digits),
                    "contribution": _round_opt(factor["contribution"], digits),
                    "available": bool(factor["available"]),
                    "detail": {
                        key: (
                            value
                            if isinstance(value, bool)
                            else (_round_opt(value, digits) if isinstance(value, (int, float)) else value)
                        )
                        for key, value in factor["detail"].items()
                    },
                }
                for factor in self.factors
            ],
            "coverage": _round_opt(self.coverage, digits),
            "agreement": _round_opt(self.agreement, digits),
            "freshness": _round_opt(self.freshness, digits),
            "guardrail_reason": self.guardrail_reason,
            "invalidation_price": _round_opt(self.invalidation_price, digits),
            "stop_loss": _round_opt(self.stop_loss, digits),
            "target_price": _round_opt(self.target_price, digits),
            "position_band": [round(self.position_band[0], 2), round(self.position_band[1], 2)],
            "exit_rule": self.exit_rule,
            "horizon_scores": dict(self.horizon_scores),
            "warnings": list(self.warnings),
        }


@dataclass
class GoldBacktest:
    """Rule backtest result with all three benchmark curves."""

    start: Any
    end: Any
    windows: Dict[str, Dict[str, Dict[str, Optional[float]]]]
    verdict: Dict[str, Dict[str, Any]]
    trades: List[Dict[str, Any]]
    params: Dict[str, Any]
    strategy_equity: Optional[pd.Series] = None
    buy_hold_equity: Optional[pd.Series] = None
    ma200_equity: Optional[pd.Series] = None

    def to_dict(self, *, digits: int = 6) -> Dict[str, Any]:
        return {
            "engine_version": self.params.get("engine_version", ENGINE_VERSION),
            "start": _iso_date(self.start),
            "end": _iso_date(self.end),
            "params": {
                key: _round_opt(value, digits) if isinstance(value, float) else value
                for key, value in self.params.items()
            },
            "windows": {
                window: {
                    label: {key: _round_opt(value, digits) for key, value in metrics.items()}
                    for label, metrics in labels.items()
                }
                for window, labels in self.windows.items()
            },
            "verdict": self.verdict,
            "trades": [
                {
                    "signal_date": _iso_date(trade["signal_date"]),
                    "exec_date": _iso_date(trade["exec_date"]),
                    "side": trade["side"],
                    "price": _round_opt(trade["price"], digits),
                    "turnover": _round_opt(trade["turnover"], digits),
                    "reason": trade["reason"],
                    "deferred": bool(trade.get("deferred", False)),
                }
                for trade in self.trades
            ],
            "trade_count": len(self.trades),
        }


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _round_opt(value: Any, digits: int = 6) -> Optional[float]:
    if not _finite(value):
        return None
    rounded = round(float(value), digits)
    # Avoid a negative zero leaking into deterministic JSON.
    return 0.0 if rounded == 0 else rounded


def _iso_date(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return None


def _clip(value: float, low: float = -2.0, high: float = 2.0) -> float:
    return max(low, min(high, float(value)))


def _numeric(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index, dtype=float)
    values = pd.to_numeric(pd.Series(series, index=index), errors="coerce")
    return values.replace([math.inf, -math.inf], np.nan)


def _clamp_score(raw: float) -> int:
    return int(max(0, min(100, math.floor(round(raw, 10)))))


def _timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize() if ts == ts.normalize() else ts


def _rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Causal Wilder RSI; exact flat windows map to 50."""

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rsi = pd.Series(np.nan, index=close.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain <= 0) & (avg_loss <= 0)
    loss_zero = valid & (avg_loss <= 0) & (avg_gain > 0)
    gain_zero = valid & (avg_gain <= 0) & (avg_loss > 0)
    regular = valid & ~both_zero & ~loss_zero & ~gain_zero
    if regular.any():
        rs = avg_gain[regular] / avg_loss[regular]
        rsi.loc[regular] = 100.0 - 100.0 / (1.0 + rs)
    rsi.loc[loss_zero] = 100.0
    rsi.loc[gain_zero] = 0.0
    rsi.loc[both_zero] = 50.0
    return rsi


def _atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=True)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _normalize_panel(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None).normalize()
    else:
        if frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)
        frame.index = frame.index.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute every causal feature used by scoring and the backtest."""

    frame = _normalize_panel(panel)
    index = frame.index
    close = _numeric(frame.get("etf_close"), index)
    high = _numeric(frame.get("etf_high"), index)
    low = _numeric(frame.get("etf_low"), index)
    close = close.where(close > 0)
    high = high.where(high > 0)
    low = low.where(low > 0)

    features = pd.DataFrame(index=index)
    features["close"] = close
    features["high"] = high
    features["low"] = low

    for window in (20, 60, 120, 200):
        features[f"ma{window}"] = close.rolling(window, min_periods=window).mean()

    features["ma60_slope_20d"] = features["ma60"] / features["ma60"].shift(20) - 1.0
    features["rsi14"] = _rsi_wilder(close, 14)
    features["atr14"] = _atr_wilder(high, low, close, 14)

    closes_frame = pd.DataFrame({"close": close})
    for window in (20, 60):
        vol = annualized_volatility(closes_frame, window)
        features[f"vol{window}"] = vol["close"]
        features[f"ret{window}"] = close / close.shift(window) - 1.0
    features["ret120"] = close / close.shift(120) - 1.0

    slope, r2 = trend_regression_stats(closes_frame, 60)
    features["trend_slope_60"] = slope["close"]
    features["trend_r2_60"] = r2["close"]
    features["stretch_atr"] = (close - features["ma20"]) / features["atr14"].where(
        features["atr14"] > 1e-12
    )
    features["low20"] = low.rolling(20, min_periods=20).min()
    features["high120"] = high.rolling(120, min_periods=120).max()

    xau = _numeric(frame.get("xauusd"), index)
    sge = _numeric(frame.get("sge_cny_g"), index)
    usdcny = _numeric(frame.get("usdcny"), index)
    us10y = _numeric(frame.get("us10y"), index)
    dxy = _numeric(frame.get("dxy"), index)
    vix = _numeric(frame.get("vix"), index)
    spdr = _numeric(frame.get("spdr_gold_tonnes"), index)

    synthetic_cny_per_gram = xau * usdcny / TROY_OUNCE_GRAMS
    features["xauusd"] = xau
    features["sge_cny_g"] = sge
    features["usdcny"] = usdcny
    features["us10y"] = us10y
    features["dxy"] = dxy
    features["vix"] = vix
    features["spdr_gold_tonnes"] = spdr
    features["synthetic_cny_per_gram"] = synthetic_cny_per_gram

    premium = sge / synthetic_cny_per_gram.where(synthetic_cny_per_gram > 0) - 1.0
    premium_mean = premium.rolling(20, min_periods=20).mean()
    premium_std = premium.rolling(20, min_periods=20).std(ddof=0)
    features["sge_premium"] = premium
    features["premium_z"] = (premium - premium_mean) / premium_std.where(premium_std > 1e-12)

    sge_ret20 = sge / sge.shift(20) - 1.0
    features["tracking_20d"] = features["ret20"] - sge_ret20
    implied_grams = close / sge.where(sge > 0)
    implied_median = implied_grams.rolling(60, min_periods=20).median()
    features["etf_implied_grams"] = implied_grams
    features["etf_implied_grams_median60"] = implied_median
    features["etf_implied_grams_deviation"] = implied_grams / implied_median.where(
        implied_median > 0
    ) - 1.0

    features["usdcny_chg20"] = usdcny / usdcny.shift(20) - 1.0
    features["dxy_chg20"] = dxy / dxy.shift(20) - 1.0
    features["us10y_chg20_bp"] = (us10y - us10y.shift(20)) * 100.0
    features["spdr_chg20"] = spdr / spdr.shift(20) - 1.0
    return features


# ---------------------------------------------------------------------------
# Factor scoring
# ---------------------------------------------------------------------------


def _blend(components: Sequence[Tuple[float, Optional[float]]]) -> Optional[float]:
    """Weighted average over the components that are actually available."""

    usable = [(weight, value) for weight, value in components if _finite(value)]
    if not usable:
        return None
    total = sum(weight for weight, _ in usable)
    if total <= 1e-12:
        return None
    return sum(weight * float(value) for weight, value in usable) / total


def _fp(value: Any) -> Optional[float]:
    return float(value) if _finite(value) else None


def _trend_structure_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    close, ma20, ma60, ma120 = row["close"], row["ma20"], row["ma60"], row["ma120"]
    detail = {
        "close": _fp(close),
        "ma20": _fp(ma20),
        "ma60": _fp(ma60),
        "ma120": _fp(ma120),
        "ma60_slope_20d": _fp(row["ma60_slope_20d"]),
    }
    if not all(_finite(value) for value in (close, ma20, ma60, ma120)):
        return None, detail

    if close > ma20 > ma60 > ma120:
        structure = 2.0
    elif close > ma20 and ma20 > ma60:
        structure = 1.0
    elif close < ma20 < ma60 < ma120:
        structure = -2.0
    elif close < ma20 and ma20 < ma60:
        structure = -1.0
    else:
        structure = 0.0
    detail["structure"] = structure

    slope = row["ma60_slope_20d"]
    if not _finite(slope):
        return structure, detail
    slope_score = _clip(float(slope) / 0.05, -2.0, 2.0)
    detail["slope_score"] = slope_score
    return _clip(0.5 * structure + 0.5 * slope_score), detail


def _momentum_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    detail = {
        "ret20": _fp(row["ret20"]),
        "ret60": _fp(row["ret60"]),
        "vol20": _fp(row["vol20"]),
        "vol60": _fp(row["vol60"]),
        "ma200": _fp(row["ma200"]),
    }
    components: List[Tuple[float, Optional[float]]] = []
    ret20, vol20 = row["ret20"], row["vol20"]
    if _finite(ret20) and _finite(vol20):
        if float(vol20) > 1e-12:
            components.append(
                (0.6, _clip(float(ret20) / (float(vol20) * math.sqrt(20.0 / TRADING_DAYS_PER_YEAR))))
            )
        else:
            components.append((0.6, 2.0 if ret20 > 0 else (-2.0 if ret20 < 0 else 0.0)))
    ret60, vol60 = row["ret60"], row["vol60"]
    if _finite(ret60) and _finite(vol60):
        if float(vol60) > 1e-12:
            components.append(
                (0.4, _clip(float(ret60) / (float(vol60) * math.sqrt(60.0 / TRADING_DAYS_PER_YEAR))))
            )
        else:
            components.append((0.4, 2.0 if ret60 > 0 else (-2.0 if ret60 < 0 else 0.0)))
    raw = _blend(components)
    if raw is None:
        return None, detail
    close, ma200 = row["close"], row["ma200"]
    if _finite(close) and _finite(ma200) and float(close) < float(ma200):
        raw = min(raw, 0.0)
        detail["ma200_cap"] = True
    return raw, detail


def _trend_quality_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    r2, slope = row["trend_r2_60"], row["trend_slope_60"]
    detail = {"trend_r2_60": _fp(r2), "trend_slope_60": _fp(slope)}
    if not _finite(r2) or not _finite(slope):
        return None, detail
    if r2 >= 0.7:
        score = 2.0 if slope > 0 else (-2.0 if slope < 0 else 0.0)
    elif r2 >= 0.5:
        score = 1.0 if slope > 0 else (-1.0 if slope < 0 else 0.0)
    else:
        score = 0.0
    detail["score"] = score
    return score, detail


def _mean_reversion_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    rsi, stretch = row["rsi14"], row["stretch_atr"]
    detail = {"rsi14": _fp(rsi), "stretch_atr": _fp(stretch)}
    components: List[Tuple[float, Optional[float]]] = []
    if _finite(rsi):
        if rsi > 75:
            rsi_score = -1.5
        elif rsi >= 65:
            rsi_score = -0.5
        elif rsi < 30:
            rsi_score = 1.5
        elif rsi < 45:
            rsi_score = 0.5
        else:
            rsi_score = 0.0
        components.append((0.6, rsi_score))
        detail["rsi_score"] = rsi_score
    if _finite(stretch):
        stretch_score = _clip(-float(stretch) / 2.0, -2.0, 2.0)
        components.append((0.4, stretch_score))
        detail["stretch_score"] = stretch_score
    raw = _blend(components)
    return (None if raw is None else _clip(raw), detail)


def _macro_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    detail = {
        "dxy_chg20": _fp(row["dxy_chg20"]),
        "usdcny_chg20": _fp(row["usdcny_chg20"]),
        "us10y_chg20_bp": _fp(row["us10y_chg20_bp"]),
        "vix": _fp(row["vix"]),
    }
    components: List[Tuple[float, Optional[float]]] = []
    dxy_chg = row["dxy_chg20"]
    fx_chg = row["usdcny_chg20"]
    if _finite(dxy_chg):
        components.append((0.60, _clip(-float(dxy_chg) / 0.03, -2.0, 2.0)))
        detail["usd_source"] = "dxy"
    elif _finite(fx_chg):
        # USD/CNY is a noisier proxy than DXY; plan calls for a lower weight.
        components.append((0.36, _clip(-float(fx_chg) / 0.03, -2.0, 2.0)))
        detail["usd_source"] = "usdcny"
    rate_chg = row["us10y_chg20_bp"]
    if _finite(rate_chg):
        components.append((0.40, _clip(-float(rate_chg) / 50.0, -2.0, 2.0)))
    vix = row["vix"]
    if _finite(vix):
        components.append((0.15, _clip((float(vix) - 20.0) / 15.0, -1.0, 1.0)))
    raw = _blend(components)
    return (None if raw is None else _clip(raw), detail)


def _premium_tracking_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    z, tracking = row["premium_z"], row["tracking_20d"]
    detail = {"premium_z": _fp(z), "tracking_20d": _fp(tracking)}
    components: List[Tuple[float, Optional[float]]] = []
    if _finite(z):
        premium_score = 1.0 if z < -2.0 else (-1.0 if z > 2.0 else 0.0)
        components.append((1.0, premium_score))
        detail["premium_score"] = premium_score
    if _finite(tracking):
        # If the ETF has run ahead of Shanghai gold, fade the excess a little.
        components.append((1.0, _clip(-float(tracking) / 0.03, -0.5, 0.5)))
    raw = _blend(components)
    return (None if raw is None else _clip(raw), detail)


def _institutional_flow_score(row: pd.Series) -> Tuple[Optional[float], Dict[str, Any]]:
    chg = row["spdr_chg20"]
    detail = {"spdr_chg20": _fp(chg)}
    if not _finite(chg):
        return None, detail
    if chg > 0.01:
        score = 1.0
    elif chg < -0.01:
        score = -1.0
    else:
        score = 0.0
    detail["score"] = score
    return score, detail


_FACTOR_FUNCS = {
    "trend_structure": _trend_structure_score,
    "momentum": _momentum_score,
    "trend_quality": _trend_quality_score,
    "mean_reversion": _mean_reversion_score,
    "macro": _macro_score,
    "premium_tracking": _premium_tracking_score,
    "institutional_flow": _institutional_flow_score,
}


def score_factors(row: pd.Series) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[float]]]:
    """Score every frozen factor for one feature row."""

    factors: List[Dict[str, Any]] = []
    raw_by_key: Dict[str, Optional[float]] = {}
    for key, label, weight in FACTOR_WEIGHTS:
        raw, detail = _FACTOR_FUNCS[key](row)
        raw_by_key[key] = raw
        factors.append(
            {
                "key": key,
                "label": label,
                "weight": weight,
                "raw_score": raw,
                "contribution": (weight * raw / TOTAL_FACTOR_WEIGHT) if raw is not None else None,
                "available": raw is not None,
                "detail": detail,
            }
        )
    return factors, raw_by_key


def aggregate_score(raw_by_key: Mapping[str, Optional[float]]) -> Tuple[Optional[int], float, float, float]:
    """Return (score, S, coverage, agreement) from raw factor scores."""

    available_weight = 0.0
    weighted_sum = 0.0
    abs_sum = 0.0
    for key, weight in FACTOR_WEIGHT_MAP.items():
        raw = raw_by_key.get(key)
        if raw is None or not _finite(raw):
            continue
        available_weight += weight
        weighted_sum += weight * float(raw)
        abs_sum += weight * abs(float(raw))
    if available_weight <= 1e-12:
        return None, 0.0, 0.0, 0.0
    coverage = available_weight / TOTAL_FACTOR_WEIGHT
    normalized = weighted_sum / available_weight
    agreement = abs(weighted_sum) / abs_sum if abs_sum > 1e-12 else 0.0
    return _clamp_score(50.0 + 25.0 * normalized + 0.5), normalized, coverage, agreement


def _freshness(series_quality: Optional[Mapping[str, Mapping[str, Any]]], price_is_stale: bool) -> float:
    if series_quality is None:
        return 0.6 if price_is_stale else 1.0
    etf = series_quality.get("etf_518880") or {}
    if str(etf.get("status") or "error") == "error":
        return 0.0
    stale_count = 0
    for key in FRESHNESS_SERIES:
        info = series_quality.get(key) or {}
        if not info or str(info.get("status") or "error") != "ok":
            stale_count += 1
    if price_is_stale and stale_count == 0:
        stale_count = 1
    if stale_count == 0:
        return 1.0
    if stale_count == 1:
        return 0.6
    return 0.3


def _confidence(coverage: float, agreement: float, freshness: float) -> int:
    value = 100.0 * coverage * (AGREEMENT_PIVOT + AGREEMENT_SPAN * agreement) * freshness
    return int(max(0, min(100, round(value))))


def _regime(row: pd.Series) -> str:
    close, ma60, ma120 = row["close"], row["ma60"], row["ma120"]
    slope = row["ma60_slope_20d"]
    if not all(_finite(value) for value in (close, ma60, ma120, slope)):
        return "unknown"
    if close > ma60 > ma120 and slope > 0:
        return "uptrend"
    if close < ma60 < ma120 and slope < 0:
        return "downtrend"
    return "range"


def _position_band(score: Optional[int], confidence: int, status: str) -> Tuple[float, float]:
    if score is None or status == "data_insufficient":
        return (0.0, 0.0)
    if score >= 80 and confidence >= 70:
        return (10.0, 15.0)
    if score >= 60 and confidence >= 60:
        return (5.0, 10.0)
    if score >= 40 or confidence < 55:
        return (0.0, 5.0)
    return (0.0, 0.0)


def _levels(row: pd.Series, action: str) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    close = row["close"]
    atr = row["atr14"]
    ma20 = row["ma20"]
    ma60 = row["ma60"]
    low20 = row["low20"]
    high120 = row["high120"]

    if action in ("reduce", "sell"):
        invalidation = float(ma20) if _finite(ma20) else None
        return (
            invalidation,
            None,
            None,
            "持仓者：连续两日收盘跌破 MA20 视为退出信号；空仓者不新开仓",
        )

    invalidation = None
    if _finite(ma60) and _finite(low20):
        invalidation = max(float(ma60), float(low20))
    elif _finite(ma60):
        invalidation = float(ma60)
    elif _finite(low20):
        invalidation = float(low20)

    stop = None
    if _finite(close) and _finite(atr) and float(atr) > 0:
        stop = float(close) - 2.0 * float(atr)

    target = None
    if _finite(close) and _finite(atr) and float(atr) > 0:
        candidates = [float(close) + 3.0 * float(atr)]
        if _finite(high120) and float(high120) > float(close):
            candidates.append(float(high120))
        target = min(candidates)

    if action == "buy":
        rule = "收盘跌破失效位（max(MA60, 20日低点)）或评分降至 40 以下视为离场"
    else:
        rule = "动作未确认前不新开仓；参考失效位与止损位，确认转多后再执行"
    return invalidation, stop, target, rule


def _insufficient_assessment(
    *,
    as_of: Any,
    price_as_of: Any,
    warnings: Sequence[str],
    series_quality: Optional[Mapping[str, Mapping[str, Any]]],
    params: GoldParams,
    reason: str,
) -> GoldAssessment:
    freshness = _freshness(series_quality, price_is_stale=price_as_of is None)
    return GoldAssessment(
        as_of=as_of,
        price_as_of=price_as_of,
        status="data_insufficient",
        action="watch",
        score=None,
        confidence=0,
        regime="unknown",
        horizon=HORIZON,
        metrics={},
        factors=[],
        coverage=0.0,
        agreement=0.0,
        freshness=freshness,
        guardrail_reason=reason,
        invalidation_price=None,
        stop_loss=None,
        target_price=None,
        exit_rule="数据不足：不新开仓，等待下一交易日重新评估",
        position_band=(0.0, 0.0),
        horizon_scores={"short": None, "long": None},
        warnings=list(warnings),
        engine_version=params.engine_version,
    )


def assess_gold(
    panel: pd.DataFrame,
    *,
    as_of: Any = None,
    params: GoldParams = GoldParams(),
    series_quality: Optional[Mapping[str, Mapping[str, Any]]] = None,
    warnings: Optional[Sequence[str]] = None,
) -> GoldAssessment:
    """Assess gold for ``as_of`` using only data on or before that date.

    ``panel`` must already be as-of aligned by the data service: every row's
    macro columns carry the value that was actually known at that A-share
    close.  Prices dated after ``as_of`` are ignored here as a second guard.
    """

    notes = list(warnings or [])
    if panel is None or panel.empty:
        return _insufficient_assessment(
            as_of=as_of,
            price_as_of=None,
            warnings=notes + ["518880 日线不可用"],
            series_quality=series_quality,
            params=params,
            reason="etf_missing",
        )

    frame = _normalize_panel(panel)
    requested = _timestamp(as_of) if as_of is not None else frame.index[-1]
    history = frame.loc[frame.index <= requested]
    if history.empty:
        return _insufficient_assessment(
            as_of=as_of,
            price_as_of=None,
            warnings=notes + ["评估日之前没有可用行情"],
            series_quality=series_quality,
            params=params,
            reason="etf_missing",
        )

    features = build_features(history)
    valid_close = features["close"].dropna()
    if valid_close.empty:
        return _insufficient_assessment(
            as_of=as_of,
            price_as_of=None,
            warnings=notes + ["518880 日线缺少有效收盘价"],
            series_quality=series_quality,
            params=params,
            reason="etf_missing",
        )

    price_as_of = valid_close.index[-1]
    row = features.loc[price_as_of]
    price_is_stale = price_as_of.date() < requested.date()
    if price_is_stale:
        notes.append(
            f"518880 最新收盘为 {price_as_of.date():%Y-%m-%d}，早于评估日 "
            f"{requested.date():%Y-%m-%d}（数据过期）"
        )

    factors, raw_by_key = score_factors(row)
    score, _normalized, coverage, agreement = aggregate_score(raw_by_key)
    freshness = _freshness(series_quality, price_is_stale=price_is_stale)
    confidence = _confidence(coverage, agreement, freshness)
    regime = _regime(row)

    status = "stale" if price_is_stale else "ok"
    action = action_for_score(score) if score is not None else "watch"
    guardrail_reason: Optional[str] = None

    if score is None or coverage <= 1e-12:
        status = "data_insufficient"
        action = "watch"
        confidence = 0
        guardrail_reason = "coverage_zero"
    elif coverage < MIN_COVERAGE:
        confidence = min(confidence, 35)
        if action != "watch":
            guardrail_reason = f"coverage_below_{MIN_COVERAGE:.2f}"
        action = "watch"
    elif action == "buy" and confidence < LOW_CONFIDENCE_BULLISH:
        guardrail_reason = f"low_confidence_bullish:{confidence}<{LOW_CONFIDENCE_BULLISH}"
        action = "watch"

    invalidation, stop, target, exit_rule = _levels(row, action)
    band = _position_band(score, confidence, status)

    short_score = None
    if _finite(raw_by_key.get("momentum")):
        short_score = _clamp_score(50.0 + 25.0 * float(raw_by_key["momentum"]) + 0.5)
    trend_components = [
        (0.6, raw_by_key.get("trend_structure")),
        (0.4, raw_by_key.get("trend_quality")),
    ]
    long_raw = _blend(trend_components)
    long_score = _clamp_score(50.0 + 25.0 * long_raw + 0.5) if long_raw is not None else None

    deviation = row["etf_implied_grams_deviation"]
    if _finite(deviation) and abs(float(deviation)) > 0.03:
        notes.append(
            "ETF 隐含克/份偏离 60 日中位数 "
            f"{float(deviation) * 100:+.2f}%，请核对份额与跟踪基准"
        )

    metrics = {
        "close": _fp(row["close"]),
        "ma20": _fp(row["ma20"]),
        "ma60": _fp(row["ma60"]),
        "ma120": _fp(row["ma120"]),
        "ma200": _fp(row["ma200"]),
        "ma60_slope_20d": _fp(row["ma60_slope_20d"]),
        "rsi14": _fp(row["rsi14"]),
        "atr14": _fp(row["atr14"]),
        "vol20": _fp(row["vol20"]),
        "vol60": _fp(row["vol60"]),
        "ret20": _fp(row["ret20"]),
        "ret60": _fp(row["ret60"]),
        "ret120": _fp(row["ret120"]),
        "stretch_atr": _fp(row["stretch_atr"]),
        "trend_slope_60": _fp(row["trend_slope_60"]),
        "trend_r2_60": _fp(row["trend_r2_60"]),
        "xauusd": _fp(row["xauusd"]),
        "usdcny": _fp(row["usdcny"]),
        "synthetic_cny_per_gram": _fp(row["synthetic_cny_per_gram"]),
        "sge_cny_per_gram": _fp(row["sge_cny_g"]),
        "sge_premium": _fp(row["sge_premium"]),
        "etf_implied_grams": _fp(row["etf_implied_grams"]),
        "etf_implied_grams_median60": _fp(row["etf_implied_grams_median60"]),
        "tracking_20d": _fp(row["tracking_20d"]),
        "us10y": _fp(row["us10y"]),
        "dxy": _fp(row["dxy"]),
        "vix": _fp(row["vix"]),
        "spdr_gold_tonnes": _fp(row["spdr_gold_tonnes"]),
        "premium_z": _fp(row["premium_z"]),
        "low20": _fp(row["low20"]),
        "high120": _fp(row["high120"]),
    }

    return GoldAssessment(
        as_of=requested.date(),
        price_as_of=price_as_of.date(),
        status=status,
        action=action,
        score=score,
        confidence=int(confidence),
        regime=regime,
        horizon=HORIZON,
        metrics=metrics,
        factors=factors,
        coverage=coverage,
        agreement=agreement,
        freshness=freshness,
        guardrail_reason=guardrail_reason,
        invalidation_price=invalidation,
        stop_loss=stop,
        target_price=target,
        exit_rule=exit_rule,
        position_band=band,
        horizon_scores={"short": short_score, "long": long_score},
        warnings=notes,
        engine_version=params.engine_version,
    )


# ---------------------------------------------------------------------------
# Rule backtest
# ---------------------------------------------------------------------------


def _row_signal(
    features: pd.DataFrame,
    position: int,
) -> Tuple[Optional[int], int, Optional[float], Optional[float], Optional[float]]:
    row = features.iloc[position]
    _factors, raw_by_key = score_factors(row)
    score, _normalized, coverage, agreement = aggregate_score(raw_by_key)
    confidence = _confidence(coverage, agreement, 1.0)

    action = action_for_score(score) if score is not None else "watch"
    if score is None or coverage <= 1e-12:
        confidence = 0
        action = "watch"
    elif coverage < MIN_COVERAGE:
        confidence = min(confidence, 35)
        action = "watch"
    elif action == "buy" and confidence < LOW_CONFIDENCE_BULLISH:
        action = "watch"

    invalidation = None
    if _finite(row["ma60"]) and _finite(row["low20"]):
        invalidation = max(float(row["ma60"]), float(row["low20"]))
    elif _finite(row["ma60"]):
        invalidation = float(row["ma60"])
    elif _finite(row["low20"]):
        invalidation = float(row["low20"])
    stop = None
    if _finite(row["close"]) and _finite(row["atr14"]):
        stop = float(row["close"]) - 2.0 * float(row["atr14"])
    close = float(row["close"]) if _finite(row["close"]) else None
    return score, int(confidence), invalidation, stop, close


def _execute_price(row: pd.Series) -> Optional[float]:
    open_px = row["etf_open"] if "etf_open" in row.index else None
    close_px = row["etf_close"] if "etf_close" in row.index else None
    if _finite(open_px) and float(open_px) > 0:
        return float(open_px)
    if _finite(close_px) and float(close_px) > 0:
        return float(close_px)
    return None


def _metrics_for_window(
    equity: pd.Series,
    trades: Sequence[GoldTrade],
) -> Dict[str, Optional[float]]:
    if equity is None or len(equity.dropna()) < 2:
        return {
            "total_return": None,
            "cagr": None,
            "ann_vol": None,
            "sharpe": None,
            "max_drawdown": None,
            "calmar": None,
            "annual_turnover": None,
            "trade_count": float(len(trades)),
        }
    metrics = compute_extended_metrics(equity, None, trades)
    result: Dict[str, Optional[float]] = {}
    for key in (
        "total_return",
        "cagr",
        "ann_vol",
        "sharpe",
        "max_drawdown",
        "calmar",
        "annual_turnover",
    ):
        result[key] = _fp(metrics.get(key))
    result["trade_count"] = float(len(trades))
    return result


def _run_curve(
    dates: pd.DatetimeIndex,
    frame: pd.DataFrame,
    signals: Sequence[Tuple[Optional[int], int, Optional[float], Optional[float], Optional[float]]],
    params: GoldParams,
) -> Tuple[pd.Series, List[GoldTrade], int]:
    """Run the binary long/cash rule; signals at close t execute at t+1 open."""

    cash = 1.0
    shares = 0.0
    entry_position: Optional[int] = None
    pending: Optional[Tuple[str, pd.Timestamp, str, int]] = None
    equity_values: List[float] = []
    trades: List[GoldTrade] = []
    deferred = 0
    last_equity = 1.0
    cost_rate = params.cost_bps / 10000.0

    for position, day in enumerate(dates):
        row = frame.loc[day]
        close_px = row.get("etf_close")
        close_ok = _finite(close_px) and float(close_px) > 0

        if pending is not None:
            side, signal_day, reason, signal_position = pending
            exec_px = _execute_price(row)
            if exec_px is None:
                deferred += 1
            elif side == "enter" and shares == 0:
                shares = cash * (1.0 - cost_rate) / exec_px
                cash = 0.0
                entry_position = position
                trades.append(
                    GoldTrade(
                        signal_date=signal_day,
                        exec_date=day,
                        side="buy",
                        price=exec_px,
                        turnover=1.0,
                        reason=reason,
                        deferred=position != signal_position + 1,
                    )
                )
                pending = None
            elif side == "exit" and shares > 0:
                cash = shares * exec_px * (1.0 - cost_rate)
                shares = 0.0
                entry_position = None
                trades.append(
                    GoldTrade(
                        signal_date=signal_day,
                        exec_date=day,
                        side="sell",
                        price=exec_px,
                        turnover=1.0,
                        reason=reason,
                        deferred=position != signal_position + 1,
                    )
                )
                pending = None
            elif side == "enter" and shares > 0:
                pending = None

        if shares > 0 and close_ok:
            equity = shares * float(close_px)
        elif shares > 0:
            equity = last_equity
        else:
            equity = cash
        equity_values.append(float(equity))
        last_equity = float(equity)

        score, confidence, invalidation, _stop, signal_close = signals[position]
        if score is None:
            continue
        if shares > 0:
            held = position - (entry_position if entry_position is not None else position)
            should_exit = score <= params.exit_score
            if not should_exit and _finite(invalidation) and _finite(signal_close):
                should_exit = float(signal_close) < float(invalidation)
            if should_exit and held >= params.min_hold_days and pending is None:
                pending = (
                    "exit",
                    day,
                    "score_exit" if score <= params.exit_score else "invalidation",
                    position,
                )
        else:
            if score >= params.entry_score and confidence >= params.entry_confidence and pending is None:
                pending = ("enter", day, "score_entry", position)

    equity_series = pd.Series(equity_values, index=dates, dtype=float, name="strategy")
    return equity_series, trades, deferred


def _benchmark_buy_hold(
    dates: pd.DatetimeIndex,
    frame: pd.DataFrame,
    params: GoldParams,
) -> pd.Series:
    cost_rate = params.cost_bps / 10000.0
    shares = 0.0
    cash = 1.0
    pending_buy = True
    values: List[float] = []
    last = 1.0
    for position, day in enumerate(dates):
        row = frame.loc[day]
        close_px = row.get("etf_close")
        # Match the strategy's earliest possible execution (t+1 open).
        if pending_buy and position > 0:
            px = _execute_price(row)
            if px is not None:
                shares = cash * (1.0 - cost_rate) / px
                cash = 0.0
                pending_buy = False
        if shares > 0 and _finite(close_px) and float(close_px) > 0:
            value = shares * float(close_px)
        elif shares > 0:
            value = last
        else:
            value = cash
        values.append(float(value))
        last = float(value)
    return pd.Series(values, index=dates, dtype=float, name="buy_hold")


def _benchmark_ma200(
    dates: pd.DatetimeIndex,
    frame: pd.DataFrame,
    features: pd.DataFrame,
    params: GoldParams,
) -> pd.Series:
    cost_rate = params.cost_bps / 10000.0
    shares = 0.0
    cash = 1.0
    pending: Optional[str] = "enter"
    values: List[float] = []
    last = 1.0
    for position, day in enumerate(dates):
        row = frame.loc[day]
        close_px = row.get("etf_close")
        close_ok = _finite(close_px) and float(close_px) > 0
        if pending is not None and position > 0:
            px = _execute_price(row)
            if px is not None and pending == "enter" and shares == 0:
                shares = cash * (1.0 - cost_rate) / px
                cash = 0.0
                pending = None
            elif px is not None and pending == "exit" and shares > 0:
                cash = shares * px * (1.0 - cost_rate)
                shares = 0.0
                pending = None
        if shares > 0 and close_ok:
            value = shares * float(close_px)
        elif shares > 0:
            value = last
        else:
            value = cash
        values.append(float(value))
        last = float(value)

        close = features.iloc[position]["close"]
        ma200 = features.iloc[position]["ma200"]
        if not (_finite(close) and _finite(ma200)):
            continue
        if shares > 0 and close < ma200 and pending is None:
            pending = "exit"
        elif shares == 0 and close > ma200 and pending is None:
            pending = "enter"
    return pd.Series(values, index=dates, dtype=float, name="ma200")


def _window_slice(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    return series.loc[(series.index >= start) & (series.index <= end)]


def _verdict_for_window(
    window: str,
    labels: Dict[str, Dict[str, Optional[float]]],
) -> Dict[str, Any]:
    strategy = labels["strategy"]

    def _excess(base_key: str) -> Optional[float]:
        s = strategy.get("cagr")
        b = labels[base_key].get("cagr")
        if s is None or b is None:
            return None
        return float(s) - float(b)

    excess_buy_hold = _excess("buy_hold")
    excess_ma200 = _excess("ma200")
    beat_buy_hold = excess_buy_hold is not None and excess_buy_hold > 1e-9
    beat_ma200 = excess_ma200 is not None and excess_ma200 > 1e-9
    has_edge = bool(beat_buy_hold and beat_ma200)
    if excess_buy_hold is None or excess_ma200 is None:
        text = "可回测数据不足，无法判定是否跑赢基准"
    elif has_edge:
        text = "策略同时跑赢买入持有与 200 日均线"
    elif beat_buy_hold:
        text = "策略跑赢买入持有，但未跑赢 200 日均线"
    elif beat_ma200:
        text = "策略跑赢 200 日均线，但未跑赢买入持有"
    else:
        text = "策略未跑赢买入持有或 200 日均线：无优势"
    return {
        "window": window,
        "excess_cagr_vs_buy_hold": excess_buy_hold,
        "excess_cagr_vs_ma200": excess_ma200,
        "beat_buy_hold": bool(beat_buy_hold),
        "beat_ma200": bool(beat_ma200),
        "has_edge": has_edge,
        "text": text,
        "strategy_cagr": strategy.get("cagr"),
        "buy_hold_cagr": labels["buy_hold"].get("cagr"),
        "ma200_cagr": labels["ma200"].get("cagr"),
    }


def run_gold_backtest(
    panel: pd.DataFrame,
    params: GoldParams = GoldParams(),
    *,
    start_date: Any = DEFAULT_BACKTEST_START,
) -> GoldBacktest:
    """Simulate the score card with next-open execution and benchmark curves.

    Signals use only data available at each close; the execution price is the
    next session's open (next close when the open is missing).  Positions are
    binary: fully long 518880 or fully in cash.
    """

    empty_params = {
        "engine_version": params.engine_version,
        "cost_bps": params.cost_bps,
        "entry_score": params.entry_score,
        "entry_confidence": params.entry_confidence,
        "exit_score": params.exit_score,
        "min_hold_days": params.min_hold_days,
    }
    if panel is None or panel.empty:
        return GoldBacktest(
            start=None, end=None, windows={}, verdict={}, trades=[], params=empty_params
        )

    frame = _normalize_panel(panel)
    features = build_features(frame)

    start_ts = _timestamp(start_date)
    candidates = [
        position
        for position, day in enumerate(frame.index)
        if day >= start_ts
        and _finite(features["close"].iloc[position])
        and _finite(features["ma200"].iloc[position])
    ]
    if not candidates:
        return GoldBacktest(
            start=None, end=None, windows={}, verdict={}, trades=[], params=empty_params
        )

    start_position = candidates[0]
    frame = frame.iloc[start_position:]
    features = features.iloc[start_position:]
    dates = frame.index

    signals = [_row_signal(features, position) for position in range(len(features))]
    strategy, trades, _deferred = _run_curve(dates, frame, signals, params)
    buy_hold = _benchmark_buy_hold(dates, frame, params)
    ma200 = _benchmark_ma200(dates, frame, features, params)

    window_specs = (
        ("full", dates[0], dates[-1]),
        ("in_sample_2017_2021", pd.Timestamp("2017-01-01"), pd.Timestamp(IN_SAMPLE_END)),
        ("out_of_sample_2022_2026", pd.Timestamp(OUT_OF_SAMPLE_START), dates[-1]),
    )
    windows: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    verdict: Dict[str, Dict[str, Any]] = {}
    for window_name, window_start, window_end in window_specs:
        if window_end < window_start or window_end < dates[0] or window_start > dates[-1]:
            continue
        start = max(window_start, dates[0])
        end = min(window_end, dates[-1])
        window_trades = [trade for trade in trades if start <= trade.exec_date <= end]
        labels = {
            "strategy": _metrics_for_window(_window_slice(strategy, start, end), window_trades),
            "buy_hold": _metrics_for_window(_window_slice(buy_hold, start, end), []),
            "ma200": _metrics_for_window(_window_slice(ma200, start, end), []),
        }
        windows[window_name] = labels
        verdict[window_name] = _verdict_for_window(window_name, labels)

    return GoldBacktest(
        start=dates[0].date(),
        end=dates[-1].date(),
        windows=windows,
        verdict=verdict,
        trades=[
            {
                "signal_date": trade.signal_date,
                "exec_date": trade.exec_date,
                "side": trade.side,
                "price": trade.price,
                "turnover": trade.turnover,
                "reason": trade.reason,
                "deferred": trade.deferred,
            }
            for trade in trades
        ],
        params=empty_params,
        strategy_equity=strategy,
        buy_hold_equity=buy_hold,
        ma200_equity=ma200,
    )


# ---------------------------------------------------------------------------
# Outcome direction mapping
# ---------------------------------------------------------------------------


def direction_for_action(action: str) -> Optional[str]:
    """Map a gold action to the DecisionSignal direction vocabulary."""

    normalized = str(action or "").strip().lower()
    if normalized in ("buy", "add"):
        return "up"
    if normalized in ("hold",):
        return "not_down"
    if normalized in ("reduce", "sell", "avoid"):
        return "not_up"
    if normalized in ("watch",):
        return None
    return None


def aggregate_outcomes(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Hit-rate summary used by the report's recent-outcome section."""

    completed = [row for row in rows if str(row.get("eval_status") or "") == "completed"]
    by_horizon: Dict[str, Dict[str, Any]] = {}
    for horizon in BACKTEST_HORIZONS:
        subset = [row for row in completed if row.get("horizon") == horizon]
        correct = [row for row in subset if row.get("direction_correct") is True]
        returns = [
            float(row["return_pct"])
            for row in subset
            if row.get("return_pct") is not None and _finite(row["return_pct"])
        ]
        by_horizon[horizon] = {
            "completed": len(subset),
            "correct": len(correct),
            "hit_rate": (len(correct) / len(subset)) if subset else None,
            "avg_return_pct": (sum(returns) / len(returns)) if returns else None,
        }

    by_action: Dict[str, Dict[str, Any]] = {}
    for row in completed:
        action = str(row.get("action") or "unknown")
        bucket = by_action.setdefault(action, {"completed": 0, "correct": 0})
        bucket["completed"] += 1
        if row.get("direction_correct") is True:
            bucket["correct"] += 1
    for bucket in by_action.values():
        bucket["hit_rate"] = bucket["correct"] / bucket["completed"] if bucket["completed"] else None

    by_confidence: Dict[str, Dict[str, Any]] = {}
    for row in completed:
        confidence = row.get("confidence")
        if confidence is None:
            bucket_key = "unknown"
        elif confidence >= 70:
            bucket_key = "high_70_100"
        elif confidence >= 55:
            bucket_key = "medium_55_69"
        else:
            bucket_key = "low_0_54"
        bucket = by_confidence.setdefault(bucket_key, {"completed": 0, "correct": 0})
        bucket["completed"] += 1
        if row.get("direction_correct") is True:
            bucket["correct"] += 1
    for bucket in by_confidence.values():
        bucket["hit_rate"] = bucket["correct"] / bucket["completed"] if bucket["completed"] else None

    return {
        "total_completed": len(completed),
        "by_horizon": by_horizon,
        "by_action": by_action,
        "by_confidence": by_confidence,
        "calibration_ready": len(completed) >= 30,
    }
