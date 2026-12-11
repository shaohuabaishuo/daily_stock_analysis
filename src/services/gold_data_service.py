# -*- coding: utf-8 -*-
"""Load and align every data series needed by the gold assessment.

The service is the only place that talks to the gold fetcher, the database
and the A-share trading calendar.  It stores raw fetched bars, falls back to
the database copy when a source fails, and produces one causal panel where
row ``D`` only contains values that were known at the close of session ``D``:

- 518880: bar dated ``D``;
- XAU/GC, SGE, US10Y, DXY, VIX, SPDR: last bar strictly before ``D``;
- USD/CNY: last bar on or before ``D``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import hashlib
import json
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from data_provider.gold_market_fetcher import SERIES_KEYS, SERIES_UNITS, GoldMarketFetcher, SeriesResult
from src.core.gold_assessment import TROY_OUNCE_GRAMS
from src.repositories.gold_repo import GoldRepository
from src.repositories.stock_repo import StockRepository
from src.storage import DatabaseManager

logger = logging.getLogger(__name__)

ETF_CODE = "518880"
CALENDAR_MARKET = "cn"

# Natural-day tolerances used to decide "ok" vs "stale".
_FRESH_TOLERANCE_DAYS: Dict[str, int] = {
    "etf_518880": 0,
    "usdcny": 4,
    "xauusd_spot": 5,
    "sge_au9999": 5,
}
_DEFAULT_FRESH_TOLERANCE_DAYS = 7

# Series whose last bar must be strictly before the assessment date.
_STRICT_BEFORE_KEYS = frozenset(
    {"xauusd_spot", "sge_au9999", "us10y", "dxy", "vix", "spdr_gold_tonnes"}
)

_MACRO_PANEL_COLUMNS = {
    "xauusd_spot": "xauusd",
    "sge_au9999": "sge_cny_g",
    "usdcny": "usdcny",
    "us10y": "us10y",
    "dxy": "dxy",
    "vix": "vix",
    "spdr_gold_tonnes": "spdr_gold_tonnes",
}


@dataclass
class GoldInputs:
    """Aligned inputs plus per-series provenance for one assessment date."""

    as_of: date
    requested_as_of: date
    requested_start: date
    panel: pd.DataFrame
    series_quality: Dict[str, Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)
    sources: Dict[str, str] = field(default_factory=dict)

    @property
    def last_row(self) -> Optional[pd.Series]:
        if self.panel is None or self.panel.empty:
            return None
        return self.panel.iloc[-1]


def _as_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return pd.Timestamp(value).date()
    except (TypeError, ValueError):
        return None


def _to_frame(rows: List[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
    records = []
    for row in rows:
        records.append(
            {
                "date": pd.Timestamp(row.date),
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "volume": row.volume,
                "amount": row.amount,
            }
        )
    return pd.DataFrame(records)


def _merge_frames(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    """Merge fetched bars over the database copy; fetched wins on duplicates."""

    frames = []
    for frame in (fallback, primary):
        if frame is None or frame.empty:
            continue
        working = frame.copy()
        if "date" not in working.columns:
            working = working.reset_index()
            working = working.rename(columns={working.columns[0]: "date"})
        working["date"] = pd.to_datetime(working["date"], errors="coerce")
        working = working.dropna(subset=["date"])
        for column in ("open", "high", "low", "close", "volume", "amount"):
            if column not in working.columns:
                working[column] = np.nan
        frames.append(working[["date", "open", "high", "low", "close", "volume", "amount"]])
    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = combined["date"].dt.normalize()
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return combined.reset_index(drop=True)


def _asof_align(
    frame: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    *,
    strict_before: bool,
) -> pd.Series:
    """For each session, pick the last close known under the as-of rule."""

    if frame is None or frame.empty:
        return pd.Series(np.nan, index=sessions, dtype=float)
    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce").dt.normalize()
    working = working.dropna(subset=["date", "close"])
    working = working[~working["date"].duplicated(keep="last")].sort_values("date")
    if working.empty:
        return pd.Series(np.nan, index=sessions, dtype=float)
    session_index = pd.DatetimeIndex(sessions).as_unit("ns")
    left = pd.DataFrame({"date": session_index.values.astype("datetime64[ns]")}).sort_values("date")
    right = pd.DataFrame(
        {
            "date": working["date"].values.astype("datetime64[ns]"),
            "value": pd.to_numeric(working["close"], errors="coerce").values,
        }
    )
    merged = pd.merge_asof(
        left,
        right,
        on="date",
        direction="backward",
        allow_exact_matches=not strict_before,
    )
    merged = merged.set_index("date").reindex(session_index)
    return pd.to_numeric(merged["value"], errors="coerce")


def _etf_panel(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    columns = ["etf_open", "etf_high", "etf_low", "etf_close"]
    if frame is None or frame.empty:
        return pd.DataFrame(np.nan, index=sessions, columns=columns)
    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce").dt.normalize()
    working = working.dropna(subset=["date"])
    working = working[~working["date"].duplicated(keep="last")].set_index("date").sort_index()
    working = working.reindex(sessions)
    result = pd.DataFrame(index=sessions)
    result["etf_open"] = pd.to_numeric(working.get("open"), errors="coerce")
    result["etf_high"] = pd.to_numeric(working.get("high"), errors="coerce")
    result["etf_low"] = pd.to_numeric(working.get("low"), errors="coerce")
    result["etf_close"] = pd.to_numeric(working.get("close"), errors="coerce")
    for column in columns:
        result[column] = result[column].where(result[column] > 0)
    return result


class GoldDataService:
    """Fetch, persist, merge and as-of align all gold assessment inputs."""

    def __init__(
        self,
        config=None,
        *,
        fetcher: Optional[GoldMarketFetcher] = None,
        repo: Optional[GoldRepository] = None,
        stock_repo: Optional[StockRepository] = None,
        db: Optional[DatabaseManager] = None,
    ) -> None:
        self.config = config
        self.db = db or DatabaseManager.get_instance()
        self.fetcher = fetcher or GoldMarketFetcher(
            timeout_seconds=getattr(config, "gold_assessment_fetch_timeout_seconds", 20),
            total_budget_seconds=getattr(config, "gold_assessment_total_budget_seconds", 45),
        )
        self.repo = repo or GoldRepository(self.db)
        self.stock_repo = stock_repo or StockRepository(self.db)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def resolve_as_of(self, as_of: Optional[date]) -> Tuple[date, List[str]]:
        """Resolve the requested date to the latest completed A-share session."""

        warnings: List[str] = []
        from src.core.trading_calendar import get_effective_trading_date, get_trading_dates

        if as_of is None:
            try:
                return get_effective_trading_date(CALENDAR_MARKET), warnings
            except Exception as exc:
                logger.warning("[GoldData] effective trading date unavailable: %s", exc)
                return date.today(), ["A 股交易日历不可用，使用自然日"]

        requested = _as_date(as_of)
        if requested is None:
            raise ValueError(f"invalid as_of date: {as_of!r}")
        sessions = get_trading_dates(
            CALENDAR_MARKET,
            requested - timedelta(days=30),
            requested,
        )
        if sessions is None:
            warnings.append("A 股交易日历不可用，按请求日期直接评估")
            return requested, warnings
        if len(sessions) == 0:
            warnings.append(f"{requested} 之前 30 天没有 A 股交易日，按请求日期直接评估")
            return requested, warnings
        resolved = sessions[-1].date()
        if resolved != requested:
            warnings.append(
                f"{requested} 不是 A 股交易日，已回退到最近交易日 {resolved}"
            )
        return resolved, warnings

    def load_inputs(
        self,
        as_of: Optional[date] = None,
        *,
        history_years: Optional[int] = None,
        allow_fetch: bool = True,
    ) -> GoldInputs:
        """Return aligned inputs; a total source failure yields an empty panel."""

        resolved_as_of, resolve_warnings = self.resolve_as_of(as_of)
        warnings: List[str] = list(resolve_warnings)
        years = int(history_years or getattr(self.config, "gold_assessment_history_years", 12))
        requested_start = resolved_as_of - timedelta(days=int(years * 365.25))

        requests = self._build_requests(requested_start, resolved_as_of)
        fetched: Dict[str, SeriesResult] = {}
        if allow_fetch:
            try:
                fetched = self.fetcher.fetch_many(requests)
            except Exception as exc:  # defensive: fetch_many should already not raise
                logger.warning("[GoldData] fetch_many failed: %s", exc)
                warnings.append(f"取数失败：{type(exc).__name__}: {exc}")
        else:
            fetched = {
                key: SeriesResult(
                    key=key,
                    frame=pd.DataFrame(),
                    source="disabled",
                    as_of=None,
                    status="error",
                    error="fetch_disabled",
                    unit=SERIES_UNITS.get(key, ""),
                )
                for key in requests
            }

        series_quality: Dict[str, Dict[str, Any]] = {}
        merged: Dict[str, pd.DataFrame] = {}
        sources: Dict[str, str] = {}

        for key in requests:
            result = fetched.get(key)
            db_frame = self._db_frame(key, requested_start, resolved_as_of)
            fetched_frame = (
                result.frame if result is not None and result.status == "ok" else pd.DataFrame()
            )
            frame = _merge_frames(fetched_frame, db_frame)
            merged[key] = frame
            source = result.source if result is not None and result.status == "ok" else "db"
            sources[key] = source
            if result is not None and result.status != "ok" and not db_frame.empty:
                warnings.append(
                    f"{key} 在线取数失败（{result.error or 'error'}），使用数据库历史数据"
                )
            elif result is not None and result.status != "ok":
                warnings.append(f"{key} 取数失败：{result.error or 'error'}")
            self._persist(key, result)
            series_quality[key] = self._quality(key, frame, source, resolved_as_of)

        self._apply_synthetic_fallbacks(merged, series_quality, sources, warnings, resolved_as_of)

        sessions = self._sessions(requested_start, resolved_as_of, merged, warnings)
        panel = self._build_panel(merged, sessions)
        return GoldInputs(
            as_of=resolved_as_of,
            requested_as_of=_as_date(as_of) or resolved_as_of,
            requested_start=requested_start,
            panel=panel,
            series_quality=series_quality,
            warnings=warnings,
            sources=sources,
        )

    @staticmethod
    def compute_inputs_hash(inputs: GoldInputs, engine_version: str) -> str:
        """Stable fingerprint of the last aligned row and series as-of dates."""

        series: Dict[str, Any] = {}
        for key, info in sorted(inputs.series_quality.items()):
            series[key] = {
                "as_of": _as_date(info.get("as_of")).isoformat() if info.get("as_of") else None,
                "status": info.get("status"),
            }
        last_row = inputs.last_row
        values: Dict[str, Any] = {}
        if last_row is not None:
            for column, value in last_row.items():
                if isinstance(value, (int, float, np.floating)) and math.isfinite(float(value)):
                    values[str(column)] = round(float(value), 8)
        payload = {
            "engine_version": engine_version,
            "as_of": inputs.as_of.isoformat(),
            "series": series,
            "values": values,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Fetch requests and persistence
    # ------------------------------------------------------------------
    def _build_requests(self, start: date, end: date) -> Dict[str, Tuple[date, date]]:
        requests: Dict[str, Tuple[date, date]] = {}
        for key in SERIES_KEYS:
            requests[key] = (start, end)
        # Incremental USD/CNY window per plan; full history when the DB is cold.
        latest_fx = self.repo.latest_series_date("usdcny")
        if latest_fx is not None and latest_fx >= end - timedelta(days=60):
            requests["usdcny"] = (max(start, latest_fx - timedelta(days=45)), end)
        # The rate endpoint is slow; 2015-06 already covers the 2017 backtest warmup.
        us10y_start = max(start, date(2015, 6, 1))
        requests["us10y"] = (us10y_start, end)
        return requests

    def _db_frame(self, key: str, start: date, end: date) -> pd.DataFrame:
        if key == "etf_518880":
            try:
                rows = self.stock_repo.get_range(ETF_CODE, start, end)
            except Exception as exc:
                logger.warning("[GoldData] ETF DB fallback failed: %s", exc)
                return pd.DataFrame()
            return _to_frame(rows)
        if key in _MACRO_PANEL_COLUMNS:
            try:
                return self.repo.get_series(key, start, end)
            except Exception as exc:
                logger.warning("[GoldData] %s DB fallback failed: %s", key, exc)
                return pd.DataFrame()
        return pd.DataFrame()

    def _persist(self, key: str, result: Optional[SeriesResult]) -> None:
        if result is None or result.status != "ok" or result.frame is None or result.frame.empty:
            return
        try:
            if key == "etf_518880":
                self.db.save_daily_data(result.frame, ETF_CODE, data_source=result.source)
            else:
                self.repo.upsert_macro_series(
                    key,
                    result.frame,
                    unit=result.unit,
                    source=result.source,
                )
        except Exception as exc:
            logger.warning("[GoldData] failed to persist %s: %s", key, exc)

    # ------------------------------------------------------------------
    # Quality
    # ------------------------------------------------------------------
    def _quality(
        self,
        key: str,
        frame: pd.DataFrame,
        source: str,
        as_of: date,
    ) -> Dict[str, Any]:
        unit = SERIES_UNITS.get(key, "")
        if frame is None or frame.empty:
            return {
                "status": "error",
                "source": source,
                "as_of": None,
                "rows": 0,
                "unit": unit,
            }
        dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
        if dates.empty:
            return {
                "status": "error",
                "source": source,
                "as_of": None,
                "rows": 0,
                "unit": unit,
            }
        last_date = dates.max().date()
        tolerance = _FRESH_TOLERANCE_DAYS.get(key, _DEFAULT_FRESH_TOLERANCE_DAYS)
        age = (as_of - last_date).days
        if key == "etf_518880":
            fresh = last_date == as_of
        else:
            fresh = 0 <= age <= tolerance
        return {
            "status": "ok" if fresh else "stale",
            "source": source,
            "as_of": last_date,
            "rows": int(len(frame)),
            "unit": unit,
        }

    def _apply_synthetic_fallbacks(
        self,
        merged: Dict[str, pd.DataFrame],
        series_quality: Dict[str, Dict[str, Any]],
        sources: Dict[str, str],
        warnings: List[str],
        as_of: date,
    ) -> None:
        xau = merged.get("xauusd_spot")
        sge = merged.get("sge_au9999")
        fx = merged.get("usdcny")

        if (xau is None or xau.empty) and sge is not None and not sge.empty and fx is not None and not fx.empty:
            merged["xauusd_spot"] = self._synthetic_xau(sge, fx)
            sources["xauusd_spot"] = "synthetic_sge_fx"
            series_quality["xauusd_spot"] = self._quality(
                "xauusd_spot", merged["xauusd_spot"], "synthetic_sge_fx", as_of
            )
            warnings.append("XAU/USD 取数失败，已用上海金 × USD/CNY 合成")

        if (sge is None or sge.empty) and xau is not None and not xau.empty and fx is not None and not fx.empty:
            merged["sge_au9999"] = self._synthetic_sge(xau, fx)
            sources["sge_au9999"] = "synthetic_xau_fx"
            series_quality["sge_au9999"] = self._quality(
                "sge_au9999", merged["sge_au9999"], "synthetic_xau_fx", as_of
            )
            warnings.append("上海金取数失败，已用 XAU/USD × USD/CNY 合成")

    @staticmethod
    def _synthetic_xau(sge: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
        base = sge.copy()
        base["date"] = pd.to_datetime(base["date"], errors="coerce").dt.normalize()
        fx_frame = fx.copy()
        fx_frame["date"] = pd.to_datetime(fx_frame["date"], errors="coerce").dt.normalize()
        fx_series = pd.Series(
            pd.to_numeric(fx_frame["close"], errors="coerce").values,
            index=pd.DatetimeIndex(fx_frame["date"]).as_unit("ns"),
        ).dropna()
        base_dates = pd.DataFrame(
            {"date": pd.DatetimeIndex(base["date"]).values.astype("datetime64[ns]")}
        ).sort_values("date")
        fx_values = pd.merge_asof(
            base_dates,
            pd.DataFrame(
                {"date": fx_series.index.values.astype("datetime64[ns]"), "fx": fx_series.values}
            ).sort_values("date"),
            on="date",
            direction="backward",
        )["fx"]
        converted = pd.to_numeric(base["close"], errors="coerce") * fx_values / TROY_OUNCE_GRAMS
        return pd.DataFrame({"date": base["date"], "close": converted})

    @staticmethod
    def _synthetic_sge(xau: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
        base = xau.copy()
        base["date"] = pd.to_datetime(base["date"], errors="coerce").dt.normalize()
        fx_frame = fx.copy()
        fx_frame["date"] = pd.to_datetime(fx_frame["date"], errors="coerce").dt.normalize()
        fx_series = pd.Series(
            pd.to_numeric(fx_frame["close"], errors="coerce").values,
            index=pd.DatetimeIndex(fx_frame["date"]).as_unit("ns"),
        ).dropna()
        base_dates = pd.DataFrame(
            {"date": pd.DatetimeIndex(base["date"]).values.astype("datetime64[ns]")}
        ).sort_values("date")
        fx_values = pd.merge_asof(
            base_dates,
            pd.DataFrame(
                {"date": fx_series.index.values.astype("datetime64[ns]"), "fx": fx_series.values}
            ).sort_values("date"),
            on="date",
            direction="backward",
        )["fx"]
        converted = pd.to_numeric(base["close"], errors="coerce") * fx_values / TROY_OUNCE_GRAMS
        return pd.DataFrame({"date": base["date"], "close": converted})

    # ------------------------------------------------------------------
    # Panel assembly
    # ------------------------------------------------------------------
    def _sessions(
        self,
        start: date,
        end: date,
        merged: Mapping[str, pd.DataFrame],
        warnings: List[str],
    ) -> pd.DatetimeIndex:
        from src.core.trading_calendar import get_trading_dates

        sessions = get_trading_dates(CALENDAR_MARKET, start, end)
        if sessions is not None and len(sessions) > 0:
            return pd.DatetimeIndex(sessions).normalize()
        etf = merged.get("etf_518880")
        if etf is not None and not etf.empty:
            dates = pd.to_datetime(etf["date"], errors="coerce").dropna()
            dates = dates[(dates.dt.date >= start) & (dates.dt.date <= end)]
            if len(dates) > 0:
                warnings.append("A 股交易日历不可用，使用 518880 实际交易日")
                return pd.DatetimeIndex(sorted(set(dates.dt.normalize())))
        warnings.append("A 股交易日历与 518880 行情均不可用，无法构建交易日面板")
        return pd.DatetimeIndex([])

    def _build_panel(
        self,
        merged: Mapping[str, pd.DataFrame],
        sessions: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        if len(sessions) == 0:
            return pd.DataFrame()
        panel = _etf_panel(merged.get("etf_518880", pd.DataFrame()), sessions)
        for key, column in _MACRO_PANEL_COLUMNS.items():
            panel[column] = _asof_align(
                merged.get(key, pd.DataFrame()),
                sessions,
                strict_before=key in _STRICT_BEFORE_KEYS,
            )
        return panel


# Exposed for tests and the assessment service.
__all__ = [
    "GoldDataService",
    "GoldInputs",
    "ETF_CODE",
]
