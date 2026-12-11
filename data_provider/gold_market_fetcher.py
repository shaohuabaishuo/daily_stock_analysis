# -*- coding: utf-8 -*-
"""Independent gold-market data reader.

This reader is deliberately NOT registered into ``DataFetcherManager`` so it
cannot pollute the stock daily-bar routing or circuit-breaker semantics.

Every call returns a :class:`SeriesResult` with the normalized frame, the
winning source, the actual ``as_of`` and an explicit ``ok``/``error`` status.
A single failing source never raises out of ``fetch_many``; each series carries
its own error and the caller can fall back to the database copy.

As-of rule (implemented as a hard end trim):
- 518880 and USD/CNY may include the assessment date itself;
- XAU/GC, SGE, US10Y, DXY, VIX and SPDR are trimmed to dates strictly before
  the assessment date, because at the A-share close the international session
  and the SGE night session have not settled yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SERIES_UNITS: Dict[str, str] = {
    "etf_518880": "CNY/股",
    "xauusd_spot": "USD/oz",
    "xauusd_fut": "USD/oz",
    "sge_au9999": "CNY/克",
    "usdcny": "CNY/USD",
    "us10y": "%",
    "dxy": "指数",
    "vix": "指数",
    "spdr_gold_tonnes": "吨",
}
SERIES_KEYS = tuple(SERIES_UNITS)

# These series must never persist a bar dated on the assessment date itself.
STRICT_END_KEYS = frozenset(
    {
        "xauusd_spot",
        "xauusd_fut",
        "sge_au9999",
        "us10y",
        "dxy",
        "vix",
        "spdr_gold_tonnes",
    }
)

_FRAME_COLUMNS = ("date", "open", "high", "low", "close", "volume", "amount")


@dataclass(frozen=True)
class SeriesResult:
    """Outcome of one series fetch."""

    key: str
    frame: pd.DataFrame
    source: str
    as_of: Optional[date]
    status: str
    error: Optional[str]
    unit: str


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=_FRAME_COLUMNS)


def _load_akshare():
    import akshare as ak

    return ak


def _load_yfinance():
    import yfinance as yf

    return yf


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> Any:
    """Run ``fn`` in a daemon thread and give up after ``timeout`` seconds."""

    result_queue: "queue.Queue[Tuple[bool, Any]]" = queue.Queue(maxsize=1)

    def runner() -> None:
        try:
            result_queue.put((True, fn()))
        except BaseException as exc:  # propagated on the caller thread
            result_queue.put((False, exc))

    thread = threading.Thread(target=runner, name="gold-fetch", daemon=True)
    thread.start()
    try:
        ok, value = result_queue.get(timeout=max(0.1, float(timeout)))
    except queue.Empty as exc:
        raise TimeoutError(f"gold fetch timed out after {timeout:.1f}s") from exc
    if not ok:
        raise value
    return value


def _standardize_frame(
    df: pd.DataFrame,
    columns: Mapping[str, str],
    *,
    allow_zero_volume: bool = False,
) -> pd.DataFrame:
    """Rename source columns and normalize to the shared OHLCV contract."""

    if df is None or len(df) == 0:
        return _empty_frame()
    working = df.copy()
    if isinstance(working.index, pd.DatetimeIndex) and "date" not in working.columns:
        working = working.reset_index()
        first = working.columns[0]
        if first != "date":
            working = working.rename(columns={first: "date"})

    renamed = {source: target for target, source in columns.items() if source in working.columns}
    working = working.rename(columns=renamed)
    if "date" not in working.columns or "close" not in working.columns:
        raise ValueError("frame missing date/close columns")

    for column in ("open", "high", "low", "close", "volume", "amount"):
        if column not in working.columns:
            working[column] = np.nan
        working[column] = pd.to_numeric(working[column], errors="coerce")

    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date", "close"])
    working = working[np.isfinite(working["close"].astype(float)) & (working["close"] > 0)]
    if not allow_zero_volume:
        working["volume"] = working["volume"].where(working["volume"] > 0)
    working = working[list(_FRAME_COLUMNS)]
    working = working.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    working["date"] = working["date"].dt.normalize()
    return working.reset_index(drop=True)


def _trim_frame(
    frame: pd.DataFrame,
    start: date,
    end: date,
    *,
    strict_end: bool,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty_frame()
    day = frame["date"].dt.date
    mask = day >= start
    if strict_end:
        mask &= day < end
    else:
        mask &= day <= end
    return frame.loc[mask].reset_index(drop=True)


class GoldMarketFetcher:
    """Fetch gold-related daily series with per-source timeouts and fallbacks."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        total_budget_seconds: float = 45.0,
        max_workers: int = 4,
        optional_timeout_seconds: float = 8.0,
    ) -> None:
        try:
            self._timeout_seconds = max(1.0, float(timeout_seconds))
        except (TypeError, ValueError):
            self._timeout_seconds = 20.0
        try:
            self._total_budget_seconds = max(1.0, float(total_budget_seconds))
        except (TypeError, ValueError):
            self._total_budget_seconds = 45.0
        self._max_workers = max(1, int(max_workers))
        try:
            self._optional_timeout_seconds = max(1.0, float(optional_timeout_seconds))
        except (TypeError, ValueError):
            self._optional_timeout_seconds = 8.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fetch(
        self,
        key: str,
        *,
        start: date,
        end: date,
        deadline: Optional[float] = None,
    ) -> SeriesResult:
        """Fetch one series; never raises (error is encoded on the result)."""

        unit = SERIES_UNITS.get(key, "")
        strict_end = key in STRICT_END_KEYS
        if deadline is None:
            deadline = time.monotonic() + self._timeout_seconds * 2
        try:
            frame, source, errors = self._dispatch(
                key, start=start, end=end, deadline=deadline
            )
            frame = _trim_frame(frame, start, end, strict_end=strict_end)
            if frame.empty:
                detail = "; ".join(errors[-3:]) if errors else "no_data"
                return SeriesResult(
                    key=key,
                    frame=_empty_frame(),
                    source=source or "none",
                    as_of=None,
                    status="error",
                    error=detail[:300],
                    unit=unit,
                )
            as_of = frame["date"].iloc[-1].date()
            return SeriesResult(
                key=key,
                frame=frame,
                source=source,
                as_of=as_of,
                status="ok",
                error=None,
                unit=unit,
            )
        except Exception as exc:
            logger.warning("[GoldFetcher] %s fetch failed: %s", key, exc)
            return SeriesResult(
                key=key,
                frame=_empty_frame(),
                source="none",
                as_of=None,
                status="error",
                error=f"{type(exc).__name__}: {exc}"[:300],
                unit=unit,
            )

    def fetch_many(
        self,
        requests: Mapping[str, Tuple[date, date]],
    ) -> Dict[str, SeriesResult]:
        """Fetch several series concurrently with a shared total budget."""

        results: Dict[str, SeriesResult] = {}
        lock = threading.Lock()
        semaphore = threading.Semaphore(self._max_workers)
        deadline = time.monotonic() + self._total_budget_seconds

        def run(key: str, start: date, end: date) -> None:
            with semaphore:
                result = self.fetch(key, start=start, end=end, deadline=deadline)
            with lock:
                results[key] = result

        threads = []
        for key, (start, end) in requests.items():
            thread = threading.Thread(
                target=run,
                args=(key, start, end),
                name=f"gold-fetch-{key}",
                daemon=True,
            )
            thread.start()
            threads.append(thread)

        while time.monotonic() < deadline:
            with lock:
                if len(results) >= len(requests):
                    break
            time.sleep(0.02)

        with lock:
            snapshot = dict(results)
        for key in requests:
            if key not in snapshot:
                snapshot[key] = SeriesResult(
                    key=key,
                    frame=_empty_frame(),
                    source="none",
                    as_of=None,
                    status="error",
                    error="timeout",
                    unit=SERIES_UNITS.get(key, ""),
                )
        return snapshot

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def _dispatch(
        self,
        key: str,
        *,
        start: date,
        end: date,
        deadline: float,
    ) -> Tuple[pd.DataFrame, str, list]:
        if key == "etf_518880":
            return self._fetch_etf(start, end, deadline)
        if key == "xauusd_spot":
            return self._fetch_yahoo_foreign("XAU", start, end, deadline)
        if key == "xauusd_fut":
            return self._fetch_yahoo_foreign("GC", start, end, deadline)
        if key == "sge_au9999":
            return self._fetch_sge(start, end, deadline)
        if key == "usdcny":
            return self._fetch_usdcny(start, end, deadline)
        if key == "us10y":
            return self._fetch_us10y(start, end, deadline)
        if key == "dxy":
            return self._fetch_dxy(start, end, deadline)
        if key == "vix":
            return self._fetch_vix(start, end, deadline)
        if key == "spdr_gold_tonnes":
            return self._fetch_spdr(start, end, deadline)
        raise ValueError(f"unknown gold series key: {key}")

    def _attempt_timeout(self, deadline: float, *, optional: bool = False) -> float:
        remaining = deadline - time.monotonic()
        cap = self._optional_timeout_seconds if optional else self._timeout_seconds
        return max(0.1, min(remaining, cap))

    # ------------------------------------------------------------------
    # ETF 518880
    # ------------------------------------------------------------------
    def _fetch_etf(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        for source, loader in (
            ("akshare_sina", self._fetch_etf_sina),
            ("tencent", self._fetch_etf_tencent),
            ("efinance", self._fetch_etf_efinance),
            ("akshare_em", self._fetch_etf_em),
        ):
            if time.monotonic() >= deadline:
                errors.append("budget_exhausted")
                break
            try:
                frame = _run_with_timeout(
                    lambda loader=loader: loader(start, end),
                    self._attempt_timeout(deadline),
                )
                if frame is not None and not frame.empty:
                    return frame, source, errors
            except Exception as exc:
                errors.append(f"{source}:{type(exc).__name__}")
                logger.info("[GoldFetcher] ETF source %s failed: %s", source, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_etf_sina(start: date, end: date) -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.fund_etf_hist_sina("sh518880")
        return _standardize_frame(
            df,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "amount": "amount",
            },
        )

    @staticmethod
    def _fetch_etf_tencent(start: date, end: date) -> pd.DataFrame:
        from data_provider.tencent_fetcher import TencentFetcher

        fetcher = TencentFetcher()
        df = fetcher.get_daily_data(
            "518880",
            start_date=start.isoformat(),
            end_date=end.isoformat(),
        )
        return _standardize_frame(
            df,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "amount": "amount",
            },
        )

    @staticmethod
    def _fetch_etf_efinance(start: date, end: date) -> pd.DataFrame:
        from data_provider.efinance_fetcher import EfinanceFetcher

        fetcher = EfinanceFetcher()
        df = fetcher.get_daily_data(
            "518880",
            start_date=start.isoformat(),
            end_date=end.isoformat(),
        )
        return _standardize_frame(
            df,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "amount": "amount",
            },
        )

    @staticmethod
    def _fetch_etf_em(start: date, end: date) -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.fund_etf_hist_em(
            symbol="518880",
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="",
        )
        return _standardize_frame(
            df,
            {
                "date": "日期",
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
                "volume": "成交量",
                "amount": "成交额",
            },
        )

    # ------------------------------------------------------------------
    # International gold
    # ------------------------------------------------------------------
    def _fetch_yahoo_foreign(
        self, symbol: str, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        try:
            frame = _run_with_timeout(
                lambda: self._fetch_futures_foreign(symbol),
                self._attempt_timeout(deadline),
            )
            if frame is not None and not frame.empty:
                return frame, f"akshare_futures_foreign_{symbol}", errors
        except Exception as exc:
            errors.append(f"futures_foreign_{symbol}:{type(exc).__name__}")
            logger.info("[GoldFetcher] futures_foreign_hist(%s) failed: %s", symbol, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_futures_foreign(symbol: str) -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.futures_foreign_hist(symbol)
        return _standardize_frame(
            df,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
            },
        )

    # ------------------------------------------------------------------
    # SGE
    # ------------------------------------------------------------------
    def _fetch_sge(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        for source, loader in (
            ("sge_spot", self._fetch_sge_spot),
            ("sge_benchmark", self._fetch_sge_benchmark),
        ):
            if time.monotonic() >= deadline:
                errors.append("budget_exhausted")
                break
            try:
                frame = _run_with_timeout(
                    loader, self._attempt_timeout(deadline)
                )
                if frame is not None and not frame.empty:
                    return frame, source, errors
            except Exception as exc:
                errors.append(f"{source}:{type(exc).__name__}")
                logger.info("[GoldFetcher] SGE source %s failed: %s", source, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_sge_spot() -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.spot_hist_sge("Au99.99")
        return _standardize_frame(
            df,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
            },
        )

    @staticmethod
    def _fetch_sge_benchmark() -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.spot_golden_benchmark_sge()
        return _standardize_frame(
            df,
            {"date": "交易时间", "close": "晚盘价"},
        )

    # ------------------------------------------------------------------
    # FX and macro
    # ------------------------------------------------------------------
    def _fetch_usdcny(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        for source, loader in (
            ("boc_midrate", lambda: self._fetch_boc_midrate(start, end)),
            ("yfinance_cny", lambda: self._fetch_yfinance_close("CNY=X", start, end)),
        ):
            if time.monotonic() >= deadline:
                errors.append("budget_exhausted")
                break
            try:
                frame = _run_with_timeout(
                    loader,
                    self._attempt_timeout(deadline, optional=source == "yfinance_cny"),
                )
                if frame is not None and not frame.empty:
                    return frame, source, errors
            except Exception as exc:
                errors.append(f"{source}:{type(exc).__name__}")
                logger.info("[GoldFetcher] USD/CNY source %s failed: %s", source, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_boc_midrate(start: date, end: date) -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.currency_boc_sina(
            "美元",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
        )
        working = df.copy()
        if "央行中间价" in working.columns:
            values = pd.to_numeric(working["央行中间价"], errors="coerce")
            if "中行折算价" in working.columns:
                values = values.fillna(pd.to_numeric(working["中行折算价"], errors="coerce"))
        else:
            values = pd.to_numeric(working["中行折算价"], errors="coerce")
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(working["日期"], errors="coerce"),
                "close": values / 100.0,
            }
        )
        return _standardize_frame(frame, {"date": "date", "close": "close"})

    def _fetch_us10y(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        for source, loader in (
            ("bond_zh_us_rate", lambda: self._fetch_bond_us10y(start)),
            ("yfinance_tnx", lambda: self._fetch_yfinance_close("^TNX", start, end)),
        ):
            if time.monotonic() >= deadline:
                errors.append("budget_exhausted")
                break
            try:
                frame = _run_with_timeout(
                    loader,
                    self._attempt_timeout(deadline, optional=source == "yfinance_tnx"),
                )
                if frame is not None and not frame.empty:
                    return frame, source, errors
            except Exception as exc:
                errors.append(f"{source}:{type(exc).__name__}")
                logger.info("[GoldFetcher] US10Y source %s failed: %s", source, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_bond_us10y(start: date) -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.bond_zh_us_rate(start_date=start.strftime("%Y%m%d"))
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(df["日期"], errors="coerce"),
                "close": pd.to_numeric(df["美国国债收益率10年"], errors="coerce"),
            }
        )
        return _standardize_frame(frame, {"date": "date", "close": "close"})

    def _fetch_dxy(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        errors = []
        for source, loader in (
            ("yfinance_dxy", lambda: self._fetch_yfinance_close("DX-Y.NYB", start, end)),
            ("akshare_index_global", self._fetch_index_global_dxy),
        ):
            if time.monotonic() >= deadline:
                errors.append("budget_exhausted")
                break
            try:
                frame = _run_with_timeout(
                    loader, self._attempt_timeout(deadline, optional=True)
                )
                if frame is not None and not frame.empty:
                    return frame, source, errors
            except Exception as exc:
                errors.append(f"{source}:{type(exc).__name__}")
                logger.info("[GoldFetcher] DXY source %s failed: %s", source, exc)
        return _empty_frame(), "none", errors

    @staticmethod
    def _fetch_index_global_dxy() -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.index_global_hist_em("美元指数")
        return _standardize_frame(
            df,
            {
                "date": "日期",
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
            },
        )

    def _fetch_vix(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        try:
            frame = _run_with_timeout(
                lambda: self._fetch_yfinance_close("^VIX", start, end),
                self._attempt_timeout(deadline, optional=True),
            )
            if frame is not None and not frame.empty:
                return frame, "yfinance_vix", []
        except Exception as exc:
            logger.info("[GoldFetcher] VIX source failed: %s", exc)
            return _empty_frame(), "none", [f"yfinance_vix:{type(exc).__name__}"]
        return _empty_frame(), "none", ["yfinance_vix:no_data"]

    def _fetch_spdr(
        self, start: date, end: date, deadline: float
    ) -> Tuple[pd.DataFrame, str, list]:
        try:
            frame = _run_with_timeout(
                lambda: self._fetch_spdr_holdings(),
                self._attempt_timeout(deadline, optional=True),
            )
            if frame is not None and not frame.empty:
                return frame, "akshare_macro_cons_gold", []
        except Exception as exc:
            logger.info("[GoldFetcher] SPDR source failed: %s", exc)
            return _empty_frame(), "none", [f"macro_cons_gold:{type(exc).__name__}"]
        return _empty_frame(), "none", ["macro_cons_gold:no_data"]

    @staticmethod
    def _fetch_spdr_holdings() -> pd.DataFrame:
        ak = _load_akshare()
        df = ak.macro_cons_gold()
        working = df.copy()
        if "商品" in working.columns:
            working = working[working["商品"] == "黄金"]
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(working["日期"], errors="coerce"),
                "close": pd.to_numeric(working["总库存"], errors="coerce"),
            }
        )
        return _standardize_frame(frame, {"date": "date", "close": "close"})

    @staticmethod
    def _fetch_yfinance_close(symbol: str, start: date, end: date) -> pd.DataFrame:
        yf = _load_yfinance()
        ticker = yf.Ticker(symbol)
        history = ticker.history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
        )
        if history is None or getattr(history, "empty", True) or "Close" not in history:
            return _empty_frame()
        working = history.reset_index()
        date_column = "Date" if "Date" in working.columns else working.columns[0]
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(working[date_column], errors="coerce"),
                "close": pd.to_numeric(working["Close"], errors="coerce"),
                "open": pd.to_numeric(working.get("Open", np.nan), errors="coerce"),
                "high": pd.to_numeric(working.get("High", np.nan), errors="coerce"),
                "low": pd.to_numeric(working.get("Low", np.nan), errors="coerce"),
                "volume": pd.to_numeric(working.get("Volume", np.nan), errors="coerce"),
            }
        )
        # Yahoo timestamps for non-US symbols may carry a timezone; date() is
        # the trading-day label used everywhere else in this pipeline.
        if getattr(frame["date"].dt, "tz", None) is not None:
            frame["date"] = frame["date"].dt.tz_localize(None)
        return _standardize_frame(
            frame,
            {
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
            },
        )
