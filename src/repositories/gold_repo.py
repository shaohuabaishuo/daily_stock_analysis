# -*- coding: utf-8 -*-
"""Repository for gold macro series, assessments and forward outcomes."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import and_, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from src.storage import (
    DatabaseManager,
    GoldAssessmentOutcomeRecord,
    GoldAssessmentRecord,
    MacroDailySeriesRecord,
    utc_naive_now,
)

_SERIES_COLUMNS = ("open", "high", "low", "close", "volume", "amount")


def _as_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = pd.Timestamp(value)
    return parsed.date() if not pd.isna(parsed) else None


def _clean_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _frame_records(
    frame: pd.DataFrame,
    *,
    series_key: str,
    unit: str,
    source: str,
    metadata_json: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    working = frame.copy()
    if "date" in working.columns:
        dates = pd.to_datetime(working.pop("date"))
    else:
        dates = pd.to_datetime(working.index)
    records: List[Dict[str, Any]] = []
    for position, row_date in enumerate(dates):
        row = working.iloc[position]
        record: Dict[str, Any] = {
            "series_key": series_key,
            "series_date": _as_date(row_date),
            "unit": unit,
            "source": source,
            "metadata_json": metadata_json,
        }
        if record["series_date"] is None:
            continue
        for column in _SERIES_COLUMNS:
            record[column] = _clean_float(row.get(column))
        records.append(record)
    # Last duplicate wins, mirroring the fetcher's sorted-output contract.
    deduped: Dict[date, Dict[str, Any]] = {record["series_date"]: record for record in records}
    return [deduped[key] for key in sorted(deduped)]


class GoldRepository:
    """DB access for the three gold assessment tables."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager or DatabaseManager.get_instance()

    # ------------------------------------------------------------------
    # Macro series
    # ------------------------------------------------------------------
    def upsert_macro_series(
        self,
        series_key: str,
        frame: pd.DataFrame,
        *,
        unit: str,
        source: str,
        metadata_json: Optional[str] = None,
    ) -> int:
        """Upsert daily bars for one non-equity series; returns row count."""

        records = _frame_records(
            frame,
            series_key=series_key,
            unit=unit,
            source=source,
            metadata_json=metadata_json,
        )
        if not records:
            return 0
        now = utc_naive_now()
        for record in records:
            record["created_at"] = now
            record["updated_at"] = now

        with self.db.get_session() as session:
            if getattr(self.db, "_is_sqlite_engine", False):
                chunk_size = 100
                for start in range(0, len(records), chunk_size):
                    chunk = records[start:start + chunk_size]
                    statement = sqlite_insert(MacroDailySeriesRecord).values(chunk)
                    excluded = statement.excluded
                    statement = statement.on_conflict_do_update(
                        index_elements=["series_key", "series_date"],
                        set_={
                            "open": excluded.open,
                            "high": excluded.high,
                            "low": excluded.low,
                            "close": excluded.close,
                            "volume": excluded.volume,
                            "amount": excluded.amount,
                            "unit": excluded.unit,
                            "source": excluded.source,
                            "metadata_json": excluded.metadata_json,
                            "updated_at": excluded.updated_at,
                        },
                    )
                    session.execute(statement)
            else:
                existing = {
                    row.series_date: row
                    for row in session.execute(
                        select(MacroDailySeriesRecord).where(
                            and_(
                                MacroDailySeriesRecord.series_key == series_key,
                                MacroDailySeriesRecord.series_date.in_(
                                    [record["series_date"] for record in records]
                                ),
                            )
                        )
                    ).scalars().all()
                }
                for record in records:
                    row = existing.get(record["series_date"])
                    if row is None:
                        session.add(MacroDailySeriesRecord(**record))
                        continue
                    for column in _SERIES_COLUMNS:
                        setattr(row, column, record[column])
                    row.unit = record["unit"]
                    row.source = record["source"]
                    row.metadata_json = record["metadata_json"]
                    row.updated_at = now
            session.commit()
        return len(records)

    def get_series(
        self,
        series_key: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> pd.DataFrame:
        """Return one series as a date-indexed OHLCV frame (empty when absent)."""

        conditions = [MacroDailySeriesRecord.series_key == series_key]
        if start_date is not None:
            conditions.append(MacroDailySeriesRecord.series_date >= start_date)
        if end_date is not None:
            conditions.append(MacroDailySeriesRecord.series_date <= end_date)
        with self.db.get_session() as session:
            rows = session.execute(
                select(MacroDailySeriesRecord)
                .where(and_(*conditions))
                .order_by(MacroDailySeriesRecord.series_date)
            ).scalars().all()
        if not rows:
            return pd.DataFrame(columns=["date", *_SERIES_COLUMNS])
        return pd.DataFrame(
            [
                {
                    "date": pd.Timestamp(row.series_date),
                    "open": row.open,
                    "high": row.high,
                    "low": row.low,
                    "close": row.close,
                    "volume": row.volume,
                    "amount": row.amount,
                }
                for row in rows
            ]
        )

    def latest_series_date(self, series_key: str) -> Optional[date]:
        with self.db.get_session() as session:
            row = session.execute(
                select(MacroDailySeriesRecord.series_date)
                .where(MacroDailySeriesRecord.series_key == series_key)
                .order_by(MacroDailySeriesRecord.series_date.desc())
                .limit(1)
            ).scalar_one_or_none()
        return row

    # ------------------------------------------------------------------
    # Assessments
    # ------------------------------------------------------------------
    def upsert_assessment(self, fields: Dict[str, Any]) -> Tuple[GoldAssessmentRecord, bool]:
        allowed = set(GoldAssessmentRecord.__table__.columns.keys())
        payload = {key: value for key, value in fields.items() if key in allowed}
        now = utc_naive_now()
        with self.db.get_session() as session:
            existing = session.execute(
                select(GoldAssessmentRecord)
                .where(
                    GoldAssessmentRecord.assessment_date == payload["assessment_date"],
                    GoldAssessmentRecord.instrument == payload["instrument"],
                    GoldAssessmentRecord.horizon == payload["horizon"],
                    GoldAssessmentRecord.engine_version == payload["engine_version"],
                )
                .limit(1)
            ).scalar_one_or_none()
            if existing is None:
                payload.setdefault("created_at", now)
                payload["updated_at"] = now
                row = GoldAssessmentRecord(**payload)
                session.add(row)
                session.commit()
                session.refresh(row)
                return row, True

            for key, value in payload.items():
                if key in {"id", "created_at"}:
                    continue
                setattr(existing, key, value)
            existing.updated_at = now
            session.commit()
            session.refresh(existing)
            return existing, False

    def get_assessment(
        self,
        assessment_date: date,
        *,
        instrument: str = "518880",
        horizon: str = "medium",
        engine_version: str = "gold-trend-v1",
    ) -> Optional[GoldAssessmentRecord]:
        with self.db.get_session() as session:
            return session.execute(
                select(GoldAssessmentRecord)
                .where(
                    GoldAssessmentRecord.assessment_date == assessment_date,
                    GoldAssessmentRecord.instrument == instrument,
                    GoldAssessmentRecord.horizon == horizon,
                    GoldAssessmentRecord.engine_version == engine_version,
                )
                .limit(1)
            ).scalar_one_or_none()

    def list_assessments(
        self,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        instrument: Optional[str] = None,
        engine_version: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[GoldAssessmentRecord]:
        conditions = []
        if start_date is not None:
            conditions.append(GoldAssessmentRecord.assessment_date >= start_date)
        if end_date is not None:
            conditions.append(GoldAssessmentRecord.assessment_date <= end_date)
        if instrument is not None:
            conditions.append(GoldAssessmentRecord.instrument == instrument)
        if engine_version is not None:
            conditions.append(GoldAssessmentRecord.engine_version == engine_version)
        statement = select(GoldAssessmentRecord)
        if conditions:
            statement = statement.where(and_(*conditions))
        statement = statement.order_by(
            GoldAssessmentRecord.assessment_date.asc(),
            GoldAssessmentRecord.id.asc(),
        )
        if limit is not None:
            statement = statement.limit(max(1, int(limit)))
        with self.db.get_session() as session:
            return list(session.execute(statement).scalars().all())

    # ------------------------------------------------------------------
    # Outcomes
    # ------------------------------------------------------------------
    def upsert_outcome(self, fields: Dict[str, Any]) -> Tuple[GoldAssessmentOutcomeRecord, bool]:
        allowed = set(GoldAssessmentOutcomeRecord.__table__.columns.keys())
        payload = {key: value for key, value in fields.items() if key in allowed}
        now = utc_naive_now()
        with self.db.get_session() as session:
            existing = session.execute(
                select(GoldAssessmentOutcomeRecord)
                .where(
                    GoldAssessmentOutcomeRecord.assessment_id == payload["assessment_id"],
                    GoldAssessmentOutcomeRecord.horizon == payload["horizon"],
                    GoldAssessmentOutcomeRecord.engine_version == payload["engine_version"],
                )
                .limit(1)
            ).scalar_one_or_none()
            if existing is None:
                payload.setdefault("created_at", now)
                payload["updated_at"] = now
                row = GoldAssessmentOutcomeRecord(**payload)
                session.add(row)
                session.commit()
                session.refresh(row)
                return row, True

            for key, value in payload.items():
                if key in {"id", "created_at"}:
                    continue
                setattr(existing, key, value)
            existing.updated_at = now
            session.commit()
            session.refresh(existing)
            return existing, False

    def get_outcome(
        self,
        assessment_id: int,
        horizon: str,
        engine_version: str = "gold-trend-v1",
    ) -> Optional[GoldAssessmentOutcomeRecord]:
        with self.db.get_session() as session:
            return session.execute(
                select(GoldAssessmentOutcomeRecord)
                .where(
                    GoldAssessmentOutcomeRecord.assessment_id == assessment_id,
                    GoldAssessmentOutcomeRecord.horizon == horizon,
                    GoldAssessmentOutcomeRecord.engine_version == engine_version,
                )
                .limit(1)
            ).scalar_one_or_none()

    def list_outcome_rows(
        self,
        *,
        engine_version: str = "gold-trend-v1",
        horizons: Optional[List[str]] = None,
        assessment_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Outcome rows joined with the assessment fields used for grouping."""

        conditions = [GoldAssessmentOutcomeRecord.engine_version == engine_version]
        if horizons:
            conditions.append(GoldAssessmentOutcomeRecord.horizon.in_(horizons))
        if assessment_ids:
            conditions.append(GoldAssessmentOutcomeRecord.assessment_id.in_(assessment_ids))
        with self.db.get_session() as session:
            rows = session.execute(
                select(GoldAssessmentOutcomeRecord, GoldAssessmentRecord)
                .join(
                    GoldAssessmentRecord,
                    GoldAssessmentRecord.id == GoldAssessmentOutcomeRecord.assessment_id,
                )
                .where(and_(*conditions))
                .order_by(
                    GoldAssessmentOutcomeRecord.anchor_date.asc(),
                    GoldAssessmentOutcomeRecord.id.asc(),
                )
            ).all()
        result: List[Dict[str, Any]] = []
        for outcome, assessment in rows:
            result.append(
                {
                    "id": outcome.id,
                    "assessment_id": outcome.assessment_id,
                    "horizon": outcome.horizon,
                    "engine_version": outcome.engine_version,
                    "eval_status": outcome.eval_status,
                    "outcome": outcome.outcome,
                    "direction_expected": outcome.direction_expected,
                    "direction_correct": outcome.direction_correct,
                    "unable_reason": outcome.unable_reason,
                    "anchor_date": outcome.anchor_date,
                    "eval_window_days": outcome.eval_window_days,
                    "start_price": outcome.start_price,
                    "end_close": outcome.end_close,
                    "max_high": outcome.max_high,
                    "min_low": outcome.min_low,
                    "return_pct": outcome.return_pct,
                    "xau_return_pct": outcome.xau_return_pct,
                    "fx_return_pct": outcome.fx_return_pct,
                    "assessment_date": assessment.assessment_date,
                    "action": assessment.action,
                    "score": assessment.score,
                    "confidence": assessment.confidence,
                    "regime": assessment.regime,
                }
            )
        return result
