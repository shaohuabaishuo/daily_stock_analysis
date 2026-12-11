# -*- coding: utf-8 -*-
"""End-to-end gold assessment: run, persist, render, notify, evaluate.

The deterministic score card and backtest live in
``src.core.gold_assessment``; this module only orchestrates I/O and renders
the human report / machine-readable JSON sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.core.backtest_engine import BacktestEngine, EvaluationConfig
from src.core.gold_assessment import (
    BACKTEST_HORIZONS,
    DEFAULT_BACKTEST_START,
    ENGINE_VERSION,
    HORIZON,
    INSTRUMENT,
    MARKET,
    GoldAssessment,
    GoldBacktest,
    GoldParams,
    aggregate_outcomes,
    assess_gold,
    direction_for_action,
    run_gold_backtest,
)
from src.repositories.gold_repo import GoldRepository
from src.repositories.stock_repo import StockRepository
from src.services.gold_data_service import ETF_CODE, GoldDataService, GoldInputs
from src.storage import DatabaseManager

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "gold-assessment-v1"
HORIZON_DAYS = {"5d": 5, "20d": 20, "60d": 60}
REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"

_SERIES_LABELS = {
    "etf_518880": "518880 日线",
    "xauusd_spot": "XAU/USD 现货金",
    "xauusd_fut": "COMEX GC 黄金期货",
    "sge_au9999": "上海金 Au99.99",
    "usdcny": "USD/CNY 中间价",
    "us10y": "美国 10Y 国债收益率",
    "dxy": "美元指数 DXY",
    "vix": "VIX 恐慌指数",
    "spdr_gold_tonnes": "SPDR 黄金持仓",
}
_STATUS_LABELS = {"ok": "新鲜", "stale": "⚠️ 过期", "error": "❌ 缺失"}


@dataclass
class GoldReport:
    """Result of one assessment run."""

    markdown: str
    payload: Dict[str, Any]
    assessment: GoldAssessment
    backtest: Optional[GoldBacktest]
    report_paths: Dict[str, str]


# ---------------------------------------------------------------------------
# Config / params
# ---------------------------------------------------------------------------


def params_from_config(config) -> GoldParams:
    """Build frozen strategy params from ``GOLD_ASSESSMENT_*`` settings."""

    cost_bps = getattr(config, "gold_assessment_cost_bps", 8.0)
    if isinstance(cost_bps, bool) or cost_bps is None:
        cost_bps = 8.0
    try:
        cost_bps = float(cost_bps)
    except (TypeError, ValueError):
        logger.warning("[GoldAssessment] Invalid GOLD_ASSESSMENT_COST_BPS=%r; falling back to 8", cost_bps)
        cost_bps = 8.0
    if cost_bps < 0:
        cost_bps = 8.0

    min_hold = getattr(config, "gold_assessment_min_hold_days", 0)
    if isinstance(min_hold, bool) or min_hold is None:
        min_hold = 0
    try:
        min_hold = int(min_hold)
    except (TypeError, ValueError):
        min_hold = 0
    if min_hold < 0:
        min_hold = 0

    return GoldParams(
        engine_version=ENGINE_VERSION,
        cost_bps=cost_bps,
        entry_score=60,
        entry_confidence=55,
        exit_score=40,
        min_hold_days=min_hold,
        neutral_band_pct=2.0,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _is_num(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _num(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}" if _is_num(value) else "-"


def _pct(value: Any, digits: int = 2) -> str:
    return f"{float(value) * 100:.{digits}f}%" if _is_num(value) else "-"


def _pct_point(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}%" if _is_num(value) else "-"


def _price(value: Any) -> str:
    return f"{float(value):.4f}" if _is_num(value) else "-"


def _level(value: Any) -> str:
    return f"{float(value):.4f}" if _is_num(value) else "-"


def _series_as_of(info: Mapping[str, Any]) -> str:
    value = info.get("as_of") if info else None
    if value is None:
        return "-"
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value)


def _as_json_date(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _round_json(value: Any, digits: int = 6) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _round_json(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_json(item, digits) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return round(number, digits) if math.isfinite(number) else None
    return value


def _summary_sentence(assessment: GoldAssessment) -> str:
    if assessment.status == "data_insufficient":
        return "数据不足，无法给出有效评分；按观望处理，等待下一交易日重新评估。"
    action = assessment.action
    regime = assessment.regime
    if action == "buy":
        return f"{regime} 结构下趋势与动量偏多；仅在失效位上方持有，跌破即离场。"
    if action == "watch":
        return f"{regime} 结构下信号中性或确认不足；等待评分与结构进一步确认，暂不新开仓。"
    if action == "reduce":
        return f"{regime} 结构下风险抬升；优先降低暴露，等待重新转强。"
    if action == "sell":
        return f"{regime} 结构下趋势显著恶化；优先退出，不做左侧抄底。"
    return "信号不明确；保持观望。"


def _factor_detail_text(factor: Mapping[str, Any]) -> str:
    detail = factor.get("detail") or {}
    key = factor.get("key")
    if key == "trend_structure":
        return (
            f"close={_price(detail.get('close'))} / MA20={_price(detail.get('ma20'))} / "
            f"MA60={_price(detail.get('ma60'))} / MA120={_price(detail.get('ma120'))}; "
            f"MA60 20日斜率={_pct(detail.get('ma60_slope_20d'))}"
        )
    if key == "momentum":
        return (
            f"ret20={_pct(detail.get('ret20'))}, ret60={_pct(detail.get('ret60'))}, "
            f"vol20={_pct(detail.get('vol20'))}, vol60={_pct(detail.get('vol60'))}"
            + ("（close<MA200 上限 0）" if detail.get("ma200_cap") else "")
        )
    if key == "trend_quality":
        return f"60日 OLS R²={_num(detail.get('trend_r2_60'), 3)}, 年化斜率={_num(detail.get('trend_slope_60'), 3)}"
    if key == "mean_reversion":
        return f"RSI14={_num(detail.get('rsi14'), 1)}, stretch_atr={_num(detail.get('stretch_atr'), 2)}"
    if key == "macro":
        return (
            f"美元来源={detail.get('usd_source') or '-'}, USD 20日变化 (DXY)={_pct(detail.get('dxy_chg20'))}, "
            f"USD/CNY 20日变化={_pct(detail.get('usdcny_chg20'))}, "
            f"US10Y 20日变化={_num(detail.get('us10y_chg20_bp'), 1)}bp, VIX={_num(detail.get('vix'), 1)}"
        )
    if key == "premium_tracking":
        return (
            f"SGE 溢价 20日 z={_num(detail.get('premium_z'), 2)}, "
            f"ETF-SGE 20日跟踪差={_pct(detail.get('tracking_20d'))}"
        )
    if key == "institutional_flow":
        return f"SPDR 持仓 20日变化={_pct(detail.get('spdr_chg20'))}"
    return ""


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _render_dashboard(assessment: GoldAssessment, inputs: GoldInputs) -> List[str]:
    metrics = assessment.metrics
    quality = inputs.series_quality
    rows = [
        ("518880 收盘", _price(metrics.get("close")), _series_label(quality, "etf_518880")),
        ("XAU/USD", _price(metrics.get("xauusd")), _series_label(quality, "xauusd_spot")),
        ("USD/CNY", _price(metrics.get("usdcny")), _series_label(quality, "usdcny")),
        ("上海金 Au99.99", f"{_price(metrics.get('sge_cny_per_gram'))} 元/克", _series_label(quality, "sge_au9999")),
        ("合成人民币金价", f"{_price(metrics.get('synthetic_cny_per_gram'))} 元/克", "计算：XAU×USD/CNY÷31.1034768"),
        ("SGE 溢价", _pct(metrics.get("sge_premium")), "计算：SGE/合成-1"),
        ("ETF 隐含克/份", f"{_num(metrics.get('etf_implied_grams'), 6)}", "计算：518880 收盘/SGE"),
        ("隐含克/份 60日中位数", f"{_num(metrics.get('etf_implied_grams_median60'), 6)}", "计算"),
        ("ETF-SGE 20日跟踪差", _pct(metrics.get("tracking_20d")), "计算"),
    ]
    lines = [
        "## 2. 价格仪表盘",
        "",
        "| 指标 | 数值 | 来源 / as_of |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {label} | {value} | {source} |" for label, value, source in rows]
    lines += [
        "",
        f"> 评估日 `{assessment.as_of}`；行情截止 `{assessment.price_as_of}`。"
        "XAU/上海金按 D-1 对齐，USD/CNY 允许当日，避免使用 A 股收盘后尚未结算的国际/夜盘价格。",
        "",
    ]
    return lines


def _series_label(quality: Mapping[str, Mapping[str, Any]], key: str) -> str:
    info = quality.get(key) or {}
    status = _STATUS_LABELS.get(str(info.get("status") or "error"), "❌ 缺失")
    return f"{info.get('source') or '-'} / {_series_as_of(info)}（{status}）"


def _render_factors(assessment: GoldAssessment) -> List[str]:
    lines = [
        "## 3. 因子评分表",
        "",
        "| 因子 | 权重 | 得分(-2~+2) | 加权贡献 | 状态 | 说明 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for factor in assessment.factors:
        raw = factor.get("raw_score")
        status = "可用" if factor.get("available") else "缺失（权重归一化）"
        contribution = factor.get("contribution")
        lines.append(
            f"| {factor['label']} | {float(factor['weight']) * 100:.0f}% | "
            f"{_num(raw, 3)} | {_num(contribution, 4)} | {status} | {_factor_detail_text(factor)} |"
        )
    lines += [
        "",
        "- 加权得分 S 与覆盖率见第 6 节；score = floor(50 + 25×S + 0.5)。",
        f"- 周期：medium（20–60 交易日）；short/long 参考分数："
        f"short={assessment.horizon_scores.get('short')}, long={assessment.horizon_scores.get('long')}。",
        "",
    ]
    return lines


def _render_levels(assessment: GoldAssessment) -> List[str]:
    metrics = assessment.metrics
    lines = [
        "## 4. 失效位与交易计划（参考）",
        "",
        f"- 失效位：{_level(assessment.invalidation_price)}",
        f"- 止损参考（收盘 - 2×ATR14）：{_level(assessment.stop_loss)}",
        f"- 目标参考（收盘 + 3×ATR14，或 120 日高点取更近者）：{_level(assessment.target_price)}",
        f"- 结构条件：{assessment.exit_rule}",
        "",
        f"- ATR14：{_num(metrics.get('atr14'), 4)}；MA20/60/120/200："
        f"{_num(metrics.get('ma20'), 4)} / {_num(metrics.get('ma60'), 4)} / "
        f"{_num(metrics.get('ma120'), 4)} / {_num(metrics.get('ma200'), 4)}",
        f"- 20 日低点：{_num(metrics.get('low20'), 4)}；120 日高点：{_num(metrics.get('high120'), 4)}",
        "",
    ]
    return lines


def _render_position_band(assessment: GoldAssessment) -> List[str]:
    low, high = assessment.position_band
    return [
        "## 5. 建议仓位带（仅参考，不是订单）",
        "",
        f"- 当前建议区间：**{low:.0f}%–{high:.0f}%**（基于评分与置信度，不构成交易指令）",
        "- 评分≥80 且置信度≥70：10%–15%；60–79 且置信度≥60：5%–10%；"
        "40–59 或置信度<55：0%–5%；<40：0%。",
        "- 518880 一手约百元级，最低佣金对小仓位成本较高；本流水线不自动下单。",
        "",
    ]


def _render_data_quality(assessment: GoldAssessment, inputs: GoldInputs) -> List[str]:
    lines = [
        "## 6. 数据质量与来源",
        "",
        f"- coverage（可用权重/总权重）：{assessment.coverage * 100:.1f}%",
        f"- agreement（因子一致性）：{assessment.agreement * 100:.1f}%",
        f"- freshness（关键序列新鲜度）：{assessment.freshness * 100:.1f}%",
        f"- 置信度：{assessment.confidence}/100",
        "",
        "| 序列 | 状态 | 来源 | as_of | 行数 | 单位 |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for key, info in inputs.series_quality.items():
        lines.append(
            f"| {_SERIES_LABELS.get(key, key)} | "
            f"{_STATUS_LABELS.get(str(info.get('status') or 'error'), '❌ 缺失')} | "
            f"{info.get('source') or '-'} | {_series_as_of(info)} | "
            f"{int(info.get('rows') or 0)} | {info.get('unit') or '-'} |"
        )
    warnings = list(inputs.warnings) + list(assessment.warnings)
    # Deduplicate while preserving order.
    seen = set()
    unique_warnings = []
    for warning in warnings:
        if warning and warning not in seen:
            seen.add(warning)
            unique_warnings.append(warning)
    lines += ["", "**数据告警：**"]
    lines += [f"- {warning}" for warning in unique_warnings] if unique_warnings else ["- 无"]
    lines.append("")
    return lines


def _render_backtest(backtest: Optional[GoldBacktest]) -> List[str]:
    if backtest is None or not backtest.windows:
        return [
            "## 7. 回测汇总",
            "",
            "- 回测不可用：历史数据不足或已关闭。",
            "",
        ]
    lines = [
        "## 7. 回测汇总（信号日收盘打分，次日开盘执行，已扣单边成本）",
        "",
        f"- 回测区间：{backtest.start} ~ {backtest.end}",
        f"- 参数：entry score≥{backtest.params.get('entry_score')} 且 confidence≥"
        f"{backtest.params.get('entry_confidence')}；exit score≤{backtest.params.get('exit_score')} "
        f"或收盘跌破失效位；单边成本 {backtest.params.get('cost_bps')} bps；"
        f"最短持有 {backtest.params.get('min_hold_days')} 日；共 {len(backtest.trades)} 笔成交。",
        "",
        "| 窗口 | 策略年化 | 买入持有年化 | 200日均线年化 | 策略最大回撤 | 策略夏普 | 结论 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for window, labels in backtest.windows.items():
        strategy = labels.get("strategy") or {}
        buy_hold = labels.get("buy_hold") or {}
        ma200 = labels.get("ma200") or {}
        verdict = backtest.verdict.get(window) or {}
        lines.append(
            f"| {window} | {_pct(strategy.get('cagr'))} | {_pct(buy_hold.get('cagr'))} | "
            f"{_pct(ma200.get('cagr'))} | {_pct(strategy.get('max_drawdown'))} | "
            f"{_num(strategy.get('sharpe'), 2)} | {verdict.get('text') or '-'} |"
        )
    lines += [
        "",
        "> 回测结论按年化收益与两个基准逐窗口比较；跑输即写“无优势”，不为美化结果调整参数。"
        "回测不代表未来收益。",
        "",
    ]
    return lines


def _render_outcomes(summary: Mapping[str, Any]) -> List[str]:
    lines = [
        "## 8. 近期结果统计（5/20/60 交易日）",
        "",
        f"- 已完成结果样本：{summary.get('total_completed', 0)} 条"
        + ("" if summary.get("calibration_ready") else "（不足 30 条，暂不校准置信度公式）"),
        "",
        "| 周期 | 已完成 | 方向正确 | 命中率 | 平均收益 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    by_horizon = summary.get("by_horizon") or {}
    for horizon in BACKTEST_HORIZONS:
        bucket = by_horizon.get(horizon) or {}
        lines.append(
            f"| {horizon} | {bucket.get('completed', 0)} | {bucket.get('correct', 0)} | "
            f"{_pct(bucket.get('hit_rate'))} | {_pct_point(bucket.get('avg_return_pct'))} |"
        )
    lines.append("")
    return lines


def _render_event_risk() -> List[str]:
    return [
        "## 9. 事件风险提示（不参与评分）",
        "",
        "- 本报告不接入新闻、不调用 LLM、不做网页搜索；事件仅作人工核对清单。",
        "- 建议自行核对：美联储议息会议、美国 CPI/非农、地缘冲突、人民币汇率政策、"
        "上海金溢价异常与 ETF 申赎公告。",
        "- 这些事件不会改变本次分数；若发生重大事件，请在下一交易日重新运行评估。",
        "",
    ]


def _render_method(assessment: GoldAssessment) -> List[str]:
    return [
        "## 10. 方法与免责声明",
        "",
        f"- 引擎版本：`{assessment.engine_version}`；评估对象：518880（华安黄金 ETF）。",
        "- 评分仅来自可复现的价格/汇率/利率/持仓序列；同输入必得同分数与同 JSON。",
        "- 因子权重冻结（趋势 25%、动量 20%、趋势质量 10%、均值回归 10%、宏观 20%、"
        "国内溢价/跟踪 10%、机构资金流 5%），未在回测窗口上调参。",
        "- XAU/上海金按 D-1、USD/CNY 按 D、美债/SPDR 按 D-1 对齐，防止未来函数。",
        "- 本报告为规则化研究工具，不构成投资建议，也不接入模拟盘自动交易。",
        "",
    ]


def render_markdown(
    assessment: GoldAssessment,
    inputs: GoldInputs,
    backtest: Optional[GoldBacktest],
    outcome_summary: Mapping[str, Any],
) -> str:
    """Render the ten-section report; deterministic for identical inputs."""

    lines = [f"# 黄金走势评估 {assessment.as_of}", ""]
    lines += [
        "## 1. 结论",
        "",
        "| 项目 | 数值 |",
        "| --- | --- |",
        f"| 动作 | **{assessment.action}** |",
        f"| 综合评分 | {assessment.score if assessment.score is not None else '-'} / 100 |",
        f"| 置信度 | {assessment.confidence} / 100 |",
        f"| 周期 | {assessment.horizon}（20–60 交易日） |",
        f"| Regime | {assessment.regime} |",
        f"| 数据状态 | {assessment.status} |",
    ]
    if assessment.guardrail_reason:
        lines.append(f"| 护栏原因 | {assessment.guardrail_reason} |")
    lines += ["", f"**一句话**：{_summary_sentence(assessment)}", ""]
    lines += _render_dashboard(assessment, inputs)
    lines += _render_factors(assessment)
    lines += _render_levels(assessment)
    lines += _render_position_band(assessment)
    lines += _render_data_quality(assessment, inputs)
    lines += _render_backtest(backtest)
    lines += _render_outcomes(outcome_summary)
    lines += _render_event_risk()
    lines += _render_method(assessment)
    return "\n".join(lines).rstrip() + "\n"


def build_report_payload(
    assessment: GoldAssessment,
    inputs: GoldInputs,
    backtest: Optional[GoldBacktest],
    outcome_summary: Mapping[str, Any],
    inputs_hash: str,
) -> Dict[str, Any]:
    """Build the machine-readable sidecar; no timestamps or machine paths."""

    data_quality = {
        "coverage": assessment.coverage,
        "agreement": assessment.agreement,
        "freshness": assessment.freshness,
        "series": {
            key: {
                "status": info.get("status"),
                "source": info.get("source"),
                "as_of": _as_json_date(info.get("as_of")),
                "rows": info.get("rows"),
                "unit": info.get("unit"),
            }
            for key, info in sorted(inputs.series_quality.items())
        },
        "warnings": sorting_warnings(list(inputs.warnings) + list(assessment.warnings)),
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "engine_version": assessment.engine_version,
        "instrument": INSTRUMENT,
        "market": MARKET,
        "horizon": HORIZON,
        "as_of": assessment.as_of.isoformat() if isinstance(assessment.as_of, date) else str(assessment.as_of),
        "price_as_of": assessment.price_as_of.isoformat()
        if isinstance(assessment.price_as_of, date)
        else str(assessment.price_as_of),
        "assessment": assessment.to_dict(),
        "data_quality": data_quality,
        "backtest": backtest.to_dict() if backtest is not None else None,
        "recent_outcomes": dict(outcome_summary),
        "inputs_hash": inputs_hash,
    }
    return _round_json(payload)


def sorting_warnings(warnings: Sequence[str]) -> List[str]:
    """Deduplicate warnings while preserving their deterministic order."""

    seen = set()
    result = []
    for warning in warnings:
        text = str(warning or "")
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


# ---------------------------------------------------------------------------
# Persistence / delivery
# ---------------------------------------------------------------------------


def _record_fields(
    assessment: GoldAssessment,
    inputs: GoldInputs,
    backtest: Optional[GoldBacktest],
    inputs_hash: str,
    report_path: str,
) -> Dict[str, Any]:
    data_quality = {
        "coverage": assessment.coverage,
        "agreement": assessment.agreement,
        "freshness": assessment.freshness,
        "series": {
            key: {
                "status": info.get("status"),
                "source": info.get("source"),
                "as_of": _as_json_date(info.get("as_of")),
                "rows": info.get("rows"),
                "unit": info.get("unit"),
            }
            for key, info in sorted(inputs.series_quality.items())
        },
        "warnings": sorting_warnings(list(inputs.warnings) + list(assessment.warnings)),
    }
    return {
        "assessment_date": assessment.as_of,
        "instrument": INSTRUMENT,
        "market": MARKET,
        "horizon": HORIZON,
        "engine_version": assessment.engine_version,
        "status": assessment.status,
        "action": assessment.action,
        "score": assessment.score,
        "confidence": assessment.confidence,
        "regime": assessment.regime,
        "close_price": assessment.metrics.get("close"),
        "xauusd": assessment.metrics.get("xauusd"),
        "usdcny": assessment.metrics.get("usdcny"),
        "cny_per_gram": assessment.metrics.get("synthetic_cny_per_gram"),
        "sge_cny_per_gram": assessment.metrics.get("sge_cny_per_gram"),
        "invalidation_price": assessment.invalidation_price,
        "stop_loss": assessment.stop_loss,
        "target_price": assessment.target_price,
        "inputs_hash": inputs_hash,
        "factors_json": json.dumps(
            _round_json(
                {
                    "factors": assessment.to_dict()["factors"],
                    "horizon_scores": assessment.to_dict()["horizon_scores"],
                }
            ),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "data_quality_json": json.dumps(_round_json(data_quality), ensure_ascii=False, sort_keys=True),
        "backtest_json": (
            json.dumps(_round_json(backtest.to_dict()), ensure_ascii=False, sort_keys=True)
            if backtest is not None
            else None
        ),
        "report_path": report_path,
    }


def _save_report(notifier, content: str, filename: str) -> str:
    """Save via NotificationService, falling back to a direct reports/ write."""

    if notifier is not None:
        try:
            return str(notifier.save_report_to_file(content, filename))
        except Exception as exc:
            logger.warning("[GoldAssessment] notifier save failed: %s", exc)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def _deliver(report: GoldReport, send_notification: bool, notifier) -> None:
    try:
        if notifier is None:
            from src.notification import NotificationService

            notifier = NotificationService()
    except Exception as exc:
        logger.warning(
            "[GoldAssessment] NotificationService init failed; saving locally only: %s",
            exc,
        )
        notifier = None

    markdown_name = f"gold_assessment_{report.assessment.as_of:%Y%m%d}.md"
    json_name = f"gold_assessment_{report.assessment.as_of:%Y%m%d}.json"
    try:
        report.report_paths["markdown"] = _save_report(notifier, report.markdown, markdown_name)
    except Exception as exc:
        logger.warning("[GoldAssessment] failed to save markdown: %s", exc)
    try:
        json_text = json.dumps(report.payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        report.report_paths["json"] = _save_report(notifier, json_text, json_name)
    except Exception as exc:
        logger.warning("[GoldAssessment] failed to save JSON: %s", exc)

    if not send_notification or notifier is None:
        return
    try:
        if not notifier.is_available():
            logger.info("[GoldAssessment] No notification channel configured; skipping send")
        elif not notifier.send(report.markdown, route_type="report"):
            logger.warning("[GoldAssessment] Notification send failed")
    except Exception as exc:
        logger.warning("[GoldAssessment] Notification send error: %s", exc)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def run_gold_assessment(
    config,
    as_of: Optional[date] = None,
    *,
    send_notification: bool = True,
    data_service: Optional[GoldDataService] = None,
    notifier=None,
    db: Optional[DatabaseManager] = None,
) -> GoldReport:
    """Run one assessment end to end and return the rendered report."""

    params = params_from_config(config)
    database = db or DatabaseManager.get_instance()
    service = data_service or GoldDataService(config, db=database)
    repo = GoldRepository(database)

    inputs = service.load_inputs(as_of)
    assessment = assess_gold(
        inputs.panel,
        as_of=inputs.as_of,
        params=params,
        series_quality=inputs.series_quality,
        warnings=inputs.warnings,
    )

    backtest: Optional[GoldBacktest] = None
    if getattr(config, "gold_assessment_backtest_enabled", True) and inputs.panel is not None:
        try:
            backtest = run_gold_backtest(
                inputs.panel,
                params,
                start_date=DEFAULT_BACKTEST_START,
            )
        except Exception as exc:
            logger.warning("[GoldAssessment] backtest failed: %s", exc)
            backtest = None

    outcome_rows = repo.list_outcome_rows(engine_version=params.engine_version)
    outcome_summary = aggregate_outcomes(outcome_rows)
    inputs_hash = GoldDataService.compute_inputs_hash(inputs, params.engine_version)

    report_path = f"reports/gold_assessment_{assessment.as_of:%Y%m%d}.md"
    repo.upsert_assessment(
        _record_fields(assessment, inputs, backtest, inputs_hash, report_path)
    )

    markdown = render_markdown(assessment, inputs, backtest, outcome_summary)
    payload = build_report_payload(assessment, inputs, backtest, outcome_summary, inputs_hash)
    report = GoldReport(
        markdown=markdown,
        payload=payload,
        assessment=assessment,
        backtest=backtest,
        report_paths={},
    )
    _deliver(report, send_notification, notifier)
    logger.info(
        "Gold assessment completed: as_of=%s action=%s score=%s confidence=%s",
        assessment.as_of,
        assessment.action,
        assessment.score,
        assessment.confidence,
    )
    return report


def _series_value_asof(frame: pd.DataFrame, target: date, *, strict: bool) -> Optional[float]:
    if frame is None or frame.empty:
        return None
    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce").dt.normalize()
    working = working.dropna(subset=["date"])
    dates = working["date"].dt.date
    mask = dates < target if strict else dates <= target
    subset = working.loc[mask]
    if subset.empty:
        return None
    values = pd.to_numeric(subset["close"], errors="coerce").dropna()
    return float(values.iloc[-1]) if len(values) else None


def _attribution(
    repo: GoldRepository,
    anchor_date: date,
    end_date: Optional[date],
) -> Tuple[Optional[float], Optional[float]]:
    if end_date is None:
        return None, None
    start = anchor_date - timedelta(days=15)
    xau_frame = repo.get_series("xauusd_spot", start, end_date)
    fx_frame = repo.get_series("usdcny", start, end_date)
    xau_start = _series_value_asof(xau_frame, anchor_date, strict=True)
    xau_end = _series_value_asof(xau_frame, end_date, strict=False)
    fx_start = _series_value_asof(fx_frame, anchor_date, strict=False)
    fx_end = _series_value_asof(fx_frame, end_date, strict=False)
    xau_return = (xau_end / xau_start - 1.0) * 100.0 if xau_start and xau_end else None
    fx_return = (fx_end / fx_start - 1.0) * 100.0 if fx_start and fx_end else None
    return xau_return, fx_return


def _outcome_fields(
    assessment,
    horizon: str,
    days: int,
    forward_bars: Sequence[Any],
    repo: GoldRepository,
    params: GoldParams,
) -> Dict[str, Any]:
    direction = direction_for_action(assessment.action)
    anchor = assessment.assessment_date
    start_price = assessment.close_price
    base: Dict[str, Any] = {
        "assessment_id": assessment.id,
        "horizon": horizon,
        "engine_version": params.engine_version,
        "anchor_date": anchor,
        "eval_window_days": days,
        "start_price": start_price,
        "direction_expected": direction,
        "eval_status": "unable",
        "unable_reason": None,
        "outcome": None,
        "direction_correct": None,
        "end_close": None,
        "max_high": None,
        "min_low": None,
        "return_pct": None,
        "xau_return_pct": None,
        "fx_return_pct": None,
    }
    if direction is None:
        base["unable_reason"] = "watch_action_not_evaluable"
        return base
    if start_price is None or start_price <= 0:
        base["unable_reason"] = "invalid_anchor_price"
        return base
    result = BacktestEngine.evaluate_decision_signal(
        direction_expected=direction,
        anchor_date=anchor,
        start_price=float(start_price),
        forward_bars=forward_bars,
        config=EvaluationConfig(
            eval_window_days=days,
            neutral_band_pct=params.neutral_band_pct,
            engine_version=params.engine_version,
        ),
    )
    base.update(
        {
            "eval_status": result.get("eval_status", "unable"),
            "unable_reason": result.get("unable_reason"),
            "outcome": result.get("outcome"),
            "direction_correct": result.get("direction_correct"),
            "start_price": result.get("start_price", start_price),
            "end_close": result.get("end_close"),
            "max_high": result.get("max_high"),
            "min_low": result.get("min_low"),
            "return_pct": result.get("stock_return_pct"),
        }
    )
    if base["eval_status"] == "completed" and forward_bars:
        end_date = forward_bars[min(days, len(forward_bars)) - 1].date
        xau_return, fx_return = _attribution(repo, anchor, end_date)
        base["xau_return_pct"] = xau_return
        base["fx_return_pct"] = fx_return
    return base


def run_gold_outcomes(
    config,
    as_of: Optional[date] = None,
    *,
    repo: Optional[GoldRepository] = None,
    stock_repo: Optional[StockRepository] = None,
    db: Optional[DatabaseManager] = None,
) -> Dict[str, Any]:
    """Evaluate stored assessments on 5/20/60 forward trading days."""

    params = params_from_config(config)
    database = db or DatabaseManager.get_instance()
    repository = repo or GoldRepository(database)
    stock = stock_repo or StockRepository(database)

    from src.core.trading_calendar import get_effective_trading_date

    effective = as_of or get_effective_trading_date("cn")
    assessments = repository.list_assessments(engine_version=params.engine_version)
    updated = 0
    skipped = 0

    for assessment in assessments:
        if assessment.assessment_date >= effective:
            skipped += 1
            continue
        for horizon in BACKTEST_HORIZONS:
            days = HORIZON_DAYS[horizon]
            existing = repository.get_outcome(assessment.id, horizon, params.engine_version)
            terminal_unable = {"watch_action_not_evaluable", "invalid_anchor_price"}
            if existing is not None and (
                existing.eval_status == "completed"
                or (existing.eval_status == "unable" and existing.unable_reason in terminal_unable)
            ):
                skipped += 1
                continue
            forward_bars = stock.get_forward_bars(
                code=ETF_CODE,
                analysis_date=assessment.assessment_date,
                eval_window_days=days,
            )
            fields = _outcome_fields(assessment, horizon, days, forward_bars, repository, params)
            repository.upsert_outcome(fields)
            updated += 1

    rows = repository.list_outcome_rows(engine_version=params.engine_version)
    summary = aggregate_outcomes(rows)
    logger.info(
        "Gold outcomes completed: updated=%d skipped=%d total_completed=%d",
        updated,
        skipped,
        summary.get("total_completed", 0),
    )
    return {
        "updated": updated,
        "skipped": skipped,
        "summary": summary,
        "as_of": effective.isoformat() if isinstance(effective, date) else str(effective),
    }


__all__ = [
    "GoldReport",
    "params_from_config",
    "render_markdown",
    "build_report_payload",
    "run_gold_assessment",
    "run_gold_outcomes",
]
