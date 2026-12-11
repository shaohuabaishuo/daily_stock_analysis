# 黄金走势评估（规则化）

`python main.py --gold-assessment` 对 **518880（华安黄金 ETF）** 与 **国际现货金 XAU/USD** 做每日规则化评估：输出评分、动作、置信度、失效位、数据来源、回测汇总与 5/20/60 日结果统计。整个流程 **不调用 LLM、不搜索新闻、不使用随机数**；同一份输入必得同一份分数与同一份 JSON。

## 使用

```bash
python main.py --gold-assessment                 # 评估最近已完成 A 股交易日
python main.py --gold-assessment --gold-as-of 2026-12-10  # 补跑/回放指定交易日
python main.py --gold-assessment --no-notify     # 只生成本地报告，不推送
python main.py --gold-outcomes                   # 评估历史信号的 5/20/60 日结果
python main.py --gold-outcomes --gold-as-of 2026-12-31
```

报告写入：

- `reports/gold_assessment_YYYYMMDD.md`：人读报告（10 节）
- `reports/gold_assessment_YYYYMMDD.json`：机器可读 sidecar（分数、因子、数据质量、回测、结果统计）

> 本命令不接入 `--schedule`。建议用外部 cron 在 A 股收盘后运行，例如工作日 18:10：
> `10 18 * * 1-5 cd /path/to/repo && python main.py --gold-assessment --no-notify`

## 评估对象与数据源

| key | 数据 | 主源 | 备源 | 单位 |
| --- | --- | --- | --- | --- |
| `etf_518880` | 518880 日线 | `ak.fund_etf_hist_sina("sh518880")` | Tencent → Efinance → `ak.fund_etf_hist_em` → 数据库 | CNY/股 |
| `xauusd_spot` | 国际现货金 | `ak.futures_foreign_hist("XAU")` | 上海金×USD/CNY 合成 → 数据库 | USD/oz |
| `xauusd_fut` | COMEX GC | `ak.futures_foreign_hist("GC")` | 数据库 | USD/oz |
| `sge_au9999` | 上海金 Au99.99 | `ak.spot_hist_sge("Au99.99")` | `ak.spot_golden_benchmark_sge()` → 合成 → 数据库 | CNY/克 |
| `usdcny` | USD/CNY 中间价 | `ak.currency_boc_sina("美元")` | yfinance `CNY=X` → 数据库 | CNY/USD |
| `us10y` | 美债 10Y | `ak.bond_zh_us_rate()` | yfinance `^TNX` → 数据库 | % |
| `dxy` | 美元指数 | yfinance `DX-Y.NYB` | `ak.index_global_hist_em("美元指数")` | 指数 |
| `vix` | VIX | yfinance `^VIX` | — | 指数 |
| `spdr_gold_tonnes` | SPDR 黄金持仓 | `ak.macro_cons_gold()` | 数据库 | 吨 |

- 518880 使用现有 `stock_daily` 表；其余序列写入 `macro_daily_series`。
- 每个数据源单独超时，单个来源失败不会拖垮整轮评估；取到的数据立即落库，后续运行走增量窗口 + 数据库兜底。
- DXY/VIX/SPDR 是可选因子；缺失时权重自动归一化，不阻塞报告。
- 不注册进 `DataFetcherManager`，不影响股票日线路由与熔断。

## As-of 规则（防未来函数）

令 `D` 为解析后的 A 股交易日（`--gold-as-of` 非交易日会回退到最近交易日）：

- 518880：取 `<= D` 的最后一根，且最新 bar 应为 `D`；
- XAU/GC、上海金、US10Y、DXY、VIX、SPDR：取 `< D` 的最后一根（A 股收盘时国际/夜盘尚未结算）；
- USD/CNY：取 `<= D` 的最后一根。

数据服务用 `merge_asof` 做逐日对齐；报告中每个序列都标注 `source` / `as_of`，过期会标 `⚠️ 过期`。引擎再次截断 `as_of` 之后的行，单测覆盖“修改评估日之后价格不影响结果”。

## 评分（gold-trend-v1，权重冻结）

| 因子 | 权重 | 说明 |
| --- | ---: | --- |
| 趋势结构 | 25% | `close>MA20>MA60>MA120` 得 +2；`close>MA20 且 MA20>MA60` 得 +1；空头镜像 -1/-2；与 MA60 20 日斜率（±5% 映射到 ±2）各占 50% |
| 动量 | 20% | 20 日风险调整收益 `r20/(vol20×√(20/244))`（0.6）与 60 日同法（0.4），裁剪到 ±2；`close<MA200` 时上限 0 |
| 趋势质量 | 10% | 60 日对数价格 OLS：R²≥0.7 且斜率>0 得 +2；R²≥0.5 得 +1；负向镜像 -1/-2 |
| 均值回归/超买超卖 | 10% | RSI14：>75 得 -1.5，65–75 得 -0.5，30–45 得 +0.5，<30 得 +1.5；与 `stretch_atr=(close-MA20)/ATR14` 反向项按 0.6/0.4 混合 |
| 宏观 | 20% | 美元 20 日变化（DXY 优先；否则 USD/CNY 降权 0.36）、US10Y 20 日变化（50bp 映射 ±2）、VIX 仅小权重对冲项；缺省子因子重新归一化 |
| 国内溢价/跟踪 | 10% | 上海金溢价 20 日 z-score：>+2 得 -1，<-2 得 +1；ETF 与上海金 20 日跟踪差做小幅反向调整 |
| 机构资金流 | 5% | SPDR 持仓 20 日变化：>+1% 得 +1，<-1% 得 -1 |

聚合：

```text
S     = Σ(w_i × s_i) / Σw_i          # 仅可用因子，[-2, +2]
score = floor(50 + 25×S + 0.5)       # [0, 100]
action = action_for_score(score)     # ≥80/60 buy，40–59 watch，20–39 reduce，<20 sell
```

置信度：

```text
coverage  = 可用权重 / 总权重
agreement = |Σw×s| / Σw×|s|          # 分母为 0 时取 0
freshness = 1.0（全部新鲜）/ 0.6（1 条过期）/ 0.3（≥2 条过期）/ 0（ETF 缺失）
confidence = round(100 × coverage × (0.45 + 0.55×agreement) × freshness)
```

护栏：

- ETF 缺失 → `data_insufficient`，`watch`，置信度 0；
- `coverage < 0.60` → 置信度上限 35，强制 `watch`；
- 看多且置信度 < 55 → 降级 `watch` 并记录 `guardrail_reason`；看空不因低置信度降级。

Regime：`close>MA60>MA120` 且 MA60 斜率>0 → `uptrend`；镜像为 `downtrend`；否则 `range`。

失效位：看多/观望参考 `max(MA60, 20日低点)`，止损参考 `close-2×ATR14`，目标参考 `min(close+3×ATR14, 120日高点)`；看空/持仓退出条件为连续两日收盘跌破 MA20。报告同时给出数字与结构条件。

## 回测与结果评估

回测 `run_gold_backtest`：

- 信号在交易日 `t` 收盘按当时可见数据计算，`t+1` 开盘执行（开盘缺失时用 `t+1` 收盘并标注）；
- 入场：`score≥60 且 confidence≥55`；出场：`score≤40` 或收盘跌破失效位；可选最短持有 `GOLD_ASSESSMENT_MIN_HOLD_DAYS`；
- 单边成本 `GOLD_ASSESSMENT_COST_BPS`（默认 8bp，518880 无印花税）；
- 基准：518880 买入持有 + 200 日均线择时，三条曲线统一从 2017 年（上海金历史起点）开始、同日起算；
- 报告同时给出全期、2017–2021 样本内、2022–2026 样本外；若评分卡跑不赢基准，报告明确写“无优势”，不为结果调参。

结果评估 `--gold-outcomes`：

- 对每条历史评估按 5/20/60 个交易日，用 `StockRepository.get_forward_bars("518880")` 与 `BacktestEngine.evaluate_decision_signal` 判定方向；
- 动作映射：`buy/add → up`，`hold → not_down`，`reduce/sell/avoid → not_up`，`watch → unable`；
- 同时记录 XAU 收益与汇率收益做归因；
- 同一 `assessment_id + horizon + engine_version` 幂等，已完成结果不重复计算；不足 30 条完成样本前不调整置信度公式。

## 存储

| 表 | 用途 |
| --- | --- |
| `stock_daily` | 518880 日线（复用现有表，不改结构） |
| `macro_daily_series` | XAU/GC、上海金、USD/CNY、US10Y、DXY、VIX、SPDR 日线；`UNIQUE(series_key, series_date)` |
| `gold_assessments` | 每日评估快照：动作、分数、置信度、regime、关键点位、因子/数据质量/回测 JSON；`UNIQUE(assessment_date, instrument, horizon, engine_version)` |
| `gold_assessment_outcomes` | 5/20/60 日结果：方向、命中、收益、XAU/汇率归因；`UNIQUE(assessment_id, horizon, engine_version)` |

## 配置

以下配置均可选，不配置时使用默认值：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `GOLD_ASSESSMENT_ENABLED` | `true` | 是否允许运行 `--gold-assessment` |
| `GOLD_ASSESSMENT_FETCH_TIMEOUT_SECONDS` | `20` | 单个数据源超时（秒） |
| `GOLD_ASSESSMENT_TOTAL_BUDGET_SECONDS` | `45` | 整轮取数总预算（秒） |
| `GOLD_ASSESSMENT_HISTORY_YEARS` | `12` | 回测/指标预热拉取的历史年数 |
| `GOLD_ASSESSMENT_COST_BPS` | `8` | 回测单边成本（bp） |
| `GOLD_ASSESSMENT_MIN_HOLD_DAYS` | `0` | 回测最短持有交易日 |
| `GOLD_ASSESSMENT_BACKTEST_ENABLED` | `true` | 是否在报告中附带回测汇总 |

## 边界与免责声明

- 本流水线只输出研究结论，**不自动下单、不接入模拟盘、不改动模拟盘风控**。
- 免费数据源不稳定；取不到时报告会明确降级为“数据不足”或标注过期，不会用假数据补齐。
- 评分卡是规则化基准，不保证样本外优势；请先看报告第 7 节回测汇总与第 8 节结果统计，再决定是否参考。
- 新闻/事件（议息、CPI、地缘事件）只在报告第 9 节列为人工核对清单，**不参与评分**。
- 本报告不构成投资建议。
