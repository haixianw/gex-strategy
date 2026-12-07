# gex-strategy：SPY/QQQ 负 GEX + 5 分钟结构 日内策略研究框架

## 策略假设
Net GEX 为负（做市商 short gamma）时，行情更容易单边延续；此时只做 5 分钟 BOS 方向的顺势单，
Put/Call Wall 作目标，CHOCH / 前摆动点作止损。正 GEX 日不做或改做区间。
**先用数据验证假设，再写交易逻辑。**

## 目录
| 路径 | 作用 |
|---|---|
| `gexlab/bs.py` | Black-Scholes gamma、价格、隐含波动率（二分法） |
| `gexlab/gex.py` | GEX 引擎：逐行权价 GEX、Net GEX、Gamma Flip、Call/Put Wall；做市商仓位符号可替换 |
| `gexlab/structure.py` | 摆动点、BOS、CHOCH 识别（无未来函数：摆动点在右侧 N 根 K 线后才确认） |
| `gexlab/data/ibkr.py` | 通过 TWS / IB Gateway 拉期权链（OI、模型 IV、gamma），推荐的数据源 |
| `gexlab/data/cboe.py` | CBOE 免费延迟期权链（经常被 CBOE 反爬拦截，备用） |
| `gexlab/data/yahoo.py` | Yahoo 5 分钟 K 线（只有最近 60 天，用于原型） |
| `scripts/gex_snapshot.py` | 打印当前 GEX 快照：`python scripts/gex_snapshot.py SPY --source ibkr --port 7496 --max-dte 30` |
| `scripts/bos_baseline.py` | 不加 GEX 过滤时，BOS/CHOCH 之后 30 分钟的表现（对照组） |
| `gexlab/data/thetadata.py` | ThetaData v3 历史数据下载 + 逐 5 分钟重建历史 GEX（订阅 Standard 后可用） |
| `gexlab/backtest.py` | 日内回测引擎：下一根开盘进场、摆动点止损、R 倍数止盈、收盘前平仓、按风险算仓位、日亏损上限；`allow` 参数接入 GEX 过滤 |
| `gexlab/fvg.py` | FVG（三根同色 K 线，第 1 根与第 3 根之间的缺口）识别 + 回踩限价进场信号 |
| `scripts/fvg_backtest.py` | FVG 回踩策略的多种参数回测 |
| `scripts/plot_structure.py` / `scripts/plot_fvg.py` | 画单日标注图（BOS/CHOCH、FVG 和交易） |
| `gexlab/strategy_v1.py` | 交易规则 v1 的一键回测 `strategy_v1.backtest(bars, regime_allow=GEX过滤)` |
| `scripts/fvg_grid.py` | 参数稳健性测试（按最差情况挑参数，防止过拟合） |
| `gexlab/portfolio.py` | 多标的回测：同一时刻多个信号时选缺口最大的（缺口 ÷ ATR），全局只持一个仓位；支持现金账户 T+1 交割限制 |
| `gexlab/regime.py` | GEX 状态：每个标的 Net GEX 在自己过去一年中的百分位（无未来函数） |
| `gexlab/universe.py` | 默认标的池（16 个期权最活跃的 ETF 和大盘股） |
| `scripts/build_daily_gex.py` | 用 ThetaData 生成每个标的每日开盘 GEX 历史 |
| `scripts/download_ibkr_bars.py` | 从 IBKR 下载多年 5 分钟 K 线（需 IBKR Pro + TWS API），可断点续传 |
| `scripts/universe_backtest.py` | 多标的回测，可加 `--gex-dir` 只在极端负 GEX 日交易 |
| `gexlab/costs.py` | IBKR Pro 手续费模型（Fixed / Tiered）+ 滑点 |
| `scripts/backtest_demo.py` | 用最近 60 天 Yahoo K 线跑基准回测（无 GEX 过滤） |
| `scripts/build_gex_history.py` | 用 ThetaData 下载并生成历史日内 GEX 序列 |
| `tests/` | 单元测试：`python -m pytest -q` |

## 交易规则 v1（FVG + BOS，`gexlab/strategy_v1.py`）
1. **前提**：最近 30 分钟内（6 根 K 线）出现过同方向的 BOS 或 CHOCH，且当前结构趋势同向
2. **形态**：连续 3 根同色 5 分钟 K 线，第 1 根与第 3 根之间有缺口（≥ 2 个基点）
3. **进场**：在缺口**中间**挂限价单，有效 1 小时；收盘穿过缺口另一侧则撤单
4. **止损**：第 1 根 K 线的最低价（做空用最高价）再往外 0.1 倍 ATR
5. **出场**：3R 止盈，否则 15:55 收盘平仓；不移保本
6. **风控**：每笔风险 0.5%，最多 2 倍杠杆，每天最多 3 笔，当日亏 1.5% 停止；只在 9:45–15:30 开新仓

参数是在 60 天数据上按「SPY/QQQ × 前后两段时间里最差的结果」挑的，属于初版，需要用多年数据和 GEX 过滤再检验。

## GEX 口径
`GEX = 符号 × gamma × OI × 100 × 现价² × 1%`，单位：标的每变动 1%，做市商需要对冲的美元金额。
- `call_pos_put_neg`（默认，与 Obelion / Quant Data 一致）：Call 记正、Put 记负
- `all_short`：假设做市商卖出所有期权
- 也可以传入自定义函数（以后可做「按成交方向推断」的模型）

Gamma Flip = 把价格在 ±8% 范围内平移、重新计算总 GEX 后，离现价最近的零点。

## 研究结论（2026-12-04，16 个标的，IBKR 5 分钟 K 线 2024-01 至 2026-12）

- v1（FVG + BOS）不筛选：12,424 笔，平均 -0.12R，三年都亏；扣成本前约 0R，成本约 0.1R/笔。
- GEX 负且最低 20% 的日子：扣成本前 +0.05R（不显著），改善主要来自做空；放宽止损或换 15 分钟都没能同时通过样本内（2024–25）和样本外（2026）。
- 负 GEX / 低分位的日子振幅明显更大（ETF 最低档 1.29 倍，最高档 0.87 倍），但单边程度和早盘方向延续率与其他日子没有差别：**GEX 预测波动，不预测方向**。
- 因此 GEX 目前只用于风险管理：`scripts/premarket_gex.py` 每天开盘前给出分位、Gamma Flip、墙位和建议仓位倍数。
- 相关脚本：`gex_filter_study.py`、`cost_lever_study.py`、`gex_daytype_study.py`。

## 盘中提醒 + 主观交易记录（2026-12-04）

1. 每天开盘前：`python scripts/premarket_gex.py`（需要 Theta Terminal）——当天 GEX 分位和墙位。
2. 盘中：`python scripts/live_scanner.py --port 7496`（需要 TWS 登录、API 开启，只提醒不下单）。
   出现 BOS 之后的 FVG 就在终端打印并弹出 macOS 通知，同时写入 `data_cache/live/signals_YYYYMMDD.csv`。
3. 在记录表里填 `taken`（y/n）、`reason`，做了的再填 `my_entry` / `my_exit` / `my_pnl`。
4. 一两个月后：`python scripts/journal_review.py`——对比做了的信号和跳过的信号，看主观判断有没有带来优势。

## 路线图
1. ✅ GEX 引擎、结构识别、对照组统计、回测引擎、手续费模型
2. ⏳ IBKR Pro 生效后，用 TWS 跑实时 GEX 快照，和 Obelion 对比
3. ⏳ 订阅 ThetaData 一个月，下载 SPY/QQQ 多年每日期权链 + 5 分钟 K 线，重建历史 GEX 序列
4. ⏳ 事件研究：按 GEX 正负 / 历史百分位分组，比较 BOS 后的收益、波动率
5. ⏳ 完整回测（手续费、滑点、风控、样本外）
6. ⏳ IBKR 模拟账户（ib_async）→ 实盘


## Swing study: earnings rule and the BROAD universe (2026-12-06)

- `scripts/download_earnings.py` downloads historical + upcoming earnings dates (Nasdaq calendar, free) into
  `data_cache/earnings/earnings.csv`. Earnings rule: no entry when a report falls within the next 5 sessions;
  a held stock is sold at the close of the session before the report's gap.
- `gexlab.universe.BROAD`: 50 older large caps (incl. ones that did badly since 2024) to test whether the
  swing rule only works on today's hot stocks. Daily bars: `scripts/download_ibkr_daily.py` (one request per symbol).
- `python scripts/swing_study.py --set broad|all --no-grid` reports per trade by group (ETF / hot / broad),
  earnings rule on/off and GEX sign, plus $4k portfolios. `swing_signals.py --stocks --broad` applies the
  earnings rule live.

## Swing: cross-sectional pick (GEX + trend), 2026-12-07

swing_study section 4 (99 symbols, earnings rule, 3 positions, $4k, 2024-01..2026-12): ranking same-day
signals by the average of GEX percentile rank (low first) and trend rank (close/SMA200, high first) gave
+139% (DD -14%, every year positive) vs random choice median +66% and SPY +56%. Seven rankings were compared on
the same data, so `scripts/swing_rank_check.py` checks 2/3/4 positions, GEX weights 1:2 / 1:1 / 2:1 and every
year against the random distribution.

Daily workflow:
1. After the close (16:15-21:00 ET): `python scripts/swing_signals.py --all --held SYM:DATE ...`
2. Morning after ~06:45 ET, Theta Terminal running: `python scripts/swing_pick.py --held SYM:DATE ...`
   -> ranked candidates, BUY marks for the free slots, shares for equity/slots.
3. Weekly: `python scripts/download_earnings.py` (upcoming reports) and `build_daily_gex.py` to fill GEX gaps.
