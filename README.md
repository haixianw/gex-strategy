# GEX 波段策略

$4,000 现金账户、只做多的日线波段策略，配一个本地可视化平台。
（之前的日内研究，包括 FVG/BOS、Put/Call Wall、IBKR 5 分钟线和实时扫描器，都存在 `archive-intraday` 分支。）

## 规则

| | |
|---|---|
| 候选 | 收盘 > SMA200，且 RSI(2) < 10 |
| 财报 | 未来 5 个交易日内有财报跳空就不买；持仓在财报跳空前一天**收盘**卖出 |
| 选股 | 同一天的候选按「今天开盘 GEX 在自己过去一年的分位（越低越好）」和「收盘高出 SMA200 的幅度（越高越好）」各自排名，取平均分，分低的先买 |
| 仓位 | 最多 3 只，每只约 1/3 资金；只用已结算资金（T+1） |
| 买入 | 次日开盘（接近开盘价的限价单） |
| 卖出 | 收盘 > SMA5，或持有满 10 天 → 次日开盘卖出 |

股票池共 99 只（`gexlab/universe.py`）：9 只 ETF、40 只热门股、50 只老牌大盘股。

回测（2024-01 至 2026-12，含 IBKR 佣金）：GEX + 趋势排名、3 只仓位，总收益 +139%，最大回撤 −14%。
同期随机挑股的中位数是 +66%，持有 SPY 是 +56%。持 2 只和 4 只、换不同权重时，总收益仍赢过 90% 以上的随机结果，
但收益幅度变化很大（+83% 到 +243%）。这个选法是看过这段数据之后才挑出来的，**需要实盘前向检验**。

## 安装和启动

```
cd ~/Documents/gex-strategy
pip install -r requirements.txt
streamlit run app/dashboard.py
```
浏览器会自动打开 http://localhost:8501 。

| 页面 | 内容 |
|---|---|
| 今日 | ① 收盘后：更新日线并生成信号；② 早上：读取开盘 GEX 并排名，标出要买的股票和股数。附候选股走势图 |
| 盘中 | 5 分钟实时 K 线（Yahoo）+ Gamma Flip / Call Wall / Put Wall 随时间的变化 + 各行权价 GEX。Theta Terminal 连着时可以点「立即计算」，或者打开「每 30 分钟自动计算」（只在页面开着、9:30–16:00 时算）；没连就只显示 K 线 |
| 持仓与记录 | 记录买入和卖出、浮动盈亏、已平仓统计、累计盈亏曲线、每天的选股记录 |
| 回测 | 自己调股票池、开始日期、仓位数、选股方式、是否避开财报；看净值（对比 SPY 和随机选股区间）、每年收益、回撤；点任意一笔交易看K线 |
| 个股 | K线 + SMA200/SMA5 + RSI(2) + 每日 Net GEX 和分位 + 财报日 + 历史买卖点 |
| 数据 | 各数据的最新日期，一键更新 |

## 数据

| 数据 | 来源 | 更新 |
|---|---|---|
| 日线 | Yahoo（不需要 TWS） | 每天收盘后（「今日」① 会自动更新） |
| 开盘 GEX | ThetaData（Theta Terminal 要开着） | 早上「今日」② 会自动加上当天；漏掉的天在「数据」页补齐 |
| 财报日期 | Nasdaq 财报日历 | 每周一次 |

所有数据都在 `data_cache/`（不上传 GitHub）。持仓和交易记录在 `data_cache/live/`。

## 命令行（不用平台时）

```
python scripts/update_data.py           # 更新日线 + 财报 + GEX
python scripts/swing_signals.py         # 收盘后：候选和持仓的卖出信号
python scripts/swing_pick.py            # 早上：GEX + 趋势排名
python scripts/swing_study.py           # 完整回测，对比随机选股
pytest -q
```

## 代码结构

```
app/dashboard.py      平台
gexlab/swing.py       规则交易和 4000 美元现金账户模拟
gexlab/study.py       回测：生成交易、排名、对比随机
gexlab/daily.py       每天的两步：收盘后出信号，早上排名
gexlab/intraday.py    盘中 GEX 位（今天的未平仓量 + 最新 IV，按现价重算）
gexlab/swing_live.py  单只股票的信号判断、候选排名
gexlab/journal.py     持仓和交易记录、策略额度
gexlab/broker.py      IBKR 下单（预览、检查、发送、同步成交）
gexlab/earnings.py    财报日期
gexlab/store.py       数据文件读写、更新
gexlab/gex.py, bs.py, data/thetadata.py   GEX 计算
gexlab/costs.py       IBKR Pro 佣金
```

## IBKR 半自动下单（「今日」页 ③）

- 策略只用自己的额度：本金（默认 $4,000，在「持仓与记录」页改）+ 已实现盈亏。IBKR 账户里的其他钱不会被用到。
- 每个买单都是**开盘限价单**（LOO，tif OPG）：限价 = 昨收 × 1.02，股数 = 分配金额 ÷ 限价，所以最多花分配的钱；高开超过 2% 就不成交。
- 卖出：信号是开盘卖 → 开盘市价单（MOO）；财报前要卖 → 收盘市价单（MOC）。
- 发送前的硬性检查：买单总额 ≤ 策略可用的已结算现金，并且 ≤ IBKR 已结算现金；不买已经持有的；同一只不重复；卖出股数 ≤ IBKR 持仓；每天最多 8 单；没有未成交的同类策略订单。任何一条不通过就不发。
- 流程：点 ② 排名 → 选账户（默认模拟 7497）→「连接并检查」→ 勾选核对 →「发送订单」（9:28 前）→ 开盘成交后「同步今天的成交到记录」。
- TWS 设置：File → Global Configuration → API → Settings：勾选 Enable ActiveX and Socket Clients，**取消** Read-Only API，端口模拟 7497 / 真实 7496。
- 先用模拟账户跑 2–4 周。所有订单都带 `gexswing` 标记，「取消」只会取消带这个标记的订单。
