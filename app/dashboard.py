"""GEX 波段策略平台 (Streamlit).

启动:  streamlit run app/dashboard.py
页面:  今日 / 持仓与记录 / 回测 / 个股 / 数据
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _reload_changed_gexlab() -> None:
    """Streamlit keeps imported modules across reruns, so after `git pull` the page would mix new
    dashboard code with old gexlab code. Reload every gexlab module whose file changed (deps first)."""
    import importlib

    mods = sorted((m for n, m in list(sys.modules.items()) if n.startswith("gexlab") and getattr(m, "__file__", None)),
                  key=lambda m: m.__name__.count("."), reverse=True)
    seen = _MTIMES
    changed = False
    for m in mods:
        t = Path(m.__file__).stat().st_mtime
        if seen.get(m.__name__, t) != t:
            changed = True
        seen[m.__name__] = t
    if changed:
        order = ["universe", "costs", "regime", "bs", "gex", "data", "store", "earnings", "journal", "swing",
                 "swing_live", "study", "daily", "broker", "intraday"]
        for name in sorted(sys.modules, key=lambda n: next((i for i, o in enumerate(order) if f".{o}" in n), 99)):
            if name.startswith("gexlab.") and getattr(sys.modules[name], "__file__", None):
                importlib.reload(sys.modules[name])
        st.cache_data.clear()


_MTIMES: dict = sys.modules.setdefault("_gexlab_mtimes", type(sys)("_gexlab_mtimes")).__dict__.setdefault("d", {})
from gexlab import broker, daily, earnings, intraday, journal, store, study  # noqa: E402

_reload_changed_gexlab()  # first run: remembers file times; later reruns: reloads what changed
from gexlab.swing import add_indicators  # noqa: E402
from gexlab.universe import ALL, BROAD, ETFS, HOT  # noqa: E402

st.set_page_config(page_title="GEX 波段策略", page_icon="📈", layout="wide")

UP, DOWN = "#26a69a", "#ef5350"
C_MAIN, C_SPY, C_RND = "#2962ff", "#9e9e9e", "rgba(158,158,158,0.25)"
GROUPS = {"ETF": ETFS, "热门股": HOT, "老牌大盘股": BROAD}
ACTION_CN = {"BUY at open": "开盘买入", "hold": "继续持有"}


def cn_action(a: str) -> str:
    if a in ACTION_CN:
        return ACTION_CN[a]
    if a.startswith("SELL at open (close > SMA5)"):
        return "开盘卖出（收盘 > SMA5）"
    if a.startswith("SELL at open (earnings"):
        return "开盘卖出（明天财报跳空）"
    if a.startswith("SELL tomorrow before the close"):
        return "明天收盘前卖出（财报）"
    if a.startswith("SELL at open ("):
        return "开盘卖出（满 10 天）"
    if a.startswith("skip (market"):
        return "跳过（大盘：SPY 在 200 日线下方）"
    if a.startswith("skip"):
        return "跳过（5 天内财报）"
    return a


# ---------------------------------------------------------------- cached data
@st.cache_data(ttl=3600, show_spinner="读取日线和 GEX …")
def universe(symbols: tuple) -> tuple[dict, dict]:
    return study.load_universe(symbols)


@st.cache_data(ttl=3600, show_spinner=False)
def earn_table() -> pd.DataFrame:
    return earnings.load()


@st.cache_data(ttl=3600, show_spinner="生成全部规则交易 …")
def trades(symbols: tuple, start: str, use_earnings: bool, market: bool = True) -> pd.DataFrame:
    d, g = universe(symbols)
    return study.build_trades(d, g, start, earn_table() if use_earnings else None, market_filter=market)


@st.cache_data(ttl=3600, show_spinner="模拟 4000 美元账户 …")
def backtest(symbols: tuple, start: str, use_earnings: bool, slots: int, ranking: str, market: bool = True):
    d, _ = universe(symbols)
    return study.run(trades(symbols, start, use_earnings, market), d, slots, ranking)


@st.cache_data(ttl=3600, show_spinner="随机选股对照 …")
def random_band(symbols: tuple, start: str, use_earnings: bool, slots: int, runs: int,
                market: bool = True) -> pd.DataFrame:
    d, _ = universe(symbols)
    eqs = study.random_runs(trades(symbols, start, use_earnings, market), d, slots, runs)
    return pd.concat(eqs, axis=1).ffill()


def clear_caches():
    st.cache_data.clear()


# ---------------------------------------------------------------- charts
def price_chart(sym: str, start=None, end=None, marks: pd.DataFrame | None = None, height: int = 620,
                show_gex: bool = True) -> go.Figure | None:
    d = store.load_daily(sym)
    if d.empty:
        return None
    d = add_indicators(d, 200)
    if start is not None:
        d = d[d.index >= pd.Timestamp(start)]
    if end is not None:
        d = d[d.index <= pd.Timestamp(end)]
    g = store.load_gex(sym) if show_gex else pd.DataFrame()
    if len(g):
        g = g.reindex(d.index)
    rows = 3 if len(g) and g["net_gex"].notna().any() else 2
    heights = [0.6, 0.2, 0.2] if rows == 3 else [0.75, 0.25]
    specs = [[{}]] * (rows - 1) + [[{"secondary_y": rows == 3}]]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights, specs=specs)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name=sym, increasing_line_color=UP, decreasing_line_color=DOWN), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["sma_trend"], name="SMA200", line=dict(color="#ff9800", width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["sma5"], name="SMA5", line=dict(color="#7e57c2", width=1)), 1, 1)
    et = earn_table()
    if len(et):
        gd = [x for x in earnings.gap_days(et, sym) if d.index.min() <= x <= d.index.max()]
        for x in sorted(gd):
            fig.add_vline(x=x, line=dict(color="rgba(255,152,0,0.35)", dash="dot", width=1), row=1, col=1)
    if marks is not None and len(marks):
        fig.add_trace(go.Scatter(x=marks["entry_date"], y=marks["entry"], mode="markers", name="买入",
                                 marker=dict(symbol="triangle-up", size=12, color=UP, line=dict(width=1, color="white")),
                                 hovertemplate="买入 %{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=marks["exit_date"], y=marks["exit"], mode="markers", name="卖出",
                                 marker=dict(symbol="triangle-down", size=12, color=DOWN, line=dict(width=1, color="white")),
                                 hovertemplate="卖出 %{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["rsi2"], name="RSI(2)", line=dict(color="#26c6da", width=1)), 2, 1)
    fig.add_hline(y=10, line=dict(color=UP, dash="dash", width=1), row=2, col=1)
    if rows == 3:
        colors = np.where(g["net_gex"] < 0, DOWN, UP)
        fig.add_trace(go.Bar(x=g.index, y=g["net_gex"] / 1e9, name="Net GEX ($B)", marker_color=colors,
                             opacity=0.7), 3, 1)
        fig.add_trace(go.Scatter(x=g.index, y=g["pct"] * 100, name="GEX 分位 %",
                                 line=dict(color="#455a64", width=1)), 3, 1, secondary_y=True)
        fig.update_yaxes(title_text="GEX $B", row=3, col=1, secondary_y=False)
        fig.update_yaxes(title_text="分位 %", range=[0, 100], row=3, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="价格", row=1, col=1)
    fig.update_yaxes(title_text="RSI2", range=[0, 100], row=2, col=1)
    fig.update_layout(height=height, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04, x=0), hovermode="x unified",
                      xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


def equity_chart(eq: pd.Series, spy: pd.Series | None, band: pd.DataFrame | None, title: str) -> go.Figure:
    fig = go.Figure()
    if band is not None and len(band):
        b = band.reindex(eq.index).ffill()
        lo, mid, hi = b.quantile(0.1, axis=1), b.median(axis=1), b.quantile(0.9, axis=1)
        fig.add_trace(go.Scatter(x=hi.index, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=lo.index, y=lo, fill="tonexty", fillcolor=C_RND, line=dict(width=0),
                                 name="随机选股 10%–90%"))
        fig.add_trace(go.Scatter(x=mid.index, y=mid, name="随机选股 中位数", line=dict(color=C_SPY, dash="dot")))
    if spy is not None:
        fig.add_trace(go.Scatter(x=spy.index, y=spy, name="持有 SPY", line=dict(color=C_SPY)))
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name=title, line=dict(color=C_MAIN, width=2.5)))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="账户 $",
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    return fig


# ---------------------------------------------------------------- pages
def page_today():
    st.header("今日")
    st.caption("规则：SPY 在 200 日线上方时，收盘 > SMA200 且 RSI(2) < 10 → 次日开盘买；收盘 > SMA5 或满 10 天 → 次日开盘卖；"
               "财报前 5 天不买、持仓在财报前一天收盘卖。同一天多个信号按趋势强弱（高出 SMA200 越多越好）排名，持 3 只。")
    held = journal.held()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("① 收盘后（16:15–21:00）")
        if st.button("更新日线并生成信号", type="primary", use_container_width=True):
            port = int(journal.setting("ib_port", broker.PAPER))
            try:  # today's fills first, otherwise new positions get no sell signal (TWS keeps only today's fills)
                msgs = ib_call(port, broker.sync_fills)
                st.info("已同步 IBKR 成交：" + ("；".join(msgs) if msgs else "没有新的成交"))
                held = journal.held()
            except Exception as e:  # noqa: BLE001
                st.warning(f"没连上 TWS（端口 {port}），没有同步今天的成交。如果今天有成交，请打开 TWS 后再点一次：{e}")
            with st.spinner("下载 99 只股票的日线（约 1 分钟）…"):
                ev = daily.evening(ALL, held, refresh=True)
            journal.LIVE.mkdir(parents=True, exist_ok=True)
            ev.to_csv(journal.LIVE / "evening.csv", index=False)
            clear_caches()
            st.success(f"完成：最后收盘日 {ev['date'].max()}")
    with c2:
        st.subheader("② 第二天开盘前（9:28 前）")
        use_gex = st.toggle("旧规则：GEX + 趋势排名（需要 Theta Terminal）", value=False)
        if st.button("排名并选出今天要买的", type="primary", use_container_width=True):
            f = journal.LIVE / "evening.csv"
            ev = daily.read_evening(f) if f.exists() else daily.evening(ALL, held, refresh=False)
            try:
                with st.spinner("排名中 …"):
                    c, free = daily.morning(ev, use_gex=use_gex, held=held)
                st.session_state["picks"] = (c, free, use_gex)
            except Exception as e:  # noqa: BLE001
                st.error(f"排名失败{'（Theta Terminal 开着吗？）' if use_gex else ''}：{e}")

    f = journal.LIVE / "evening.csv"
    if not f.exists():
        st.info("还没有信号。收盘后点 ①。")
        return
    ev = daily.read_evening(f)
    mk = daily.market_up()
    st.caption(f"信号基于 {ev['date'].max()} 收盘　大盘过滤："
               + ("SPY 在 200 日线上方，可以开新仓" if mk else "⚠️ SPY 在 200 日线下方，不开新仓（持仓照常卖），"
                  "策略的闲置现金在 ③ 里买成 SGOV（短期国债 ETF）"
                  if mk is not None else "没有 SPY 日线"))
    h = ev[ev["symbol"].isin(held)].reindex(
        columns=["symbol", "date", "close", "sma5", "rsi2", "held_days", "next_earn_gap", "action"])
    st.subheader("持仓")
    pos = journal.positions()
    if len(pos):
        p = pos.merge(h, on="symbol", how="left")
        fresh = pd.to_datetime(p["date"]) >= pd.to_datetime(p["entry_date"])  # signal row from after the buy
        p.loc[~fresh, ["close", "held_days"]] = np.nan
        p["浮盈 $"] = ((p["close"] - p["entry_price"]) * p["shares"]).round(2)
        p["浮盈 %"] = ((p["close"] / p["entry_price"] - 1) * 100).round(2)
        p["操作"] = p["action"].fillna("").map(cn_action)
        p.loc[~fresh, "操作"] = "今天收盘后点 ① 再判断"
        park = p["symbol"] == daily.PARK
        p.loc[park, "操作"] = "闲置现金（国债 ETF），大盘回到 200 日线上方后开盘卖出"
        p.loc[park, ["held_days", "next_earn_gap"]] = np.nan, ""
        st.dataframe(p[["symbol", "entry_date", "entry_price", "shares", "close", "浮盈 $", "浮盈 %", "held_days",
                        "next_earn_gap", "操作"]], hide_index=True, use_container_width=True)
    else:
        st.write("没有持仓（在「持仓与记录」页记录买入）。")

    st.subheader("候选")
    if "picks" in st.session_state:
        c, free, used = st.session_state["picks"]
        at = c.attrs if len(c) else {}
        st.write(f"开盘空余仓位：**{free}**　账户 ${at.get('equity', 0):,.0f}，可用已结算现金 ${at.get('cash', 0):,.0f}，"
                 f"每只约 ${at.get('per_position', 0):,.0f}（用接近开盘价的限价单）" + ("　（旧规则：GEX + 趋势）" if used else "　（按趋势排名）"))
        if len(c):
            show = c[["pick", "symbol", "score", "gex_pct", "gex_$B", "trend_pct", "rsi2", "close", "shares",
                      "next_earn_gap"]].rename(columns={"pick": "操作", "score": "综合分(低=好)", "gex_pct": "GEX分位",
                                                        "trend_pct": "高出SMA200 %", "shares": "股数"})
            st.dataframe(show, hide_index=True, use_container_width=True)
    else:
        c = ev[ev["action"].fillna("").str.startswith(("BUY", "skip"))].sort_values("rsi2")
        if len(c):
            c = c.assign(操作=c["action"].map(cn_action))
            st.dataframe(c[["symbol", "group", "close", "rsi2", "trend_pct", "next_earn_gap", "操作"]],
                         hide_index=True, use_container_width=True)
            st.caption("早上点 ② 按趋势排名，选出要买的。")
        else:
            st.write("今天没有买入候选。")
            c = pd.DataFrame()
    order_panel(ev)
    syms = list(c["symbol"]) if len(c) else []
    for s in syms[:8]:
        with st.expander(f"{s} 走势（近 9 个月）"):
            fig = price_chart(s, start=pd.Timestamp.now() - pd.Timedelta(days=270), height=520)
            if fig:
                st.plotly_chart(fig, use_container_width=True, key=f"today_{s}")


def ib_call(port: int, fn):
    ib = broker.connect(port)
    try:
        return fn(ib)
    finally:
        ib.disconnect()


PER_TRADE_CN = {"n": "交易笔数", "win%": "胜率%", "avg_gross%": "平均毛收益%", "avg_cost%": "平均成本%",
                "avg_net%": "平均净收益%", "t": "t值", "avg_win%": "平均盈利%", "avg_loss%": "平均亏损%",
                "worst%": "最差一笔%", "hold_d": "平均持有天数"}
TYPE_CN = {"LOO": "开盘限价单", "MOO": "开盘市价单", "MOC": "收盘市价单"}


def order_panel(ev: pd.DataFrame):
    st.subheader("③ IBKR 下单（开盘单要在 9:28 前发出）")
    picks = st.session_state["picks"][0] if "picks" in st.session_state else pd.DataFrame()
    plan = broker.build_plan(ev, picks)
    acct = journal.account()
    st.caption(f"策略额度：本金 ${acct['capital']:,.0f} + 已实现盈亏 = **${acct['equity']:,.0f}**，"
               f"可用已结算现金 **${acct['cash']:,.0f}**。买单是开盘限价单，限价 = 昨收 × 1.02，"
               "股数按限价算，所以就算高开也不会超出额度（高开超过 2% 就不成交）。")
    if plan.empty:
        st.write("今天没有要发的订单。" + ("" if "picks" in st.session_state else "（早上先点 ② 排名）"))
    else:
        show = plan.assign(单型=plan["type"].map(TYPE_CN)).rename(
            columns={"action": "方向", "symbol": "代码", "qty": "股数", "limit": "限价", "est_value": "最多花费/预计金额 $",
                     "why": "原因"})
        st.dataframe(show[["方向", "代码", "股数", "单型", "限价", "最多花费/预计金额 $", "原因"]], hide_index=True,
                     use_container_width=True)
    c1, c2 = st.columns([1, 2])
    saved = int(journal.setting("ib_port", broker.PAPER))
    acct_type = c1.radio("账户（会记住你的选择）", ["模拟账户（7497）", "真实账户（7496）"],
                         index=0 if saved == broker.PAPER else 1)
    port = broker.PAPER if acct_type.startswith("模拟") else broker.LIVE
    if port != saved:
        journal.set_setting("ib_port", port)
    live_ok = port == broker.PAPER or c2.checkbox("我确认要用真实账户下单")
    b = st.columns(4)
    if b[0].button("连接并检查", use_container_width=True):
        try:
            stt = ib_call(port, broker.account_state)
            probs = broker.check(plan, stt["settled_cash"], stt["positions"], stt["open_tagged"],
                                 stt["unsynced"]) if len(plan) else []
            st.session_state["ib_check"] = (port, stt, probs)
        except Exception as e:  # noqa: BLE001
            st.error(f"连不上 TWS（开着吗？API 打开了吗？端口 {port}）：{e}")
    if "ib_check" in st.session_state and st.session_state["ib_check"][0] == port:
        _, stt, probs = st.session_state["ib_check"]
        st.write(f"IBKR 账户 {', '.join(stt['account'])}：已结算现金 ${stt['settled_cash'] or 0:,.0f}；"
                 f"未成交的策略订单：{', '.join(sorted(stt['open_tagged'])) or '无'}；"
                 f"还没同步的成交：{', '.join(sorted(stt['unsynced'])) or '无'}")
        for p in probs:
            st.error(p)
        if len(plan) and not probs:
            st.success("检查通过")
    ok = len(plan) > 0 and live_ok and "ib_check" in st.session_state and st.session_state["ib_check"][0] == port \
        and not st.session_state["ib_check"][2]
    confirm = st.checkbox("我已核对上面的订单", disabled=not ok)
    if b[1].button("发送订单", type="primary", disabled=not (ok and confirm), use_container_width=True):
        try:
            res = ib_call(port, lambda ib: broker.submit(ib, plan))
            st.success("已发送：" + "；".join(f"{r['action']} {r['qty']} {r['symbol']}（{r['status']}）" for r in res))
            st.session_state.pop("ib_check", None)
        except Exception as e:  # noqa: BLE001
            st.error(f"没有发送：{e}")
    if b[2].button("同步今天的成交到记录", use_container_width=True, disabled=not live_ok):
        try:
            msgs = ib_call(port, broker.sync_fills)
            st.success("；".join(msgs) if msgs else "没有新的成交")
        except Exception as e:  # noqa: BLE001
            st.error(f"同步失败：{e}")
    if b[3].button("取消所有未成交的策略订单", use_container_width=True, disabled=not live_ok):
        try:
            n = ib_call(port, broker.cancel_open)
            st.success(f"已取消 {n} 个订单")
        except Exception as e:  # noqa: BLE001
            st.error(f"取消失败：{e}")
    st.caption("只会动带 gexswing 标记的订单。开盘成交后点「同步」，持仓和账户金额会自动更新。")


def page_positions():
    st.header("持仓与记录")
    p = journal.positions()
    acct = journal.account()
    a = st.columns(4)
    a[0].metric("账户（本金 + 已实现盈亏）", f"${acct['equity']:,.0f}")
    a[1].metric("持仓成本", f"${acct['open_cost']:,.0f}")
    a[2].metric("未结算（T+1）", f"${acct['unsettled']:,.0f}")
    a[3].metric("可用已结算现金", f"${acct['cash']:,.0f}")
    with st.expander("本金设置（入金 / 出金后改这里）"):
        cap = st.number_input("本金 = 初始资金 + 入金 − 出金", min_value=0.0, value=journal.capital(), step=100.0)
        if st.button("保存本金"):
            journal.set_capital(cap)
            st.rerun()
        st.caption(f"每只仓位 = 账户 ÷ {daily.SLOTS}，赚了会变大、亏了会变小，跟回测一样；同时不超过可用的已结算现金。")
    tab1, tab2, tab3 = st.tabs(["当前持仓", "已平仓", "每日选股记录"])
    with tab1:
        if len(p):
            last = {s: store.load_daily(s)["close"].iloc[-1] for s in p["symbol"] if not store.load_daily(s).empty}
            p = p.assign(最新收盘=p["symbol"].map(last))
            p["浮盈 $"] = ((p["最新收盘"] - p["entry_price"]) * p["shares"]).round(2)
            p["市值 $"] = (p["最新收盘"] * p["shares"]).round(2)
            st.dataframe(p, hide_index=True, use_container_width=True)
            m1, m2 = st.columns(2)
            m1.metric("持仓市值", f"${p['市值 $'].sum():,.0f}")
            m2.metric("浮动盈亏", f"${p['浮盈 $'].sum():,.0f}")
        else:
            st.write("没有持仓。")
        a, b = st.columns(2)
        with a.form("buy"):
            st.markdown("**记录买入**")
            sym = st.text_input("代码").upper().strip()
            dt = st.date_input("买入日期", value=pd.Timestamp.now().date())
            px = st.number_input("成交价", min_value=0.0, step=0.01, format="%.2f")
            sh = st.number_input("股数", min_value=1, step=1)
            note = st.text_input("备注（可选）")
            if st.form_submit_button("保存买入"):
                try:
                    journal.add_position(sym, dt, px, sh, note)
                    st.success(f"已记录 {sym}")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        with b.form("sell"):
            st.markdown("**记录卖出**")
            sym2 = st.selectbox("持仓", list(p["symbol"]) if len(p) else [])
            dt2 = st.date_input("卖出日期", value=pd.Timestamp.now().date())
            px2 = st.number_input("卖出价", min_value=0.01, value=None, step=0.01, format="%.2f")
            reason = st.selectbox("原因", ["收盘 > SMA5", "满 10 天", "财报前卖出", "主观判断", "其他"])
            if st.form_submit_button("保存卖出") and sym2:
                if not px2:
                    st.error("请填写卖出价")
                else:
                    r = journal.close_position(sym2, dt2, px2, reason)
                    st.success(f"{sym2} 已平仓，盈亏 ${r['pnl']:,.2f}（已扣估算佣金）")
                    st.rerun()
    with tab2:
        c = journal.closed()
        if len(c):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("交易数", len(c))
            m2.metric("胜率", f"{(c['pnl'] > 0).mean() * 100:.0f}%")
            m3.metric("总盈亏", f"${c['pnl'].sum():,.0f}")
            m4.metric("平均每笔", f"{c['ret_pct'].mean():+.2f}%")
            cs = c.sort_values("exit_date")
            fig = go.Figure(go.Scatter(x=cs["exit_date"], y=cs["pnl"].cumsum(), mode="lines+markers",
                                       line=dict(color=C_MAIN)))
            fig.update_layout(height=300, title="累计已实现盈亏 $", margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(c.sort_values("exit_date", ascending=False), hide_index=True, use_container_width=True)
            with st.form("fix_exit"):
                st.markdown("**修正卖出价**（记错了卖出价时用，盈亏会重新计算）")
                f1, f2 = st.columns(2)
                fs = f1.selectbox("股票（改它最近一笔已平仓交易）", sorted(c["symbol"].unique()))
                fp = f2.number_input("正确的卖出价", min_value=0.01, value=None, step=0.01, format="%.2f")
                if st.form_submit_button("保存修正") and fs and fp:
                    r = journal.fix_exit_price(fs, fp)
                    st.success(f"{fs} 卖出价改为 {fp:.2f}，盈亏 ${r['pnl']:,.2f}")
                    st.rerun()
        else:
            st.write("还没有平仓记录。")
    with tab3:
        k = journal.picks()
        if len(k):
            st.caption("每天早上排名的全部候选（含没买的），3 个月后用来对比实盘和回测。")
            st.dataframe(k.iloc[::-1], hide_index=True, use_container_width=True)
        else:
            st.write("还没有记录（早上点「今日」页的 ② 会自动记录）。")


def page_backtest():
    st.header("回测")
    with st.sidebar:
        st.subheader("回测设置")
        groups = st.multiselect("股票池", list(GROUPS), default=list(GROUPS))
        start = st.date_input("开始日期", value=pd.Timestamp("2024-01-01").date())
        slots = st.slider("持仓数", 1, 5, 3)
        ranking = st.selectbox("同一天多个信号怎么选", list(study.RANKINGS), index=0)
        use_e = st.toggle("避开财报", value=True)
        use_m = st.toggle("大盘过滤（SPY 在 200 日线上方才买）", value=True)
        runs = st.slider("随机选股对照次数", 0, 50, 20, step=10)
    syms = tuple(s for g in groups for s in GROUPS[g])
    if not syms:
        st.warning("至少选一个股票池")
        return
    if use_e and earn_table().empty:
        st.warning("没有财报数据（数据页更新），本次不避开财报。")
        use_e = False
    start_s = str(start)
    tk, eq = backtest(syms, start_s, use_e, slots, ranking, use_m)
    if eq.empty:
        st.warning("没有数据，先到「数据」页更新。")
        return
    d, g = universe(syms)
    spy = None
    sd = store.load_daily("SPY")
    if len(sd):
        s = sd["close"][sd.index >= pd.Timestamp(start_s)]
        spy = s / s.iloc[0] * 4000
    band = random_band(syms, start_s, use_e, slots, runs, use_m) if runs else None
    stt = study.stats(tk, eq)
    m = st.columns(7)
    m[0].metric("总收益", f"{stt['total%']:+.1f}%",
                f"SPY {(spy.iloc[-1] / 4000 - 1) * 100:+.1f}%" if spy is not None else None, delta_color="off")
    m[1].metric("年化", f"{stt['per_year%']:+.1f}%")
    m[2].metric("最大回撤", f"{stt['maxDD%']:.1f}%")
    m[3].metric("夏普", f"{stt['sharpe']:.2f}")
    m[4].metric("交易数", f"{stt['trades']}")
    m[5].metric("胜率", f"{stt['win%']:.0f}%")
    if band is not None:
        beat = (band.iloc[-1] < eq.iloc[-1]).mean() * 100
        m[6].metric("赢过随机选股", f"{beat:.0f}%")
    if len(g) < len(d) * 0.5:
        st.info(f"只有 {len(g)}/{len(d)} 只股票有 GEX 数据，GEX 排名效果会打折扣。")
    st.plotly_chart(equity_chart(eq, spy, band, f"策略（{ranking}，{slots} 只）"), use_container_width=True)

    c1, c2 = st.columns(2)
    yr = study.year_returns(eq, 4000.0)
    ys = study.year_returns(spy, 4000.0) if spy is not None else {}
    fig = go.Figure([go.Bar(x=[str(y) for y in yr], y=list(yr.values()), name="策略", marker_color=C_MAIN),
                     go.Bar(x=[str(y) for y in ys], y=list(ys.values()), name="SPY", marker_color=C_SPY)])
    fig.update_layout(height=320, title="每年收益 %", barmode="group", margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fig, use_container_width=True)
    dd = (eq / eq.cummax() - 1) * 100
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=DOWN)))
    fig.update_layout(height=320, title="回撤 %", margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fig, use_container_width=True)

    st.subheader("每笔交易（点一行看图）")
    show = tk[["symbol", "group", "entry_date", "entry", "exit_date", "exit", "reason", "shares", "pnl", "pct",
               "trend_pct", "rsi2"]].copy()
    show["ret%"] = ((tk["exit"] / tk["entry"] - 1) * 100).round(2)
    show["pct"] = (show["pct"] * 100).round(0)
    show["trend_pct"] = (show["trend_pct"] * 100).round(1)
    show = show.rename(columns={"pct": "GEX分位", "trend_pct": "高出SMA200 %", "pnl": "盈亏$", "reason": "卖出原因"})
    show = show.sort_values("entry_date", ascending=False).reset_index(drop=True)
    ev = st.dataframe(show.round(2), hide_index=True, use_container_width=True, on_select="rerun",
                      selection_mode="single-row", height=320)
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        r = show.iloc[rows[0]]
        mk = pd.DataFrame([{"entry_date": r["entry_date"], "entry": r["entry"], "exit_date": r["exit_date"],
                            "exit": r["exit"]}])
        fig = price_chart(r["symbol"], start=r["entry_date"] - pd.Timedelta(days=120),
                          end=r["exit_date"] + pd.Timedelta(days=30), marks=mk)
        st.plotly_chart(fig, use_container_width=True)
    by = tk.assign(ret=(tk["exit"] / tk["entry"] - 1) * 100).groupby("group").agg(
        交易数=("ret", "size"), 平均收益pct=("ret", "mean"), 胜率=("pnl", lambda x: (x > 0).mean() * 100),
        盈亏=("pnl", "sum")).round(2)
    st.subheader("按股票类型")
    st.dataframe(by, use_container_width=True)


def page_symbol():
    st.header("个股")
    c1, c2, c3 = st.columns([2, 2, 1])
    sym = c1.selectbox("股票", ALL, index=ALL.index("NVDA"))
    start = c2.date_input("从", value=(pd.Timestamp.now() - pd.Timedelta(days=500)).date())
    use_e = c3.toggle("避开财报", value=not earn_table().empty)
    t = trades(tuple(ALL), "2023-06-01", use_e and not earn_table().empty)
    mk = t[(t["symbol"] == sym) & (t["entry_date"] >= pd.Timestamp(start))] if len(t) else None
    fig = price_chart(sym, start=start, marks=mk, height=720)
    if fig is None:
        st.warning("没有这只股票的日线，先到「数据」页更新。")
        return
    st.plotly_chart(fig, use_container_width=True)
    st.caption("▲ 买入 ▼ 卖出：规则的所有信号（不代表组合一定买了，组合只持 3 只）。橙色虚线 = 财报跳空日。"
               "最下面：开盘 Net GEX（红 = 负），灰线 = 在自己过去一年里的分位。")
    if mk is not None and len(mk):
        per = journal.account()["equity"] / daily.SLOTS
        st.markdown(f"**这只股票按规则的每一笔交易平均下来怎么样**（扣掉 IBKR 佣金和滑点，按每笔约 ${per:,.0f} 算）")
        st.dataframe(pd.DataFrame([study.per_trade(mk, notional=per)]).rename(columns=PER_TRADE_CN), hide_index=True)


def page_live():
    st.header("盘中")
    pool = list(journal.held())
    f = journal.LIVE / "evening.csv"
    if f.exists():
        ev = daily.read_evening(f)
        pool += list(ev.loc[ev["action"] == "BUY at open", "symbol"])
    pool = list(dict.fromkeys(pool + ["SPY", "QQQ"] + ALL))
    c1, c2, c3 = st.columns([2, 1, 1])
    sym = c1.selectbox("股票（持仓和今天的候选排在前面）", pool)
    days = c2.selectbox("显示天数", [1, 2, 5], index=0)
    extended = c3.toggle("含盘前盘后", value=False)
    conn = intraday.theta_connected()
    if conn:
        st.success("Theta Terminal 已连接：可以计算 Gamma Flip / Call Wall / Put Wall")
    else:
        st.warning("Theta Terminal 没有连接：只显示 K 线，不计算 GEX。打开 Theta Terminal 后刷新页面。")
    b1, b2, b3 = st.columns(3)
    now_btn = b1.button("立即计算 GEX", type="primary", disabled=not conn, use_container_width=True)
    auto_gex = b2.toggle("盘中每 30 分钟自动计算", value=False, disabled=not conn)
    auto_k = b3.toggle("K 线每分钟刷新", value=True)
    if now_btn:
        try:
            bars = intraday.live_bars(sym, 1, extended)
            with st.spinner(f"计算 {sym} 的 GEX（大的期权链可能要 1 分钟）…"):
                intraday.snapshot(sym, spot=float(bars["close"].iloc[-1]) if len(bars) else None)
        except Exception as e:  # noqa: BLE001
            st.error(f"计算失败：{e}")
    st.caption("K 线来自 Yahoo（免费，接近实时，可能慢几十秒）。GEX：今天的未平仓量 + 最新隐含波动率，"
               "按当前价格重算；自动计算只在页面开着、且在 9:30–16:00 之间进行。")

    @st.fragment(run_every="60s" if (auto_k or auto_gex) else None)
    def panel():
        try:
            bars = intraday.live_bars(sym, days, extended)
        except Exception as e:  # noqa: BLE001
            st.error(f"取 K 线失败：{e}")
            return
        if bars.empty:
            st.write("没有 K 线数据。")
            return
        if auto_gex and conn and intraday.market_open() and intraday.due(sym, 30):
            try:
                intraday.snapshot(sym, spot=float(bars["close"].iloc[-1]))
            except Exception as e:  # noqa: BLE001
                st.warning(f"自动计算失败：{e}")
        h = intraday.history(sym)
        last = h.iloc[-1] if len(h) else None
        m = st.columns(6)
        m[0].metric("最新价", f"{bars['close'].iloc[-1]:.2f}", f"{bars.index[-1]:%H:%M}", delta_color="off")
        if last is not None:
            ng = last["net_gex"] / 1e9
            m[1].metric("Net GEX", f"{ng:+.2f} $B", "负：波动放大" if ng < 0 else "正：波动收敛", delta_color="off")
            m[2].metric("Gamma Flip", f"{last['gamma_flip']:.2f}" if pd.notna(last["gamma_flip"]) else "无")
            m[3].metric("Call Wall", f"{last['call_wall']:.2f}" if pd.notna(last["call_wall"]) else "无")
            m[4].metric("Put Wall", f"{last['put_wall']:.2f}" if pd.notna(last["put_wall"]) else "无")
            m[5].metric("GEX 更新于", f"{last['asof']:%H:%M}", str(last["iv_source"]).replace("today", "今天的 IV")
                        .replace("close", "IV 用收盘"), delta_color="off")
        left, right = st.columns([3, 1])
        fig = go.Figure(go.Candlestick(x=bars.index, open=bars["open"], high=bars["high"], low=bars["low"],
                                       close=bars["close"], name=sym, increasing_line_color=UP,
                                       decreasing_line_color=DOWN))
        if len(h):
            # snapshots are taken between bars (and often after the newest Yahoo bar), so the step line must
            # run to whichever is later; otherwise the latest level is drawn backwards and hidden
            end = max(bars.index[-1] + pd.Timedelta(minutes=5), h["asof"].max())
            for col, name, color in (("call_wall", "Call Wall", UP), ("put_wall", "Put Wall", DOWN),
                                     ("gamma_flip", "Gamma Flip", "#ff9800")):
                y = h[col]
                if y.notna().any():
                    xs = list(h["asof"]) + [end]
                    ys = list(y) + [y.iloc[-1]]
                    fig.add_trace(go.Scatter(x=xs, y=ys, name=f"{name}（历史）", mode="lines", line_shape="hv",
                                             opacity=0.45, showlegend=False,
                                             line=dict(color=color, width=1, dash="dot")))
                    v = y.iloc[-1]
                    if pd.notna(v):  # current level across the whole chart, labelled with its value
                        fig.add_hline(y=float(v), line=dict(color=color, width=2,
                                                            dash="dash" if col == "gamma_flip" else "solid"),
                                      annotation_text=f"{name} {float(v):.2f}", annotation_position="top left",
                                      annotation_font_color=color)
        fig.update_layout(height=560, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.06, x=0), hovermode="x unified",
                          xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])] +
                                     ([] if extended else [dict(bounds=[16.01, 9.5], pattern="hour")])))
        left.plotly_chart(fig, use_container_width=True, key=f"live_{sym}")
        k = intraday.latest_strikes(sym)
        if len(k):
            spot = float(bars["close"].iloc[-1])
            k = k[(k["strike"] > spot * 0.9) & (k["strike"] < spot * 1.1)]
            sf = go.Figure([go.Bar(y=k["strike"], x=k["call_gex"] / 1e6, orientation="h", name="Call", marker_color=UP),
                            go.Bar(y=k["strike"], x=k["put_gex"] / 1e6, orientation="h", name="Put", marker_color=DOWN)])
            sf.add_hline(y=spot, line=dict(color="#2962ff", width=1.5), annotation_text="现价")
            sf.update_layout(height=560, barmode="relative", title="各行权价 GEX ($M)",
                             margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.05))
            right.plotly_chart(sf, use_container_width=True, key=f"strikes_{sym}")
        else:
            right.info("还没算过今天的 GEX。")

    panel()


def page_data():
    st.header("数据")
    fr = store.freshness(ALL)
    et = earn_table()
    c = st.columns(3)
    c[0].metric("日线最新", fr["last_bar"].replace("", np.nan).max() or "无")
    c[1].metric("GEX 最新", fr["last_gex"].replace("", np.nan).max() or "无")
    c[2].metric("财报记录", f"{len(et):,}")
    b = st.columns(3)
    if b[0].button("更新日线（Yahoo，约 1 分钟）", use_container_width=True):
        with st.spinner("下载中 …"):
            failed = store.update_daily(ALL, verbose=False)
        clear_caches()
        st.success("完成" + (f"，失败：{' '.join(failed)}" if failed else ""))
    if b[1].button("更新财报日期（Nasdaq）", use_container_width=True):
        with st.spinner("下载中 …"):
            earnings.download_calendar("2023-01-01", (pd.Timestamp.now() + pd.Timedelta(days=45)).strftime("%Y-%m-%d"),
                                       verbose=False)
        clear_caches()
        st.success("完成")
    if b[2].button("补齐 GEX（需要 Theta Terminal）", use_container_width=True):
        with st.spinner("下载中，第一次可能要很久 …"):
            try:
                store.update_gex(ALL, verbose=False)
                clear_caches()
                st.success("完成")
            except Exception as e:  # noqa: BLE001
                st.error(f"失败（Theta Terminal 开着吗？）：{e}")
    st.caption("也可以在终端跑：python scripts/update_data.py")
    st.dataframe(fr, hide_index=True, use_container_width=True, height=500)


PAGES = {"今日": page_today, "盘中": page_live, "持仓与记录": page_positions, "回测": page_backtest, "个股": page_symbol, "数据": page_data}
with st.sidebar:
    st.title("📈 GEX 波段")
    page = st.radio("页面", list(PAGES), label_visibility="collapsed")
PAGES[page]()
