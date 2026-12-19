"""Semi-automatic orders through IBKR TWS (ib_async). Nothing is sent without submit().

Budget: the strategy only ever uses its own money, journal.account() = capital (default $4,000,
set on the positions page) + realized P&L. Every buy is checked against
  1. the strategy's settled cash (that budget minus open positions and unsettled sales), and
  2. the IBKR account's settled cash,
and each buy is a LIMIT-ON-OPEN order whose limit x shares is at most the position's allocation, so a
gap up can never spend more than planned (the order just does not fill above the limit).

Orders (all tagged orderRef='gexswing'):
  BUY   LOO  (limit on open, tif OPG)   limit = last close x (1 + max_gap), shares = allocation // limit
  SELL  MOO  (market on open, tif OPG)  for 'SELL at open' signals
  SELL  MOC  (market on close)          for 'sell before the close' (earnings tomorrow)
Cash parking (daily.PARK = SGOV, T-bill ETF): while SPY closed below its SMA200 (no new entries) the
strategy's settled cash buys SGOV with an opening limit order; the first morning after SPY closes back
above, SGOV is sold at the open (its cash settles T+1, so stock buys resume the day after).
OPG orders must reach IBKR before 09:28 ET; MOC before 15:50 ET.

TWS: File/Global Configuration > API > Settings: Enable ActiveX and Socket Clients, UNtick Read-Only API,
socket port 7497 (paper) / 7496 (live).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import journal

TAG = "gexswing"
NY = "America/New_York"
PAPER, LIVE = 7497, 7496
MAX_ORDERS_PER_DAY = 8


def park_order(market_up: bool | None, planned_buys: float = 0.0, now=None) -> dict | None:
    """SGOV order for the cash parking rule, or None."""
    from . import daily, store

    pos = journal.positions()
    held = pos.loc[pos["symbol"] == daily.PARK, "shares"]
    if market_up is None:
        return None
    if market_up and len(held):
        q = int(held.iloc[0])
        return {"action": "SELL", "symbol": daily.PARK, "qty": q, "type": "MOO", "limit": None,
                "est_value": round(q * float(store.load_daily(daily.PARK)["close"].iloc[-1]), 2),
                "why": "park: SPY back above SMA200 -> sell T-bill ETF"}
    if not market_up:
        d = store.load_daily(daily.PARK)
        if d.empty:
            return None
        cash = journal.account(now)["cash"] - planned_buys
        limit = round(float(d["close"].iloc[-1]) * 1.003, 2)
        q = int(max(cash, 0) * 0.99 // limit)  # 1% left for commissions
        if q * limit >= 300:
            return {"action": "BUY", "symbol": daily.PARK, "qty": q, "type": "LOO", "limit": limit,
                    "est_value": round(q * limit, 2),
                    "why": "park: SPY below SMA200 -> idle cash in T-bill ETF" + (" (top up)" if len(held) else "")}
    return None


def build_plan(ev: pd.DataFrame, picks: pd.DataFrame, max_gap: float = 0.02, market_up: bool | None = None,
               park: bool = True) -> pd.DataFrame:
    """Orders for today from last night's evaluation `ev` and the morning ranking `picks`
    (+ the SGOV cash-parking order; market_up=None reads it from SPY bars)."""
    from . import daily

    rows = []
    pos = journal.positions().set_index("symbol") if len(journal.positions()) else pd.DataFrame()
    if len(ev) and len(pos):
        for _, r in ev[ev["symbol"].isin(pos.index)].iterrows():
            a = str(r.get("action", ""))
            qty = int(pos.at[r["symbol"], "shares"])
            if a.startswith("SELL at open"):
                rows.append({"action": "SELL", "symbol": r["symbol"], "qty": qty, "type": "MOO", "limit": None,
                             "est_value": round(qty * float(r["close"]), 2), "why": a})
            elif a.startswith("SELL tomorrow before the close"):
                rows.append({"action": "SELL", "symbol": r["symbol"], "qty": qty, "type": "MOC", "limit": None,
                             "est_value": round(qty * float(r["close"]), 2), "why": a})
    if len(picks):
        for _, r in picks[picks["pick"] == "BUY"].iterrows():
            limit = round(float(r["close"]) * (1 + max_gap), 2)
            alloc = float(r["alloc"]) if "alloc" in r and r["alloc"] > 0 else float(r["shares"]) * float(r["close"])
            qty = int(alloc // limit)
            if qty > 0:
                rows.append({"action": "BUY", "symbol": r["symbol"], "qty": qty, "type": "LOO", "limit": limit,
                             "est_value": round(qty * limit, 2), "why": f"rank score {r['score']}"})
    if park and len(ev):
        mu = daily.market_up() if market_up is None else market_up
        po = park_order(mu, sum(r["est_value"] for r in rows if r["action"] == "BUY"))
        if po:
            rows.append(po)
    plan = pd.DataFrame(rows, columns=["action", "symbol", "qty", "type", "limit", "est_value", "why"])
    plan.attrs["signal_date"] = str(ev["date"].max()) if len(ev) and "date" in ev else None
    plan.attrs["picks_date"] = picks.attrs.get("run_date") if len(picks) else None
    return plan


def _et_now(now=None) -> pd.Timestamp:
    now = pd.Timestamp.now(tz=NY) if now is None else pd.Timestamp(now)
    return now.tz_localize(NY) if now.tzinfo is None else now.tz_convert(NY)


def timing_problems(plan: pd.DataFrame, now=None) -> list[str]:
    """Opening orders only 04:00-09:28 ET on the day after the signal close; MOC only until 15:45 ET."""
    now = _et_now(now)
    today = pd.Timestamp(now.date())
    mins = now.hour * 60 + now.minute
    out = []
    if now.weekday() >= 5:
        out.append("today is a weekend")
    opg = plan["type"].isin(["LOO", "MOO"]).any()
    if opg and not (4 * 60 <= mins < 9 * 60 + 28):
        out.append(f"opening orders (LOO/MOO) can only be sent 04:00-09:28 ET; it is {now:%H:%M} ET")
    if (plan["type"] == "MOC").any() and mins >= 15 * 60 + 45:
        out.append(f"MOC orders must be sent before 15:45 ET; it is {now:%H:%M} ET")
    sig = plan.attrs.get("signal_date")
    if sig:
        gap = int(np.busday_count(pd.Timestamp(sig).date(), today.date()))
        if gap < 1 or gap > 2:
            out.append(f"signals are from the close of {sig}, not the last session before today (run step 1 again)")
    from . import daily

    stock_buys = (plan["action"] == "BUY") & (plan["symbol"] != daily.PARK)
    if stock_buys.any() and plan.attrs.get("picks_date") != today.strftime("%Y%m%d"):
        out.append("the BUY ranking is not from this morning (run step 2 again)")
    return out


def check(plan: pd.DataFrame, ib_settled_cash: float | None = None, ib_positions: dict | None = None,
          open_tagged: set | None = None, unsynced: set | None = None, now=None) -> list[str]:
    """Hard checks. An empty list means the plan may be sent. `now=False` skips the clock checks (tests)."""
    problems = []
    if plan.empty:
        return ["nothing to send"]
    if now is not False:
        problems += timing_problems(plan, now)
    if unsynced:
        problems.append(f"strategy fills not yet in the journal ({', '.join(sorted(unsynced))}): click sync first")
    acct = journal.account()
    buys = plan[plan["action"] == "BUY"]
    need = float(buys["est_value"].sum())
    if need > acct["cash"] + 0.01:
        problems.append(f"buys need up to ${need:,.2f} but the strategy has ${acct['cash']:,.2f} settled cash "
                        f"(budget ${acct['equity']:,.2f})")
    if ib_settled_cash is not None and need > ib_settled_cash + 0.01:
        problems.append(f"buys need up to ${need:,.2f} but IBKR settled cash is ${ib_settled_cash:,.2f}")
    from . import daily

    held = set(journal.positions()["symbol"]) - {daily.PARK}  # SGOV may be topped up
    for s in buys["symbol"]:
        if s in held:
            problems.append(f"{s} is already held by the strategy")
    if plan["symbol"].duplicated().any():
        problems.append("a symbol appears twice in the plan")
    if len(plan) > MAX_ORDERS_PER_DAY:
        problems.append(f"{len(plan)} orders > daily limit {MAX_ORDERS_PER_DAY}")
    if (plan["qty"] <= 0).any():
        problems.append("an order has no shares")
    for _, r in plan[plan["action"] == "SELL"].iterrows():
        if ib_positions is not None and ib_positions.get(r["symbol"], 0) < r["qty"]:
            problems.append(f"sell {r['qty']} {r['symbol']} but IBKR holds {ib_positions.get(r['symbol'], 0)}")
    if open_tagged:
        dup = sorted(set(plan["symbol"]) & open_tagged)
        if dup:
            problems.append(f"open strategy orders already exist for {', '.join(dup)}")
    return problems


# ------------------------------------------------------------------ TWS side
def connect(port: int = PAPER, client_id: int = 31, host: str = "127.0.0.1"):
    import asyncio

    from ib_async import IB

    try:  # Streamlit runs scripts in a thread without an event loop
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    last = None
    for cid in range(client_id, client_id + 6):  # Error 326: client id still in use (e.g. an old session) -> try the next
        ib = IB()
        try:
            ib.connect(host, port, clientId=cid, readonly=False, timeout=15)
            return ib
        except Exception as e:  # noqa: BLE001
            ib.disconnect()
            last = e
            if "326" not in str(e) and "already in use" not in str(e) and "已被使用" not in str(e):
                raise
    raise last


def account_state(ib) -> dict:
    """IBKR settled cash, positions {symbol: shares}, open strategy orders {symbols}."""
    vals = {(v.tag, v.currency): v.value for v in ib.accountValues()}
    settled = None
    for tag in ("SettledCash", "AvailableFunds", "TotalCashValue"):
        if (tag, "USD") in vals:
            settled = float(vals[(tag, "USD")])
            break
    pos = {}
    for p in ib.positions():
        if p.contract.secType == "STK":
            pos[p.contract.symbol] = pos.get(p.contract.symbol, 0) + int(float(p.position))
    ib.reqAllOpenOrders()
    tagged = {t.contract.symbol for t in ib.openTrades() if getattr(t.order, "orderRef", "") == TAG}
    done = _synced()
    unsynced = {f.contract.symbol for f in _tagged_fills(ib) if str(f.execution.permId) not in done}
    return {"settled_cash": settled, "positions": pos, "open_tagged": tagged, "unsynced": unsynced,
            "account": ib.managedAccounts()}


def _synced() -> set:
    f = journal.LIVE / "synced_orders.txt"
    return set(f.read_text().split()) if f.exists() else set()


def _tagged_fills(ib) -> list:
    from ib_async import ExecutionFilter

    return [f for f in ib.reqExecutions(ExecutionFilter()) if f.execution.orderRef == TAG]


def _order(r):
    from ib_async import LimitOrder, MarketOrder, Order

    if r["type"] == "LOO":
        return LimitOrder("BUY", int(r["qty"]), float(r["limit"]), tif="OPG", orderRef=TAG)
    if r["type"] == "MOO":
        return MarketOrder("SELL", int(r["qty"]), tif="OPG", orderRef=TAG)
    if r["type"] == "MOC":
        return Order(action="SELL", totalQuantity=int(r["qty"]), orderType="MOC", tif="DAY", orderRef=TAG)
    raise ValueError(r["type"])


def submit(ib, plan: pd.DataFrame) -> list[dict]:
    """Re-check against the live account, then place the orders. Raises if any check fails."""
    from ib_async import Stock

    st = account_state(ib)
    problems = check(plan, st["settled_cash"], st["positions"], st["open_tagged"], st["unsynced"])
    if problems:
        raise RuntimeError("; ".join(problems))
    contracts = {}
    for s in plan["symbol"]:  # qualify everything first so a bad symbol sends nothing
        c = Stock(s, "SMART", "USD")
        if not ib.qualifyContracts(c) or not c.conId:
            raise RuntimeError(f"IBKR does not know {s}; nothing was sent")
        contracts[s] = c
    out = []
    for _, r in plan.iterrows():
        t = ib.placeOrder(contracts[r["symbol"]], _order(r))
        ib.sleep(0.5)
        out.append({"symbol": r["symbol"], "action": r["action"], "qty": r["qty"], "type": r["type"],
                    "status": t.orderStatus.status, "orderId": t.order.orderId})
    log = journal.LIVE / "orders.csv"
    journal.LIVE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).assign(time=pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M:%S")).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    return out


def cancel_open(ib) -> int:
    n = 0
    ib.reqAllOpenOrders()
    for t in ib.openTrades():
        if getattr(t.order, "orderRef", "") == TAG:
            ib.cancelOrder(t.order)
            n += 1
    return n


def sync_fills(ib) -> list[str]:
    """Write filled strategy orders into the journal (buys -> positions, sells -> closed).
    TWS only reports executions of the CURRENT day, so sync the same day (step 1 does it after the close).
    Fills are grouped per order; synced orders are remembered in synced_orders.txt."""
    from . import daily

    done_f = journal.LIVE / "synced_orders.txt"
    done = _synced()
    groups = {}
    for f in _tagged_fills(ib):
        k = str(f.execution.permId)
        g = groups.setdefault(k, {"symbol": f.contract.symbol, "side": f.execution.side, "shares": 0.0, "value": 0.0,
                                  "time": f.execution.time})
        sh, px = float(f.execution.shares), float(f.execution.price)  # ib_async 3 gives Decimal shares
        g["shares"] += sh
        g["value"] += sh * px
    msgs = []
    journal.LIVE.mkdir(parents=True, exist_ok=True)
    for k, g in sorted(groups.items(), key=lambda kv: (kv[1]["side"] != "SLD", str(kv[1]["time"]))):
        if k in done or g["shares"] <= 0:
            continue
        px = g["value"] / g["shares"]
        t = pd.Timestamp(g["time"])
        day = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(NY).date()
        sym, sh = g["symbol"], int(round(g["shares"]))
        pos = journal.positions()
        try:
            if g["side"] == "BOT" and sym in set(pos["symbol"]) and sym == daily.PARK:
                journal.add_to_position(sym, round(px, 4), sh)
                msgs.append(f"bought {sh} more {sym} @ {px:.2f}")
            elif g["side"] == "BOT":
                journal.add_position(sym, day, round(px, 4), sh, "IBKR auto")
                msgs.append(f"bought {sh} {sym} @ {px:.2f}")
            else:
                have = pos.loc[pos["symbol"] == sym, "shares"]
                if have.empty:
                    msgs.append(f"WARNING: sold {sh} {sym} but the journal does not hold it; check by hand")
                elif int(have.iloc[0]) != sh:
                    msgs.append(f"WARNING: sold {sh} {sym} but the journal holds {int(have.iloc[0])}; "
                                "partial fill? not recorded, check TWS")
                    continue  # not marked done: retried on the next sync
                else:
                    r = journal.close_position(sym, day, round(px, 4), "IBKR auto")
                    msgs.append(f"sold {sh} {sym} @ {px:.2f}, P&L ${r['pnl']:,.2f}")
        except ValueError as e:
            msgs.append(f"WARNING: {sym}: {e}")
        done.add(k)
        done_f.write_text("\n".join(sorted(done)))  # saved after every order
    return msgs
