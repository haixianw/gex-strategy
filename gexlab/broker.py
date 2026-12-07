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
OPG orders must reach IBKR before 09:28 ET; MOC before 15:50 ET.

TWS: File/Global Configuration > API > Settings: Enable ActiveX and Socket Clients, UNtick Read-Only API,
socket port 7497 (paper) / 7496 (live).
"""
from __future__ import annotations

import pandas as pd

from . import journal

TAG = "gexswing"
PAPER, LIVE = 7497, 7496
MAX_ORDERS_PER_DAY = 8


def build_plan(ev: pd.DataFrame, picks: pd.DataFrame, max_gap: float = 0.02) -> pd.DataFrame:
    """Orders for today from last night's evaluation `ev` and the morning ranking `picks`."""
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
    return pd.DataFrame(rows, columns=["action", "symbol", "qty", "type", "limit", "est_value", "why"])


def check(plan: pd.DataFrame, ib_settled_cash: float | None = None, ib_positions: dict | None = None,
          open_tagged: set | None = None) -> list[str]:
    """Hard checks. An empty list means the plan may be sent."""
    problems = []
    if plan.empty:
        return ["nothing to send"]
    acct = journal.account()
    buys = plan[plan["action"] == "BUY"]
    need = float(buys["est_value"].sum())
    if need > acct["cash"] + 0.01:
        problems.append(f"buys need up to ${need:,.2f} but the strategy has ${acct['cash']:,.2f} settled cash "
                        f"(budget ${acct['equity']:,.2f})")
    if ib_settled_cash is not None and need > ib_settled_cash + 0.01:
        problems.append(f"buys need up to ${need:,.2f} but IBKR settled cash is ${ib_settled_cash:,.2f}")
    held = set(journal.positions()["symbol"])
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
            pos[p.contract.symbol] = pos.get(p.contract.symbol, 0) + int(p.position)
    ib.reqAllOpenOrders()
    tagged = {t.contract.symbol for t in ib.openTrades() if getattr(t.order, "orderRef", "") == TAG}
    return {"settled_cash": settled, "positions": pos, "open_tagged": tagged, "account": ib.managedAccounts()}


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
    problems = check(plan, st["settled_cash"], st["positions"], st["open_tagged"])
    if problems:
        raise RuntimeError("; ".join(problems))
    out = []
    for _, r in plan.iterrows():
        c = Stock(r["symbol"], "SMART", "USD")
        ib.qualifyContracts(c)
        t = ib.placeOrder(c, _order(r))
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
    """Write today's filled strategy orders into the journal (buys -> positions, sells -> closed).
    Fills are grouped per order; already-synced orders are remembered in synced_orders.txt."""
    from ib_async import ExecutionFilter

    done_f = journal.LIVE / "synced_orders.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    fills = [f for f in ib.reqExecutions(ExecutionFilter()) if f.execution.orderRef == TAG]
    groups = {}
    for f in fills:
        k = str(f.execution.permId)
        g = groups.setdefault(k, {"symbol": f.contract.symbol, "side": f.execution.side, "shares": 0.0, "value": 0.0,
                                  "time": f.execution.time})
        g["shares"] += f.execution.shares
        g["value"] += f.execution.shares * f.execution.price
    msgs = []
    for k, g in groups.items():
        if k in done or g["shares"] <= 0:
            continue
        px = g["value"] / g["shares"]
        day = pd.Timestamp(g["time"]).tz_convert("America/New_York").date()
        if g["side"] == "BOT":
            journal.add_position(g["symbol"], day, round(px, 4), int(g["shares"]), "IBKR auto")
            msgs.append(f"bought {int(g['shares'])} {g['symbol']} @ {px:.2f}")
        else:
            r = journal.close_position(g["symbol"], day, round(px, 4), "IBKR auto")
            msgs.append(f"sold {g['symbol']} @ {px:.2f}, P&L ${r['pnl']:,.2f}")
        done.add(k)
    journal.LIVE.mkdir(parents=True, exist_ok=True)
    done_f.write_text("\n".join(sorted(done)))
    return msgs
