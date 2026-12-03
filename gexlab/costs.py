"""Transaction cost models for US stocks/ETFs at IBKR Pro (rates checked 2026-12-03).

Fixed : $0.005/share, min $1.00, max 1% of trade value (most exchange/regulatory fees included).
Tiered: $0.0035/share (<=300k shares/month), min $0.35, max 1% of trade value,
        plus third-party fees, approximated here as clearing $0.0002/share and
        exchange fee `exchange_fee` per share (default $0.003 = typical take-liquidity fee;
        use ~0 or negative for passive limit orders that earn rebates).
Sell orders also pay SEC fee + FINRA TAF; approximated by `sell_reg_bps` of notional.
Slippage is modelled separately in `slippage_bps` (per side, of notional).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IBKRProCosts:
    plan: str = "tiered"  # "tiered" or "fixed"
    exchange_fee: float = 0.003
    clearing_fee: float = 0.0002
    sell_reg_bps: float = 0.3
    slippage_bps: float = 0.5

    def commission(self, shares: float, price: float, side: str = "buy") -> float:
        shares = abs(shares)
        value = shares * price
        if self.plan == "fixed":
            fee = min(max(0.005 * shares, 1.0), 0.01 * value)
        elif self.plan == "tiered":
            fee = min(max(0.0035 * shares, 0.35), 0.01 * value)
            fee += (self.exchange_fee + self.clearing_fee) * shares
        else:
            raise ValueError(self.plan)
        if side == "sell":
            fee += value * self.sell_reg_bps / 1e4
        return fee

    def total(self, shares: float, price: float, side: str = "buy") -> float:
        """Commission + fees + slippage in dollars for one side."""
        return self.commission(shares, price, side) + abs(shares) * price * self.slippage_bps / 1e4

    def round_trip_bps(self, shares: float, price: float) -> float:
        cost = self.total(shares, price, "buy") + self.total(shares, price, "sell")
        return cost / (abs(shares) * price) * 1e4
