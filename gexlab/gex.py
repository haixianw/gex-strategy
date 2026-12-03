"""Gamma exposure (GEX) engine.

Input: an option chain as a pandas DataFrame with columns
    expiry  : date / Timestamp of expiration (options expire 16:00 America/New_York)
    strike  : float
    right   : 'C' or 'P'
    oi      : open interest (contracts)
    iv      : implied volatility (decimal), optional if bid/ask present
    bid, ask: optional, used to back out IV when iv is missing

Output: per-strike GEX, Net GEX, Gamma Flip (zero-gamma level), Call Wall, Put Wall.

GEX unit: dollars of dealer delta-hedging per 1% move in the underlying
    GEX_contract = sign * gamma * OI * multiplier * spot^2 * 0.01

Sign convention ("dealer positioning model") is pluggable because it is an
assumption, not data:
    "call_pos_put_neg" (default, used by most retail sites incl. Obelion /
        Quant Data): dealers long calls (+), short puts (-).
    "all_short": dealers short every option (customers net long), all (-).
    A callable(chain_df) -> np.ndarray of +1/-1 per row for custom/flow-based models.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Union

import numpy as np
import pandas as pd

from . import bs

NY = "America/New_York"
YEAR_SECONDS = 365.0 * 24 * 3600
MIN_T = 1.0 / (365.0 * 24 * 4)  # floor time-to-expiry at 15 minutes

SignModel = Union[str, Callable[[pd.DataFrame], np.ndarray]]


@dataclass
class GexSummary:
    asof: pd.Timestamp
    spot: float
    net_gex: float  # $ per 1% move
    call_gex: float
    put_gex: float
    gamma_flip: float | None
    call_wall: float | None
    put_wall: float | None
    n_contracts: int

    def to_dict(self):
        return asdict(self)


def _expiry_ts(expiry: pd.Series) -> pd.Series:
    ts = pd.to_datetime(expiry)
    if ts.dt.tz is None:
        ts = ts.dt.normalize() + pd.Timedelta(hours=16)
        ts = ts.dt.tz_localize(NY)
    return ts


def _signs(chain: pd.DataFrame, model: SignModel) -> np.ndarray:
    if callable(model):
        return np.asarray(model(chain), dtype=float)
    is_call = (chain["right"].str.upper() == "C").to_numpy()
    if model == "call_pos_put_neg":
        return np.where(is_call, 1.0, -1.0)
    if model == "all_short":
        return -np.ones(len(chain))
    raise ValueError(f"unknown sign model {model!r}")


def prepare_chain(
    chain: pd.DataFrame,
    spot: float,
    asof: pd.Timestamp,
    r: float = 0.04,
    q: float = 0.0,
    max_dte: float | None = None,
    strike_range: float | None = 0.25,
) -> pd.DataFrame:
    """Clean chain, compute time to expiry and fill missing IV from mid price."""
    df = chain.copy()
    df["right"] = df["right"].str.upper().str[0]
    asof = pd.Timestamp(asof)
    if asof.tz is None:
        asof = asof.tz_localize(NY)
    df["expiry_ts"] = _expiry_ts(df["expiry"])
    df["t"] = (df["expiry_ts"] - asof).dt.total_seconds() / YEAR_SECONDS
    df = df[df["t"] > 0]
    df["t"] = df["t"].clip(lower=MIN_T)
    if max_dte is not None:
        df = df[df["t"] * 365.0 <= max_dte]
    if strike_range is not None:
        df = df[(df["strike"] >= spot * (1 - strike_range)) & (df["strike"] <= spot * (1 + strike_range))]
    if "iv" not in df.columns:
        df["iv"] = np.nan
    missing = df["iv"].isna() | (df["iv"] <= 0)
    if missing.any() and {"bid", "ask"} <= set(df.columns):
        mid = (df.loc[missing, "bid"] + df.loc[missing, "ask"]) / 2
        df.loc[missing, "iv"] = bs.implied_vol(
            mid, spot, df.loc[missing, "strike"], df.loc[missing, "t"],
            df.loc[missing, "right"] == "C", r, q,
        )
    df = df[(df["iv"] > 0) & np.isfinite(df["iv"]) & (df["oi"] > 0)]
    return df.reset_index(drop=True)


def contract_gex(df: pd.DataFrame, spot: float, sign_model: SignModel = "call_pos_put_neg",
                 r: float = 0.04, q: float = 0.0, multiplier: float = 100.0) -> np.ndarray:
    g = bs.gamma(spot, df["strike"].to_numpy(), df["t"].to_numpy(), df["iv"].to_numpy(), r, q)
    return _signs(df, sign_model) * g * df["oi"].to_numpy() * multiplier * spot * spot * 0.01


def gex_by_strike(df: pd.DataFrame, spot: float, sign_model: SignModel = "call_pos_put_neg",
                  r: float = 0.04, q: float = 0.0) -> pd.DataFrame:
    out = df[["strike", "right"]].copy()
    out["gex"] = contract_gex(df, spot, sign_model, r, q)
    piv = out.pivot_table(index="strike", columns="right", values="gex", aggfunc="sum", fill_value=0.0)
    piv = piv.reindex(columns=["C", "P"], fill_value=0.0).rename(columns={"C": "call_gex", "P": "put_gex"})
    piv["net_gex"] = piv["call_gex"] + piv["put_gex"]
    return piv.reset_index()


def gamma_profile(df: pd.DataFrame, spot: float, sign_model: SignModel = "call_pos_put_neg",
                  r: float = 0.04, q: float = 0.0, width: float = 0.08, n: int = 161) -> pd.DataFrame:
    """Total GEX if the underlying were at each hypothetical price (IV, OI held fixed)."""
    levels = np.linspace(spot * (1 - width), spot * (1 + width), n)
    totals = [contract_gex(df, s, sign_model, r, q).sum() for s in levels]
    return pd.DataFrame({"price": levels, "net_gex": totals})


def find_gamma_flip(profile: pd.DataFrame, spot: float) -> float | None:
    """Zero crossing of the gamma profile closest to spot (linear interpolation)."""
    p = profile["price"].to_numpy()
    v = profile["net_gex"].to_numpy()
    s = np.sign(v)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return None
    crossings = p[idx] - v[idx] * (p[idx + 1] - p[idx]) / (v[idx + 1] - v[idx])
    return float(crossings[np.argmin(np.abs(crossings - spot))])


def compute(chain: pd.DataFrame, spot: float, asof, sign_model: SignModel = "call_pos_put_neg",
            r: float = 0.04, q: float = 0.0, max_dte: float | None = None,
            strike_range: float | None = 0.25) -> tuple[GexSummary, pd.DataFrame, pd.DataFrame]:
    """Full GEX snapshot. Returns (summary, per-strike table, gamma profile)."""
    df = prepare_chain(chain, spot, asof, r, q, max_dte, strike_range)
    by_strike = gex_by_strike(df, spot, sign_model, r, q)
    profile = gamma_profile(df, spot, sign_model, r, q)
    call_wall = put_wall = None
    if len(by_strike):
        if (by_strike["call_gex"].abs() > 0).any():
            call_wall = float(by_strike.loc[by_strike["call_gex"].abs().idxmax(), "strike"])
        if (by_strike["put_gex"].abs() > 0).any():
            put_wall = float(by_strike.loc[by_strike["put_gex"].abs().idxmax(), "strike"])
    asof_ts = pd.Timestamp(asof)
    summary = GexSummary(
        asof=asof_ts,
        spot=float(spot),
        net_gex=float(by_strike["net_gex"].sum()) if len(by_strike) else 0.0,
        call_gex=float(by_strike["call_gex"].sum()) if len(by_strike) else 0.0,
        put_gex=float(by_strike["put_gex"].sum()) if len(by_strike) else 0.0,
        gamma_flip=find_gamma_flip(profile, spot),
        call_wall=call_wall,
        put_wall=put_wall,
        n_contracts=len(df),
    )
    return summary, by_strike, profile
