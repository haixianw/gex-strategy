"""Black-Scholes helpers (vectorised with numpy).

All times are in years, rates/dividend yields are continuous annual rates.
"""
from __future__ import annotations

import numpy as np

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _norm_pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _norm_cdf(x):
    """Standard normal CDF via Abramowitz-Stegun 7.1.26 erf (abs error < 1.5e-7)."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def d1(spot, strike, t, iv, r=0.0, q=0.0):
    spot, strike, t, iv = map(np.asarray, (spot, strike, t, iv))
    return (np.log(spot / strike) + (r - q + 0.5 * iv**2) * t) / (iv * np.sqrt(t))


def gamma(spot, strike, t, iv, r=0.0, q=0.0):
    """Black-Scholes gamma (same for calls and puts)."""
    spot = np.asarray(spot, dtype=float)
    strike = np.asarray(strike, dtype=float)
    t = np.asarray(t, dtype=float)
    iv = np.asarray(iv, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        _d1 = d1(spot, strike, t, iv, r, q)
        g = np.exp(-q * t) * _norm_pdf(_d1) / (spot * iv * np.sqrt(t))
    return np.where(np.isfinite(g), g, 0.0)


def price(spot, strike, t, iv, is_call, r=0.0, q=0.0):
    spot, strike, t, iv, is_call = map(np.asarray, (spot, strike, t, iv, is_call))
    _d1 = d1(spot, strike, t, iv, r, q)
    _d2 = _d1 - iv * np.sqrt(t)
    call = spot * np.exp(-q * t) * _norm_cdf(_d1) - strike * np.exp(-r * t) * _norm_cdf(_d2)
    put = strike * np.exp(-r * t) * _norm_cdf(-_d2) - spot * np.exp(-q * t) * _norm_cdf(-_d1)
    return np.where(is_call, call, put)


def implied_vol(opt_price, spot, strike, t, is_call, r=0.0, q=0.0, lo=1e-3, hi=5.0, iters=60):
    """Bisection implied volatility. Returns NaN where no solution in [lo, hi]."""
    opt_price, spot, strike, t, is_call = np.broadcast_arrays(
        *map(lambda a: np.asarray(a, dtype=float), (opt_price, spot, strike, t, is_call))
    )
    lo_v = np.full(opt_price.shape, lo)
    hi_v = np.full(opt_price.shape, hi)
    p_lo = price(spot, strike, t, lo_v, is_call.astype(bool), r, q)
    p_hi = price(spot, strike, t, hi_v, is_call.astype(bool), r, q)
    valid = (opt_price >= p_lo) & (opt_price <= p_hi)
    for _ in range(iters):
        mid = 0.5 * (lo_v + hi_v)
        p_mid = price(spot, strike, t, mid, is_call.astype(bool), r, q)
        too_high = p_mid > opt_price
        hi_v = np.where(too_high, mid, hi_v)
        lo_v = np.where(too_high, lo_v, mid)
    return np.where(valid, 0.5 * (lo_v + hi_v), np.nan)
