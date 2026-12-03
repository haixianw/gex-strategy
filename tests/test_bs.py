import numpy as np
from gexlab import bs


def test_gamma_known_value():
    # S=K=100, T=1, vol=20%, r=q=0 -> gamma = pdf(0.1)/(100*0.2) = 0.019848
    assert abs(bs.gamma(100, 100, 1.0, 0.2) - 0.0198476) < 1e-5


def test_put_call_parity():
    c = bs.price(100, 95, 0.5, 0.25, True, r=0.03)
    p = bs.price(100, 95, 0.5, 0.25, False, r=0.03)
    assert abs((c - p) - (100 - 95 * np.exp(-0.03 * 0.5))) < 1e-4


def test_implied_vol_roundtrip():
    strikes = np.array([90, 100, 110.0])
    for is_call in (True, False):
        px = bs.price(100, strikes, 0.25, 0.3, is_call)
        iv = bs.implied_vol(px, 100, strikes, 0.25, is_call)
        assert np.allclose(iv, 0.3, atol=1e-4)
