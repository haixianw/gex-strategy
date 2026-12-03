from gexlab.costs import IBKRProCosts


def test_fixed_minimum_and_rate():
    c = IBKRProCosts(plan="fixed", sell_reg_bps=0, slippage_bps=0)
    assert c.commission(100, 600) == 1.0       # 100*0.005=0.5 -> min $1
    assert c.commission(1000, 600) == 5.0      # 1000*0.005


def test_tiered_minimum_plus_fees():
    c = IBKRProCosts(plan="tiered", exchange_fee=0.003, clearing_fee=0.0002, sell_reg_bps=0, slippage_bps=0)
    assert abs(c.commission(100, 600) - (0.35 + 0.32)) < 1e-9


def test_round_trip_bps_reasonable():
    c = IBKRProCosts()
    bps = c.round_trip_bps(100, 600)
    assert 1.0 < bps < 3.0
