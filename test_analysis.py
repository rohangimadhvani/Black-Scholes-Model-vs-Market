"""Check the analysis calculations against simple one-at-a-time pricing.

Run with:  python3 test_analysis.py     (or: pytest, if you have it installed)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import (
    clean_quotes,
    find_outliers,
    flat_vol_price_errors,
    implied_forward,
    implied_volatility,
    pnl_grid,
    smile_from_chain,
)
from blackscholes import BlackScholes
from scenarios import SCENARIOS


def make(base):
    return BlackScholes(**base)


def test_pnl_grid_matches_pricing_one_option_at_a_time():
    for name, base in SCENARIOS.items():
        model = make(base)
        prices = np.linspace(base["current_price"] * 0.7, base["current_price"] * 1.3, 7)
        for option_type in ("call", "put"):
            paid = model.call_price if option_type == "call" else model.put_price
            years_left, pnl = pnl_grid(option_type, model, paid, prices, rows=6)
            for i, years in enumerate(years_left[:-1]):
                for j, price in enumerate(prices):
                    single = BlackScholes(**{**base, "time_to_maturity": years, "current_price": price})
                    value = single.call_price if option_type == "call" else single.put_price
                    assert abs(pnl[i, j] - (value - paid)) < 1e-9, (name, option_type, i, j)


def test_pnl_grid_last_row_is_the_expiry_payoff():
    for name, base in SCENARIOS.items():
        model = make(base)
        prices = np.linspace(base["strike"] * 0.6, base["strike"] * 1.4, 9)
        _, call_pnl = pnl_grid("call", model, 3.0, prices)
        _, put_pnl = pnl_grid("put", model, 2.0, prices)
        assert np.allclose(call_pnl[-1], np.maximum(prices - base["strike"], 0) - 3.0), name
        assert np.allclose(put_pnl[-1], np.maximum(base["strike"] - prices, 0) - 2.0), name


def test_pnl_grid_starts_at_zero_when_you_pay_the_model_price():
    # Pay the fair price today, and at today's asset price you have made nothing yet.
    for name, base in SCENARIOS.items():
        model = make(base)
        prices = np.array([base["current_price"] * 0.9, base["current_price"], base["current_price"] * 1.1])
        years_left, call_pnl = pnl_grid("call", model, model.call_price, prices)
        _, put_pnl = pnl_grid("put", model, model.put_price, prices)
        assert years_left[0] == base["time_to_maturity"] and years_left[-1] == 0, name
        assert abs(call_pnl[0, 1]) < 1e-9 and abs(put_pnl[0, 1]) < 1e-9, name


def test_pnl_grid_shape():
    model = make(SCENARIOS["at the money"])
    years_left, pnl = pnl_grid("call", model, 1.0, np.linspace(80, 120, 9), rows=10)
    assert len(years_left) == 10 and pnl.shape == (10, 9)


# ---------- Implied volatility and the smile ----------

def fake_chain(spot=100.0, dividend_yield=0.0, time_to_maturity=0.5, interest_rate=0.04,
               volatility_at=lambda strike, forward: 0.20, half_spread=0.01):
    """Build a synthetic option chain with a known volatility for every strike.

    Prices come from Black-Scholes run on the asset price net of dividends. Bids and asks sit
    symmetrically around the price, so the midpoint is exactly the model price.
    """
    effective_spot = spot * np.exp(-dividend_yield * time_to_maturity)
    forward = spot * np.exp((interest_rate - dividend_yield) * time_to_maturity)
    strikes = np.arange(70.0, 131.0, 2.5)
    chains = {}
    for option_type in ("call", "put"):
        prices = []
        for strike in strikes:
            vol = volatility_at(strike, forward)
            model = BlackScholes(time_to_maturity, strike, effective_spot, vol, interest_rate)
            prices.append(model.call_price if option_type == "call" else model.put_price)
        prices = np.array(prices)
        chains[option_type] = pd.DataFrame({
            "strike": strikes,
            "bid": prices * (1 - half_spread),
            "ask": prices * (1 + half_spread),
            "lastPrice": prices,
            "volume": 10.0,
        })
    return chains["call"], chains["put"], forward


def test_implied_volatility_recovers_the_volatility_used_to_price():
    for name, base in SCENARIOS.items():
        model = BlackScholes(**base)
        if model.vega < 1e-6:  # price is stuck at intrinsic value: volatility cannot be recovered
            continue
        for option_type, price in (("call", model.call_price), ("put", model.put_price)):
            found = implied_volatility(
                price, option_type, base["current_price"], base["strike"],
                base["time_to_maturity"], base["interest_rate"],
            )
            assert abs(found - base["volatility"]) < 1e-8, (name, option_type)


def test_implied_volatility_rejects_impossible_prices():
    args = ("call", 100.0, 100.0, 1.0, 0.05)
    assert np.isnan(implied_volatility(0.0, *args))
    assert np.isnan(implied_volatility(-1.0, *args))
    assert np.isnan(implied_volatility(100.0, *args))   # a call cannot cost as much as the asset
    assert np.isnan(implied_volatility(1.0, "put", 100.0, 120.0, 1.0, 0.05))  # below intrinsic value


def test_forward_is_recovered_even_with_dividends():
    for dividend_yield in (0.0, 0.02, 0.05):
        calls, puts, forward = fake_chain(dividend_yield=dividend_yield)
        found = implied_forward(clean_quotes(calls), clean_quotes(puts), 0.5, 0.04)
        assert abs(found - forward) < 1e-6, dividend_yield


def test_smile_recovers_a_known_skew():
    # A made-up smile: higher volatility for low strikes, like real equity options.
    def skew(strike, forward):
        return 0.20 + 0.25 * (1 - strike / forward) ** 2 + 0.10 * max(1 - strike / forward, 0)

    calls, puts, forward = fake_chain(dividend_yield=0.02, volatility_at=skew)
    smile, found_forward = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    assert abs(found_forward - forward) < 1e-6
    assert len(smile) > 20
    for _, row in smile.iterrows():
        assert abs(row["implied_vol"] - skew(row["strike"], forward)) < 1e-6
        # only out-of-the-money options are used
        assert (row["type"] == "put") == (row["strike"] < forward)


def test_bad_quotes_are_dropped():
    calls, puts, _ = fake_chain()
    calls.loc[0, "bid"] = 0.0                                   # no bid
    calls.loc[1, ["bid", "ask"]] = [5.0, 4.0]                   # crossed market
    calls.loc[2, "ask"] = calls.loc[2, "bid"] * 5               # very wide spread
    cleaned = clean_quotes(calls)
    assert len(cleaned) == len(calls) - 3
    assert (cleaned["bid"] > 0).all() and (cleaned["ask"] >= cleaned["bid"]).all()


def test_last_price_mode_uses_traded_contracts_only():
    calls, puts, _ = fake_chain()
    calls[["bid", "ask"]] = 0.0          # a market that is closed: no live quotes
    calls.loc[0, "volume"] = 0.0         # this one never traded
    assert len(clean_quotes(calls, "mid")) == 0
    assert len(clean_quotes(calls, "last")) == len(calls) - 1


def test_cheap_options_are_dropped_from_the_smile():
    calls, puts, _ = fake_chain()
    smile, _ = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    assert smile["price"].min() >= 0.10
    # a lower floor keeps more strikes, so the floor is really doing the filtering
    wider, _ = smile_from_chain(calls, puts, 100.0, 0.5, 0.04, min_price=0.0)
    assert len(wider) > len(smile)


def test_a_smooth_smile_has_no_outliers():
    def skew(strike, forward):
        return 0.20 + 0.25 * (1 - strike / forward) ** 2 + 0.10 * max(1 - strike / forward, 0)

    calls, puts, _ = fake_chain(volatility_at=skew)
    smile, _ = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    assert not smile["outlier"].any()


def test_one_stale_price_is_flagged_and_nothing_else():
    calls, puts, forward = fake_chain()
    stale = puts[puts["strike"] == 85.0].index[0]
    for column in ("bid", "ask", "lastPrice"):
        puts.loc[stale, column] *= 3          # one put quoted at three times its fair price
    smile, _ = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    flagged = smile[smile["outlier"]]
    assert list(flagged["strike"]) == [85.0]


def test_find_outliers_ignores_a_steady_slope_but_catches_a_spike():
    slope = np.linspace(0.40, 0.20, 30)       # a steep but perfectly regular smile
    assert not find_outliers(slope).any()
    spiky = slope.copy()
    spiky[10] += 0.15
    assert list(np.flatnonzero(find_outliers(spiky))) == [10]


def test_find_outliers_works_at_the_edges_of_the_data():
    values = np.linspace(0.40, 0.20, 30)
    values[0] += 0.2
    assert find_outliers(values)[0]


def test_real_spy_snapshot_flags_the_known_stale_quotes():
    """Regression test on a real SPY chain (expiry 2026-11-30) saved in data/."""
    path = Path(__file__).parent / "data" / "smile_SPY_2026-11-30.csv"
    if not path.exists():
        return
    real = pd.read_csv(path)
    real = real[real["price"] >= 0.10].sort_values("strike").reset_index(drop=True)
    flagged = set(real.loc[find_outliers(real["implied_vol"].to_numpy()), "strike"])
    # The 587 and 614 puts were quoted near $1.40 while their neighbours were $0.05 to $0.15.
    assert {587.0, 614.0} <= flagged
    assert len(flagged) <= 5                   # the genuine skew must not be flagged away


def test_flat_volatility_has_no_pricing_errors_but_a_skew_does():
    calls, puts, forward = fake_chain()
    smile, found_forward = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    errors = flat_vol_price_errors(smile, found_forward, 0.20, 0.5, 0.04)
    assert errors["error"].abs().max() < 1e-6

    def skew(strike, forward):
        return 0.20 + 0.30 * max(1 - strike / forward, 0)

    calls, puts, forward = fake_chain(volatility_at=skew)
    smile, found_forward = smile_from_chain(calls, puts, 100.0, 0.5, 0.04)
    errors = flat_vol_price_errors(smile, found_forward, 0.20, 0.5, 0.04)
    low_strikes = errors[errors["strike"] < 0.85 * found_forward]
    assert (low_strikes["error"] < 0).all()   # a flat volatility underprices the low-strike puts


if __name__ == "__main__":
    tests = [value for key, value in sorted(globals().items()) if key.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print("\nAll checks passed.")