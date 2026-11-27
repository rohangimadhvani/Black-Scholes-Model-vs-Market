"""Calculations built on top of the Black-Scholes model.

This file has no Streamlit or plotting code, so everything in it can be tested on its own.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from blackscholes import BlackScholes


def pnl_grid(option_type, model, price_paid, prices, rows=10):
    """Profit or loss per share for every (time left, asset price) pair.

    This is for someone who bought the option today at `price_paid` and looks at its value
    later, keeping volatility and the interest rate as they are now.

    Returns (years_left, pnl). `years_left` has one entry per row, from today down to zero
    (expiry day). `pnl` has one row per entry of `years_left` and one column per price.
    """
    years_left = model.time_to_maturity * (1 - np.linspace(0, 1, rows))

    # Rows before expiry are priced with Black-Scholes. Arrays of different shapes combine
    # automatically: times of shape (rows, 1) against prices of shape (1, columns) price
    # every combination at once.
    before_expiry = BlackScholes(
        time_to_maturity=years_left[:-1, None],
        strike=model.strike,
        current_price=prices[None, :],
        volatility=model.volatility,
        interest_rate=model.interest_rate,
    )
    if option_type == "call":
        value = before_expiry.call_price
        payoff = np.maximum(prices - model.strike, 0)
    else:
        value = before_expiry.put_price
        payoff = np.maximum(model.strike - prices, 0)

    # The last row is expiry day, where the option is worth exactly its payoff.
    return years_left, np.vstack([value, payoff[None, :]]) - price_paid


# ---------- Implied volatility and the volatility smile ----------

def implied_volatility(price, option_type, spot, strike, time_to_maturity, interest_rate):
    """Find the volatility that makes the Black-Scholes price equal a market price.

    Black-Scholes prices rise steadily with volatility, so exactly one volatility fits any
    price that is possible at all. Returns nan when no volatility can produce the price
    (for example a price below the option's intrinsic value).
    """
    discounted_strike = strike * np.exp(-interest_rate * time_to_maturity)
    if option_type == "call":
        lowest, highest = max(spot - discounted_strike, 0.0), spot
    else:
        lowest, highest = max(discounted_strike - spot, 0.0), discounted_strike
    if not lowest < price < highest:
        return np.nan

    def price_gap(volatility):
        model = BlackScholes(time_to_maturity, strike, spot, volatility, interest_rate)
        model_price = model.call_price if option_type == "call" else model.put_price
        return model_price - price

    try:
        return brentq(price_gap, 1e-6, 5.0, xtol=1e-12)
    except ValueError:  # the price is too close to a bound for any volatility in range
        return np.nan


def clean_quotes(options, price_basis="mid", max_spread=0.5):
    """Keep only usable quotes and add a `price` column.

    `options` needs the columns strike, bid, ask, lastPrice and volume. With price_basis
    "mid" the price is the bid/ask midpoint, and quotes with no bid or a very wide spread
    are dropped. With "last" the price is the last traded price, for contracts that traded.
    """
    if price_basis == "mid":
        usable = (options["bid"] > 0) & (options["ask"] >= options["bid"])
        options = options[usable].copy()
        options["price"] = (options["bid"] + options["ask"]) / 2
        options = options[(options["ask"] - options["bid"]) / options["price"] <= max_spread].copy()
    else:
        options = options[(options["lastPrice"] > 0) & (options["volume"] > 0)].copy()
        options["price"] = options["lastPrice"]
    return options.reset_index(drop=True)


def implied_forward(calls, puts, time_to_maturity, interest_rate):
    """Estimate the forward price of the asset from put-call parity.

    A call minus a put equals the discounted forward minus the discounted strike, so each
    strike that has both quotes gives an estimate. We average the three where the call and
    put prices are closest, which is near the money. This quietly accounts for dividends.
    """
    both = calls.merge(puts, on="strike", suffixes=("_call", "_put"))
    if both.empty:
        return np.nan
    gap = both["price_call"] - both["price_put"]
    closest = both.loc[gap.abs().nsmallest(3).index]
    estimates = closest["strike"] + np.exp(interest_rate * time_to_maturity) * (
        closest["price_call"] - closest["price_put"]
    )
    return float(estimates.mean())


def find_outliers(values, half_window=3, min_gap=0.03, mad_multiplier=3.0):
    """Flag points that sit far from their neighbours (a rolling-median, or Hampel, filter).

    For each point, look at up to `half_window` points on each side, leaving the point itself
    out. The point is flagged when it differs from the median of those neighbours by more than
    `min_gap` AND by more than `mad_multiplier` typical deviations (the median absolute
    deviation, scaled so it matches a standard deviation for normal data). The `min_gap` floor
    stops tiny wiggles from being flagged in very smooth stretches. Returns a True/False array.
    """
    values = np.asarray(values, dtype=float)
    flagged = np.zeros(len(values), dtype=bool)
    for i in range(len(values)):
        start = max(0, i - half_window)
        neighbours = np.delete(values[start:i + half_window + 1], i - start)
        if len(neighbours) < 3:
            continue
        centre = np.median(neighbours)
        spread = 1.4826 * np.median(np.abs(neighbours - centre))
        if abs(values[i] - centre) > max(min_gap, mad_multiplier * spread):
            flagged[i] = True
    return flagged


def smile_from_chain(calls, puts, spot, time_to_maturity, interest_rate, price_basis="mid",
                     min_price=0.10):
    """Turn raw option chains into an implied-volatility smile.

    Uses out-of-the-money options only: puts below the forward price and calls above it.
    They are the most actively quoted, and they are least affected by the early-exercise
    feature of US-style options. Returns (smile, forward), where `smile` has one row per
    strike with its option type, price, implied volatility and an `outlier` flag.

    Options priced below `min_price` are dropped: prices move in steps of a cent, so a
    one-cent rounding error is a huge relative error there and the implied volatility is
    mostly noise. Points that sit far from their neighbours (often stale quotes) are kept
    but flagged, so the caller can show or hide them.
    """
    calls = clean_quotes(calls, price_basis)
    puts = clean_quotes(puts, price_basis)

    forward = implied_forward(calls, puts, time_to_maturity, interest_rate)
    if not np.isfinite(forward):  # no strike has both quotes: fall back to "no dividends"
        forward = spot * np.exp(interest_rate * time_to_maturity)
    # Black-Scholes with no dividends, run on this asset price, reproduces the forward.
    effective_spot = forward * np.exp(-interest_rate * time_to_maturity)

    rows = []
    for option_type, options in (("put", puts), ("call", calls)):
        if option_type == "put":
            wanted = options[options["strike"] < forward]
        else:
            wanted = options[options["strike"] >= forward]
        for _, row in wanted.iterrows():
            volatility = implied_volatility(
                row["price"], option_type, effective_spot, row["strike"],
                time_to_maturity, interest_rate,
            )
            rows.append(
                {"strike": row["strike"], "type": option_type,
                 "price": row["price"], "implied_vol": volatility}
            )
    smile = pd.DataFrame(rows, columns=["strike", "type", "price", "implied_vol"])
    smile = smile.dropna()
    smile = smile[smile["price"] >= min_price].sort_values("strike").reset_index(drop=True)
    smile["outlier"] = find_outliers(smile["implied_vol"].to_numpy())
    return smile, forward


def flat_vol_price_errors(smile, forward, flat_vol, time_to_maturity, interest_rate):
    """Price every option in the smile with ONE volatility and compare with the market.

    `error` is the model price minus the market price: negative means the flat-volatility
    model prices the option too cheaply.
    """
    effective_spot = forward * np.exp(-interest_rate * time_to_maturity)
    result = smile.copy()
    model_prices = []
    for strike, option_type in zip(smile["strike"], smile["type"]):
        model = BlackScholes(time_to_maturity, strike, effective_spot, flat_vol, interest_rate)
        model_prices.append(model.call_price if option_type == "call" else model.put_price)
    result["model_price"] = model_prices
    result["error"] = result["model_price"] - result["price"]
    return result