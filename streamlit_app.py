"""Black-Scholes Model vs Market: a Streamlit dashboard that prices options with Black-Scholes
and tests the model against real option prices."""

import base64
from datetime import date, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from analysis import flat_vol_price_errors, pnl_grid, smile_from_chain
from blackscholes import BlackScholes
from market_data import fetch_chain, list_expiries
from snapshot import snapshot_from_csv, snapshot_to_csv


# ---------- Page setup ----------
def load_page_icon():
    """The browser-tab icon: a small skew curve over a flat-volatility line (assets/favicon.png)."""
    try:
        from PIL import Image  # installed together with Streamlit
        return Image.open(Path(__file__).parent / "assets" / "favicon.png")
    except Exception:
        return ":material/show_chart:"  # a plain chart icon if the file is missing


st.set_page_config(
    page_title="Black-Scholes Model vs Market",
    page_icon=load_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------- Input defaults and quick scenarios ----------
DEFAULTS = {
    "current_price": 100.0,
    "strike": 100.0,
    "time_to_maturity": 1.0,
    "volatility": 0.20,
    "interest_rate": 0.05,
}

PRESETS = {
    "At the money": {**DEFAULTS},
    "Call in the money": {**DEFAULTS, "current_price": 120.0},
    "Put in the money": {**DEFAULTS, "current_price": 80.0},
    "Short-dated": {**DEFAULTS, "time_to_maturity": 0.1},
    "High volatility": {**DEFAULTS, "volatility": 0.60},
}

# Give each input a starting value the first time the page loads.
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_preset(values):
    """Overwrite the input boxes with a preset scenario (runs when a button is clicked)."""
    st.session_state.update(values)


# ---------- Helpers ----------
# Each option is "in", "at" or "out" of the money. One palette is used everywhere.
MONEYNESS_STYLE = {
    "in": ("In the money", "#3DD56D"),      # green
    "at": ("At the money", "#4C9AFF"),      # blue
    "out": ("Out of the money", "#FFA421"),  # orange
}


def moneyness(option_type, spot, strike):
    """Return "in", "at" or "out" for a call or put, given the spot and strike prices."""
    if abs(spot / strike - 1) < 0.01:
        return "at"
    in_the_money = spot > strike if option_type == "call" else spot < strike
    return "in" if in_the_money else "out"


# Pure-CSS hover tooltip (works without any Streamlit widget): the explanation
# sits in a hidden <span> that becomes visible while the mouse is over the icon.
TOOLTIP_CSS = (
    "<style>"
    ".opt-tip { position: relative; display: inline-block; cursor: help; margin-left: 4px; }"
    ".opt-tip .opt-tip-text { visibility: hidden; opacity: 0; position: absolute; z-index: 1000; "
    "top: 135%; left: 50%; transform: translateX(-50%); width: 230px; padding: 8px 10px; "
    "border-radius: 6px; background: #31333F; color: #FAFAFA; border: 1px solid #4A4D5A; "
    "font-size: 0.8rem; font-weight: 400; line-height: 1.35; text-align: left; "
    "transition: opacity 0.15s; }"
    ".opt-tip:hover .opt-tip-text { visibility: visible; opacity: 1; }"
    "</style>"
)

def input_warnings(time_to_maturity, volatility, interest_rate):
    """Return friendly warnings for inputs that are valid but probably not what was meant."""
    warnings = []
    if volatility > 1.5:
        warnings.append(
            "Volatility is above 150%. It is a yearly decimal, so enter 20% as 0.20, not 20."
        )
    if abs(interest_rate) > 0.25:
        warnings.append(
            "The risk-free rate is beyond 25%. It is a yearly decimal, so enter 5% as 0.05, not 5."
        )
    if time_to_maturity > 10:
        warnings.append(
            "Time to expiry is more than 10 years. It is measured in years, "
            "so enter six months as 0.5."
        )
    return warnings


def option_card(container, title, help_text, price, status):
    """Show one option as a centered card whose color reflects its moneyness."""
    label, color = MONEYNESS_STYLE[status]
    container.markdown(
        TOOLTIP_CSS
        + f'<div style="border: 1px solid {color}66; border-radius: 12px; '
        f'padding: 14px 8px; text-align: center;">'
        f'<div style="font-size: 0.95rem;"><span style="opacity: 0.8;">{title}</span>'
        f'<span class="opt-tip">ⓘ<span class="opt-tip-text">{help_text}</span></span></div>'
        f'<div style="font-size: 2.4rem; font-weight: 700; line-height: 1.25; '
        f'color: {color};">&#36;{price:,.2f}</div>'
        f'<span style="display: inline-block; margin-top: 4px; padding: 3px 12px; '
        f'border-radius: 6px; background-color: {color}26; color: {color}; '
        f'font-size: 0.85rem; font-weight: 600;">{label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

def compute_price_grids(time_to_maturity, strike, interest_rate, spot_range, vol_range):
    """Calculate call and put prices for every (volatility, spot price) pair."""
    call_prices = np.zeros((len(vol_range), len(spot_range)))
    put_prices = np.zeros((len(vol_range), len(spot_range)))

    for i, vol in enumerate(vol_range):
        for j, spot in enumerate(spot_range):
            option = BlackScholes(
                time_to_maturity=time_to_maturity,
                strike=strike,
                current_price=spot,
                volatility=vol,
                interest_rate=interest_rate,
            )

            call_prices[i, j] = option.call_price
            put_prices[i, j] = option.put_price

    return call_prices, put_prices


# Shared chart styling, so every chart on every tab uses the same size and fonts.
FIG_SIZE = (8, 5.5)
FONT_LABEL = 10  # axis labels
FONT_TICK = 9    # tick numbers, legends and small notes

# Colors for the payoff charts (they match the dark theme and the moneyness palette).
PAGE_BG = "#0E1117"
TEXT = "#FAFAFA"
MUTED = "#9AA0AE"
GREEN = "#3DD56D"
ORANGE = "#FFA421"
BLUE = "#4C9AFF"


def plot_heatmap(prices, spot_range, vol_range):
    """Draw one heatmap of option prices (rows = volatility, columns = spot price)."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    sns.heatmap(
        prices,
        xticklabels=np.round(spot_range, 2),
        yticklabels=np.round(vol_range, 2),
        annot=True,
        fmt=".2f",
        cmap="viridis",
        annot_kws={"size": FONT_TICK - 1},
        ax=ax,
    )
    ax.set_xlabel("Spot price ($)", color=TEXT, fontsize=FONT_LABEL)
    ax.set_ylabel("Volatility", color=TEXT, fontsize=FONT_LABEL)
    ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    colorbar.outline.set_visible(False)
    return fig

def pin_legend_below(ax):
    """Put the legend in a fixed spot under the chart, so it never covers data or jumps around."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False,
              labelcolor=TEXT, fontsize=FONT_TICK)


def payoff_curves(option_type, bs_model):
    """Value of one option at expiry and today, across a range of asset prices.

    Returns (prices, at_expiry, today, premium, breakeven). The price range depends only on
    the asset price and strike, so the call and put charts always share the same x-axis.
    """
    strike = bs_model.strike
    spot = bs_model.current_price
    prices = np.linspace(min(spot, strike) * 0.5, max(spot, strike) * 1.5, 300)

    # The class works on whole arrays of prices, so no loop is needed.
    curve = BlackScholes(
        time_to_maturity=bs_model.time_to_maturity,
        strike=strike,
        current_price=prices,
        volatility=bs_model.volatility,
        interest_rate=bs_model.interest_rate,
    )

    if option_type == "call":
        at_expiry = np.maximum(prices - strike, 0)
        return prices, at_expiry, curve.call_price, bs_model.call_price, strike + bs_model.call_price
    at_expiry = np.maximum(strike - prices, 0)
    return prices, at_expiry, curve.put_price, bs_model.put_price, strike - bs_model.put_price


def payoff_y_limits(bs_model):
    """One y-axis range shared by the call and put charts.

    It is the same whether or not profit / loss is shown: the lowest point is minus the larger
    price paid (the most a buyer can lose) and the highest is the top of the value curves.
    """
    lows, highs = [], []
    for option_type in ("call", "put"):
        _, at_expiry, today, premium, _ = payoff_curves(option_type, bs_model)
        lows.append(-premium)
        highs.append(max(at_expiry.max(), today.max()))
    low, high = min(lows), max(highs)
    padding = 0.06 * (high - low)
    return low - padding, high + padding


def plot_payoff(option_type, bs_model, show_profit, y_limits):
    """Draw the value (or profit/loss) of one option at expiry and today, versus the asset price."""
    prices, at_expiry, today, premium, breakeven = payoff_curves(option_type, bs_model)
    strike = bs_model.strike
    spot = bs_model.current_price

    if show_profit:
        at_expiry = at_expiry - premium
        today = today - premium

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    ax.set_ylim(*y_limits)

    ax.axhline(0, color=MUTED, linewidth=0.8)
    if show_profit:
        ax.fill_between(prices, at_expiry, 0, where=at_expiry >= 0, color=GREEN, alpha=0.18)
        ax.fill_between(prices, at_expiry, 0, where=at_expiry < 0, color=ORANGE, alpha=0.18)

    ax.plot(prices, at_expiry, color=BLUE, linewidth=2.5, label="At expiry")
    ax.plot(prices, today, color=TEXT, linewidth=1.8, linestyle="--", label="Today (includes time value)")

    ax.axvline(spot, color=MUTED, linestyle=":", linewidth=1)
    ax.axvline(strike, color=MUTED, linestyle=":", linewidth=1, alpha=0.5)
    ax.text(spot, 1.02, "Current price", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=MUTED, fontsize=FONT_TICK)
    ax.text(strike, 0.02, "Strike", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=MUTED, fontsize=FONT_TICK,
            bbox=dict(facecolor=PAGE_BG, edgecolor="none", pad=1.5))

    if show_profit and prices[0] <= breakeven <= prices[-1]:
        ax.plot(breakeven, 0, "o", color=TEXT, markersize=7)
        ax.annotate(f"Breakeven ${breakeven:,.2f}", (breakeven, 0), textcoords="offset points",
                    xytext=(0, 14), ha="center", color=TEXT, fontsize=FONT_TICK,
                    bbox=dict(facecolor=PAGE_BG, edgecolor="none", pad=1.5))

    ax.set_xlabel("Asset price ($)", color=TEXT, fontsize=FONT_LABEL)
    ax.set_ylabel(
        "Profit / loss per share ($)" if show_profit else "Option value per share ($)",
        color=TEXT, fontsize=FONT_LABEL,
    )
    ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(True, color=MUTED, alpha=0.15)
    pin_legend_below(ax)
    return fig

VIOLET = "#C792EA"

# Profit / loss colors: orange for losses, near the page color at break-even, green for profits.
# They are dark enough for white numbers to stay readable on top.
PNL_CMAP = LinearSegmentedColormap.from_list("pnl", ["#B45309", "#161B26", "#15803D"])

# For each Greek: the call attribute, the put attribute (None if call and put are identical),
# the display scale (vega and rho per 1 point, theta per day), and the y-axis label.
GREEKS = {
    "Delta": ("call_delta", "put_delta", 1, "Delta (price change per $1 move)"),
    "Gamma": ("gamma", None, 1, "Gamma (change in delta per $1 move)"),
    "Vega": ("vega", None, 1 / 100, "Vega (per 1 percentage point of volatility)"),
    "Theta": ("call_theta", "put_theta", 1 / 365, "Theta (per day)"),
    "Rho": ("call_rho", "put_rho", 1 / 100, "Rho (per 1 percentage point of rate)"),
}

GREEK_NOTES = {
    "Delta": (
        "Delta measures how closely the option follows the asset. Deep out of the money it is "
        "near 0, and deep in the money it is near 1 for a call and near -1 for a put. The steep "
        "stretch in the middle is where gamma is large."
    ),
    "Gamma": (
        "Gamma is the slope of delta: how quickly the option's behavior changes as the asset "
        "moves. It is a hump that fades to nearly zero far from the strike. The peak sits below "
        "the strike, further below the more time is left and the higher the volatility, and it "
        "moves toward the strike, getting taller and narrower, as expiry approaches. Calls and "
        "puts share one gamma."
    ),
    "Vega": (
        "Vega is how much the price changes if volatility rises one percentage point. It is "
        "positive for both calls and puts, largest for options near the strike, and it tends to "
        "grow with time to expiry. Calls and puts share one vega."
    ),
    "Theta": (
        "Theta is time decay: the value an option loses as a day passes. With positive interest "
        "rates, a call's theta is always negative, and it is most negative at or above the "
        "strike (further above when a lot of time is left or volatility is high). With positive "
        "rates, a deep in-the-money put can have positive theta. With zero or negative rates, "
        "these patterns can change."
    ),
    "Rho": (
        "Rho is how much the price changes if interest rates rise one percentage point. Calls "
        "have positive rho and puts negative rho, and the effect tends to be larger with more "
        "time to expiry."
    ),
}


def plot_greek(greek, bs_model):
    """Plot one Greek for the call and put against the asset price."""
    call_attr, put_attr, scale, ylabel = GREEKS[greek]
    strike = bs_model.strike
    spot = bs_model.current_price
    prices = np.linspace(min(spot, strike) * 0.5, max(spot, strike) * 1.5, 300)

    curve = BlackScholes(
        time_to_maturity=bs_model.time_to_maturity,
        strike=strike,
        current_price=prices,
        volatility=bs_model.volatility,
        interest_rate=bs_model.interest_rate,
    )

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    ax.axhline(0, color=MUTED, linewidth=0.8)

    lines = [(call_attr, BLUE, "Call and put (identical)" if put_attr is None else "Call")]
    if put_attr is not None:
        lines.append((put_attr, VIOLET, "Put"))

    for attr, color, label in lines:
        ax.plot(prices, getattr(curve, attr) * scale, color=color, linewidth=2.2, label=label)
        ax.plot(spot, getattr(bs_model, attr) * scale, "o", color=color, markersize=8,
                markeredgecolor=TEXT)

    ax.axvline(spot, color=MUTED, linestyle=":", linewidth=1)
    ax.axvline(strike, color=MUTED, linestyle=":", linewidth=1, alpha=0.5)
    ax.text(spot, 1.02, "Current price", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=MUTED, fontsize=FONT_TICK)
    ax.text(strike, 0.02, "Strike", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=MUTED, fontsize=FONT_TICK,
            bbox=dict(facecolor=PAGE_BG, edgecolor="none", pad=1.5))

    ax.set_xlabel("Asset price ($)", color=TEXT, fontsize=FONT_LABEL)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=FONT_LABEL)
    ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(True, color=MUTED, alpha=0.15)
    pin_legend_below(ax)
    return fig

def plot_pnl_heatmap(option_type, bs_model, price_paid):
    """Heatmap of profit or loss per share by asset price (across) and days to expiry (down)."""
    spot, strike = bs_model.current_price, bs_model.strike
    prices = np.linspace(min(spot, strike) * 0.75, max(spot, strike) * 1.25, 9)
    years_left, pnl = pnl_grid(option_type, bs_model, price_paid, prices)

    days_left = years_left * 365
    day_labels = [f"{d:.0f}" if days_left[0] >= 20 else f"{d:.1f}" for d in days_left]

    # A symmetric color scale keeps break-even exactly at the middle color.
    limit = max(np.abs(pnl).max(), 1e-9)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    sns.heatmap(
        pnl, ax=ax, cmap=PNL_CMAP, vmin=-limit, vmax=limit,
        annot=True, fmt=".2f", annot_kws={"size": FONT_TICK - 1, "color": TEXT},
        xticklabels=np.round(prices, 2), yticklabels=day_labels,
        linewidths=0.5, linecolor=PAGE_BG,
    )
    ax.set_xlabel("Asset price ($)", color=TEXT, fontsize=FONT_LABEL)
    ax.set_ylabel("Days until expiry", color=TEXT, fontsize=FONT_LABEL)
    ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    colorbar.outline.set_visible(False)
    return fig


def greeks_table(bs_model):
    """Return the Greeks for the call and put as a table, in the units traders quote."""
    rows = [
        ("Delta", bs_model.call_delta, bs_model.put_delta,
         "Change in option price when the asset price moves $1"),
        ("Gamma", bs_model.gamma, bs_model.gamma,
         "Change in delta when the asset price moves $1"),
        ("Vega", bs_model.vega / 100, bs_model.vega / 100,
         "Change in option price when volatility rises 1 percentage point"),
        ("Theta", bs_model.call_theta / 365, bs_model.put_theta / 365,
         "Change in option price as one day passes"),
        ("Rho", bs_model.call_rho / 100, bs_model.put_rho / 100,
         "Change in option price when the interest rate rises 1 percentage point"),
    ]
    return pd.DataFrame(
        [
            {"Greek": name, "Call": f"{call:.4f}", "Put": f"{put:.4f}", "What it measures": meaning}
            for name, call, put, meaning in rows
        ]
    ).set_index("Greek")


@st.cache_data(ttl=600, show_spinner=False)
def load_expiries(symbol):
    """Download the list of option expiry dates (remembered for 10 minutes)."""
    return list_expiries(symbol)


@st.cache_data(ttl=600, show_spinner=False)
def load_chain(symbol, expiry):
    """Download one option chain (remembered for 10 minutes)."""
    return fetch_chain(symbol, expiry)


def style_dark_axes(fig, ax, xlabel, ylabel):
    """Give a chart the dark look and the shared fonts used across the app."""
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=FONT_LABEL)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=FONT_LABEL)
    ax.tick_params(colors=TEXT, labelsize=FONT_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(True, color=MUTED, alpha=0.15)


def plot_smile(smile, forward, flat_vol):
    """Implied volatility for each strike, against the single volatility Black-Scholes assumes."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for option_type, color, label in (
        ("put", VIOLET, "Out-of-the-money puts"),
        ("call", BLUE, "Out-of-the-money calls"),
    ):
        part = smile[(smile["type"] == option_type) & ~smile["outlier"]]
        ax.plot(part["strike"], part["implied_vol"] * 100, "o-", color=color,
                markersize=4, linewidth=1.2, label=label)
    removed = smile[smile["outlier"]]
    if len(removed) > 0:
        ax.plot(removed["strike"], removed["implied_vol"] * 100, "x", color=ORANGE,
                markersize=7, markeredgewidth=1.5, linestyle="none",
                label="Removed as outliers")
    ax.axhline(flat_vol * 100, color=TEXT, linestyle="--", linewidth=1.5,
               label=f"One flat volatility: {flat_vol:.1%}")
    ax.axvline(forward, color=MUTED, linestyle=":", linewidth=1)
    ax.text(forward, 1.02, "Forward price", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=MUTED, fontsize=FONT_TICK)
    style_dark_axes(fig, ax, "Strike ($)", "Implied volatility (%)")
    pin_legend_below(ax)
    return fig


def plot_price_errors(errors):
    """How far a single flat volatility is from each market price."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    strikes = errors["strike"].to_numpy()
    width = np.diff(strikes).min() * 0.8 if len(strikes) > 1 else 1.0
    colors = [GREEN if value >= 0 else ORANGE for value in errors["error"]]
    ax.bar(strikes, errors["error"], width=width, color=colors)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    style_dark_axes(fig, ax, "Strike ($)", "Flat-volatility price minus market price ($)")
    return fig


# ---------- Header ----------
@st.dialog("How to use this app", width="large")
def show_help():
    """A pop-up with a quick tour of the app and the assumptions behind the model."""
    st.markdown("#### Quick tour")
    st.markdown(
        "1. **Option setup:** enter the asset price, strike, time to expiry, volatility and "
        "interest rate, or click a quick scenario. The call and put prices appear straight away.\n"
        "2. **Scenarios:** see the payoff at expiry, how your profit or loss changes as time "
        "passes, and how the price changes with the asset price and volatility.\n"
        "3. **Greeks:** see how sensitive the price is to each input, with a chart for each Greek.\n"
        "4. **Market data:** download a real option chain (or load a saved snapshot), work out "
        "the volatility each market price implies, and compare it with the single volatility "
        "Black-Scholes assumes."
    )
    st.markdown("#### What the model assumes")
    st.markdown(
        "- The option is **European**: it can only be exercised at expiry. Most US stock and ETF "
        "options, including SPY, are American-style, so on the Market data tab the numbers are "
        "approximate.\n"
        "- The asset pays **no dividends**. On the Market data tab, dividends are absorbed into "
        "the forward price, which is estimated from put-call parity.\n"
        "- **Volatility is constant** until expiry. Real markets disagree, which is exactly "
        "what the volatility smile on the Market data tab shows.\n"
        "- The **interest rate is constant**, and the asset price moves randomly with no jumps "
        "and no trading costs."
    )
    st.caption("This is a learning project, not financial advice.")


title_col, help_col = st.columns([5, 1], vertical_alignment="center")
with title_col:
    st.title("Black-Scholes Model vs Market")
    st.caption(
        "Does constant volatility hold up in real option prices? Explore how Black-Scholes "
        "prices a European call and put, then test it against market data. The model assumes no "
        "dividends and a constant volatility and interest rate; open How to use for details. "
        "For learning only, not financial advice."
    )
with help_col:
    if st.button("How to use", icon=":material/help:", type="primary", width="stretch"):
        show_help()


# ---------- Option setup (inputs) ----------
with st.expander("Option setup", expanded=True):
    input_cols = st.columns(5)
    current_price = input_cols[0].number_input(
        "Asset price", key="current_price", min_value=0.01, format="%g"
    )
    strike = input_cols[1].number_input(
        "Strike price", key="strike", min_value=0.01, format="%g"
    )
    time_to_maturity = input_cols[2].number_input(
        "Years to expiry", key="time_to_maturity", min_value=0.01, format="%g",
        help="Measured in years: 0.5 is six months, 0.25 is three months.",
    )
    volatility = input_cols[3].number_input(
        "Volatility (σ)", key="volatility", min_value=0.01, format="%g",
        help="Yearly, as a decimal: 0.20 means 20%.",
    )
    interest_rate = input_cols[4].number_input(
        "Risk-free rate", key="interest_rate", format="%g",
        help="Yearly, as a decimal: 0.05 means 5%.",
    )

    st.caption("Quick scenarios")
    preset_cols = st.columns(len(PRESETS))
    for col, (name, values) in zip(preset_cols, PRESETS.items()):
        is_active = all(st.session_state[key] == value for key, value in values.items())
        col.button(
            name,
            on_click=apply_preset,
            args=(values,),
            width="stretch",
            type="primary" if is_active else "secondary",
        )
    st.button(
        "Reset inputs to defaults",
        icon=":material/restart_alt:",
        help="Put all five inputs back to their starting values.",
        on_click=apply_preset,
        args=(DEFAULTS,),
    )

# ---------- Input warnings ----------
for message in input_warnings(time_to_maturity, volatility, interest_rate):
    st.warning(message)

# ---------- Results strip (visible above every tab) ----------
bs_model = BlackScholes(
    time_to_maturity=time_to_maturity,
    strike=strike,
    current_price=current_price,
    volatility=volatility,
    interest_rate=interest_rate,
)

years = f"{time_to_maturity:g} year" + ("" if time_to_maturity == 1 else "s")
st.write(
    f"Options expiring in {years}, with a \\${strike:,.2f} strike, "
    f"on an asset trading at \\${current_price:,.2f} "
    f"(assuming {volatility * 100:g}% volatility and a {interest_rate * 100:g}% risk-free rate)."
)


call_col, put_col = st.columns(2)
option_card(
    call_col,
    "Call option",
    "The right to BUY the asset at the strike price on the expiry date.",
    bs_model.call_price,
    moneyness("call", current_price, strike),
)
option_card(
    put_col,
    "Put option",
    "The right to SELL the asset at the strike price on the expiry date.",
    bs_model.put_price,
    moneyness("put", current_price, strike),
)


# ---------- Tabs ----------
tab_scenarios, tab_greeks, tab_market = st.tabs(["Scenarios", "Greeks", "Market data"])

with tab_scenarios:
    view = st.radio(
        "What do you want to see?",
        ["Payoff at expiry", "Profit / loss over time", "Price by market conditions"],
        horizontal=True,
    )

    if view == "Payoff at expiry":
        st.write("What is each option worth on expiry day, and how does that compare with today?")
        show_profit = st.toggle("Show profit / loss (subtracts the price you paid today)")

        y_limits = payoff_y_limits(bs_model)
        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Call option")
            fig_call_payoff = plot_payoff("call", bs_model, show_profit, y_limits)
            st.pyplot(fig_call_payoff)
            plt.close(fig_call_payoff)
        with right_col:
            st.subheader("Put option")
            fig_put_payoff = plot_payoff("put", bs_model, show_profit, y_limits)
            st.pyplot(fig_put_payoff)
            plt.close(fig_put_payoff)

        st.caption(
            "The solid line is what the option is worth on expiry day. The dashed line is what "
            "the model says it is worth today, and the gap between them is time value. "
            "(A deep in-the-money put can dip slightly below its expiry value, because the "
            "strike you would receive is paid later and is worth less today.) "
            "Profit / loss is per share and assumes you buy the option today at the price shown "
            "in the card above and hold it to expiry, ignoring fees."
        )

    elif view == "Profit / loss over time":
        st.write(
            "Buy the option today and see what you would make or lose later. Each cell is the "
            "profit or loss per share if the asset is at that price (across) with that many days "
            "left (down). The top row is today and the bottom row is expiry day."
        )
        pnl_left, pnl_right = st.columns(2)
        with pnl_left:
            st.markdown("**Call option**")
            paid_call = st.number_input(
                "Price paid per share (call)", min_value=0.0, value=round(bs_model.call_price, 2),
                step=0.01, format="%g",
            )
            fig_pnl_call = plot_pnl_heatmap("call", bs_model, paid_call)
            st.pyplot(fig_pnl_call)
            plt.close(fig_pnl_call)
        with pnl_right:
            st.markdown("**Put option**")
            paid_put = st.number_input(
                "Price paid per share (put)", min_value=0.0, value=round(bs_model.put_price, 2),
                step=0.01, format="%g",
            )
            fig_pnl_put = plot_pnl_heatmap("put", bs_model, paid_put)
            st.pyplot(fig_pnl_put)
            plt.close(fig_pnl_put)
        st.caption(
            "Green is profit and orange is loss. The price paid starts at today's model price, "
            "and you can change it to what you actually paid. This keeps volatility and the "
            "interest rate fixed at the values above, and ignores fees."
        )

    else:
        st.write(
            "Each cell shows the option price for one combination of spot price "
            "(x-axis) and volatility (y-axis), with the strike held fixed."
        )

        range_cols = st.columns(4)
        spot_min = range_cols[0].number_input(
            "Min spot price", min_value=0.01, value=max(current_price * 0.8, 0.01),
            step=0.01, format="%g",
        )
        spot_max = range_cols[1].number_input(
            "Max spot price", min_value=0.01, value=current_price * 1.2,
            step=0.01, format="%g",
        )
        vol_min = range_cols[2].number_input(
            "Min volatility", min_value=0.01, value=max(volatility * 0.5, 0.01),
            step=0.01, format="%g",
        )
        vol_max = range_cols[3].number_input(
            "Max volatility", min_value=0.01, value=max(volatility * 1.5, 0.02),
            step=0.01, format="%g",
        )

        if spot_min >= spot_max or vol_min >= vol_max:
            st.error("Each minimum must be smaller than its maximum.")
        else:
            spot_range = np.linspace(spot_min, spot_max, 10)
            vol_range = np.linspace(vol_min, vol_max, 10)
            call_prices, put_prices = compute_price_grids(
                time_to_maturity, strike, interest_rate, spot_range, vol_range
            )

            left_col, right_col = st.columns(2)

            with left_col:
                st.subheader("Call option")
                fig_call = plot_heatmap(call_prices, spot_range, vol_range)
                st.pyplot(fig_call)
                plt.close(fig_call)

            with right_col:
                st.subheader("Put option")
                fig_put = plot_heatmap(put_prices, spot_range, vol_range)
                st.pyplot(fig_put)
                plt.close(fig_put)

with tab_greeks:
    st.write(
        "The Greeks measure how sensitive each option's price is to one input changing "
        "while everything else stays the same."
    )
    st.table(greeks_table(bs_model))
    st.caption(
        "All values are per share, and one standard equity option contract usually covers "
        "100 shares. Vega and rho are per 1 percentage point; theta is per calendar day."
    )

    st.subheader("Reading your numbers")
    st.markdown(
        f"- **Delta:** if the asset rises \\$1, the call changes by about "
        f"{bs_model.call_delta:+.2f} dollars and the put by about {bs_model.put_delta:+.2f}.\n"
        f"- **Gamma:** each \\$1 move shifts delta itself by about {bs_model.gamma:.4f}, "
        f"so these sensitivities keep changing as the price moves.\n"
        f"- **Vega:** if volatility rises one percentage point, each option gains about "
        f"{bs_model.vega / 100:.2f} dollars.\n"
        f"- **Theta:** each day that passes, the call changes by about "
        f"{bs_model.call_theta / 365:+.4f} dollars and the put by about "
        f"{bs_model.put_theta / 365:+.4f}.\n"
        f"- **Rho:** if interest rates rise one percentage point, the call changes by about "
        f"{bs_model.call_rho / 100:+.2f} dollars and the put by about {bs_model.put_rho / 100:+.2f}."
    )

    st.subheader("Greek explorer")
    greek = st.selectbox("Choose a Greek", list(GREEKS))
    chart_col, notes_col = st.columns(2)
    with chart_col:
        fig_greek = plot_greek(greek, bs_model)
        st.pyplot(fig_greek)
        plt.close(fig_greek)
    with notes_col:
        st.markdown(f"**How to read {greek.lower()}**")
        st.write(GREEK_NOTES[greek])
        st.caption("The dots mark where your option is right now.")


with tab_market:
    st.write(
        "Black-Scholes assumes one constant volatility for every strike. Real option prices "
        "disagree. Here we work backwards from live option prices to the volatility each one "
        "implies, and see how far a single flat volatility is from the market."
    )

    ticker_col, load_col = st.columns([3, 1], vertical_alignment="bottom")
    symbol = ticker_col.text_input("Ticker", value="SPY").strip().upper()
    if load_col.button("Load expiries"):
        try:
            dates = load_expiries(symbol)
            st.session_state["market_expiries"] = {"symbol": symbol, "dates": dates}
            if not dates:
                st.error(f"No listed options found for {symbol}.")
        except ImportError:
            st.error("This tab needs the yfinance package. Install it with: pip install yfinance")
        except Exception as error:  # yfinance is unofficial and can fail in many ways
            st.error(f"Could not load option data for {symbol}: {error}")

    expiries = st.session_state.get("market_expiries")
    if expiries and expiries["dates"]:
        today = date.today()
        usable = [d for d in expiries["dates"] if (date.fromisoformat(d) - today).days >= 3]
        if not usable:
            st.warning("Every listed expiry is less than 3 days away, which is too close to use.")
        else:
            expiry_col, basis_col = st.columns(2)
            # Start on the first expiry at least 30 days away, where quotes are usually richest.
            default = next(
                (i for i, d in enumerate(usable) if (date.fromisoformat(d) - today).days >= 30),
                len(usable) - 1,
            )
            expiry = expiry_col.selectbox("Expiry", usable, index=default)
            basis_label = basis_col.radio(
                "Option price to use",
                ["Bid/ask midpoint", "Last traded price"],
                horizontal=True,
                help="The midpoint is better, but Yahoo often shows no bids and asks when the "
                "market is closed. Then use the last traded price.",
            )
            if st.button("Build smile"):
                try:
                    with st.spinner("Downloading the option chain..."):
                        spot, calls, puts = load_chain(expiries["symbol"], expiry)
                    days = (date.fromisoformat(expiry) - today).days
                    smile, forward = smile_from_chain(
                        calls, puts, spot, days / 365, interest_rate,
                        "mid" if basis_label == "Bid/ask midpoint" else "last",
                    )
                    st.session_state["market_smile"] = {
                        "symbol": expiries["symbol"], "expiry": expiry, "days": days,
                        "rate": interest_rate, "spot": spot, "forward": forward,
                        "smile": smile, "basis": basis_label,
                        "downloaded": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }
                except ImportError:
                    st.error("This tab needs the yfinance package. Install it with: pip install yfinance")
                except Exception as error:
                    st.error(f"Could not build the smile: {error}. You can load a saved snapshot below instead.")

    with st.expander("No live data? Load a saved snapshot"):
        st.write(
            "A snapshot is a smile you downloaded earlier, with its date, prices and interest "
            "rate stored in the file. It works offline, after the market has closed, and if "
            "Yahoo Finance is unavailable."
        )
        example = Path(__file__).parent / "data" / "snapshot_SPY_2026-12-31.csv"
        example_col, upload_col = st.columns(2)
        with example_col:
            if example.exists() and st.button("Load the bundled SPY example"):
                st.session_state["market_smile"] = snapshot_from_csv(example)
        with upload_col:
            uploaded = st.file_uploader("Or choose a snapshot CSV", type="csv")
            if uploaded is not None and st.button("Load this file"):
                try:
                    st.session_state["market_smile"] = snapshot_from_csv(uploaded)
                except ValueError as error:
                    st.error(str(error))

    result = st.session_state.get("market_smile")
    if result:
        all_points = result["smile"]
        smile = all_points[~all_points["outlier"]].reset_index(drop=True)  # outliers set aside
        if len(smile) < 5:
            st.warning(
                f"Only {len(smile)} usable quotes were found, which is too few for a smile. "
                "If the market is closed, try the last traded price, or pick another expiry."
            )
        else:
            flat_vol = float(np.interp(result["forward"], smile["strike"], smile["implied_vol"]))
            errors = flat_vol_price_errors(
                smile, result["forward"], flat_vol, result["days"] / 365, result["rate"]
            )

            metric_cols = st.columns(4)
            metric_cols[0].metric("Asset price", f"${result['spot']:,.2f}")
            metric_cols[1].metric("Forward price", f"${result['forward']:,.2f}")
            metric_cols[2].metric("Days to expiry", result["days"])
            metric_cols[3].metric("At-the-money volatility", f"{flat_vol:.1%}")

            if result["basis"] == "Last traded price":
                st.warning(
                    "These use last traded prices, which come from different moments of the day, "
                    "so neighbouring strikes can disagree and the chart is noisier. The forward "
                    "price and at-the-money volatility shift too. When the market is open, the "
                    "bid/ask midpoint is cleaner."
                )

            smile_col, error_col = st.columns(2)
            with smile_col:
                st.subheader("Implied volatility by strike")
                fig_smile = plot_smile(all_points, result["forward"], flat_vol)
                st.pyplot(fig_smile)
                plt.close(fig_smile)
            with error_col:
                st.subheader("What one flat volatility gets wrong")
                fig_errors = plot_price_errors(errors)
                st.pyplot(fig_errors)
                plt.close(fig_errors)

            st.caption(
                f"{result['symbol']}, expiry {result['expiry']}, downloaded {result['downloaded']}, "
                f"using the {result['basis'].lower()}. Options priced under \\$0.10 are left out "
                f"(a one-cent price error would swamp their volatility), and "
                f"{int(all_points['outlier'].sum())} quote(s) far from their neighbours were set aside "
                "(orange crosses on the left chart). The right chart prices every option with the "
                "at-the-money volatility; green bars mean that model price is too high and orange "
                "means too low."
            )
            st.download_button(
                "Download this snapshot as CSV",
                snapshot_to_csv(result),
                file_name=f"snapshot_{result['symbol']}_{result['expiry']}.csv",
                mime="text/csv",
            )

    st.caption(
        "Implied volatility is the volatility that makes Black-Scholes match a market price, found "
        "with a numerical solver. Only out-of-the-money options are used, and the forward price is "
        "estimated from put-call parity, which also absorbs dividends. Equity and ETF options are "
        "usually American-style, which Black-Scholes ignores, so treat the numbers as approximate. "
        "The risk-free rate comes from the setup panel at the top. Yahoo Finance data can be "
        "delayed or incomplete."
    )


# ---------- Footer ----------
st.markdown("---")
st.caption(
    "This is a learning project. Nothing here is financial advice, and Black-Scholes "
    "prices are model outputs, not recommendations to trade."
)
LINKEDIN_URL = "https://www.linkedin.com/in/rohangimadhvani/"
linkedin_icon = Path(__file__).parent / "assets" / "linkedin.png"
if linkedin_icon.exists():
    icon_data = base64.b64encode(linkedin_icon.read_bytes()).decode()
    st.markdown(
        f'<a href="{LINKEDIN_URL}" target="_blank" style="text-decoration: none; color: inherit;">'
        f'<img src="data:image/png;base64,{icon_data}" width="22" height="22" '
        'style="vertical-align: middle; margin-right: 10px;">'
        "Created by Rohangi Madhvani</a>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(f"Created by Rohangi Madhvani · [LinkedIn]({LINKEDIN_URL})")