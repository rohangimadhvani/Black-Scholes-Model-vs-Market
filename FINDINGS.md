# What the SPY volatility smile shows

**Question:** Black-Scholes assumes one constant volatility for an asset. Do real option prices agree?

**Short answer:** No. When I work backwards from real SPY option prices, the volatility the market implies depends strongly on the strike, and pricing every option with a single flat volatility gets individual options wrong by up to about $3 a share.

## The data

- SPY options expiring 31 December 2026 (32 days away), downloaded from Yahoo Finance on 29 November 2026. The US market was closed at the time, so these are the last quotes of the previous session. The raw snapshot is saved in `data/snapshot_SPY_2026-12-31.csv` and loads in the app's Market data tab.
- Prices are the midpoint of the bid and ask. 250 strikes from 460 to 809 (169 puts, 81 calls). Options priced under $0.10 were left out, and no remaining quote was flagged as an outlier.
- Interest rate: 5%, the app's default. The 3-month Treasury yield was about 4.4% on 24 November, so this is a little high. It barely changes the smile, because the forward price comes from the market, not the rate.

## Method

1. **Forward price.** Estimated from put-call parity using the strikes where the call and put prices are closest. This also absorbs dividends.
2. **Implied volatility.** For each out-of-the-money option (puts below the forward, calls above), find the volatility that makes Black-Scholes reproduce the market price, using a numerical root-finder (Brent's method).
3. **Flat-volatility comparison.** Take the at-the-money volatility (20.1%), price every option with it, and compare with the market price.

## Finding 1: the volatility depends on the strike (a "skew")

| Strike (% of forward price) | Implied volatility |
|---|---|
| 80% (about $583) | 41.1% |
| 90% (about $656) | 29.8% |
| 100% (at the money) | 20.1% |
| 105% (about $765) | 15.4% |
| 110% (about $802) | 14.7% |

![Implied volatility of SPY options by strike, falling from about 64% at low strikes to about 14-15% at high strikes, against a flat dashed line at 20.1%](docs/findings-smile.png)

If constant volatility held, this would be a flat line. Instead, low-strike puts (the ones that pay out if SPY falls sharply) are priced with far higher volatility than high-strike calls. The curve is smooth, and the put and call sides meet at the forward price with almost no gap (20.2% against 20.1%).

## Finding 2: what ignoring the skew costs

Pricing everything at one flat 20.1% volatility gives these errors, in dollars per share (an option contract covers 100 shares):

- The 675 put trades at **$5.10**. The flat-volatility model says **$1.93**: the market pays about 2.6 times as much.
- The 770 call trades at **$1.74**. The flat-volatility model says **$4.26**: the model is about 2.4 times too high.
- The largest errors are **-$3.18** (679 put) and **+$2.66** (763 call). At the money the error is zero by construction.

![Bar chart of flat-volatility price minus market price for each SPY option: negative for puts, up to -$3.18, and positive for calls, up to +$2.66](docs/findings-errors.png)

## Finding 3: the forward price reveals a dividend

The forward price is $728.81, against a spot of $728.32. Earning only the 5% interest rate would put it near $731.5, about $2.7 higher (about $2.3 at a 4.36% rate). That gap is a little larger than one quarterly SPY dividend (the last four were $1.80 to $1.99 per share, per Yahoo Finance), and the December ex-dividend date has fallen on the third Friday of the month (19 December in 2025, so likely 18 December 2026, which I have not confirmed), inside this option's life. The remainder could come from the early-exercise premium of American puts and from the rate and price noise in the estimate. This is why the forward is estimated from the market and not taken from spot and interest alone: a model with no dividends and the spot price would shift the whole curve.

## How to read this, and its limits

- **The usual explanation** for the skew is that investors pay extra for protection against sharp falls, and that real market drops are larger and more sudden than the bell-curve assumption in Black-Scholes. This project shows the skew exists. It does not test that explanation.
- **SPY options are American-style** (they can be exercised early). Black-Scholes assumes European, so all numbers are approximate. Early exercise matters most for puts, and could account for part of the forward-price gap above.
- **One snapshot, one expiry.** A different day or expiry would give a different curve. I have not yet checked how stable the shape is.
- **Cheap options are excluded** (under $0.10), because a one-cent rounding error would swamp their implied volatility.
- Data comes from an unofficial Yahoo Finance feed and can be delayed or incomplete.

## Reproduce it

Run the app (`streamlit run streamlit_app.py`), open the Market data tab, and click "Load the bundled SPY example". Or build a live smile for any ticker. The tests (`python3 -m pytest -q`) check the pricing, Greeks, implied-volatility solver, forward estimate and data-cleaning rules.
