# Options Lab

An interactive Black-Scholes dashboard built with Streamlit. It prices European options, shows how the price and the Greeks respond to each input, and tests the model's central assumption against real market data.

**Live app:** _link added after deployment_

![Market data tab: the volatility smile for SPY](docs/market-data.png)

## What it does

**Scenarios.** Enter an option (asset price, strike, time to expiry, volatility, interest rate) and see:
- the payoff at expiry, and your profit or loss as time passes;
- price heatmaps across asset prices and volatilities.

**Greeks.** Delta, gamma, vega, theta and rho in a table, with a chart and a plain-English note for each.

**Market data.** Downloads a real option chain (via Yahoo Finance), works backwards to the volatility each market price implies, and compares it with the single flat volatility Black-Scholes assumes. A saved SPY snapshot is included, so this tab also works offline.

![Scenarios tab](docs/scenarios.png)

## Main finding

Black-Scholes assumes one constant volatility. On a real SPY option chain, the implied volatility ran from about 41% at strikes 20% below the forward price to about 15% at strikes 10% above it. Pricing every option with one flat volatility misprices individual options by up to about $3 a share. The full write-up, with the data, method and limits, is in [FINDINGS.md](FINDINGS.md).

## Run it locally

Requires Python 3.10 or newer.

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Tests

```bash
pip install pytest
python3 -m pytest -q
```

The tests check:
- the prices against an independent numerical integration and against put-call parity;
- every Greek against a finite-difference estimate of the derivative;
- no-arbitrage bounds, and convergence to the payoff at expiry;
- the implied-volatility solver, the forward-price estimate and the data-cleaning rules, using synthetic option chains with known answers;
- saving and loading of market snapshots.

## How it is organised

| File | Role |
|---|---|
| `blackscholes.py` | Black-Scholes prices and Greeks |
| `analysis.py` | Profit-and-loss grid, implied volatility, forward price, smile building, data cleaning |
| `market_data.py` | Downloads option chains from Yahoo Finance |
| `snapshot.py` | Saves and loads a smile snapshot as one CSV file |
| `streamlit_app.py` | The dashboard |
| `data/` | A saved SPY snapshot, and an older raw run used in a regression test |
| `test_*.py` | Tests |

## Limitations

- **European options only.** Black-Scholes assumes an option can only be exercised at expiry. US stock and ETF options, including SPY, are American-style, so the Market data numbers are approximate.
- **No dividends** in the pricing model. On the Market data tab, dividends are absorbed into the forward price, which is estimated from put-call parity.
- **Constant volatility and interest rate**, no jumps and no trading costs. The Market data tab shows how far real prices are from that.
- **Data quality.** Yahoo Finance is an unofficial source and can be delayed, incomplete or rate-limited. Cheap options (under $0.10) are excluded and clearly off-trend quotes are flagged.
- **The interest rate is entered by hand** (default 5%).

This is a learning project, not financial advice.

## Author

Rohangi Madhvani, [LinkedIn](https://www.linkedin.com/in/rohangimadhvani/)
