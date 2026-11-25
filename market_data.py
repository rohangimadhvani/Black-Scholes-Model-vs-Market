"""Download option data from Yahoo Finance through the yfinance package.

This is the only file that needs an internet connection and the yfinance package. It imports
yfinance only when a function is called, so the rest of the app works without it installed.
"""

CHAIN_COLUMNS = ["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]


def list_expiries(symbol):
    """Return the available option expiry dates (as YYYY-MM-DD text) for a ticker."""
    import yfinance as yf

    return list(yf.Ticker(symbol).options)


def fetch_chain(symbol, expiry):
    """Return (spot, calls, puts) for one ticker and one expiry date."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    spot = float(ticker.history(period="5d")["Close"].dropna().iloc[-1])
    chain = ticker.option_chain(expiry)
    return spot, chain.calls[CHAIN_COLUMNS].copy(), chain.puts[CHAIN_COLUMNS].copy()