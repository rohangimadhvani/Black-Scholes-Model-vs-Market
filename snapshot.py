"""Save and load a volatility-smile snapshot as one self-contained CSV file.

Every row repeats the snapshot's details (symbol, expiry, spot, forward, days, rate, price
basis and download time), so a single flat file holds everything needed to redraw the smile
without downloading anything.
"""

import numpy as np
import pandas as pd

SMILE_COLUMNS = ["strike", "type", "price", "implied_vol", "outlier"]
META_COLUMNS = ["symbol", "expiry", "spot", "forward", "days", "rate", "basis", "downloaded"]


def snapshot_to_csv(result):
    """Turn a snapshot dict (the app's `market_smile` entry) into CSV text."""
    table = result["smile"][SMILE_COLUMNS].copy()
    for column in META_COLUMNS:
        table[column] = result[column]
    return table.to_csv(index=False)


def snapshot_from_csv(source):
    """Read a snapshot saved by `snapshot_to_csv`. `source` is a file path or file object.

    Raises ValueError with a plain-English message if the file is not a usable snapshot.
    """
    try:
        table = pd.read_csv(source)
    except Exception as error:
        raise ValueError(f"That file could not be read as a CSV ({error}).") from error

    missing = [c for c in SMILE_COLUMNS + META_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(
            "This is not a snapshot file: it is missing the column(s) "
            + ", ".join(missing)
            + ". Smile files saved by older versions of the app only hold the chart data; "
            "download a new one from the Market data tab."
        )
    if len(table) == 0:
        raise ValueError("The snapshot file has no rows.")

    for column in META_COLUMNS:
        if table[column].nunique(dropna=False) != 1:
            raise ValueError(f"The snapshot is inconsistent: '{column}' has more than one value.")
    first = table.iloc[0]

    try:
        result = {
            "symbol": str(first["symbol"]),
            "expiry": str(first["expiry"]),
            "spot": float(first["spot"]),
            "forward": float(first["forward"]),
            "days": int(first["days"]),
            "rate": float(first["rate"]),
            "basis": str(first["basis"]),
            "downloaded": str(first["downloaded"]),
        }
    except (TypeError, ValueError) as error:
        raise ValueError(f"The snapshot has a value that is not a number ({error}).") from error

    if not (result["spot"] > 0 and result["forward"] > 0 and result["days"] > 0):
        raise ValueError("The snapshot's spot, forward and days must all be positive.")
    if not np.isfinite(result["rate"]):
        raise ValueError("The snapshot's interest rate is not a number.")

    smile = table[SMILE_COLUMNS].copy()
    smile["outlier"] = smile["outlier"].astype(str).str.lower().eq("true")
    smile = smile.sort_values("strike").reset_index(drop=True)
    if not (smile["implied_vol"].between(0, 5).all() and smile["type"].isin(["put", "call"]).all()):
        raise ValueError("The snapshot has implied volatilities or option types that make no sense.")
    result["smile"] = smile
    return result