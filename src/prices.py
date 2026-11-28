"""Daily price bars (yfinance) + support / resistance levels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf


def daily_bars(tickers: list[str], days: int) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        df = yf.Ticker(t).history(period=f"{days}d", interval="1d", auto_adjust=False)
        if df.empty:
            continue
        df.index = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
        out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
    return out


def support_resistance(df: pd.DataFrame, window: int = 3, lookback: int = 60) -> dict:
    """Classic floor pivots (last session) + nearest swing-low support / swing-high
    resistance from fractal pivots over the lookback window."""
    d = df.tail(lookback)
    last = d.iloc[-1]
    p = (last.High + last.Low + last.Close) / 3
    piv = {"pivot": p, "R1": 2 * p - last.Low, "S1": 2 * p - last.High,
           "R2": p + (last.High - last.Low), "S2": p - (last.High - last.Low)}
    hi, lo = d["High"].values, d["Low"].values
    swing_h = [hi[i] for i in range(window, len(d) - window) if hi[i] == hi[i - window:i + window + 1].max()]
    swing_l = [lo[i] for i in range(window, len(d) - window) if lo[i] == lo[i - window:i + window + 1].min()]
    c = last.Close
    res = [h for h in swing_h if h > c]
    sup = [l for l in swing_l if l < c]
    piv["swing_resistance"] = min(res) if res else float(d["High"].max())
    piv["swing_support"] = max(sup) if sup else float(d["Low"].min())
    return {k: float(np.round(v, 2)) for k, v in piv.items()}
