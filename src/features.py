"""Align posts to price bars (UTC) and build per-ticker daily features."""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CLOSE_LOCAL = {"HKEX": (16, 0), "KRX": (15, 30)}
SOCIAL_COLS = ["mentions", "sent_mean", "sent_weighted", "bull_ratio", "engagement", "n_sources", "news_sent"]


def session_closes(bars: pd.DataFrame, exchange: str, tz: str) -> pd.Series:
    """UTC timestamp of each session's close, indexed by session date."""
    h, m = CLOSE_LOCAL[exchange]
    z = ZoneInfo(tz)
    dates = [pd.Timestamp(i.tz_convert(z).date()) for i in bars.index]
    closes = [pd.Timestamp(d.year, d.month, d.day, h, m, tzinfo=z).tz_convert("UTC") for d in dates]
    return pd.Series(closes, index=pd.DatetimeIndex(dates, name="session"))


def engagement_weight(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    raw = (df["likes"].clip(lower=0).fillna(0) + df["comments"].fillna(0) + df["reposts"].fillna(0) * 2
           + df["views"].fillna(0) / 100 + df["author_followers"].fillna(0) / 1000)
    return 1 + np.log1p(raw)


def _align_to_sessions(ts_series: pd.Series, edges_ns: np.ndarray, index: pd.DatetimeIndex) -> tuple[np.ndarray, list]:
    ts_ns = pd.to_datetime(ts_series, utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(edges_ns, ts_ns, side="left")
    mask = idx < len(edges_ns)
    return mask, [index[i] for i in idx[mask]]


def build_daily(posts: pd.DataFrame, news: pd.DataFrame, bars: dict, exchanges: dict) -> pd.DataFrame:
    rows = []
    for ex, cfg in exchanges.items():
        for a in cfg["assets"]:
            t = a["ticker"]
            if t not in bars or bars[t].empty:
                continue
            b = bars[t].copy()
            closes = session_closes(b, ex, cfg["timezone"])
            b.index = closes.index
            b["close_utc"] = closes
            b["ret_1"] = b["Close"].pct_change()
            b["ret_3"] = b["Close"].pct_change(3)
            b["vol_5"] = b["ret_1"].rolling(5).std()
            b["target_ret"] = b["Close"].shift(-1) / b["Close"] - 1
            b["next_close"] = b["Close"].shift(-1)

            edges_ns = pd.to_datetime(b["close_utc"], utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
            # bucket each post into the first session close at/after it (UTC alignment)
            if not posts.empty:
                p = posts[posts["ticker"] == t].copy()
                if not p.empty:
                    mask, sess = _align_to_sessions(p["ts_utc"], edges_ns, b.index)
                    p = p.loc[mask].copy()
                    if not p.empty:
                        p["session"] = sess
                        p["w"] = engagement_weight(p)
                        p["sw"] = p["sentiment"] * p["w"]
                        p["pos"] = (p["sentiment"] > 0).astype(int)
                        p["nz"] = (p["sentiment"] != 0).astype(int)
                        g = p.groupby("session")
                        agg = pd.DataFrame({
                            "mentions": g.size(),
                            "sent_mean": g["sentiment"].mean(),
                            "sent_weighted": g["sw"].sum() / g["w"].sum().replace(0, np.nan),
                            "bull_ratio": g["pos"].sum() / g["nz"].sum().clip(lower=1),
                            "engagement": g["w"].sum(),
                            "n_sources": g["source"].nunique(),
                        })
                        b = b.join(agg)
            if not news.empty:
                n = news[news["ticker"] == t].copy()
                if not n.empty:
                    mask, sess = _align_to_sessions(n["ts_utc"], edges_ns, b.index)
                    n = n.loc[mask].copy()
                    if not n.empty:
                        n["session"] = sess
                        b = b.join(n.groupby("session")["news_sentiment"].mean().rename("news_sent"))
            b["exchange"], b["ticker"], b["name"] = ex, t, a["name"]
            rows.append(b.reset_index())
    if not rows:
        return pd.DataFrame(columns=["session", "Open", "High", "Low", "Close", "Volume", "close_utc",
                                     "ret_1", "ret_3", "vol_5", "target_ret", "next_close",
                                     "exchange", "ticker", "name", *SOCIAL_COLS, "mentions_z"])
    df = pd.concat(rows, ignore_index=True)
    for c in SOCIAL_COLS:
        if c not in df:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)
    df["mentions_z"] = df.groupby("ticker")["mentions"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9)
    ).fillna(0.0)
    return df
