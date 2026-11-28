"""Recent news per asset from Exa (exa.com), scored with the same sentiment model."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import pandas as pd

from .sentiment import score_texts

log = logging.getLogger(__name__)


def fetch_news(assets: list[dict], cutoff: datetime, per_asset: int = 8) -> pd.DataFrame:
    key = os.getenv("EXA_API_KEY")
    cols = ["ticker", "ts_utc", "title", "url", "snippet", "news_sentiment"]
    if not key:
        log.warning("EXA_API_KEY not set: news sentiment skipped")
        return pd.DataFrame(columns=cols)
    from exa_py import Exa
    exa = Exa(api_key=key)
    rows = []
    for a in assets:
        q = f'{a["name"]} ({a["ticker"]}) stock news'
        try:
            res = exa.search_and_contents(
                q, num_results=per_asset, type="auto", category="news",
                start_published_date=cutoff.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                text={"max_characters": 1200})
        except Exception as e:
            log.warning("Exa failed for %s: %s", a["ticker"], e)
            continue
        for r in res.results:
            ts = pd.to_datetime(getattr(r, "published_date", None) or datetime.now(timezone.utc), utc=True)
            rows.append({"ticker": a["ticker"], "ts_utc": ts, "title": r.title or "",
                         "url": r.url, "snippet": (r.text or "")[:1200]})
    df = pd.DataFrame(rows, columns=cols[:-1])
    if df.empty:
        out = pd.DataFrame(columns=cols)
        out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
        return out
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["news_sentiment"] = score_texts((df["title"] + ". " + df["snippet"]).tolist())
    return df
