"""HengSeng / KRX social-sentiment price-prediction agent.

    python -m src.pipeline              # Apify (needs APIFY_TOKEN) + Exa (EXA_API_KEY)
    python -m src.pipeline --direct     # no Apify token: same sources over plain HTTP (dev mode)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import yaml
from dotenv import load_dotenv

from . import features, model, news_exa, prices, report, social_ingest
from .sentiment import score_texts

log = logging.getLogger("agent")


def direction_and_position(sent: float, pred_ret: float, price: float, sr: dict) -> tuple[str, str]:
    direction = "BULLISH" if sent > 0.05 else "BEARISH" if sent < -0.05 else "NEUTRAL"
    if pred_ret > 0.003 and sent > 0:
        return direction, f"LONG, stop {sr['swing_support']:,.2f}, target {sr['R1']:,.2f}"
    if pred_ret < -0.003 and sent < 0:
        return direction, f"SHORT, stop {sr['swing_resistance']:,.2f}, target {sr['S1']:,.2f}"
    return direction, "FLAT (signals disagree or too weak)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="output")
    ap.add_argument("--direct", action="store_true", help="skip Apify, scrape directly (development)")
    args = ap.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    os.makedirs(args.out, exist_ok=True)
    ex_cfg = cfg["exchanges"]
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=cfg["lookback_days"])
    max_pages = max(1, cfg["max_posts_per_source"] // 20)

    # 1. social ingestion
    token = os.getenv("APIFY_TOKEN")
    if token and not args.direct:
        posts, runs = social_ingest.ingest_apify(token, ex_cfg, cutoff, max_pages)
    else:
        log.warning("Running in direct mode (no Apify)")
        posts, runs = social_ingest.ingest_direct(ex_cfg, cutoff, max_pages)
    json.dump(runs, open(f"{args.out}/apify_runs.json", "w"), indent=2)
    log.info("posts: %d", len(posts))
    posts["sentiment"] = score_texts(posts["text"].fillna("").tolist()) if not posts.empty else pd.Series(dtype=float)
    posts["w"] = features.engagement_weight(posts) if not posts.empty else pd.Series(dtype=float)

    # 2. news (Exa)
    assets = [a for c in ex_cfg.values() for a in c["assets"]]
    news = news_exa.fetch_news(assets, cutoff)

    # 3. prices + features
    bars = prices.daily_bars([a["ticker"] for a in assets], cfg["price_history_days"])
    daily = features.build_daily(posts, news, bars, ex_cfg)
    social_start = pd.Timestamp((cutoff - timedelta(days=1)).date())

    # 4. model: walk-forward OOS + n+1 forecast
    oos, metrics = model.walk_forward(daily, social_start)
    fc = model.forecast_next(daily, social_start)

    # 5. per-ticker extraction
    rows = []
    for a_ex, c in ex_cfg.items():
        for a in c["assets"]:
            t = a["ticker"]
            if t not in bars or bars[t].empty or fc.empty:
                continue
            fc_t = fc[fc.ticker == t]
            if fc_t.empty:
                continue
            p = posts[posts.ticker == t] if not posts.empty else posts
            n = news[news.ticker == t] if not news.empty else news
            sr = prices.support_resistance(bars[t])
            f = fc_t.iloc[0]
            w_sum = float(p.w.sum()) if len(p) else 0.0
            sent = float((p.sentiment * p.w).sum() / w_sum) if w_sum > 0 else 0.0
            news_sent = float(n.news_sentiment.mean()) if len(n) else 0.0
            direction, position = direction_and_position(sent, float(f.pred_ret), float(f.Close), sr)
            rows.append({"exchange": a_ex, "ticker": t, "name": a["name"], "name_short": a["name"][:18],
                         "price": round(float(bars[t].Close.iloc[-1]), 2), "mentions": int(len(p)),
                         "mentions_by_source": p.source.value_counts().to_dict() if len(p) else {},
                         "sentiment": round(sent, 3), "news_sent": round(news_sent, 3), "news_count": int(len(n)),
                         "direction": direction, "position": position, **sr,
                         "pred_ret": round(float(f.pred_ret), 5), "pred_close": round(float(f.pred_close), 2),
                         "forecast_for": "next session after " + str(f.session.date())})
    summary_cols = ["exchange", "ticker", "name", "name_short", "price", "mentions", "mentions_by_source",
                    "sentiment", "news_sent", "news_count", "direction", "position", "pivot", "R1", "S1", "R2", "S2",
                    "swing_resistance", "swing_support", "pred_ret", "pred_close", "forecast_for"]
    summary = (pd.DataFrame(rows).sort_values(["exchange", "mentions", "sentiment"], ascending=[True, False, False])
               if rows else pd.DataFrame(columns=summary_cols))

    # 6. outputs
    posts.to_csv(f"{args.out}/social_posts.csv", index=False)
    news.to_csv(f"{args.out}/news.csv", index=False)
    daily.to_csv(f"{args.out}/daily_features.csv", index=False)
    oos.to_csv(f"{args.out}/oos_predictions.csv", index=False)
    metrics.to_csv(f"{args.out}/validation_metrics.csv", index=False)
    summary.drop(columns=["name_short"]).to_json(f"{args.out}/ticker_summary.json", orient="records", indent=2, force_ascii=False)
    meta = {"generated": now.strftime("%Y-%m-%d %H:%M"), "window": f"{cutoff:%Y-%m-%d} to {now:%Y-%m-%d}",
            "sources": ", ".join(sorted(posts.source.unique())) + (", exa news" if len(news) else ""),
            "coefs": fc.attrs.get("coefs", {})}
    report.build_report(summary, daily, oos, metrics, posts, news, meta, f"{args.out}/report.html")
    print(summary[["exchange", "ticker", "price", "mentions", "sentiment", "direction", "pred_close", "position"]].to_string(index=False))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
