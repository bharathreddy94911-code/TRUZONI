"""Visual HTML report: tickers ranked by social mentions / sentiment per exchange."""
from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def _bar(summary: pd.DataFrame, ex: str) -> str:
    s = summary[summary.exchange == ex]
    if s.empty:
        return ""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    colors = ["#16a34a" if v > 0.05 else "#dc2626" if v < -0.05 else "#9ca3af" for v in s.sentiment]
    ax.barh(s.name_short[::-1], s.mentions[::-1], color=colors[::-1])
    for i, (m, v) in enumerate(zip(s.mentions[::-1], s.sentiment[::-1])):
        ax.text(m, i, f"  {m:,}  ({v:+.2f})", va="center", fontsize=8)
    ax.set_title(f"{ex}: social mentions, last 10 days (colour = sentiment)")
    ax.spines[["top", "right"]].set_visible(False)
    return _img(fig)


def _exchange_daily_chart(daily: pd.DataFrame, ex: str, days: int = 10) -> str:
    d = daily[daily["exchange"] == ex].copy()
    if d.empty:
        return ""
    d["session"] = pd.to_datetime(d["session"])
    last_sessions = sorted(d["session"].unique())[-days:]
    d = d[d["session"].isin(last_sessions)]
    if d.empty:
        return ""
    d["sw"] = d["sent_weighted"] * d["mentions"]
    g = d.groupby("session", as_index=False).agg(mentions=("mentions", "sum"), sw=("sw", "sum"))
    g["sentiment"] = g.apply(lambda r: r["sw"] / r["mentions"] if r["mentions"] > 0 else 0.0, axis=1)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bar_colors = ["#16a34a" if v > 0.05 else "#dc2626" if v < -0.05 else "#9ca3af" for v in g["sentiment"]]
    ax.bar(g["session"], g["mentions"], color=bar_colors, alpha=0.45, width=0.65, label="Mentions")
    ax.set_ylabel("Daily mentions", fontsize=8)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top"]].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(g["session"], g["sentiment"], color="#111827", marker="o", ms=4, lw=1.6, label="Weighted sentiment")
    ax2.axhline(0, color="#9ca3af", ls="--", lw=0.8)
    ax2.set_ylim(-1, 1)
    ax2.set_ylabel("Sentiment", fontsize=8)
    ax2.tick_params(axis="y", labelsize=8)
    ax2.spines[["top"]].set_visible(False)
    ax.set_title(f"{ex}: 10-day daily mentions & sentiment")
    return _img(fig)


def _exchange_summary_line(s: pd.DataFrame) -> str:
    if s.empty:
        return ""
    bull = s.loc[s["sentiment"].idxmax()]
    bear = s.loc[s["sentiment"].idxmin()]
    top_m = s.loc[s["mentions"].idxmax()]
    return (
        "<p class='summary-line'>"
        f"<strong>Most bullish:</strong> {bull.ticker} ({html.escape(str(bull.name_short))}, {bull.sentiment:+.2f}) &middot; "
        f"<strong>Most bearish:</strong> {bear.ticker} ({html.escape(str(bear.name_short))}, {bear.sentiment:+.2f}) &middot; "
        f"<strong>Most mentioned:</strong> {top_m.ticker} ({html.escape(str(top_m.name_short))}, {top_m.mentions:,})"
        "</p>"
    )


def _sent_vs_price(daily: pd.DataFrame, ticker: str, name: str, sr: dict) -> str:
    d = daily[daily.ticker == ticker].tail(15).copy()
    if d.empty:
        return ""
    d["session"] = pd.to_datetime(d["session"])
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(d.session, d.Close, color="#111827", lw=1.6, label="Close")
    for k, c in [("swing_support", "#16a34a"), ("swing_resistance", "#dc2626")]:
        ax.axhline(sr[k], color=c, ls="--", lw=0.9)
    ax2 = ax.twinx()
    ax2.bar(d.session, d.sent_weighted, color=["#16a34a" if v > 0 else "#dc2626" for v in d.sent_weighted],
            alpha=0.35, width=0.7)
    ax2.set_ylim(-1, 1)
    ax.set_title(f"{name}: price vs weighted sentiment", fontsize=9)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=7)
    ax2.tick_params(axis="y", labelsize=7)
    return _img(fig)


def _oos_chart(oos: pd.DataFrame) -> str:
    if oos.empty:
        return "<p>Not enough sessions for out-of-sample evaluation.</p>"
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(100 * oos.target_ret, 100 * oos.pred_sentiment, s=18, c="#2563eb", label="price+sentiment")
    ax.scatter(100 * oos.target_ret, 100 * oos.pred_price_only, s=12, c="#f59e0b", alpha=0.6, label="price only")
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.axvline(0, color="#9ca3af", lw=0.8)
    ax.set_xlabel("actual next-session return %")
    ax.set_ylabel("predicted %")
    ax.set_title("Walk-forward out-of-sample predictions")
    ax.legend(fontsize=8)
    return _img(fig)


def build_report(summary: pd.DataFrame, daily: pd.DataFrame, oos: pd.DataFrame, metrics: pd.DataFrame,
                 posts: pd.DataFrame, news: pd.DataFrame, meta: dict, path: str) -> None:
    css = """body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1150px;margin:24px auto;color:#111827}
    table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 18px}th,td{border-bottom:1px solid #e5e7eb;padding:6px 8px;text-align:left}
    th{background:#f9fafb}.bull{color:#16a34a;font-weight:600}.bear{color:#dc2626;font-weight:600}.flat{color:#6b7280}
    .grid{display:flex;flex-wrap:wrap;gap:8px}.muted{color:#6b7280;font-size:12px}
    .summary-line{background:#f9fafb;border-left:3px solid #111827;padding:8px 12px;font-size:13px;margin:8px 0}
    h2{margin-top:34px;border-bottom:2px solid #111827}"""
    out = [f"<html><head><meta charset='utf-8'><title>HengSeng Sentiment Agent</title><style>{css}</style></head><body>",
           "<h1>Social Sentiment Price Prediction Agent</h1>",
           f"<p class='muted'>Generated {meta['generated']} UTC &middot; window {meta['window']} &middot; "
           f"{len(posts):,} social posts, {len(news):,} news articles &middot; sources: {meta['sources']}</p>"]
    if not summary.empty:
        for ex in summary.exchange.unique():
            s = summary[summary.exchange == ex]
            out.append(f"<h2>{ex}</h2>{_exchange_summary_line(s)}")
            out.append(f"<div class='grid'>{_bar(summary, ex)}{_exchange_daily_chart(daily, ex)}</div>")
            out.append("<table><tr><th>#</th><th>Ticker</th><th>Asset</th><th>Price</th><th>Mentions</th><th>Sentiment</th>"
                       "<th>News Sent.</th><th>Direction</th><th>Position</th><th>Support (S1 / swing)</th><th>Resistance (R1 / swing)</th>"
                       "<th>n+1 forecast</th></tr>")
            for i, r in enumerate(s.itertuples(), 1):
                cls = {"BULLISH": "bull", "BEARISH": "bear"}.get(r.direction, "flat")
                ns = getattr(r, "news_sent", 0.0)
                out.append(f"<tr><td>{i}</td><td>{r.ticker}</td><td>{html.escape(str(r.name))}</td><td>{r.price:,.2f}</td>"
                           f"<td>{r.mentions:,}</td><td>{r.sentiment:+.2f}</td><td>{ns:+.2f}</td>"
                           f"<td class='{cls}'>{r.direction}</td>"
                           f"<td>{html.escape(str(r.position))}</td><td>{r.S1:,.2f} / {r.swing_support:,.2f}</td>"
                           f"<td>{r.R1:,.2f} / {r.swing_resistance:,.2f}</td>"
                           f"<td>{r.pred_close:,.2f} ({100 * r.pred_ret:+.2f}%)</td></tr>")
            out.append("</table><div class='grid'>")
            for r in s.itertuples():
                out.append(_sent_vs_price(daily, r.ticker, r.name, r._asdict()))
            out.append("</div>")
    out.append("<h2>Out-of-sample validation (n+1)</h2>")
    out.append(metrics.to_html(index=False) if not metrics.empty else "<p>n/a</p>")
    out.append(_oos_chart(oos))
    out.append("<p class='muted'>Expanding-window walk-forward: price base trained on 90d history, sentiment residual "
               "trained on the social window with Ridge regularisation and shrinkage toward naive random walk.</p>")
    out.append("<h2>Model weights (standardised)</h2><table><tr><th>Feature</th><th>Coefficient</th></tr>")
    for k, v in meta.get("coefs", {}).items():
        out.append(f"<tr><td>{k}</td><td>{v:+.5f}</td></tr>")
    out.append("</table>")
    out.append("<h2>Latest news (Exa)</h2>")
    if not news.empty:
        out.append("<table><tr><th>Ticker</th><th>Date</th><th>Headline</th><th>Sent.</th></tr>")
        for r in news.sort_values("ts_utc", ascending=False).groupby("ticker").head(2).itertuples():
            out.append(f"<tr><td>{r.ticker}</td><td>{r.ts_utc:%Y-%m-%d}</td><td><a href='{html.escape(str(r.url or ''))}'>"
                       f"{html.escape(str(r.title or ''))}</a></td><td>{r.news_sentiment:+.2f}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='muted'>No Exa news articles fetched (set EXA_API_KEY to enable).</p>")
    out.append("<h2>Most-engaged posts</h2>")
    if not posts.empty:
        out.append("<table><tr><th>Ticker</th><th>Source</th><th>UTC</th><th>Post</th><th>Sent.</th></tr>")
        for r in posts.sort_values("w", ascending=False).groupby("ticker").head(2).itertuples():
            out.append(f"<tr><td>{r.ticker}</td><td>{r.source}</td><td>{r.ts_utc:%m-%d %H:%M}</td>"
                       f"<td><a href='{html.escape(str(r.url or ''))}'>{html.escape(str(r.text)[:140])}</a></td><td>{r.sentiment:+.2f}</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class='muted'>No social posts available.</p>")
    out.append("<p class='muted'>Research prototype, not investment advice.</p></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
