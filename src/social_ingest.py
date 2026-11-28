"""Social-post ingestion via Apify (Cheerio Scraper actor), with a direct-HTTP
fallback used for local testing when no APIFY_TOKEN is set.

Every source is normalised to one schema:
    exchange, ticker, source, post_id, ts_utc, text, likes, reposts, views,
    comments, author, author_followers, url
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser

log = logging.getLogger(__name__)

APIFY_ACTOR_ID = "apify/cheerio-scraper"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
HKT = timezone(timedelta(hours=8))
KST = timezone(timedelta(hours=9))

NAVER_API = ("https://stock.naver.com/api/community/discussion/posts/by-item"
             "?discussionType=domesticStock&itemCode={code}&isHolderOnly=false"
             "&excludesItemNews=false&isItemNewsOnly=false"
             "&isCleanbotPassedOnly=false&pageSize=50{offset}")
LIHKG_API = ("https://lihkg.com/api_v2/thread/search?q={q}&page={page}&count=30"
             "&sort=desc_create_time&type=now")
TG_SEARCH = "https://t.me/s/{channel}?q={q}"
AASTOCKS_URL = "https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{code}/0/hk-stock-news"

COLUMNS = ["exchange", "ticker", "source", "post_id", "ts_utc", "text", "likes",
           "reposts", "views", "comments", "author", "author_followers", "url"]


# ----------------------------------------------------------------- helpers
def _num(v) -> float:
    """'12.3K' -> 12300, '1.2M' -> 1_200_000, None -> 0."""
    if v is None:
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "").upper()
    mult = 1
    if s.endswith("K"):
        mult, s = 1_000, s[:-1]
    elif s.endswith("M"):
        mult, s = 1_000_000, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return 0.0


def _row(**kw) -> dict:
    return {c: kw.get(c) for c in COLUMNS}


def _hk_code(asset: dict) -> str:
    return str(asset.get("code") or asset["ticker"].split(".")[0]).zfill(5)


# ------------------------------------------------------- page parsers (shared)
def parse_naver(payload: dict, asset: dict, exchange: str) -> list[dict]:
    rows = []
    for p in payload.get("posts", []) or []:
        ts = dtparser.parse(p["writtenAt"])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=KST)
        ts = ts.astimezone(timezone.utc)
        text = f'{p.get("title", "")} {p.get("contentSwReplacedButImg") or p.get("contentSwReplaced") or ""}'.strip()
        rows.append(_row(
            exchange=exchange, ticker=asset["ticker"], source="naver",
            post_id=f'naver:{p["id"]}', ts_utc=ts, text=text,
            likes=_num(p.get("recommendCount")) - _num(p.get("notRecommendCount")),
            reposts=0, views=_num(p.get("viewCount")), comments=_num(p.get("commentCount")),
            author=(p.get("writer") or {}).get("nickname"),
            # Naver boards do not expose follower counts; holder-verified authors get a weight bump
            author_followers=100.0 if p.get("isHolderVerified") else 0.0,
            url=f'https://stock.naver.com/domestic/stock/{asset["code"]}/discussion/{p["id"]}'))
    return rows


def parse_lihkg(payload: dict, asset: dict, exchange: str) -> list[dict]:
    rows = []
    for t in ((payload.get("response") or {}).get("items") or []):
        rows.append(_row(
            exchange=exchange, ticker=asset["ticker"], source="lihkg",
            post_id=f'lihkg:{t.get("thread_id")}',
            ts_utc=datetime.fromtimestamp(int(t.get("create_time", 0)), tz=timezone.utc),
            text=t.get("title", ""), likes=_num(t.get("like_count")) - _num(t.get("dislike_count")),
            reposts=0, views=0, comments=_num(t.get("no_of_reply")),
            author=(t.get("user") or {}).get("nickname"), author_followers=0.0,
            url=f'https://lihkg.com/thread/{t.get("thread_id")}/page/1'))
    return rows


def parse_telegram(html: str, asset: dict, exchange: str, channel: str) -> tuple[list[dict], str | None]:
    soup = BeautifulSoup(html, "html.parser")
    followers = 0.0
    for c in soup.select(".tgme_channel_info_counter"):
        if "subscriber" in c.get_text():
            val = c.select_one(".counter_value")
            if val:
                followers = _num(val.get_text())
    rows = []
    for m in soup.select(".tgme_widget_message"):
        t = m.select_one("time[datetime]")
        txt = m.select_one(".tgme_widget_message_text")
        if not t or not txt:
            continue
        ts = dtparser.parse(t["datetime"])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts = ts.astimezone(timezone.utc)
        reactions = sum(_num("".join(ch for ch in r.get_text() if ch.isdigit() or ch in ".KM"))
                        for r in m.select(".tgme_reaction"))
        views = m.select_one(".tgme_widget_message_views")
        fwd = 1.0 if m.select_one(".tgme_widget_message_forwarded_from") else 0.0
        rows.append(_row(
            exchange=exchange, ticker=asset["ticker"], source="telegram",
            post_id=f'tg:{m.get("data-post")}', ts_utc=ts, text=txt.get_text(" ", strip=True),
            likes=reactions, reposts=fwd, views=_num(views.get_text() if views else 0), comments=0,
            author=channel, author_followers=followers,
            url=f'https://t.me/{m.get("data-post")}'))
    more = soup.select_one("a.tme_messages_more[data-before]")
    return rows, (more["data-before"] if more else None)


def parse_aastocks(html: str, asset: dict, exchange: str) -> list[dict]:
    """Parse AAStocks stock commentary/news items into the normalised schema."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for item in soup.select("div[ref]"):
        ref = item.get("ref")
        link = item.select_one(".newshead4 a")
        if not ref or not link:
            continue
        vote = item.select_one(".div_VoteTotal[data-nt]")
        ts_raw = vote.get("data-nt") if vote else None
        if ts_raw and len(ts_raw) >= 12:
            ts = datetime.strptime(ts_raw[:12], "%Y%m%d%H%M").replace(tzinfo=HKT).astimezone(timezone.utc)
        else:
            m = re.search(r"dt:'(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2})'", item.get_text())
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y/%m/%d %H:%M").replace(tzinfo=HKT).astimezone(timezone.utc)
        title = link.get_text(" ", strip=True)
        body_el = item.select_one(".newscontent4")
        body = body_el.get_text(" ", strip=True) if body_el else ""
        text = f"{title} {body}".strip()
        rec = _num(item.select_one(".divRecommend .value").get_text() if item.select_one(".divRecommend .value") else 0)
        bull = _num(item.select_one(".divBullish .value").get_text() if item.select_one(".divBullish .value") else 0)
        bear = _num(item.select_one(".divBearish .value").get_text() if item.select_one(".divBearish .value") else 0)
        src_el = item.select_one(".newshead-Source .vw1200") or item.select_one(".newshead-Source")
        href = link.get("href", "")
        rows.append(_row(
            exchange=exchange, ticker=asset["ticker"], source="aastocks",
            post_id=f"aastocks:{ref}", ts_utc=ts, text=text,
            likes=rec + bull - bear, reposts=0, views=0, comments=0,
            author=src_el.get_text(" ", strip=True) if src_el else "AASTOCKS",
            author_followers=0.0, url=urljoin("https://www.aastocks.com", href)))
    return rows


# ------------------------------------------------------------- Apify runner
PAGE_FUNCTION = r"""
async function pageFunction(context) {
    const { request, $, json, body, enqueueRequest } = context;
    const u = request.userData;
    // Raw payload is returned; parsing/normalisation happens in Python so the
    // Apify path and the direct path share exactly one parser.
    if (u.kind === 'naver' || u.kind === 'lihkg') {
        const data = json || JSON.parse(body.toString());
        if (u.kind === 'naver') {
            const posts = data.posts || [];
            const last = posts[posts.length - 1];
            if (last && last.writtenAt >= u.cutoffKst && (u.page || 1) < u.maxPages) {
                await enqueueRequest({ url: u.baseUrl + '&offset=' + last.orderNo,
                    userData: { ...u, page: (u.page || 1) + 1 } });
            }
        } else {
            const items = (data.response || {}).items || [];
            const last = items[items.length - 1];
            if (last && last.create_time >= u.cutoffEpoch && (u.page || 1) < u.maxPages) {
                await enqueueRequest({ url: u.baseUrl.replace('page=1', 'page=' + ((u.page || 1) + 1)),
                    headers: request.headers, userData: { ...u, page: (u.page || 1) + 1 } });
            }
        }
        return { meta: u, payload: data };
    }
    if (u.kind === 'telegram') {
        const more = $('a.tme_messages_more[data-before]').attr('data-before');
        const times = $('.tgme_widget_message time[datetime]').map((i, el) => $(el).attr('datetime')).get();
        const oldest = times.length ? times[0] : null;
        if (more && oldest && oldest >= u.cutoffIso && (u.page || 1) < u.maxPages) {
            await enqueueRequest({ url: u.baseUrl + '&before=' + more, userData: { ...u, page: (u.page || 1) + 1 } });
        }
    }
    return { meta: u, html: $.html() };
}
"""


def _start_requests(exchange: str, cfg: dict, cutoff: datetime, max_pages: int) -> dict[str, list]:
    reqs: dict[str, list] = {}
    for asset in cfg["assets"]:
        base_meta = {"exchange": exchange, "asset": asset, "maxPages": max_pages,
                     "cutoffIso": cutoff.isoformat(), "cutoffEpoch": int(cutoff.timestamp()),
                     "cutoffKst": cutoff.astimezone(KST).strftime("%Y-%m-%dT%H:%M:%S")}
        for src in cfg["sources"]:
            if src == "naver":
                url = NAVER_API.format(code=asset["code"], offset="")
                reqs.setdefault(src, []).append({"url": url, "userData": {**base_meta, "kind": "naver", "baseUrl": url}})
            elif src == "lihkg":
                url = LIHKG_API.format(q=quote(asset["keywords"][0]), page=1)
                reqs.setdefault(src, []).append({"url": url, "headers": {"referer": "https://lihkg.com/", "user-agent": UA},
                                                 "userData": {**base_meta, "kind": "lihkg", "baseUrl": url}})
            elif src == "aastocks":
                url = AASTOCKS_URL.format(code=_hk_code(asset))
                reqs.setdefault(src, []).append({"url": url, "headers": {"user-agent": UA},
                                                 "userData": {**base_meta, "kind": "aastocks", "baseUrl": url}})
            elif src == "telegram":
                for ch in cfg.get("telegram_channels", []):
                    for kw in asset["keywords"]:
                        url = TG_SEARCH.format(channel=ch, q=quote(kw))
                        reqs.setdefault(src, []).append({"url": url, "uniqueKey": f"{ch}|{kw}",
                                                         "userData": {**base_meta, "kind": "telegram",
                                                                      "channel": ch, "baseUrl": url}})
    return reqs


def ingest_apify(token: str, exchanges: dict, cutoff: datetime, max_pages: int) -> tuple[pd.DataFrame, list[dict]]:
    """One Cheerio Scraper run per (exchange, source). Returns posts + run log (actor/run IDs)."""
    from apify_client import ApifyClient
    client = ApifyClient(token)
    rows, runs = [], []
    for ex, cfg in exchanges.items():
        for src, start in _start_requests(ex, cfg, cutoff, max_pages).items():
            proxy_cfg = (
                {"useApifyProxy": True, "apifyProxyGroups": ["RESIDENTIAL"]}
                if src == "lihkg"
                else {"useApifyProxy": True}
            )
            run_input = {
                "startUrls": start,
                "pageFunction": PAGE_FUNCTION,
                "proxyConfiguration": proxy_cfg,
                "additionalMimeTypes": ["application/json", "text/json"],
                "maxRequestsPerCrawl": len(start) * max_pages,
                "maxConcurrency": 5,
                "ignoreSslErrors": False,
            }
            log.info("Apify %s run: %s / %s (%d start URLs)", APIFY_ACTOR_ID, ex, src, len(start))
            try:
                run = client.actor(APIFY_ACTOR_ID).call(run_input=run_input, run_timeout=timedelta(seconds=900))
            except Exception as e:
                log.warning("Apify %s / %s failed: %s", ex, src, e)
                runs.append({"exchange": ex, "source": src, "actor_id": APIFY_ACTOR_ID,
                             "status": "FAILED", "error": str(e)})
                continue
            runs.append({"exchange": ex, "source": src, "actor_id": APIFY_ACTOR_ID,
                         "run_id": run.get("id"), "dataset_id": run.get("defaultDatasetId"),
                         "status": run.get("status")})
            for item in client.dataset(run["defaultDatasetId"]).iterate_items():
                meta = item.get("meta", {})
                asset = meta.get("asset")
                if not asset:
                    continue
                kind = meta.get("kind")
                if kind == "naver":
                    rows += parse_naver(item["payload"], asset, ex)
                elif kind == "lihkg":
                    rows += parse_lihkg(item["payload"], asset, ex)
                elif kind == "aastocks":
                    rows += parse_aastocks(item["html"], asset, ex)
                else:
                    rows += parse_telegram(item["html"], asset, ex, meta.get("channel", ""))[0]
    return _finalise(rows, cutoff), runs


# ---------------------------------------------------- direct (no-token) mode
def ingest_direct(exchanges: dict, cutoff: datetime, max_pages: int) -> tuple[pd.DataFrame, list[dict]]:
    """Same sources over plain HTTP. Used for development; production path is Apify."""
    s = requests.Session()
    s.headers["User-Agent"] = UA
    rows = []
    for ex, cfg in exchanges.items():
        for asset in cfg["assets"]:
            for src in cfg["sources"]:
                try:
                    if src == "naver":
                        offset = ""
                        for _ in range(max_pages):
                            d = s.get(NAVER_API.format(code=asset["code"], offset=offset), timeout=20).json()
                            got = parse_naver(d, asset, ex)
                            rows += got
                            if not got or min(r["ts_utc"] for r in got) < cutoff:
                                break
                            offset = "&offset=" + d["posts"][-1]["orderNo"]
                            time.sleep(0.3)
                    elif src == "lihkg":
                        for page in range(1, max_pages + 1):
                            r = s.get(LIHKG_API.format(q=quote(asset["keywords"][0]), page=page),
                                      headers={"referer": "https://lihkg.com/"}, timeout=20)
                            if r.status_code != 200:
                                log.warning("LIHKG returned %s directly (Cloudflare); use Apify proxy", r.status_code)
                                break
                            got = parse_lihkg(r.json(), asset, ex)
                            rows += got
                            if not got or min(x["ts_utc"] for x in got) < cutoff:
                                break
                    elif src == "aastocks":
                        r = s.get(AASTOCKS_URL.format(code=_hk_code(asset)), timeout=20)
                        if r.status_code == 200:
                            rows += parse_aastocks(r.text, asset, ex)
                        time.sleep(0.3)
                    elif src == "telegram":
                        for ch in cfg.get("telegram_channels", []):
                            for kw in asset["keywords"]:
                                url = TG_SEARCH.format(channel=ch, q=quote(kw))
                                for _ in range(max_pages):
                                    got, before = parse_telegram(s.get(url, timeout=20).text, asset, ex, ch)
                                    rows += got
                                    if not before or not got or min(x["ts_utc"] for x in got) < cutoff:
                                        break
                                    url = TG_SEARCH.format(channel=ch, q=quote(kw)) + f"&before={before}"
                                    time.sleep(0.3)
                except Exception as e:  # keep the pipeline going if one source fails
                    log.warning("%s %s %s failed: %s", ex, asset["ticker"], src, e)
    return _finalise(rows, cutoff), []


def _finalise(rows: list[dict], cutoff: datetime) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
        return df
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df[df["ts_utc"] >= cutoff].drop_duplicates(["ticker", "post_id"])
    return df.sort_values("ts_utc").reset_index(drop=True)
