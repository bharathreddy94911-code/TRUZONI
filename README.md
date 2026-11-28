# HengSeng / KRX Social-Sentiment Price Prediction Agent

Python pipeline that scrapes retail-investor social posts with **Apify**, adds recent news from **Exa**, scores multilingual sentiment, aligns everything to price bars in UTC, and predicts each asset's **next-session (n+1) close**, validated out of sample.

Author: Choudam Bharath Reddy · B.Tech CSE, GITAM Bengaluru

## What it covers

| Requirement | Implementation |
|---|---|
| 2 exchanges, 5 assets each | **HKEX**: Tencent, Alibaba, Meituan, Xiaomi, HSBC. **KRX**: Samsung Electronics, SK hynix, NAVER, Hyundai Motor, Kakao (`config.yaml`) |
| 2 social sources per exchange from the list | **HKEX**: LIHKG + Telegram. **KRX**: Naver Finance discussion boards (종목토론실) + Telegram |
| Apify scraping, last 10 days, ticker / keyword search | `src/social_ingest.py` runs the `apify/cheerio-scraper` actor once per exchange and source, with Apify Proxy, pagination until the 10-day cutoff |
| Timestamps (UTC), text, engagement, followers | Normalised schema: `ts_utc, text, likes, reposts, views, comments, author, author_followers, url` |
| Align posts with price bars | `src/features.py`: each post is assigned to the first exchange close (HKEX 16:00 HKT, KRX 15:30 KST, converted to UTC) at or after it, so no post leaks into a session it came after |
| News via Exa | `src/news_exa.py`: `search_and_contents`, news category, published within the window |
| Per-ticker: ticker, name, price, sentiment, direction, position, support/resistance | `output/ticker_summary.json` and the report table. S/R = floor pivots (S1/S2/R1/R2) plus nearest fractal swing high/low over 60 sessions |
| Visual report sorted by mentions and sentiment per exchange | `output/report.html`: ranked tables, mention bars coloured by sentiment, price vs sentiment charts with S/R lines, validation chart |
| Predict n+1 and check results | `src/model.py`: expanding-window walk-forward. Naive random walk vs price-only Ridge vs price+sentiment Ridge, judged on MAPE and directional accuracy |

## Sentiment

Retail boards are written in Korean and Cantonese slang (떡상, 손절, 爆煲, 上車...), so generic English models miss most of it. The default scorer is a finance lexicon for Korean, Traditional/Simplified Chinese and English, which is free and reproducible. If `GEMINI_API_KEY` is set, posts are batch-scored by Gemini instead, with automatic fallback to the lexicon.

Engagement weight per post: `1 + log1p(likes + comments + 2·reposts + views/100 + followers/1000)`. Daily features: mentions (z-scored per ticker), mean and engagement-weighted sentiment, bull ratio, and Exa news sentiment, alongside 1-day and 3-day returns and 5-day volatility.

## Positions

* **LONG** when predicted n+1 return > +0.3% and social sentiment > 0. Stop at swing support, target R1.
* **SHORT** when predicted return < −0.3% and sentiment < 0. Stop at swing resistance, target S1.
* **FLAT** otherwise, when the model and the crowd disagree or the signal is too weak.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env        # add APIFY_TOKEN and EXA_API_KEY (free tiers are enough)
python -m src.pipeline      # Apify + Exa, writes everything to ./output
python -m src.pipeline --direct   # development mode: same sources over plain HTTP, no Apify token
```

Outputs in `output/`: `report.html`, `ticker_summary.json`, `social_posts.csv`, `news.csv`, `daily_features.csv`, `oos_predictions.csv`, `validation_metrics.csv`, `apify_runs.json` (actor ID, run IDs and dataset IDs for reproducibility).

## Apify actor

* Actor: `apify/cheerio-scraper` (one generic actor, with a custom `pageFunction` in `src/social_ingest.py`)
* Naver: `stock.naver.com/api/community/discussion/posts/by-item` (JSON, paginated by `offset`)
* LIHKG: `lihkg.com/api_v2/thread/search` (JSON). It's behind Cloudflare, so it needs Apify Proxy and returns 403 from plain datacenter IPs.
* Telegram: public web preview `t.me/s/<channel>?q=<keyword>` (paginated by `before`)

The Apify and direct paths share one parser per source, so results are identical apart from transport.

## Honest limitations

* Ten days of social data gives only about 7 trading sessions per asset, so the out-of-sample set is small and the metrics are noisy. The pipeline reports the naive benchmark next to the models so any edge, or lack of one, is visible.
* Naver boards don't expose follower counts. Holder-verified authors get a fixed weight bump instead.
* HK retail chatter is thinner on public Telegram than Korean chatter, and LIHKG only works through a proxy. Futu/Moomoo or AAStocks can be added as another adapter in `social_ingest.py`.

Research prototype, not investment advice.
