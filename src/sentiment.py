"""Multilingual (Korean / Traditional + Simplified Chinese / English) sentiment.

Default: a finance lexicon tuned to retail-trader slang (no API cost, fully
reproducible). Optional: Gemini LLM scoring when GEMINI_API_KEY is set.
Score range: -1 (bearish) .. +1 (bullish).
"""
from __future__ import annotations

import json
import logging
import os
import re

log = logging.getLogger(__name__)

POS = {
    # Korean retail slang + standard terms
    "매수", "상승", "급등", "떡상", "호재", "반등", "돌파", "신고가", "가즈아", "간다", "오른다", "올라",
    "강세", "저평가", "상향", "상한가", "불기둥", "줍줍", "흑자", "최대 실적", "수주", "기대", "존버 승리",
    "목표가 상향", "외국인 순매수", "순매수", "축하", "익절",
    # Chinese / Cantonese
    "升", "漲", "涨", "牛", "買入", "买入", "加倉", "加仓", "突破", "利好", "反彈", "反弹", "新高", "看好",
    "抄底", "上車", "上车", "跑贏", "跑赢", "增持", "超預期", "超预期", "強勢", "强势", "炒起", "發達", "发达",
    # English
    "buy", "bull", "bullish", "long", "upgrade", "beat", "rally", "surge", "breakout", "record high",
    "outperform", "moon", "strong", "growth", "raise", "raised",
}
NEG = {
    "매도", "하락", "급락", "떡락", "악재", "손절", "폭락", "물렸", "약세", "고평가", "하한가", "망했",
    "탈출", "적자", "하향", "공매도", "순매도", "개미 학살", "설거지", "파란불", "곡소리", "물타기",
    "跌", "熊", "沽", "賣出", "卖出", "減倉", "减仓", "利淡", "爆煲", "插水", "跌穿", "看淡", "蝕", "蚀",
    "減持", "减持", "遜預期", "逊预期", "割肉", "接火棒", "暴跌", "裁員", "裁员",
    "sell", "bear", "bearish", "short", "downgrade", "miss", "plunge", "crash", "selloff", "sell-off",
    "underperform", "weak", "cut", "lawsuit", "probe", "loss",
}
_EN = re.compile(r"[a-z][a-z\-]+")


def lexicon_score(text: str) -> float:
    if not text:
        return 0.0
    t = text.lower()
    words = set(_EN.findall(t))
    pos = sum(1 for w in POS if (w in words if w.isascii() and " " not in w else w in t))
    neg = sum(1 for w in NEG if (w in words if w.isascii() and " " not in w else w in t))
    if pos == neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def llm_scores(texts: list[str], batch: int = 40) -> list[float] | None:
    key = os.getenv("GEMINI_API_KEY")
    if not key or not texts:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        out: list[float] = []
        for i in range(0, len(texts), batch):
            chunk = [t[:400] for t in texts[i:i + batch]]
            prompt = ("You are a financial sentiment classifier for retail-investor posts in Korean, "
                      "Cantonese/Chinese and English. For each post return a number from -1 (very bearish) "
                      "to 1 (very bullish) about the stock discussed. Reply ONLY with a JSON list of numbers "
                      f"of length {len(chunk)}.\n\n" + json.dumps(chunk, ensure_ascii=False))
            r = client.models.generate_content(model="gemini-3.8-flash", contents=prompt)
            vals = json.loads(re.search(r"\[.*\]", r.text, re.S).group(0))
            out += [max(-1.0, min(1.0, float(v))) for v in vals][:len(chunk)] + [0.0] * max(0, len(chunk) - len(vals))
        return out
    except Exception as e:
        log.warning("LLM sentiment failed (%s); falling back to lexicon", e)
        return None


def score_texts(texts: list[str]) -> list[float]:
    if not texts:
        return []
    return llm_scores(texts) or [lexicon_score(t) for t in texts]
