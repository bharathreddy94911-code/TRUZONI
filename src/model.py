"""Next-session (n+1) price prediction with walk-forward out-of-sample validation.

Three models are evaluated on exactly the same expanding-window splits:
  * naive      : tomorrow's close = today's close (random-walk benchmark)
  * price_only : Ridge on 90-day price features, shrunk toward naive
  * sentiment  : 90-day price Ridge + strongly regularised social/news residual
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRICE_F = ["ret_1", "ret_3", "vol_5"]
SENT_ONLY = ["sent_weighted", "sent_mean", "bull_ratio", "mentions_z", "news_sent"]
SENT_F = PRICE_F + SENT_ONLY

PRICE_ALPHA = 100.0
SENT_ALPHA = 300.0
PRICE_SHRINK = 0.25
SENT_SHRINK = 0.15


def _fit(train: pd.DataFrame, feats: list[str], target: pd.Series, alpha: float):
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    m.fit(train[feats].fillna(0), target)
    return m


def _fit_two_stage(tr_all: pd.DataFrame, tr_soc: pd.DataFrame):
    m_price = _fit(tr_all, PRICE_F, tr_all["target_ret"], PRICE_ALPHA)
    if len(tr_soc) < 5:
        return m_price, None
    residual = tr_soc["target_ret"] - m_price.predict(tr_soc[PRICE_F].fillna(0))
    m_sent = _fit(tr_soc, SENT_ONLY, residual, SENT_ALPHA)
    return m_price, m_sent


def _predict_two_stage(df: pd.DataFrame, m_price, m_sent) -> tuple[np.ndarray, np.ndarray]:
    p_pred = PRICE_SHRINK * m_price.predict(df[PRICE_F].fillna(0))
    s_adj = SENT_SHRINK * m_sent.predict(df[SENT_ONLY].fillna(0)) if m_sent is not None else 0.0
    return p_pred, p_pred + s_adj


def walk_forward(df: pd.DataFrame, social_start: pd.Timestamp, min_train_sessions: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=PRICE_F).copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["model", "oos_rows", "MAPE_%", "directional_acc_%"])
    labelled = d.dropna(subset=["target_ret"])
    eval_sessions = sorted(labelled[labelled["session"] >= social_start]["session"].unique())
    preds = []
    for s in eval_sessions[min_train_sessions:]:
        tr_all = labelled[labelled["session"] < s]
        tr_soc = tr_all[tr_all["session"] >= social_start]
        te = labelled[labelled["session"] == s].copy()
        if len(tr_all) < 20 or len(tr_soc) < 10 or te.empty:
            continue
        m_price, m_sent = _fit_two_stage(tr_all, tr_soc)
        p_pred, s_pred = _predict_two_stage(te, m_price, m_sent)
        te["pred_naive"] = 0.0
        te["pred_price_only"] = p_pred
        te["pred_sentiment"] = s_pred
        preds.append(te)
    oos = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    metrics = []
    if not oos.empty:
        for m in ["naive", "price_only", "sentiment"]:
            pc = oos["Close"] * (1 + oos[f"pred_{m}"])
            err = (pc - oos["next_close"]).abs() / oos["next_close"]
            hit = np.sign(oos[f"pred_{m}"]) == np.sign(oos["target_ret"])
            metrics.append({"model": m, "oos_rows": len(oos), "MAPE_%": round(100 * err.mean(), 3),
                            "directional_acc_%": None if m == "naive" else round(100 * hit.mean(), 1)})
    return oos, pd.DataFrame(metrics)


def forecast_next(df: pd.DataFrame, social_start: pd.Timestamp) -> pd.DataFrame:
    """Train price base on 90d history + sentiment residual on social window, predict n+1."""
    d = df.dropna(subset=PRICE_F).copy()
    if d.empty:
        return pd.DataFrame()
    train_all = d.dropna(subset=["target_ret"])
    train_soc = train_all[train_all["session"] >= social_start]
    latest = d.sort_values("session").groupby("ticker").tail(1).copy()
    if train_all.empty or latest.empty:
        latest["pred_ret"] = 0.0
        latest["pred_close"] = latest.get("Close", 0.0)
        latest.attrs["coefs"] = {}
        return latest
    m_price, m_sent = _fit_two_stage(train_all, train_soc)
    _, s_pred = _predict_two_stage(latest, m_price, m_sent)
    latest["pred_ret"] = s_pred
    latest["pred_close"] = latest["Close"] * (1 + latest["pred_ret"])
    coefs = {k: float(v * PRICE_SHRINK) for k, v in zip(PRICE_F, m_price.named_steps["ridge"].coef_)}
    if m_sent is not None:
        coefs.update({k: float(v * SENT_SHRINK) for k, v in zip(SENT_ONLY, m_sent.named_steps["ridge"].coef_)})
    latest.attrs["coefs"] = coefs
    return latest
