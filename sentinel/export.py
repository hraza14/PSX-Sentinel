"""Turn the scored PSX market into data/latest.json, the file the Streamlit app reads.

It holds real PSX data only: prices, volume, the KSE-100, scores, reasons and metrics.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .analytics import (EST_WIN, EVENT_WIN, SCORE_NAME, TIERS, WEIGHTS, anomaly_model, layer_names,
                        score_history)
from .market import Market

HISTORY_DAYS = 40


def _clean(v):
    """JSON-safe values: NaN/inf -> None, numpy -> Python, floats rounded."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6) if abs(f) < 1 else round(f, 4)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def export_latest(m: Market, report: dict, progress=print) -> dict:
    last = len(m.dates) - 1
    progress("Scoring every stock for the last 40 sessions…")
    hist = score_history(m, HISTORY_DAYS)
    progress("Training the anomaly model…")
    an = anomaly_model(m)
    an_last = an[an.date == m.dates[last]].set_index("ticker")
    recent = an[an.date > m.dates[last - 10]].groupby("ticker").anomaly.sum()

    dates = [d.strftime("%Y-%m-%d") for d in m.dates]
    pos_of = {d: i for i, d in enumerate(m.dates)}
    hist_dates = sorted(hist.date.unique())
    names = layer_names(m)

    stocks = {}
    for tk in m.prices.columns:
        meta = m.meta.loc[tk]
        ann = m.announcements[m.announcements.ticker == tk]
        h = hist[hist.ticker == tk].sort_values("date")
        latest = h.iloc[-1]
        stocks[tk] = {
            "name": meta.company, "sector": meta.sector,
            "pe": meta.get("pe"), "sector_pe": meta.get("sector_pe"),
            "free_float": meta.get("free_float"), "ff_shares": meta.get("ff_shares"),
            "close": [round(float(x), 2) for x in m.prices[tk].to_numpy()],
            "volume": [int(x) for x in m.volume[tk].fillna(0).to_numpy()],
            "ann": [[pos_of[d], txt, bool(mat)] for d, txt, mat in
                    zip(ann.date, ann.headline, ann.material) if d in pos_of],
            "hist": [[float(r.mrs), float(r.flow), float(r.ret), float(r.fund)] for r in h.itertuples()],
            "score": float(latest.mrs), "tier": latest.tier,
            "layers": {"flow": float(latest.flow), "ret": float(latest.ret), "fund": float(latest.fund)},
            "weighted": float(latest.weighted), "floor": bool(latest.floor_applied),
            "reasons": [[round(p, 1), lay, txt] for p, lay, txt in latest.reasons],
            "notes": list(latest.notes),
            "metrics": latest.metrics,
            "ml": bool(an_last.loc[tk, "anomaly"]) if tk in an_last.index else False,
            "ml_recent": int(recent.get(tk, 0)),
        }

    out = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_session": dates[-1], "n_stocks": len(stocks),
            "index_source": m.info.get("index_source", ""), "score_name": SCORE_NAME,
            "weights": WEIGHTS, "tiers": [[u, n, c] for u, n, c in TIERS],
            "layer_names": names, "est_window": list(EST_WIN), "event_window": list(EVENT_WIN),
            "history_dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist_dates],
            "failed": report.get("failed", {}), "skipped": report.get("skipped", {}),
        },
        "dates": dates,
        "index": [round(float(x), 2) for x in m.index.to_numpy()],
        "stocks": stocks,
    }
    return _clean(out)
