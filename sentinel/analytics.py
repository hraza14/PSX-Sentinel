"""Detection layers, the Unusual Activity Score, the ML anomaly model and
portfolio analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

from .market import Market

WEIGHTS = {"flow": 0.40, "ret": 0.35, "fund": 0.25}
TIERS = [(30, "Normal", "#2F7D5B"), (55, "Watch", "#C9A227"),
         (75, "Elevated", "#D9822B"), (100, "Critical", "#B23A3A")]
LAYER_NAMES = {"flow": "Trading activity", "ret": "Abnormal return", "fund": "Fundamentals"}
SCORE_NAME = "Unusual Activity Score"


def layer_names(m: Market) -> dict:
    return LAYER_NAMES

EST_WIN = (-150, -31)    # estimation window, trading days relative to as-of day
EVENT_WIN = (-19, 0)     # event window used for scoring


def tier_of(score: float) -> tuple[str, str]:
    for upper, name, color in TIERS:
        if score <= upper:
            return name, color
    return TIERS[-1][1], TIERS[-1][2]


# ---------------------------------------------------------------- market model
def market_model(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS of stock return on market return: R_i = alpha + beta * R_m + e."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sigma = resid.std(ddof=2)
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else 0.0
    return {"alpha": coef[0], "beta": coef[1], "sigma": sigma, "r2": r2, "n": len(y)}


def event_study(stock_ret: pd.Series, mkt_ret: pd.Series, event_pos: int,
                est=EST_WIN, win=EVENT_WIN) -> dict:
    """Classic market-model event study around position `event_pos`."""
    e0, e1 = event_pos + est[0], event_pos + est[1]
    w0, w1 = event_pos + win[0], event_pos + win[1]
    if e0 < 1 or w1 >= len(stock_ret) or e1 >= w0:
        raise ValueError("Not enough history for this estimation / event window.")
    y = stock_ret.iloc[e0:e1 + 1].to_numpy()
    x = mkt_ret.iloc[e0:e1 + 1].to_numpy()
    mm = market_model(y, x)
    R = stock_ret.iloc[w0:w1 + 1]
    Rm = mkt_ret.iloc[w0:w1 + 1]
    ER = mm["alpha"] + mm["beta"] * Rm
    AR = R - ER
    frame = pd.DataFrame({"R": R, "Rm": Rm, "Expected": ER, "AR": AR, "CAR": AR.cumsum()})
    frame["day"] = range(win[0], win[0] + len(frame))
    n = len(frame)
    car = float(AR.sum())
    t = car / (mm["sigma"] * np.sqrt(n)) if mm["sigma"] > 0 else 0.0
    p = 2 * (1 - stats.t.cdf(abs(t), df=mm["n"] - 2))
    return {**mm, "frame": frame, "car": car, "t": t, "p": p, "n_event": n,
            "peak_car": float(frame["CAR"].max())}


# ---------------------------------------------------------------- the layers
def _clip(v, lo, hi):
    return float(min(max(v, lo), hi))


def layer_activity_live(m: Market, tk: str, pos: int):
    """Live mode: PSX publishes no order-level data, so this layer reads the
    daily tape: volume against normal, turnover of the free float, heavy
    volume with a flat price (a wash-trading proxy) and one-way price runs."""
    vol = m.volume[tk].to_numpy()
    px = m.prices[tk].to_numpy()
    rec = slice(pos - 4, pos + 1)
    base_mean = vol[pos - 60:pos - 25].mean()
    vol_ratio = float(vol[rec].mean() / base_mean) if base_mean > 0 else 0.0
    ret5 = float(px[pos] / px[pos - 5] - 1)
    ff = m.meta.loc[tk, "ff_shares"] if "ff_shares" in m.meta.columns else np.nan
    turnover = float(vol[rec].mean() / ff) if pd.notna(ff) and ff > 0 else np.nan
    ups = int((np.diff(px[pos - 10:pos + 1]) > 0).sum())
    parts = [
        (_clip((vol_ratio - 1.5) * 12, 0, 45), f"Volume {vol_ratio:.1f}x its normal level"),
        (_clip((turnover - 0.01) * 1000, 0, 25) if pd.notna(turnover) else 0.0,
         f"{turnover:.1%} of the free float traded per day over the last 5 sessions"
         if pd.notna(turnover) else ""),
        (30.0 if vol_ratio >= 3 and abs(ret5) < 0.02 else 0.0,
         f"Heavy volume ({vol_ratio:.1f}x) with a flat price ({ret5:+.1%}): possible wash trading"),
        (15.0 if ups >= 8 else 0.0, f"Price rose on {ups} of the last 10 sessions"),
    ]
    score = _clip(sum(p for p, _ in parts), 0, 100)
    metrics = dict(vol_ratio=vol_ratio, turnover=turnover, ret5=ret5, up_days=ups)
    return score, [p for p in parts if p[0] > 0], metrics


def layer_flow(m: Market, tk: str, pos: int):
    return layer_activity_live(m, tk, pos)


def _announcements_between(m: Market, tk: str, d0, d1, material_only=False):
    a = m.announcements
    a = a[(a.ticker == tk) & (a.date >= d0) & (a.date <= d1)]
    return a[a.material] if material_only else a


def layer_return(m: Market, tk: str, pos: int):
    es = event_study(m.returns[tk], m.index_returns, pos)
    car, t, peak = es["car"], es["t"], es["peak_car"]
    base = _clip(18 * t, 0, 100)
    parts, notes = [], []
    d0, d1 = m.dates[pos - 20], m.dates[pos]
    material = _announcements_between(m, tk, d0, d1, material_only=True)
    if base > 0:
        if len(material):
            notes.append(f"Move explained by announcement on {material.iloc[-1].date:%d %b}: "
                         f"{material.iloc[-1].headline}")
            base *= 0.35
            parts.append((base, f"Abnormal return {car:+.0%} over 20 days (t = {t:.1f}), "
                                f"but a material announcement explains it"))
        else:
            parts.append((base, f"Abnormal return {car:+.0%} over 20 days (t = {t:.1f}) "
                                f"with no material announcement"))
    if peak >= 0.20 and car <= peak - 0.10:
        parts.append((25.0, f"Sharp reversal: CAR fell from {peak:+.0%} to {car:+.0%} (dump signature)"))
    score = _clip(sum(p for p, _ in parts), 0, 100)
    metrics = dict(car=car, t=t, peak_car=peak, beta=es["beta"], alpha=es["alpha"], sigma=es["sigma"])
    return score, parts, metrics, notes


def layer_fundamental_live(m: Market, tk: str, pos: int):
    """Live mode: P/E (from the PSX screener, rolled back by the price change for
    earlier as-of dates) against the PSX-wide sector median, the 60-session
    move against the KSE-100, recent results filings, and free float."""
    meta = m.meta.loc[tk]
    px = m.prices[tk]
    pe = meta.pe * px.iloc[pos] / px.iloc[-1] if pd.notna(meta.pe) else np.nan
    peer_pe = meta.sector_pe
    gap = pe / peer_pe - 1 if pd.notna(pe) and pd.notna(peer_pe) and peer_pe > 0 else np.nan
    ret60 = float(px.iloc[pos] / px.iloc[pos - 60] - 1)
    mret60 = float(m.index.iloc[pos] / m.index.iloc[pos - 60] - 1)
    excess = ret60 - mret60
    res = _announcements_between(m, tk, m.dates[pos - 60], m.dates[pos], material_only=True)
    unsup_pts = _clip((excess - 0.10) * 80, 0, 30)
    unsup_txt = f"Price {ret60:+.0%} in 60 sessions vs KSE-100 {mret60:+.0%}"
    if len(res) and unsup_pts > 0:
        unsup_pts *= 0.5
        unsup_txt += f" (results posted {res.iloc[-1].date:%d %b} may explain part of it)"
    ff = meta.free_float
    parts = [
        (_clip(gap * 50, 0, 40) if pd.notna(gap) else 0.0,
         f"P/E {pe:.1f} vs sector median {peer_pe:.1f} ({gap:+.0%})" if pd.notna(gap) else ""),
        (unsup_pts, unsup_txt),
        (15.0 if pd.notna(ff) and ff < 0.15 else 8.0 if pd.notna(ff) and ff < 0.25 else 0.0,
         f"Low free float ({ff:.0%}): easier to push" if pd.notna(ff) else ""),
    ]
    score = _clip(sum(p for p, _ in parts), 0, 100)
    metrics = dict(pe=pe, peer_pe=peer_pe, pe_gap=gap, ret60=ret60, mret60=mret60, excess60=excess,
                   free_float=ff, results_recent=bool(len(res)))
    return score, [p for p in parts if p[0] > 0], metrics


def layer_fundamental(m: Market, tk: str, pos: int):
    return layer_fundamental_live(m, tk, pos)


# ---------------------------------------------------------------- the score
def score_stock(m: Market, tk: str, pos: int) -> dict:
    s_flow, r_flow, mt_flow = layer_flow(m, tk, pos)
    s_ret, r_ret, mt_ret, notes = layer_return(m, tk, pos)
    s_fund, r_fund, mt_fund = layer_fundamental(m, tk, pos)
    weighted = WEIGHTS["flow"] * s_flow + WEIGHTS["ret"] * s_ret + WEIGHTS["fund"] * s_fund
    top_layer = max(s_flow, s_ret, s_fund)
    floor_applied = top_layer >= 75 and 0.8 * top_layer > weighted
    mrs = round(max(weighted, 0.8 * top_layer) if top_layer >= 75 else weighted, 1)
    reasons = ([(WEIGHTS["flow"] * p, layer_names(m)["flow"], t) for p, t in r_flow] +
               [(WEIGHTS["ret"] * p, "Abnormal return", t) for p, t in r_ret] +
               [(WEIGHTS["fund"] * p, "Fundamentals", t) for p, t in r_fund])
    reasons.sort(key=lambda x: -x[0])
    tier, color = tier_of(mrs)
    return dict(ticker=tk, date=m.dates[pos], mrs=mrs, tier=tier, color=color,
                flow=round(s_flow, 1), ret=round(s_ret, 1), fund=round(s_fund, 1),
                weighted=round(weighted, 1), floor_applied=floor_applied,
                reasons=reasons, notes=notes, metrics={**mt_flow, **mt_ret, **mt_fund})


def score_history(m: Market, days: int = 40) -> pd.DataFrame:
    rows = []
    last = len(m.dates) - 1
    for pos in range(last - days + 1, last + 1):
        for tk in m.prices.columns:
            s = score_stock(m, tk, pos)
            rows.append(s)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ML layer
def anomaly_model(m: Market) -> pd.DataFrame:
    """Isolation Forest over daily stock features. Returns one row per
    (date, ticker) with an anomaly score (higher = more unusual) and a flag."""
    rows = []
    mret = m.index_returns.to_numpy()
    for tk in m.prices.columns:
        r = m.returns[tk].to_numpy()
        mm = market_model(r[1:121], mret[1:121])
        ar_z = (r - (mm["alpha"] + mm["beta"] * mret)) / mm["sigma"]
        vol = m.volume[tk]
        med = vol.rolling(20).median().shift(1).replace(0, np.nan)
        vol_ratio = (vol / med).to_numpy()
        ar5 = pd.Series(ar_z).rolling(5).sum().to_numpy()
        row = dict(ar_z=ar_z, ar5=ar5, vol_ratio=vol_ratio)
        for i in range(70, len(m.dates)):
            rows.append(dict(date=m.dates[i], ticker=tk, **{k: v[i] for k, v in row.items()}))
    df = pd.DataFrame(rows)
    feats = ["ar_z", "ar5", "vol_ratio"]
    X = np.nan_to_num(df[feats].to_numpy(dtype=float), nan=0.0, posinf=50.0, neginf=-50.0)
    model = IsolationForest(n_estimators=300, contamination=0.03, random_state=0).fit(X)
    df["anomaly_score"] = -model.score_samples(X)
    df["anomaly"] = model.predict(X) == -1
    df["anomaly_pct"] = df["anomaly_score"].rank(pct=True)
    return df


# ---------------------------------------------------------------- portfolio
def portfolio_exposure(m: Market, holdings: pd.DataFrame, pos: int, scores: pd.DataFrame,
                       rf: float = 0.10) -> dict:
    h = holdings.copy()
    h["ticker"] = h["ticker"].str.upper().str.strip()
    unknown = sorted(set(h.ticker) - set(m.prices.columns))
    h = h[h.ticker.isin(m.prices.columns)].groupby("ticker", as_index=False)["shares"].sum()
    h["price"] = [float(m.prices[t].iloc[pos]) for t in h.ticker]
    h["value"] = h.shares * h.price
    h["weight"] = h.value / h.value.sum()
    sc = scores.set_index("ticker")
    h["mrs"] = [sc.loc[t, "mrs"] for t in h.ticker]
    h["tier"] = [sc.loc[t, "tier"] for t in h.ticker]
    h["sector"] = [m.meta.loc[t, "sector"] for t in h.ticker]
    h["free_float"] = [m.meta.loc[t, "free_float"] for t in h.ticker]
    rets = m.returns.iloc[pos - 119:pos + 1]
    mret = m.index_returns.iloc[pos - 119:pos + 1].to_numpy()
    h["beta"] = [market_model(rets[t].to_numpy(), mret)["beta"] for t in h.ticker]
    h["car"] = [scores.set_index("ticker").loc[t, "metrics"]["car"] for t in h.ticker]

    # risk-aware rebalance: exit Critical, halve Elevated, spread the freed
    # weight across Normal/Watch names pro rata
    new_w = h.weight.copy()
    new_w[h.tier == "Critical"] = 0.0
    new_w[h.tier == "Elevated"] *= 0.5
    freed = 1 - new_w.sum()
    keep = h.tier.isin(["Normal", "Watch"])
    if keep.any() and freed > 0:
        new_w[keep] += freed * h.weight[keep] / h.weight[keep].sum()
    h["new_weight"] = new_w / new_w.sum()

    def stats_for(w):
        pr = rets[h.ticker].to_numpy() @ w.to_numpy()
        ann_ret = (1 + pr).prod() ** (252 / len(pr)) - 1
        ann_vol = pr.std(ddof=1) * np.sqrt(252)
        return dict(mrs=float((w * h.mrs).sum()), beta=float((w * h.beta).sum()),
                    ret=float(ann_ret), vol=float(ann_vol),
                    sharpe=float((ann_ret - rf) / ann_vol) if ann_vol > 0 else 0.0,
                    hhi=float((w ** 2).sum()), eff_n=float(1 / (w ** 2).sum()),
                    flagged=float(w[h.tier.isin(["Elevated", "Critical"])].sum()),
                    low_float=float(w[h.free_float < 0.20].sum()),
                    reversal_loss=float((w * h.car.clip(lower=0) *
                                         h.tier.isin(["Elevated", "Critical"])).sum()))

    before, after = stats_for(h.weight), stats_for(h.new_weight)
    tips = []
    for _, row in h.sort_values("mrs", ascending=False).iterrows():
        if row.tier == "Critical":
            tips.append(f"{row.ticker} has a Critical activity score ({row.mrs:.0f}) and is {row.weight:.0%} "
                        f"of the portfolio: review the reasons before holding or adding.")
        elif row.tier == "Elevated":
            tips.append(f"{row.ticker} is Elevated ({row.mrs:.0f}): check the reasons before adding.")
    big = h[h.weight > 0.25]
    for _, row in big.iterrows():
        tips.append(f"{row.ticker} is {row.weight:.0%} of the portfolio: single-name concentration above 25%.")
    sect = h.groupby("sector").weight.sum()
    if sect.max() > 0.40:
        tips.append(f"{sect.idxmax()} is {sect.max():.0%} of the portfolio: consider diversifying across sectors.")
    if before["low_float"] > 0.25:
        tips.append(f"{before['low_float']:.0%} sits in low free-float stocks (under 20%), "
                    f"which are easier to manipulate and harder to exit.")
    if not tips:
        tips.append("No high-risk holdings and no concentration issues found.")
    return dict(table=h, before=before, after=after, tips=tips, unknown=unknown,
                sectors=h.groupby("sector")[["weight", "new_weight"]].sum().reset_index())
