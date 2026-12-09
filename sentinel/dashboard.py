"""Calculations the Streamlit app runs on data/latest.json (all real PSX data)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TIERS = [(30, "Normal", "#2F7D5B"), (55, "Watch", "#B8901A"), (75, "Elevated", "#D9822B"), (100, "Critical", "#B23A3A")]
TIER_COLOR = {n: c for _, n, c in TIERS}
LIVE_SAMPLE = ["OGDC", "LUCK", "HBL", "MEBL", "SYS", "FFC", "PSO", "HUBC", "MCB", "EFERT", "PPL", "UBL"]


def tier_of(score: float) -> str:
    for upper, name, _ in TIERS:
        if score <= upper:
            return name
    return "Critical"


class Data:
    """latest.json, with returns as numpy arrays."""

    def __init__(self, path: Path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.meta = raw["meta"]
        self.dates = pd.to_datetime(raw["dates"])
        self.index = np.array(raw["index"], dtype=float)
        self.stocks = raw["stocks"]
        self.n = len(self.dates)
        self._ret = {}

    @property
    def tickers(self) -> list[str]:
        return sorted(self.stocks, key=lambda t: -self.stocks[t]["score"])

    def close(self, tk: str) -> np.ndarray:
        return np.array(self.stocks[tk]["close"], dtype=float)

    def returns(self, tk: str | None) -> np.ndarray:
        key = tk or "__index"
        if key not in self._ret:
            c = self.index if tk is None else self.close(tk)
            r = np.zeros_like(c)
            r[1:] = c[1:] / c[:-1] - 1
            self._ret[key] = r
        return self._ret[key]

    def table(self) -> pd.DataFrame:
        rows = []
        for tk, s in self.stocks.items():
            c = s["close"]
            h = s["hist"]
            rows.append({
                "Ticker": tk, "Company": s["name"], "Sector": s["sector"], "Price": c[-1],
                "1 day": c[-1] / c[-2] - 1, "20 days": c[-1] / c[-21] - 1, "Score": s["score"], "Tier": s["tier"],
                "vs yesterday": (h[-1][0] - h[-2][0]) if len(h) > 1 else 0.0, "ML": "Yes" if s["ml"] else "",
                "Top reason": s["reasons"][0][2] if s["reasons"] else "Nothing unusual",
            })
        return pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)


def market_model(y: np.ndarray, x: np.ndarray) -> dict:
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sigma = resid.std(ddof=2)
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else 0.0
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "sigma": float(sigma), "r2": float(r2), "n": len(y)}


def event_study(d: Data, tk: str, pos: int, est=(-150, -31), win=(-5, 4)) -> dict:
    r, rm = d.returns(tk), d.returns(None)
    e0, e1, w0, w1 = pos + est[0], pos + est[1], pos + win[0], pos + win[1]
    if e0 < 1 or w1 > d.n - 1 or e1 >= w0 or w0 > w1:
        raise ValueError("Not enough history for these windows: move the event date or shorten the windows.")
    mm = market_model(r[e0:e1 + 1], rm[e0:e1 + 1])
    idx = np.arange(w0, w1 + 1)
    exp = mm["alpha"] + mm["beta"] * rm[idx]
    ar = r[idx] - exp
    frame = pd.DataFrame({"Day": idx - pos, "Date": d.dates[idx], "Return": r[idx], "KSE-100": rm[idx],
                          "Expected": exp, "AR": ar, "CAR": np.cumsum(ar)})
    car = float(ar.sum())
    t = car / (mm["sigma"] * math.sqrt(len(idx))) if mm["sigma"] > 0 else 0.0
    p = float(2 * (1 - stats.t.cdf(abs(t), df=mm["n"] - 2)))
    return {**mm, "frame": frame, "car": car, "t": t, "p": p}


def sample_portfolio(d: Data) -> pd.DataFrame:
    picks = [t for t in LIVE_SAMPLE if t in d.stocks][:6]
    for t in d.tickers[:2]:
        if t not in picks:
            picks.append(t)
    for t in d.tickers:
        if len(picks) >= 4:
            break
        if t not in picks:
            picks.append(t)
    return pd.DataFrame({"Ticker": picks,
                         "Shares": [max(10, int(round(250_000 / d.close(t)[-1] / 10) * 10)) for t in picks]})


def exposure(d: Data, holdings: pd.DataFrame, rf: float = 0.10) -> dict | None:
    h = holdings.dropna().copy()
    h["Ticker"] = h["Ticker"].astype(str).str.upper().str.strip()
    unknown = sorted(set(h.Ticker) - set(d.stocks))
    h = h[h.Ticker.isin(d.stocks) & (pd.to_numeric(h.Shares, errors="coerce") > 0)]
    if h.empty:
        return None
    h = h.groupby("Ticker", as_index=False)["Shares"].sum()
    pos = d.n - 1
    rm = d.returns(None)[pos - 119:pos + 1]
    rows = []
    for tk, sh in zip(h.Ticker, h.Shares):
        s = d.stocks[tk]
        price = s["close"][-1]
        car = s["metrics"].get("car")
        rows.append({"Ticker": tk, "Sector": s["sector"], "Shares": float(sh), "Price": price, "Value": sh * price,
                     "Score": s["score"], "Tier": s["tier"], "Free float": s.get("free_float"),
                     "Beta": market_model(d.returns(tk)[pos - 119:pos + 1], rm)["beta"],
                     "car": car if car is not None else 0.0})
    t = pd.DataFrame(rows)
    t["Weight"] = t.Value / t.Value.sum()
    nw = t.Weight.where(t.Tier != "Critical", 0.0)
    nw = nw.where(t.Tier != "Elevated", nw * 0.5)
    freed = 1 - nw.sum()
    keep = t.Tier.isin(["Normal", "Watch"])
    if keep.any() and freed > 0:
        nw[keep] += freed * t.Weight[keep] / t.Weight[keep].sum()
    t["Suggested"] = nw / nw.sum()
    R = np.column_stack([d.returns(tk)[pos - 119:pos + 1] for tk in t.Ticker])
    flagged = t.Tier.isin(["Elevated", "Critical"])
    lowff = t["Free float"].astype(float).fillna(1.0) < 0.20

    def stats_for(w: pd.Series) -> dict:
        pr = R @ w.to_numpy()
        ret = float(np.prod(1 + pr) ** (252 / len(pr)) - 1)
        vol = float(pr.std(ddof=1) * math.sqrt(252))
        return {"score": float((w * t.Score).sum()), "beta": float((w * t.Beta).sum()), "ret": ret, "vol": vol,
                "sharpe": (ret - rf) / vol if vol > 0 else 0.0, "effn": float(1 / (w ** 2).sum()),
                "flagged": float(w[flagged].sum()), "lowff": float(w[lowff].sum()),
                "rev": float((w * t.car.clip(lower=0) * flagged).sum())}

    before, after = stats_for(t.Weight), stats_for(t.Suggested)
    tips = []
    for _, r in t.sort_values("Score", ascending=False).iterrows():
        if r.Tier == "Critical":
            tips.append(f"**{r.Ticker}** has a Critical activity score ({r.Score:.0f}) and is {r.Weight:.0%} of the "
                        f"portfolio: review the reasons before holding or adding.")
        elif r.Tier == "Elevated":
            tips.append(f"**{r.Ticker}** is Elevated ({r.Score:.0f}): check the reasons before adding.")
    for _, r in t[t.Weight > 0.25].iterrows():
        tips.append(f"**{r.Ticker}** is {r.Weight:.0%} of the portfolio: single-stock concentration above 25%.")
    sect = t.groupby("Sector")[["Weight", "Suggested"]].sum().sort_values("Weight", ascending=False)
    if len(sect) and sect.Weight.iloc[0] > 0.40:
        tips.append(f"**{sect.index[0]}** is {sect.Weight.iloc[0]:.0%} of the portfolio: consider spreading across sectors.")
    if before["lowff"] > 0.25:
        tips.append(f"{before['lowff']:.0%} sits in low free-float stocks (under 20%), which are easier to push and harder to exit.")
    if not tips:
        tips.append("No flagged holdings and no concentration issues found.")
    return {"table": t, "before": before, "after": after, "tips": tips, "sectors": sect.reset_index(),
            "unknown": unknown, "value": float(t.Value.sum())}
