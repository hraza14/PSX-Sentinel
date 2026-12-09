"""Live PSX data.

Fetches real end-of-day data from the PSX Data Portal (dps.psx.com.pk) through
the open-source `psxdata` library, which handles PSX's request token, retries
and rate limits. The result is saved as a snapshot on disk, so the app opens
instantly and keeps working offline after one successful fetch.

What comes from PSX
    * daily OHLCV for every stock in the universe (KSE-100 by default, plus any
      extra symbols in config/extra_symbols.txt)
    * the KSE-100 index series (falls back to an equal-weighted proxy of the
      universe if PSX does not serve it)
    * company names and sectors (symbols list), P/E and free float (screener,
      KSE-100 constituent table)
    * financial-results filings (financial reports list) as material events,
      plus any rows you add to config/announcements.csv

What PSX does not publish (so live mode cannot use it)
    * order-level data (orders, cancels, client IDs) -> the trading-activity
      layer uses volume and turnover signals instead
    * sponsor/director trades -> omitted
"""
from __future__ import annotations

import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .market import Market

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "data" / "live_snapshot.pkl"
EXTRA_SYMBOLS = ROOT / "config" / "extra_symbols.txt"
MANUAL_ANNOUNCEMENTS = ROOT / "config" / "announcements.csv"
HISTORY_DAYS = 320          # trading days kept per stock
MIN_HISTORY = 200           # stocks with less history are skipped

Progress = Callable[[float, str], None]


def _noop(_p: float, _m: str) -> None:
    pass


def read_extra_symbols() -> list[str]:
    if not EXTRA_SYMBOLS.exists():
        return []
    out = []
    for line in EXTRA_SYMBOLS.read_text(encoding="utf-8").splitlines():
        s = line.split("#")[0].strip().upper()
        if s:
            out.append(s)
    return out


def _parse_timeseries(payload) -> pd.Series:
    """Parse PSX /timeseries/eod JSON: {"data": [[unix_time, close, volume, ...], ...]}."""
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not rows:
        return pd.Series(dtype=float)
    ts = np.array([r[0] for r in rows], dtype=float)
    unit = "ms" if ts.max() > 1e11 else "s"
    dates = pd.to_datetime(ts, unit=unit).normalize()
    close = pd.Series([float(r[1]) for r in rows], index=dates)
    return close[~close.index.duplicated(keep="last")].sort_index()


def fetch_index_series(client) -> tuple[pd.Series, str]:
    """KSE-100 daily closes. Tries the PSX timeseries endpoint, then the
    historical endpoint. Returns (series, source) or (empty, reason)."""
    from psxdata.constants import BASE_URL
    from psxdata.scrapers.base import BaseScraper

    errors = []
    try:
        scr = BaseScraper()
        resp = scr._request("GET", BASE_URL + "/timeseries/eod/KSE100")
        s = _parse_timeseries(resp.json())
        if len(s) > 100:
            return s, "PSX KSE-100 (timeseries)"
        errors.append("timeseries returned too few rows")
    except Exception as e:  # noqa: BLE001
        errors.append(f"timeseries: {e}")
    try:
        df = client.stocks("KSE100")
        if len(df) > 100:
            s = df.set_index(pd.to_datetime(df["date"]).dt.normalize())["close"].astype(float)
            return s[~s.index.duplicated(keep="last")].sort_index(), "PSX KSE-100 (historical)"
        errors.append("historical returned too few rows")
    except Exception as e:  # noqa: BLE001
        errors.append(f"historical: {e}")
    return pd.Series(dtype=float), "; ".join(errors)


def _free_float_table(client, screener: pd.DataFrame) -> pd.DataFrame:
    """Free float % and free-float shares, from the KSE-100 constituent table
    where possible, otherwise from the screener."""
    out = pd.DataFrame(index=screener.symbol if "symbol" in screener else [])
    out["free_float"] = np.nan
    out["ff_shares"] = np.nan
    try:
        idx = client.indices("KSE100")
        if not idx.empty and {"symbol", "freefloat_m", "market_cap_m"} <= set(idx.columns):
            idx = idx.set_index("symbol")
            px = screener.set_index("symbol")["price"] if "price" in screener else pd.Series(dtype=float)
            for sym, r in idx.iterrows():
                p = px.get(sym, np.nan)
                if pd.notna(p) and r.market_cap_m and r.freefloat_m:
                    out.loc[sym, "free_float"] = float(r.freefloat_m) * float(p) / float(r.market_cap_m)
                    out.loc[sym, "ff_shares"] = float(r.freefloat_m) * 1e6
    except Exception:  # noqa: BLE001
        pass
    if "free_float" in screener.columns:
        for sym, v in screener.set_index("symbol")["free_float"].items():
            if sym in out.index and pd.notna(out.loc[sym, "free_float"]):
                continue
            if pd.isna(v):
                continue
            v = float(v)
            pct = v if 0 < v <= 1 else v / 100 if 1 < v <= 100 else np.nan
            out.loc[sym, "free_float"] = pct
    out["free_float"] = out["free_float"].clip(0.01, 1.0)
    return out


def fetch_live_market(extra: list[str] | None = None, use_kse100: bool = True,
                      progress: Progress = _noop) -> tuple[Market, dict]:
    import psxdata

    client = psxdata.PSXClient()
    report = {"started": datetime.now().isoformat(timespec="seconds"), "failed": {}, "skipped": {}}

    progress(0.02, "Loading the PSX symbol list and screener…")
    symbols = client.symbols()
    screener = client.screener()
    if screener.empty:
        raise RuntimeError("PSX screener returned no data.")
    names = symbols.set_index("symbol") if not symbols.empty else pd.DataFrame()

    universe: list[str] = []
    if use_kse100:
        progress(0.05, "Loading KSE-100 constituents…")
        try:
            universe = client.tickers(index="KSE100")
        except Exception as e:  # noqa: BLE001
            report["kse100_error"] = str(e)
    for s in (extra or []):
        if s not in universe:
            universe.append(s)
    if not universe:
        raise RuntimeError("No symbols to fetch (KSE-100 list unavailable and no extra symbols).")

    progress(0.08, "Loading the KSE-100 index…")
    index, index_source = fetch_index_series(client)

    closes, vols, highs, lows = {}, {}, {}, {}
    n = len(universe)
    for i, sym in enumerate(universe):
        progress(0.10 + 0.80 * i / n, f"Prices {i + 1}/{n}: {sym}")
        try:
            df = client.stocks(sym)
        except Exception as e:  # noqa: BLE001
            report["failed"][sym] = str(e)[:200]
            continue
        if df is None or df.empty:
            report["failed"][sym] = "no data"
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.drop_duplicates("date", keep="last").set_index("date").sort_index().tail(HISTORY_DAYS + 5)
        if len(df) < MIN_HISTORY:
            report["skipped"][sym] = f"only {len(df)} sessions of history"
            continue
        closes[sym] = df["close"].astype(float)
        vols[sym] = pd.to_numeric(df["volume"], errors="coerce").astype(float)
        highs[sym] = df["high"].astype(float)
        lows[sym] = df["low"].astype(float)

    if len(closes) < 5:
        raise RuntimeError(f"Only {len(closes)} stocks loaded; check the failures list.")

    progress(0.92, "Aligning dates and building the market…")
    prices = pd.DataFrame(closes)
    # trading calendar: dates on which at least half the universe traded
    counts = prices.notna().sum(axis=1)
    cal = counts[counts >= 0.5 * prices.shape[1]].index
    cal = cal[-HISTORY_DAYS:]
    prices = prices.reindex(cal).ffill(limit=5)
    volume = pd.DataFrame(vols).reindex(cal).fillna(0.0)
    keep = prices.columns[prices.notna().all()]
    for sym in prices.columns.difference(keep):
        report["skipped"][sym] = "gaps in price history"
    prices, volume = prices[keep], volume[keep]

    if len(index) > 100:
        idx = index.reindex(cal).ffill().bfill()
    else:
        rets = prices.pct_change().fillna(0).mean(axis=1)
        idx = 100000 * (1 + rets).cumprod()
        index_source = f"Equal-weighted proxy of {prices.shape[1]} stocks (KSE-100 unavailable: {index_source})"
    idx.name = "KSE-100"

    # fundamentals and sectors
    scr = screener.drop_duplicates("symbol").set_index("symbol")
    ff = _free_float_table(client, screener.drop_duplicates("symbol"))
    sector_name = names["sector_name"] if "sector_name" in names else pd.Series(dtype=str)
    sec_code = scr["sector"] if "sector" in scr else pd.Series(dtype=float)
    pe_all = scr["pe_ratio"] if "pe_ratio" in scr else pd.Series(dtype=float)
    valid_pe = pe_all[(pe_all > 0) & (pe_all < 200)]
    sector_pe = valid_pe.groupby(sec_code.reindex(valid_pe.index)).median()

    meta_rows = []
    for sym in prices.columns:
        code = sec_code.get(sym, np.nan)
        pe = pe_all.get(sym, np.nan)
        meta_rows.append(dict(
            ticker=sym,
            company=str(names["name"].get(sym, sym)) if "name" in names else sym,
            sector=str(sector_name.get(sym, "Unknown")).title() if len(sector_name) else "Unknown",
            pe=float(pe) if pd.notna(pe) and 0 < pe < 200 else np.nan,
            sector_pe=float(sector_pe.get(code, np.nan)) if pd.notna(code) else np.nan,
            free_float=float(ff["free_float"].get(sym, np.nan)) if sym in ff.index else np.nan,
            ff_shares=float(ff["ff_shares"].get(sym, np.nan)) if sym in ff.index else np.nan,
            market_cap=float(scr["market_cap"].get(sym, np.nan)) if "market_cap" in scr else np.nan,
            sponsor=np.nan, scenario="Live PSX data",
        ))
    meta = pd.DataFrame(meta_rows).set_index("ticker")

    # material events: financial results filings + manual list
    progress(0.96, "Loading financial-results filings…")
    ann_rows = []
    try:
        fr = client.fundamentals()
        if not fr.empty and {"symbol", "posting_date"} <= set(fr.columns):
            fr = fr[fr.symbol.isin(prices.columns)]
            for r in fr.itertuples():
                if pd.isna(r.posting_date):
                    continue
                kind = getattr(r, "type", "") or "Financial results"
                per = getattr(r, "period_ended", None)
                per_s = f" for period ended {pd.Timestamp(per):%d %b %Y}" if per is not None and pd.notna(per) else ""
                ann_rows.append((pd.Timestamp(r.posting_date).normalize(), r.symbol,
                                 "Financial results", True, f"{kind} results posted{per_s}"))
    except Exception as e:  # noqa: BLE001
        report["filings_error"] = str(e)[:200]
    if MANUAL_ANNOUNCEMENTS.exists():
        try:
            man = pd.read_csv(MANUAL_ANNOUNCEMENTS)
            for r in man.itertuples():
                ann_rows.append((pd.Timestamp(r.date).normalize(), str(r.symbol).upper(),
                                 str(getattr(r, "category", "Announcement")),
                                 str(getattr(r, "material", "yes")).strip().lower() in ("1", "true", "yes", "y"),
                                 str(r.headline)))
        except Exception as e:  # noqa: BLE001
            report["manual_announcements_error"] = str(e)[:200]
    ann = pd.DataFrame(ann_rows, columns=["date", "ticker", "category", "material", "headline"])
    ann["date"] = pd.to_datetime(ann["date"])
    ann["material"] = ann["material"].astype(bool)
    ann = ann.drop_duplicates().sort_values(["date", "ticker"]).reset_index(drop=True)

    m = Market(
        dates=prices.index, index=idx, prices=prices, volume=volume, meta=meta, flow={},
        announcements=ann,
        insider=pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=str),
                              "party": pd.Series(dtype=str), "side": pd.Series(dtype=str),
                              "shares": pd.Series(dtype=float)}),
        mode="live",
        info={"fetched_at": datetime.now().strftime("%d %b %Y, %H:%M"), "index_source": index_source,
              "n_stocks": prices.shape[1], "last_session": prices.index[-1].strftime("%d %b %Y"),
              "highs": pd.DataFrame(highs).reindex(prices.index)[prices.columns],
              "lows": pd.DataFrame(lows).reindex(prices.index)[prices.columns]},
    )
    report["loaded"] = prices.shape[1]
    report["index_source"] = index_source
    report["finished"] = datetime.now().isoformat(timespec="seconds")
    progress(1.0, f"Loaded {prices.shape[1]} stocks.")
    return m, report


def save_snapshot(m: Market, report: dict) -> None:
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    with open(SNAPSHOT, "wb") as f:
        pickle.dump({"market": m, "report": report, "saved": time.time()}, f)


def load_snapshot() -> tuple[Market | None, dict | None]:
    if not SNAPSHOT.exists():
        return None, None
    try:
        with open(SNAPSHOT, "rb") as f:
            d = pickle.load(f)
        return d["market"], d["report"]
    except Exception:  # noqa: BLE001
        return None, None
