"""PSX Sentinel: unusual trading activity on the Pakistan Stock Exchange.

Run locally with run_windows.bat, or:  streamlit run app.py
Reads data/latest.json, written by fetch_live_data.py from real PSX data.
"""
from __future__ import annotations

import html
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sentinel.dashboard import TIER_COLOR, TIERS, Data, event_study, exposure, sample_portfolio, tier_of
from sentinel.report import df_table, evidence_html

ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(os.environ.get("SENTINEL_DATA", ROOT / "data" / "latest.json"))
PKT = ZoneInfo("Asia/Karachi")
NAVY, GREEN, GREY = "#0F1B2D", "#0B6E50", "#9AA5B4"

st.set_page_config(page_title="PSX Sentinel", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');
.block-container{padding-top:4.2rem;padding-bottom:2rem;max-width:1320px}
h1,h2,h3{font-family:'Space Grotesk',sans-serif !important;letter-spacing:-.01em}
.hero{background:linear-gradient(120deg,#0F1B2D 0%,#16263D 70%,#0B4F3A 140%);color:#EEF1F4;border-radius:16px;
  padding:18px 24px;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.hero .brand{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;color:#fff}
.hero .tag{color:#B8C4D2;font-size:14px;margin-top:2px}
.hero .meta{font-size:13px;color:#B8C4D2;text-align:right;line-height:1.6}
.hero .meta b{color:#fff}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#3CCB95;margin-right:6px;box-shadow:0 0 0 3px rgba(60,203,149,.25)}
.eyebrow{text-transform:uppercase;letter-spacing:.1em;font-size:12px;font-weight:600;color:#0B6E50;margin:0}
.tile{background:#fff;border:1px solid #E4E1D8;border-left:6px solid #ccc;border-radius:14px;padding:14px 16px;
  box-shadow:0 1px 2px rgba(15,27,45,.05),0 6px 18px rgba(15,27,45,.05)}
.tile .l{font-size:13px;color:#5B6676}.tile .v{font-family:'Space Grotesk',sans-serif;font-size:30px;font-weight:700;line-height:1.2}
.tile .d{font-size:13px;font-weight:600}
.card{background:#fff;border:1px solid #E4E1D8;border-radius:14px;padding:16px 18px;
  box-shadow:0 1px 2px rgba(15,27,45,.05),0 6px 18px rgba(15,27,45,.05);height:100%}
.flag{display:flex;gap:14px;align-items:flex-start;border-left:6px solid #ccc;min-height:150px;margin-bottom:8px}
.flag .tk{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:18px}
.flag .nm{color:#5B6676;font-size:13px}.flag .why{font-size:13px;margin-top:6px}
.chip{display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;font-size:12px;font-weight:600;vertical-align:middle}
.big{font-family:'Space Grotesk',sans-serif;font-size:64px;font-weight:700;line-height:1}
.layer{margin:10px 0}.layer .top{display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px}
.layer .bar{height:10px;border-radius:6px;background:#EEECE5;overflow:hidden}.layer .bar i{display:block;height:100%;border-radius:6px}
.reason{border-left:4px solid #0B6E50;background:#E5F2EC;padding:9px 13px;border-radius:8px;margin-bottom:9px;font-size:14px}
.reason small{display:block;color:#5B6676;margin-top:2px}
.note{background:#EEF4FB;border-left:4px solid #3A6EA5;padding:9px 13px;border-radius:8px;font-size:14px;margin-top:6px}
.kv{width:100%;border-collapse:collapse;font-size:14px}.kv td{padding:7px 2px;border-bottom:1px solid #F0EEE8}
.kv td:last-child{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}.kv td:first-child{color:#5B6676}
.up{color:#2F7D5B}.down{color:#B23A3A}.muted{color:#5B6676}
.foot{color:#5B6676;font-size:13px;border-top:1px solid #E4E1D8;margin-top:28px;padding-top:12px}
div[data-testid="stMetricValue"]{font-family:'Space Grotesk',sans-serif}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading the latest PSX data…")
def load(path: str, mtime: float) -> Data:
    return Data(Path(path))


def run_fetch() -> None:
    import fetch_live_data
    with st.status("Fetching the latest PSX session (a few minutes the first time)…", expanded=True) as box:
        code = fetch_live_data.main(["--out", str(DATA_PATH)])
        box.update(label="Done" if code == 0 else "Could not fetch PSX data", state="complete" if code == 0 else "error")
    st.cache_resource.clear()
    st.rerun()


if not DATA_PATH.exists():
    st.title("PSX Sentinel")
    st.info("No PSX data yet. Run `run_windows.bat` (or `python fetch_live_data.py`) to download the last "
            "PSX session, or fetch it now.")
    if st.button("Fetch PSX data now", type="primary"):
        run_fetch()
    st.stop()

D = load(str(DATA_PATH), DATA_PATH.stat().st_mtime)
M = D.meta
LN = M["layer_names"]
W = M["weights"]


# ------------------------------------------------------------------ helpers
def esc(s) -> str:
    return html.escape(str(s))


def pct(v, d=0, sign=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:+.{d}%}" if sign else f"{v:.{d}%}"


def num(v, d=1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{d}f}"


def chip(t: str) -> str:
    return f'<span class="chip" style="background:{TIER_COLOR[t]}">{t}</span>'


def ring(score: float, color: str, size: int = 60) -> str:
    r = size / 2 - 5
    c = 2 * np.pi * r
    f = max(0.0, min(1.0, score / 100))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="flex:none">'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="#EEECE5" stroke-width="6"/>'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="{color}" stroke-width="6" stroke-linecap="round" '
            f'stroke-dasharray="{c*f} {c}" transform="rotate(-90 {size/2} {size/2})"/>'
            f'<text x="50%" y="50%" dominant-baseline="central" text-anchor="middle" font-family="Space Grotesk, Inter, Arial, sans-serif" '
            f'font-weight="700" font-size="{size*0.3}" fill="#1A2333">{round(score)}</text></svg>')


def fig_base(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
                      font=dict(family="Inter, Arial, sans-serif", size=12), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0), paper_bgcolor="rgba(0,0,0,0)", **kw)
    return fig


def tier_bands(fig, **kw):
    lo = 0
    for upper, _, color in TIERS:
        fig.add_hrect(y0=lo, y1=upper, fillcolor=color, opacity=0.08, line_width=0, **kw)
        lo = upper


def go_stock(tk: str) -> None:
    st.session_state["stock"] = tk
    st.switch_page(PAGE_STOCK)


def fmt_date(d, long=False) -> str:
    d = pd.Timestamp(d)
    return d.strftime("%A, %d %B %Y") if long else d.strftime("%d %b %Y")


# ------------------------------------------------------------------ header
updated = datetime.strptime(M["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(PKT)
st.markdown(f"""<div class="hero"><div><div class="brand">🛡️ PSX Sentinel</div>
<div class="tag">Unusual trading activity on the Pakistan Stock Exchange, explained</div></div>
<div class="meta"><span class="dot"></span>Live PSX data · last trading session <b>{fmt_date(M['last_session'], long=True)}</b><br>
<b>{M['n_stocks']}</b> stocks · updated {updated:%d %b %Y, %H:%M} PKT</div></div>""", unsafe_allow_html=True)


# ================================================================== pages
def page_watchlist():
    t = D.table()
    n = D.n
    idx_chg = D.index[-1] / D.index[-2] - 1
    st.markdown('<p class="eyebrow">Daily watchlist</p>', unsafe_allow_html=True)
    st.title("Unusual activity on the PSX")
    st.caption(f"Every stock scored after the close of {fmt_date(M['last_session'], long=True)}. "
               f"Select a row to see why it scored that way.")

    counts = t.Tier.value_counts()
    cols = st.columns(5)
    for col, (_, name, color) in zip(cols, reversed(TIERS)):
        col.markdown(f'<div class="tile" style="border-left-color:{color}"><div class="l">{name}</div>'
                     f'<div class="v">{int(counts.get(name, 0))}</div><div class="d muted">stocks</div></div>',
                     unsafe_allow_html=True)
    cols[4].markdown(f'<div class="tile" style="border-left-color:{NAVY}"><div class="l">KSE-100</div>'
                     f'<div class="v">{D.index[-1]:,.0f}</div><div class="d {"up" if idx_chg >= 0 else "down"}">'
                     f'{idx_chg:+.2%} on the day</div></div>', unsafe_allow_html=True)

    flagged = t[t.Tier != "Normal"].head(4)
    top = flagged if len(flagged) else t.head(4)
    st.subheader("Stocks to look at today" if len(flagged) else "Highest scores today")
    cols = st.columns(4)
    for col, (_, r) in zip(cols, top.iterrows()):
        c = TIER_COLOR[r.Tier]
        col.markdown(f'<div class="card flag" style="border-left-color:{c}">{ring(r.Score, c)}<div>'
                     f'<div class="tk">{esc(r.Ticker)} {chip(r.Tier)}</div><div class="nm">{esc(r.Company)}</div>'
                     f'<div class="why">{esc(r["Top reason"])}</div></div></div>', unsafe_allow_html=True)
        if col.button(f"Open {r.Ticker} →", key=f"open_{r.Ticker}", width="stretch"):
            go_stock(r.Ticker)

    st.write("")
    f1, f2, f3 = st.columns([2, 2, 3])
    q = f1.text_input("Search", placeholder="Ticker or company…", label_visibility="collapsed")
    sectors = f2.multiselect("Sector", sorted(t.Sector.unique()), placeholder="All sectors", label_visibility="collapsed")
    tiers = f3.segmented_control("Tier", [n for _, n, _ in TIERS], selection_mode="multi", label_visibility="collapsed")
    v = t.copy()
    if q:
        v = v[(v.Ticker + " " + v.Company).str.lower().str.contains(q.lower(), regex=False)]
    if sectors:
        v = v[v.Sector.isin(sectors)]
    if tiers:
        v = v[v.Tier.isin(tiers)]
    show = v.assign(**{"1 day": v["1 day"] * 100, "20 days": v["20 days"] * 100}).reset_index(drop=True)
    styled = show.style.apply(lambda col: [f"background-color:{TIER_COLOR.get(x, '')};color:white;font-weight:600"
                                           for x in col], subset=["Tier"])
    ev = st.dataframe(
        styled, hide_index=True, width="stretch", height=min(38 + 35 * len(show), 720),
        on_select="rerun", selection_mode="single-row", key="wl_table",
        column_config={
            "Price": st.column_config.NumberColumn("Price (Rs)", format="%.2f"),
            "1 day": st.column_config.NumberColumn(format="%+.1f%%"),
            "20 days": st.column_config.NumberColumn(format="%+.1f%%"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            "vs yesterday": st.column_config.NumberColumn(format="%+.0f"),
            "ML": st.column_config.TextColumn(help="Flagged today by the Isolation Forest anomaly check"),
            "Top reason": st.column_config.TextColumn(width="large"),
        })
    if ev and ev.selection.rows:
        go_stock(show.iloc[ev.selection.rows[0]].Ticker)
    st.caption(f"{n} sessions of price history per stock. Tiers: Normal 0–30, Watch 31–55, Elevated 56–75, Critical 76–100.")
    st.download_button("Download the watchlist (CSV)", t.to_csv(index=False).encode(),
                       f"psx_sentinel_watchlist_{M['last_session']}.csv", "text/csv")


def stock_evidence(tk: str) -> str:
    s, m = D.stocks[tk], D.stocks[tk]["metrics"]
    summary = {
        "Stock": f"{tk} · {s['name']}", "Sector": s["sector"], "Last trading session": fmt_date(M["last_session"]),
        M["score_name"]: f"{s['score']:.0f} / 100 ({s['tier']})",
        f"{LN['flow']} / {LN['ret']} / {LN['fund']}": f"{s['layers']['flow']:.0f} / {s['layers']['ret']:.0f} / {s['layers']['fund']:.0f}",
        "CAR, last 20 sessions": f"{pct(m.get('car'), 1, True)} (t = {num(m.get('t'), 2)})",
        "Volume vs normal": f"{num(m.get('vol_ratio'))}x", "P/E vs sector median": f"{num(m.get('pe'))} vs {num(m.get('peer_pe'))}",
        "Free float": pct(s.get("free_float")),
        "ML anomaly check": "Flagged today" if s["ml"] else f"{s['ml_recent']} of the last 10 sessions flagged",
    }
    reasons = "<ul>" + "".join(f"<li><b>{esc(l)}</b>: {esc(x)} (+{p} pts)</li>" for p, l, x in s["reasons"]) + "</ul>"
    if s["notes"]:
        reasons += "<p><b>Context:</b> " + esc("; ".join(s["notes"])) + "</p>"
    hd = M["history_dates"]
    hist = pd.DataFrame([{"Date": fmt_date(hd[i]), "Score": round(h[0]), "Tier": tier_of(h[0]), LN["flow"]: round(h[1]),
                          LN["ret"]: round(h[2]), LN["fund"]: round(h[3])} for i, h in enumerate(s["hist"])][::-1])
    ann = pd.DataFrame([{"Date": fmt_date(D.dates[a[0]]), "Filing": a[1]} for a in s["ann"] if a[0] > D.n - 120][::-1])
    return evidence_html(f"SEN-{M['last_session'].replace('-', '')}-{tk}", f"{tk} · {s['name']}: unusual trading activity",
                         s["tier"], TIER_COLOR[s["tier"]], summary,
                         [("Why the score is high", reasons), ("Score timeline (last 40 sessions)", df_table(hist)),
                          ("Results filings, last 120 sessions", df_table(ann) if len(ann) else "<p>None.</p>")])


def page_stock():
    order = D.tickers
    want = st.session_state.get("stock") or st.query_params.get("stock") or order[0]
    want = want if want in D.stocks else order[0]
    st.markdown('<p class="eyebrow">Stock lookup</p>', unsafe_allow_html=True)
    top_l, top_r = st.columns([3, 2])
    tk = top_r.selectbox("Stock", order, index=order.index(want),
                         format_func=lambda t: f"{t} · {D.stocks[t]['name']}  ({D.stocks[t]['score']:.0f})")
    st.session_state["stock"] = tk
    st.query_params["stock"] = tk
    s, m = D.stocks[tk], D.stocks[tk]["metrics"]
    c = s["close"]
    d1 = c[-1] / c[-2] - 1
    top_l.title(f"{tk} · {s['name']}")
    top_l.caption(f"{s['sector']} · free float {pct(s.get('free_float'))} · shareable link: add ?stock={tk} to the app address")

    col1, col2, col3 = st.columns(3)
    h = s["hist"]
    prev = h[-2][0] if len(h) > 1 else None
    col1.markdown(f"""<div class="card"><div class="muted" style="font-size:13px">{esc(M['score_name'])}</div>
      <div style="display:flex;gap:16px;align-items:center;margin-top:6px"><div class="big" style="color:{TIER_COLOR[s['tier']]}">{s['score']:.0f}</div>
      <div>{chip(s['tier'])}<div class="muted" style="font-size:13px;margin-top:6px">{f"Yesterday {prev:.0f} ({tier_of(prev)})" if prev is not None else ""}</div></div></div>
      <div style="margin-top:14px;font-family:'Space Grotesk',Inter,Arial,sans-serif;font-size:26px;font-weight:700">Rs {c[-1]:,.2f}
      <span class="{'up' if d1 >= 0 else 'down'}" style="font-size:15px;font-family:Inter,Arial,sans-serif">{d1:+.2%} on the day</span></div>
      <div class="muted" style="font-size:13px;margin-top:8px">ML check: {"<b>flagged today</b>" if s['ml'] else f"{s['ml_recent']} of the last 10 sessions flagged"}</div></div>""",
                  unsafe_allow_html=True)
    bars = "".join(
        f'<div class="layer"><div class="top"><span>{esc(LN[k])} <span class="muted">· weight {W[k]:.0%}</span></span>'
        f'<b>{s["layers"][k]:.0f}</b></div><div class="bar"><i style="width:{s["layers"][k]}%;'
        f'background:{TIER_COLOR[tier_of(s["layers"][k])]}"></i></div></div>' for k in ("flow", "ret", "fund"))
    floor = (f'<div class="muted" style="font-size:13px">Weighted score is {s["weighted"]:.0f}; one layer is 75 or more, '
             f'so the score is lifted to 80% of that layer.</div>' if s["floor"] else "")
    col2.markdown(f'<div class="card"><b>Three layers</b>{bars}{floor}</div>', unsafe_allow_html=True)
    reasons = "".join(f'<div class="reason">{esc(x)}<small>{esc(l)} · +{p} points</small></div>' for p, l, x in s["reasons"][:3])
    notes = "".join(f'<div class="note">{esc(x)}</div>' for x in s["notes"])
    col3.markdown(f'<div class="card"><b>Why</b><div style="margin-top:8px">{reasons or "<span class=muted>Nothing unusual today.</span>"}{notes}</div></div>',
                  unsafe_allow_html=True)

    st.subheader("Price against the KSE-100")
    st0 = max(0, D.n - 120)
    dates = D.dates[st0:]
    px = np.array(c[st0:])
    ix = D.index[st0:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=dates, y=px / px[0] * 100, name=tk, line=dict(color=NAVY, width=2.5)), 1, 1)
    fig.add_trace(go.Scatter(x=dates, y=ix / ix[0] * 100, name="KSE-100", line=dict(color=GREY, dash="dot")), 1, 1)
    ann = [a for a in s["ann"] if a[0] >= st0]
    if ann:
        fig.add_trace(go.Scatter(x=[D.dates[a[0]] for a in ann], y=[c[a[0]] / px[0] * 100 for a in ann], mode="markers",
                                 name="Results filing", marker=dict(symbol="star", size=15, color=GREEN),
                                 text=[a[1] for a in ann], hovertemplate="%{text}<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(x=dates, y=s["volume"][st0:], name="Volume", marker_color="#8FA3BF"), 2, 1)
    fig_base(fig, 470)
    fig.update_yaxes(title_text="Rebased to 100", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    st.caption("Last 120 sessions, both lines rebased to 100. ★ = financial results filed on PSX (hover for details).")

    a, b = st.columns(2)
    with a:
        st.subheader("Score history")
        fh = go.Figure(go.Scatter(x=pd.to_datetime(M["history_dates"]), y=[x[0] for x in h], mode="lines+markers",
                                  line=dict(color=NAVY), name="Score"))
        tier_bands(fh)
        fig_base(fh, 300, showlegend=False)
        fh.update_yaxes(range=[0, 100])
        st.plotly_chart(fh, width="stretch")
    with b:
        st.subheader("Key measures")
        kv = [("CAR, last 20 sessions", pct(m.get("car"), 1, True)), ("t-statistic", num(m.get("t"), 2)),
              ("Beta vs KSE-100", num(m.get("beta"), 2)), ("Volume vs normal", f"{num(m.get('vol_ratio'))}x"),
              ("Free-float turnover per day", pct(m.get("turnover"), 2)), ("Return, last 5 sessions", pct(m.get("ret5"), 1, True)),
              ("Up days in last 10", m.get("up_days", "n/a")), ("P/E", num(m.get("pe"))), ("Sector median P/E", num(m.get("peer_pe"))),
              ("Price change, 60 sessions", pct(m.get("ret60"), 0, True)), ("KSE-100, 60 sessions", pct(m.get("mret60"), 0, True))]
        st.markdown('<table class="kv">' + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in kv) + "</table>",
                    unsafe_allow_html=True)
    st.download_button("Download evidence package (HTML)", stock_evidence(tk).encode(),
                       f"evidence_{tk}_{M['last_session']}.html", "text/html", type="primary")


def page_event():
    st.markdown('<p class="eyebrow">Event-study explorer</p>', unsafe_allow_html=True)
    st.title("Did the price move more than the market explains?")
    st.caption("Market model: E(R) = α + β·R(KSE-100), estimated before the event. "
               "AR = actual − expected; CAR = sum of AR over the event window.")
    order = D.tickers
    left, right = st.columns([1, 2.4])
    with left:
        default_tk = st.session_state.get("stock") if st.session_state.get("stock") in D.stocks else order[0]
        tk = st.selectbox("Stock", order, index=order.index(default_tk), format_func=lambda t: f"{t} · {D.stocks[t]['name']}")
        e0, e1 = st.slider("Estimation window (sessions before the event)", -250, -5, (-150, -31))
        w0, w1 = st.slider("Event window", -20, 10, (-5, 4))
        mats = {a[0] for a in D.stocks[tk]["ann"] if a[2]}
        first = max(1 - e0, 160)
        opts = list(range(D.n - 1 - max(0, w1), first - 1, -1))
        if not opts:
            st.warning("Not enough history for these windows.")
            return
        recent = [i for i in opts if i in mats]
        ev = st.selectbox("Event date (★ = results filing)", opts, index=opts.index(recent[0]) if recent else 0,
                          format_func=lambda i: fmt_date(D.dates[i]) + (" ★" if i in mats else ""))
        st.caption("Try a ★ results date (a move the news explains), then the top-scored stock’s latest "
                   "sessions (a move nothing on record explains).")
    with right:
        try:
            r = event_study(D, tk, ev, (e0, e1), (w0, w1))
        except ValueError as e:
            st.warning(str(e))
            return
        cs = st.columns(6)
        for col, (k, v) in zip(cs, [("Alpha (daily)", f"{r['alpha']:.4f}"), ("Beta", f"{r['beta']:.2f}"), ("R²", f"{r['r2']:.2f}"),
                                    ("CAR", f"{r['car']:+.1%}"), ("t-statistic", f"{r['t']:.2f}"), ("p-value", f"{r['p']:.4f}")]):
            col.metric(k, v)
        f = r["frame"]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=f.Day, y=f.AR, name="Abnormal return (AR)",
                             marker_color=np.where(f.AR >= 0, "#3CA27E", "#C26262")), secondary_y=False)
        fig.add_trace(go.Scatter(x=f.Day, y=f.CAR, name="Cumulative (CAR)", line=dict(color=NAVY, width=3)), secondary_y=True)
        fig.add_vline(x=0, line_dash="dash", line_color=GREY)
        fig_base(fig, 380, xaxis_title="Sessions relative to the event (0)")
        fig.update_yaxes(tickformat=".1%", secondary_y=False, title_text="AR")
        fig.update_yaxes(tickformat=".0%", secondary_y=True, title_text="CAR", showgrid=False)
        st.plotly_chart(fig, width="stretch")
        inwin = [a for a in D.stocks[tk]["ann"] if ev + w0 <= a[0] <= ev + w1]
        sig = r["p"] < 0.05
        filings = "; ".join(f"{fmt_date(D.dates[a[0]])} – {a[1]}" for a in inwin)
        if inwin:
            expl = f" It is **explained** by: {filings}." if sig else f" Results filing in the window: {filings}."
        else:
            expl = " No results filing falls in the window, so **nothing on record explains it**." if sig else ""
        st.markdown(f"**Reading:** {tk} earned **{r['car']:+.1%}** more than the market model predicts over {len(f)} "
                    f"sessions. This is **{'statistically significant' if sig else 'not significant'}** at the 5% level "
                    f"(t = {r['t']:.2f}).{expl}")
        with st.expander("Daily detail"):
            st.dataframe(f.assign(Date=f.Date.dt.strftime("%d %b %Y")).style.format(
                {"Return": "{:+.2%}", "KSE-100": "{:+.2%}", "Expected": "{:+.2%}", "AR": "{:+.2%}", "CAR": "{:+.2%}"}),
                hide_index=True, width="stretch")


def page_portfolio():
    st.markdown('<p class="eyebrow">Portfolio Exposure Check</p>', unsafe_allow_html=True)
    st.title("How exposed is a portfolio to unusual activity?")
    st.caption("Edit the holdings or upload a CSV with Ticker and Shares columns. The sample uses KSE-100 names "
               "plus today’s top-scored stocks.")
    left, right = st.columns([1, 2.6])
    with left:
        up = st.file_uploader("Upload holdings (CSV)", type="csv")
        if up is not None:
            base = pd.read_csv(up)
            base.columns = [c.strip().title() for c in base.columns]
        else:
            base = sample_portfolio(D)
        holdings = st.data_editor(base[["Ticker", "Shares"]] if {"Ticker", "Shares"} <= set(base.columns) else sample_portfolio(D),
                                  num_rows="dynamic", hide_index=True, width="stretch", key="pf_editor",
                                  column_config={"Ticker": st.column_config.SelectboxColumn(options=sorted(D.stocks), required=True),
                                                 "Shares": st.column_config.NumberColumn(min_value=0, step=10)})
        rf = st.number_input("Risk-free rate for the Sharpe ratio (your assumption)", 0.0, 0.40, 0.10, 0.005, format="%.3f")
        st.download_button("Holdings template (CSV)", sample_portfolio(D).to_csv(index=False).encode(), "holdings_template.csv", "text/csv")
    res = exposure(D, holdings, rf)
    with right:
        if res is None:
            st.info("Add at least one holding.")
            return
        if res["unknown"]:
            st.warning("Not in today’s data and ignored: " + ", ".join(res["unknown"]))
        t, b, a = res["table"], res["before"], res["after"]
        wt = tier_of(b["score"])
        c = st.columns(4)
        c[0].metric("Portfolio value", f"Rs {res['value'] / 1e6:,.2f}m", help=f"Rs {res['value']:,.0f}")
        c[1].metric("Weighted activity score", f"{b['score']:.0f}", wt, delta_color="off")
        c[2].metric("Portfolio beta", f"{b['beta']:.2f}")
        c[3].metric("In Elevated or Critical", f"{b['flagged']:.0%}")
        g1, g2 = st.columns([2, 1])
        show = t[["Ticker", "Value", "Weight", "Score", "Tier", "Beta", "Suggested"]].sort_values("Score", ascending=False)
        g1.dataframe(show.style.apply(lambda col: [f"background-color:{TIER_COLOR.get(x, '')};color:white;font-weight:600" for x in col], subset=["Tier"])
                     .format({"Value": "{:,.0f}", "Weight": "{:.1%}", "Beta": "{:.2f}", "Suggested": "{:.1%}"}),
                     hide_index=True, width="stretch",
                     column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                                    "Value": "Value (Rs)", "Suggested": "Suggested weight"})
        tw = t.groupby("Tier").Weight.sum().reindex([n for _, n, _ in TIERS]).dropna()
        pie = go.Figure(go.Pie(labels=tw.index, values=tw.values, hole=0.6, sort=False,
                               marker_colors=[TIER_COLOR[x] for x in tw.index], textinfo="label+percent"))
        pie.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
        g2.plotly_chart(pie, width="stretch")
    st.subheader("What to do about it")
    st.markdown("\n".join(f"- {x}" for x in res["tips"]))
    l, r = st.columns(2)
    with l:
        st.subheader("Before and after a risk-aware rebalance")
        st.caption("Rule: exit Critical, halve Elevated, spread the freed weight across Normal and Watch holdings. "
                   "Returns use the last 120 sessions.")
        st.dataframe(pd.DataFrame({
            "Measure": ["Weighted activity score", "Portfolio beta", "Annualised return", "Annualised volatility",
                        "Sharpe ratio", "Effective no. of stocks", "Weight in Elevated/Critical",
                        "Weight in low free-float stocks", "Loss if flagged moves reverse"],
            "Current": [f"{b['score']:.0f}", f"{b['beta']:.2f}", f"{b['ret']:+.1%}", f"{b['vol']:.1%}", f"{b['sharpe']:.2f}",
                        f"{b['effn']:.1f}", f"{b['flagged']:.0%}", f"{b['lowff']:.0%}", f"{-b['rev']:.1%}"],
            "After rebalance": [f"{a['score']:.0f}", f"{a['beta']:.2f}", f"{a['ret']:+.1%}", f"{a['vol']:.1%}", f"{a['sharpe']:.2f}",
                                f"{a['effn']:.1f}", f"{a['flagged']:.0%}", f"{a['lowff']:.0%}", f"{-a['rev']:.1%}"]}),
            hide_index=True, width="stretch")
        st.caption("Past returns include any pumped gains, so exiting a flagged stock can look costly on paper. "
                   "“Loss if flagged moves reverse” is the forward-looking risk. A risk check, not investment advice.")
    with r:
        st.subheader("Sector allocation")
        sec = res["sectors"]
        fs = go.Figure([go.Bar(name="Current", x=sec.Sector, y=sec.Weight, marker_color="#8FA3BF"),
                        go.Bar(name="After rebalance", x=sec.Sector, y=sec.Suggested, marker_color=GREEN)])
        fig_base(fs, 340, barmode="group")
        fs.update_yaxes(tickformat=".0%")
        st.plotly_chart(fs, width="stretch")


def page_about():
    st.markdown('<p class="eyebrow">How it works</p>', unsafe_allow_html=True)
    st.title("One question for every unusual price move: is there a reason for it?")
    st.markdown(f"The **{M['score_name']}** (0–100) flags trading that deserves a closer look. It describes activity in "
                f"a stock; it never accuses a person, and any conclusion is for the regulator.")
    c = st.columns(3)
    blurbs = [("flow", "Volume against its normal level, daily turnover of the free float, heavy volume with a flat price "
                       "(a wash-trading sign), and one-way price runs."),
              ("ret", "A market-model event study against the KSE-100, estimated over sessions −150 to −31. CAR over the "
                      "last 20 sessions, tested with a t-statistic. A results filing in the window cuts this layer by 65%; "
                      "a sharp fall from the CAR peak adds a “dump” signal."),
              ("fund", "P/E against the PSX sector median, the 60-session move against the KSE-100 (and whether results "
                       "back it), and free float, because low-float stocks are easier to push.")]
    for col, (k, txt) in zip(c, blurbs):
        col.markdown(f'<div class="card"><p class="eyebrow">Layer · {W[k]:.0%}</p><h3>{LN[k]}</h3><p>{txt}</p></div>',
                     unsafe_allow_html=True)
    st.info("**Score** = 0.40 × trading activity + 0.35 × abnormal return + 0.25 × fundamentals. If any one layer "
            "reaches 75, the score is at least 80% of that layer, so a severe signal is never averaged away.")
    st.markdown("""
| Score | Tier | Action |
|---|---|---|
| 0–30 | Normal | None |
| 31–55 | Watch | Shown on the stock page |
| 56–75 | Elevated | Broker compliance notified |
| 76–100 | Critical | Evidence package for SECP review |

**Machine-learning check.** An Isolation Forest is trained on daily features for every stock and flags the most
unusual sessions as an independent second opinion.

**Data.** End-of-day prices and volume for the KSE-100 stocks (plus any extra symbols), the KSE-100 index, sectors,
P/E, free float and financial-results filings, all from the PSX Data Portal through the open-source *psxdata* library.
The data refreshes after every trading day, so the app always shows the last session PSX traded.
Order-level data (individual orders, cancels, client IDs) is not public; with exchange or broker access, Sentinel
would add order-to-trade ratios, fast cancels and self-matched trades to the first layer.

Weights and tier cut-offs are starting values, to be tuned by back-testing on past SECP enforcement cases.
""")
    st.caption(f"Index source for this build: {M['index_source']}")


PAGE_WATCH = st.Page(page_watchlist, title="Watchlist", icon=":material/monitoring:", default=True)
PAGE_STOCK = st.Page(page_stock, title="Stock lookup", icon=":material/search:", url_path="stock")
PAGE_EVENT = st.Page(page_event, title="Event study", icon=":material/show_chart:", url_path="event-study")
PAGE_PORT = st.Page(page_portfolio, title="Portfolio check", icon=":material/pie_chart:", url_path="portfolio")
PAGE_ABOUT = st.Page(page_about, title="How it works", icon=":material/info:", url_path="how-it-works")
st.navigation([PAGE_WATCH, PAGE_STOCK, PAGE_EVENT, PAGE_PORT, PAGE_ABOUT], position="top").run()

st.markdown('<div class="foot">PSX Sentinel flags <b>unusual trading activity</b> for review. Scores describe activity '
            'in a stock; they are not findings of manipulation and not investment advice. Data: PSX Data Portal (end of day).'
            '<br>AF 4011 Investment &amp; Portfolio Analysis · FAST NUCES · Hassan, Mazahir, Taha, Taha Usman</div>',
            unsafe_allow_html=True)
