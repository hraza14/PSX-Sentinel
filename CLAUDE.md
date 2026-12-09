# PSX Sentinel — notes for Claude Code

Student project (AF 4011 Investment & Portfolio Analysis, FAST NUCES; team: Hassan, Mazahir, Taha,
Taha Usman). A Streamlit app that flags unusual trading activity on the Pakistan Stock Exchange with an
**Unusual Activity Score** (0–100). It is deployed on Streamlit Community Cloud and its link goes on job
applications, so it must always load.

**Real data only.** The app shows real PSX data. Never add simulated or synthetic data to the app.

## Commands

```bash
pip install -r requirements.txt        # Python 3.11+ (psxdata requires it)
python fetch_live_data.py              # fetch the last PSX session -> data/latest.json
python fetch_live_data.py --offline    # rebuild from data/live_snapshot.pkl, no internet
streamlit run app.py                   # http://localhost:8501
python tests/test_build.py             # offline pipeline test with fake PSX responses -> tests/_out only
```

## Architecture

- `fetch_live_data.py` → `sentinel/live.py` (psxdata: KSE-100 + `config/extra_symbols.txt`; KSE-100 index
  from `/timeseries/eod/KSE100` with an equal-weighted fallback; screener P/E and free float; results
  filings) → `sentinel/analytics.py` (three layers, `score_stock`, `score_history`, `anomaly_model`) →
  `sentinel/export.py` → `data/latest.json` (committed to git).
- `app.py` reads `data/latest.json` (override with env `SENTINEL_DATA`), cached on file mtime.
  Pages via `st.navigation(position="top")`: watchlist (default), stock (`?stock=TICKER`), event-study,
  portfolio, how-it-works. Calculations in `sentinel/dashboard.py`.
- `.github/workflows/update-data.yml` refreshes `data/latest.json` every weekday after the PSX close;
  Streamlit Cloud redeploys on the commit. Fallback: `publish_data_windows.bat`.
- `tests/` holds a fake-PSX fixture for offline testing only; it writes to `tests/_out`, never `data/`.

## Rules for changes

- Wording: "unusual activity", never accuse a company or person; not investment advice.
- After changing analytics, export or the app, run `python tests/test_build.py`, then start the app
  with `SENTINEL_DATA=tests/_out/latest.json streamlit run app.py` and check every page.
- Use `width="stretch"`, not `use_container_width` (removed in newer Streamlit).
- If PSX changes its site and fetching breaks: `pip install -U psxdata`, then check `sentinel/live.py`.
- Weights 0.40 / 0.35 / 0.25 and tier cut-offs 30 / 55 / 75 appear in the deck and the "How it works"
  page; keep them consistent.
