# PSX Sentinel

Flags unusual trading activity on the Pakistan Stock Exchange and explains it. Every KSE-100 stock gets an
**Unusual Activity Score** (0–100), computed from the last PSX trading session.
A Streamlit app built for AF 4011 Investment & Portfolio Analysis, FAST NUCES, by Hassan, Mazahir, Taha and Taha Usman.

All data is real PSX data from the PSX Data Portal. Nothing in the app is simulated.

## How it fits together

```
PSX Data Portal ──> fetch_live_data.py ──> data/latest.json ──> app.py (Streamlit)
 (via psxdata)       fetch + score            the last session      watchlist, stock pages,
                                                                    event study, portfolio check
```

* `fetch_live_data.py` downloads end-of-day data for the KSE-100 (plus any symbols in
  `config/extra_symbols.txt`), scores every stock and saves `data/latest.json`.
* `app.py` reads that file. It always shows the **last session PSX traded**; on weekends and holidays
  that is the last working day.
* If PSX can't be reached, the last successful fetch is kept, so the app still opens.

## Run it on your computer (Windows)

Requires **Python 3.11 or newer**, with "Add Python to PATH" ticked during installation.

Double-click **`run_windows.bat`**. Each time it:
1. installs the requirements,
2. fetches the last PSX trading session (a few minutes the first time),
3. starts the app and opens it at http://localhost:8501.

Keep the window open while you use the app; close it to stop.

On macOS or Linux: `pip install -r requirements.txt && python fetch_live_data.py && streamlit run app.py`.

## Put it online with a permanent link

The online app runs on **Streamlit Community Cloud** (free) from your GitHub repository. A GitHub
workflow refreshes the data after every trading day, so the link always shows the last PSX session.

1. **Create the first data file.** Run `run_windows.bat` once, so `data/latest.json` exists.
2. **Push to GitHub.** Create a public repository and push this folder, including `data/latest.json`.
3. **Allow the daily refresh to save data.** In the repository: *Settings → Actions → General →
   Workflow permissions* → **Read and write permissions** → Save.
4. **Deploy.** Go to https://share.streamlit.io, sign in with GitHub, click *Create app → Deploy a public
   app from GitHub*, choose the repository, branch `main` and main file `app.py`. Under *Advanced settings*
   choose Python **3.12**. Pick a custom address (for example `psx-sentinel.streamlit.app`) and deploy.
5. **Daily refresh.** `.github/workflows/update-data.yml` runs every weekday at 17:00 and 20:00 Pakistan
   time, fetches the new session and commits `data/latest.json`. Streamlit Cloud picks up the change on
   its own. To refresh right away: *Actions → Update PSX data → Run workflow*.

Things to know:
* **If the workflow can't reach PSX** (PSX may block some cloud servers), run `publish_data_windows.bat`
  on your computer: it fetches the data and pushes it, and the online app updates.
* **Sleeping apps.** Streamlit Community Cloud puts apps to sleep after a period without visitors.
  The first visitor then sees a "wake up" button and waits about a minute. Open the link yourself
  before sending it to someone important.

## Pages

| Page | What it shows | Course concepts |
|---|---|---|
| Watchlist | Every stock scored and ranked; tier tiles; filters; CSV download | Investment decision-making |
| Stock lookup | Score, three layers, reasons, price vs KSE-100 with results filings, score history, evidence package; shareable link `?stock=TICKER` | CAPM / market model, valuation |
| Event study | Market-model AR and CAR with a t-test for any stock and date | Event studies, market efficiency |
| Portfolio check | Weighted activity score, beta, concentration, sector mix, risk-aware rebalance, Sharpe ratio | Diversification, asset allocation, risk-return |
| How it works | Method, weights, tiers, data | — |

## The Unusual Activity Score

* **Trading activity (40%):** volume against its normal level, daily turnover of the free float, heavy volume with a flat price, one-way price runs.
* **Abnormal return (35%):** market model `E(R) = α + β·R(KSE-100)` over sessions −150 to −31; CAR over the last 20 sessions with a t-statistic. A financial-results filing in the window (or a row in `config/announcements.csv`) cuts this layer by 65%; a sharp fall from the CAR peak adds a "dump" signal.
* **Fundamentals (25%):** P/E against the PSX-wide sector median, the 60-session move against the KSE-100, free float.
* **Score** = 0.40·L1 + 0.35·L2 + 0.25·L3. If any one layer reaches 75, the score is at least 80% of it.
* **Tiers:** 0–30 Normal · 31–55 Watch · 56–75 Elevated · 76–100 Critical.
* **ML check:** an Isolation Forest flags unusual trading days as a second opinion.

Scores describe trading activity in a stock. They are not findings of manipulation and not investment advice.

## Project layout

```
app.py                              the Streamlit app
fetch_live_data.py                  fetch the last PSX session, score, save data/latest.json
run_windows.bat                     install, fetch, start the app
publish_data_windows.bat            fetch on this computer and push to GitHub
data/latest.json                    the app's data (committed; refreshed daily)
sentinel/live.py                    PSX fetch through psxdata
sentinel/analytics.py               event study, the three layers, the score, Isolation Forest
sentinel/export.py                  writes data/latest.json
sentinel/dashboard.py               the app's calculations (event study, portfolio check)
sentinel/report.py                  evidence-package HTML
config/                             extra symbols to fetch, manual announcements
.github/workflows/update-data.yml   daily data refresh
.streamlit/config.toml              theme
tests/                              developer test with fake PSX responses (offline); never used by the app
```
