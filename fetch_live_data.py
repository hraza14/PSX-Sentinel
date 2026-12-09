"""Fetch the latest PSX session, score every stock, and save data/latest.json for the app.

    python fetch_live_data.py              # KSE-100 + config/extra_symbols.txt
    python fetch_live_data.py SYM1 SYM2    # ...plus these symbols
    python fetch_live_data.py --offline    # rebuild from the last saved fetch, no internet

The data is always the last session PSX traded (on weekends and holidays, the last working day).
If PSX can't be reached, the last successful fetch is kept, so the app still opens.
Run by run_windows.bat on every start and by the GitHub workflow after every trading day.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sentinel.export import export_latest
from sentinel.live import fetch_live_market, load_snapshot, read_extra_symbols, save_snapshot

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "latest.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use the last saved fetch, don't contact PSX")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("symbols", nargs="*", help="extra PSX symbols on top of the KSE-100")
    args = ap.parse_args(argv)

    t0 = time.time()
    m, report = None, None
    if not args.offline:
        last = [""]

        def progress(p: float, msg: str) -> None:
            if msg != last[0]:
                log(f"[{p:5.0%}] {msg}")
                last[0] = msg

        try:
            m, report = fetch_live_market(extra=read_extra_symbols() + [s.upper() for s in args.symbols],
                                          progress=progress)
            save_snapshot(m, report)
        except Exception as e:  # noqa: BLE001
            log(f"\nCould not fetch from PSX: {e}")
    if m is None:
        m, report = load_snapshot()
        if m is None:
            if args.out.exists():
                log(f"Keeping the existing {args.out.name} (no new fetch possible).")
                return 0
            log("No PSX data available yet. Check the internet connection and run again.")
            return 1
        log(f"Using the last saved PSX fetch (session {m.info.get('last_session')}).")

    latest = export_latest(m, report or {}, progress=log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(latest, separators=(",", ":")), encoding="utf-8")
    tmp.replace(args.out)

    stocks = latest["stocks"]
    log(f"\nSaved {args.out} in {time.time() - t0:.0f}s: {len(stocks)} stocks, "
        f"last session {latest['meta']['last_session']}.")
    if latest["meta"]["failed"]:
        log(f"Could not load: {', '.join(latest['meta']['failed'])}")
    log("Top 10 by Unusual Activity Score:")
    for tk, s in sorted(stocks.items(), key=lambda kv: -kv[1]["score"])[:10]:
        why = s["reasons"][0][2] if s["reasons"] else ""
        log(f"  {tk:<8} {s['score']:5.1f}  {s['tier']:<9} {why[:80]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
