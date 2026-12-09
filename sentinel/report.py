"""Evidence package: a self-contained HTML file an analyst can open and file."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

CSS = """
body{font-family:Inter,Arial,sans-serif;color:#1A2333;background:#F6F5F1;margin:0}
.wrap{max-width:1000px;margin:0 auto;padding:40px}
h1{font-family:'Space Grotesk',Arial,sans-serif;margin:0 0 4px;font-size:30px}
h2{font-family:'Space Grotesk',Arial,sans-serif;font-size:20px;margin:32px 0 10px;border-bottom:2px solid #E2DFD6;padding-bottom:6px}
.meta{color:#4A5568;font-size:14px}
.badge{display:inline-block;padding:4px 12px;border-radius:12px;color:#fff;font-weight:600;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:14px;background:#FDFCF9}
th{background:#0F1B2D;color:#F6F5F1;text-align:left;padding:8px 10px}
td{border-bottom:1px solid #E2DFD6;padding:8px 10px;vertical-align:top}
.note{background:#FFF7E6;border-left:5px solid #D9822B;padding:12px 16px;font-size:14px;margin-top:28px}
ul{margin:6px 0;padding-left:22px} li{margin-bottom:4px}
"""


def kv_table(d: dict) -> str:
    rows = "".join(f"<tr><td><b>{html.escape(str(k))}</b></td><td>{html.escape(str(v))}</td></tr>"
                   for k, v in d.items())
    return f"<table>{rows}</table>"


def df_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    return df.head(max_rows).to_html(index=False, border=0, escape=True)


def evidence_html(case_id: str, title: str, tier: str, color: str, summary: dict,
                  sections: list[tuple[str, str]]) -> str:
    body = "".join(f"<h2>{html.escape(h)}</h2>{c}" for h, c in sections)
    generated = datetime.now().strftime("%d %b %Y, %H:%M")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>{html.escape(case_id)}</title><style>{CSS}</style></head><body><div class="wrap">
<p class="meta">PSX Sentinel · Evidence package · {html.escape(case_id)} · generated {generated}</p>
<h1>{html.escape(title)}</h1>
<p><span class="badge" style="background:{color}">{html.escape(tier)}</span></p>
<h2>Case summary</h2>{kv_table(summary)}
{body}
<div class="note"><b>For analyst review only.</b> This package describes trading patterns detected
automatically. It is not a finding of wrongdoing; any conclusion rests with the regulator after
investigation. Demo build: all accounts, companies and data are simulated.</div>
</div></body></html>"""
