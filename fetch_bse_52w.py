import time
from datetime import datetime, timedelta, timezone
import pandas as pd
from curl_cffi import requests

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")

session = requests.Session(impersonate="chrome124")
rows = []
seen = set()
status_log = []

# ---------------------------------------------------------
# 1. Direct NSE 52-Week High Feed
# ---------------------------------------------------------
try:
    nse_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://nseindia.com",
    }
    session.get("https://nseindia.com", headers=nse_headers, timeout=15)
    time.sleep(1.0)
    session.get("https://nseindia.com", headers=nse_headers, timeout=15)
    time.sleep(0.5)
    nse_resp = session.get(
        "https://nseindia.com/api/live-analysis-data-52weekhighstock",
        headers=nse_headers,
        timeout=20,
    )
    if nse_resp.status_code == 200 and nse_resp.text.lstrip().startswith("{"):
        nse_data = nse_resp.json().get("data", [])
        status_log.append(f"NSE: OK ({len(nse_data)} rows)")
        for item in nse_data:
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym or sym in seen:
                continue
            seen.add(sym)
            rows.append({
                "Symbol": sym,
                "Company": str(item.get("comapnyName") or item.get("companyName") or sym).strip(),
                "LTP": round(float(item.get("ltp") or 0), 2),
                "52W_High": round(float(item.get("new52WHL") or item.get("ltp") or 0), 2),
                "1D_%": round(float(item.get("pChange") or 0), 2),
                "Exchange": "NSE",
            })
    else:
        status_log.append(f"NSE: Blocked/Empty (HTTP {nse_resp.status_code})")
except Exception as e:
    status_log.append(f"NSE Error: {e}")

# ---------------------------------------------------------
# 2. Direct BSE 52-Week High Feed
# ---------------------------------------------------------
try:
    bse_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://bseindia.com",
        "Origin": "https://bseindia.com",
    }
    session.get("https://bseindia.com", headers=bse_headers, timeout=15)
    time.sleep(0.5)
    bse_resp = session.get(
        "https://bseindia.com",
        headers=bse_headers,
        timeout=20,
    )
    if bse_resp.status_code == 200 and bse_resp.text.lstrip().startswith("{"):
        bse_data = bse_resp.json().get("Table", [])
        status_log.append(f"BSE: OK ({len(bse_data)} rows)")
        for item in bse_data:
            sym = str(item.get("scrip_id") or "").strip().upper()
            if not sym:
                continue
            if sym in seen:
                # Mark existing NSE row as listed on both NSE+BSE
                for r in rows:
                    if r["Symbol"] == sym and "BSE" not in r["Exchange"]:
                        r["Exchange"] = "NSE+BSE"
                continue
            seen.add(sym)
            rows.append({
                "Symbol": sym,
                "Company": str(item.get("scripname") or sym).strip(),
                "LTP": round(float(item.get("ltradert") or 0), 2),
                "52W_High": round(float(item.get("New52WH") or item.get("ltradert") or 0), 2),
                "1D_%": round(float(item.get("change_percent") or 0), 2),
                "Exchange": "BSE",
            })
    else:
        status_log.append(f"BSE: Blocked/Empty (HTTP {bse_resp.status_code})")
except Exception as e:
    status_log.append(f"BSE Error: {e}")

rows.sort(key=lambda x: x["1D_%"], reverse=True)

with open("latest_bse_52w_high.md", "w", encoding="utf-8") as f:
    f.write(f"# Direct NSE + BSE 52-Week High Test — Updated {now_ist}\n")
    f.write(f"**Status:** {' | '.join(status_log)} | **Unique Stocks:** {len(rows)}\n\n")
    if rows:
        f.write(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    else:
        f.write("_Both NSE and BSE direct APIs blocked GitHub Actions cloud IPs._\n")
