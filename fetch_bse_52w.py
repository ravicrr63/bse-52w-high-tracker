import io
import zipfile
from datetime import datetime, timedelta, timezone
import pandas as pd
from curl_cffi import requests

IST = timezone(timedelta(hours=5, minutes=30))
now_dt = datetime.now(IST)
now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")

session = requests.Session(impersonate="chrome124")
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/csv,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://bseindia.com",
    "Connection": "keep-alive",
}

diag_logs = []

# Warm up BSE cookies on homepage + Bhavcopy page
try:
    r_home = session.get("https://bseindia.com", headers=headers, timeout=15)
    diag_logs.append(f"BSE Home: HTTP {r_home.status_code}")
    r_bhav = session.get("https://bseindia.com", headers=headers, timeout=15)
    diag_logs.append(f"BhavCopy Page: HTTP {r_bhav.status_code}")
except Exception as e:
    diag_logs.append(f"Warmup Err: {e}")

raw_df = None
bhav_date_used = ""
endpoint_used = ""

for days_back in range(5):
    dt = now_dt - timedelta(days=days_back)
    ymd = dt.strftime("%Y%m%d")
    dmy = dt.strftime("%d%m%y")

    # Candidate A: BSE UDiFF Equity Bhavcopy CSV
    url_udiff = f"https://bseindia.comdownload/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    # Candidate B: BSE Legacy ISIN Bhavcopy ZIP (contains SC_CODE, SC_NAME, SC_GROUP, CLOSE, PREVCLOSE, NO_OF_SHRS, NO_TRADES, NET_TURNOV)
    url_legacy = f"https://bseindia.comdownload/BhavCopy/Equity/EQ_ISINCODE_{dmy}.zip"

    for label, url in [("UDiFF CSV", url_udiff), ("Legacy ZIP", url_legacy)]:
        try:
            resp = session.get(url, headers=headers, timeout=20)
            diag_logs.append(f"{dt.strftime('%d-%b')} {label}: HTTP {resp.status_code} ({len(resp.content)} bytes)")
            if resp.status_code == 200 and len(resp.content) > 5000:
                if label == "UDiFF CSV" and b"TckrSymb" in resp.content[:1000]:
                    raw_df = pd.read_csv(io.BytesIO(resp.content))
                    bhav_date_used = dt.strftime("%Y-%m-%d")
                    endpoint_used = label
                    break
                elif label == "Legacy ZIP" and resp.content[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                        csv_file = zf.namelist()[0]
                        raw_df = pd.read_csv(zf.open(csv_file))
                        bhav_date_used = dt.strftime("%Y-%m-%d")
                        endpoint_used = label
                        break
        except Exception as e:
            diag_logs.append(f"{dt.strftime('%d-%b')} {label} Err: {e}")
    if raw_df is not None:
        break

with open("latest_bse_52w_high.md", "w", encoding="utf-8") as f:
    f.write(f"# Pure BSE Bhavcopy Diagnostic — Updated {now_ist}\n")
    f.write(f"**Result:** {endpoint_used or 'Blocked'} | **Date:** {bhav_date_used or 'None'} | **Rows:** {len(raw_df) if raw_df is not None else 0}\n\n")
    f.write("### Connection Diagnostics\n")
    for line in diag_logs:
        f.write(f"- {line}\n")
    if raw_df is not None:
        f.write("\n### Detected Columns\n")
        f.write(", ".join(raw_df.columns.tolist()) + "\n")
