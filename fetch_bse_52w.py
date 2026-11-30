import io
import time
import zipfile
from datetime import datetime, timedelta, timezone
import pandas as pd
import yfinance as yf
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
}

session.get("https://bseindia.com", headers=headers, timeout=15)
session.get("https://bseindia.com", headers=headers, timeout=15)

raw_df = None
bhav_date_used = ""
base_url = "https://bseindia.com" + "/download/BhavCopy/Equity"

for days_back in range(5):
    dt = now_dt - timedelta(days=days_back)
    ymd = dt.strftime("%Y%m%d")
    url_udiff = f"{base_url}/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    try:
        resp = session.get(url_udiff, headers=headers, timeout=20)
        if resp.status_code == 200 and len(resp.content) > 5000 and b"TckrSymb" in resp.content[:1000]:
            raw_df = pd.read_csv(io.BytesIO(resp.content))
            bhav_date_used = dt.strftime("%Y-%m-%d")
            break
    except Exception:
        continue

# Fetch BSE Scrip Master for native BSE Industry mapping
bse_industry_map = {}
try:
    scrip_resp = session.get(
        "https://bseindia.com",
        headers={"Referer": "https://bseindia.com", "Origin": "https://bseindia.com"},
        timeout=15,
    )
    if scrip_resp.status_code == 200 and scrip_resp.text.lstrip().startswith("["):
        for item in scrip_resp.json():
            code_key = str(item.get("SCRIP_CD") or "").strip()
            ind_val = str(item.get("INDUSTRY") or item.get("Industry") or "").strip()
            if code_key and ind_val and ind_val != "-":
                bse_industry_map[code_key] = ind_val
except Exception:
    pass

results = []
total_bse_stocks = 0

if raw_df is not None:
    total_bse_stocks = len(raw_df)
    for _, r in raw_df.iterrows():
        group = str(r.get("SctySrs") or "").strip().upper()
        if group not in {"A", "B", "T", "X", "XT", "M", "MT"}:
            continue

        sym = str(r.get("TckrSymb") or "").strip().upper()
        code = str(r.get("FinInstrmId") or "").strip()
        cmp_price = float(r.get("ClsPric") or 0)
        prev_close = float(r.get("PrvsClsgPric") or 0)
        high_52w = float(r.get("52WkHghPric") or 0)
        day_high = float(r.get("HghPric") or cmp_price)
        volume = int(float(r.get("TtlTradgVol") or 0))
        turnover_cr = round(float(r.get("TtlTrfVal") or 0) / 1e7, 2)
        trades = int(float(r.get("TtlNbOfTxsExctd") or 0))

        if cmp_price <= 0 or high_52w <= 0:
            continue

        # Capture stocks within 5% of 52-Week High (CMP >= 0.95 * 52W_High)
        if cmp_price >= 0.95 * high_52w:
            pct_below_52wh = round(((high_52w - cmp_price) / high_52w) * 100.0, 2)
            pct_1d = round(((cmp_price - prev_close) / prev_close) * 100.0, 2) if prev_close > 0 else 0.0
            hit_today = "YES" if day_high >= high_52w * 0.999 else "NEAR"

            industry = bse_industry_map.get(code, "")
            if not industry:
                try:
                    info = yf.Ticker(f"{sym}.BO").info
                    industry = info.get("industry") or info.get("sector") or "N/A"
                    time.sleep(0.08)
                except Exception:
                    industry = "N/A"

            results.append({
                "Code": code,
                "Symbol": sym,
                "Group": group,
                "Industry": industry,
                "CMP": round(cmp_price, 2),
                "52W_High": round(high_52w, 2),
                "%_Below_52WH": max(0.0, pct_below_52wh),
                "1D_%": pct_1d,
                "Volume": volume,
                "Turnover_Cr": turnover_cr,
                "Trades": trades,
                "52WH_Status": hit_today,
            })

results.sort(key=lambda x: (x["%_Below_52WH"], -x["Turnover_Cr"]))

with open("latest_bse_52w_high.md", "w", encoding="utf-8") as f:
    f.write(f"# Pure BSE Raw Bhavcopy 52-Week High Feed — Updated {now_ist}\n")
    f.write(f"**Bhavcopy Date:** {bhav_date_used or 'Unavailable'} | **Total BSE Equities Scanned:** {total_bse_stocks} | **Within 5% of 52W High:** {len(results)}\n\n")
    if results:
        f.write(pd.DataFrame(results).to_markdown(index=False) + "\n")
    else:
        f.write("_No rows returned._\n")
