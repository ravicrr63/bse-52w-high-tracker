import io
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

NON_STOCK_WORDS = (
    "ETF", "BEES", "MUTUAL FUND", "INDEX", "NIFTY", "SENSEX",
    "LIQUID", "GOLD", "SILVER", "BHARAT 22", "ICICIB22", "CPSE",
    "NEXT50", "MIDCAP150", "SMALLCAP250", "BANKNIF", "MAKEINDIA", "GROWW"
)

def is_real_stock(row):
    inst_tp = str(row.get("FinInstrmTp") or "STK").strip().upper()
    if inst_tp and inst_tp != "STK":
        return False
    sym = str(row.get("TckrSymb") or "").strip().upper()
    full_name = str(row.get("FinInstrmNm") or "").strip().upper()
    if sym.endswith("-RE") or "-RE" in sym:
        return False
    return not any(w in sym or w in full_name for w in NON_STOCK_WORDS)

results = []
total_bse_stocks = 0

if raw_df is not None:
    valid_groups = {"A", "B", "T", "X", "XT", "M", "MT"}
    stock_df = raw_df[
        raw_df["SctySrs"].astype(str).str.strip().str.upper().isin(valid_groups)
        & (pd.to_numeric(raw_df["TtlTradgVol"], errors="coerce").fillna(0) > 0)
        & (pd.to_numeric(raw_df["ClsPric"], errors="coerce").fillna(0) > 0)
    ].copy()

    stock_df = stock_df[stock_df.apply(is_real_stock, axis=1)]
    total_bse_stocks = len(stock_df)

    stock_df["prev_c"] = pd.to_numeric(stock_df["PrvsClsgPric"], errors="coerce").fillna(0)
    stock_df["cls_c"] = pd.to_numeric(stock_df["ClsPric"], errors="coerce").fillna(0)
    stock_df["turn_cr"] = pd.to_numeric(stock_df["TtlTrfVal"], errors="coerce").fillna(0) / 1e7

    cand_df = stock_df[(stock_df["turn_cr"] >= 0.05) & (stock_df["cls_c"] >= stock_df["prev_c"] * 0.98)]

    high_52w_map = {}
    wk_avg_vol_map = {}
    bo_tickers = [f"{str(s).strip().upper()}.BO" for s in cand_df["TckrSymb"].dropna().unique()]

    for i in range(0, len(bo_tickers), 250):
        chunk = bo_tickers[i : i + 250]
        try:
            hist = yf.download(
                chunk,
                period="1y",
                interval="1d",
                group_by="ticker",
                progress=False,
                threads=True,
                timeout=20,
            )
            for t in chunk:
                try:
                    t_df = hist[t] if len(chunk) > 1 else hist
                    s_high = t_df["High"].dropna()
                    s_vol = t_df["Volume"].dropna()
                    sym_key = t.replace(".BO", "")
                    if not s_high.empty:
                        high_52w_map[sym_key] = float(s_high.max())
                    if len(s_vol) >= 6:
                        # Prior 5 trading days average daily volume (excluding today)
                        wk_avg_vol_map[sym_key] = float(s_vol.iloc[-6:-1].mean())
                    elif len(s_vol) >= 2:
                        wk_avg_vol_map[sym_key] = float(s_vol.iloc[:-1].mean())
                except Exception:
                    continue
        except Exception:
            continue

    for _, r in cand_df.iterrows():
        sym = str(r.get("TckrSymb") or "").strip().upper()
        code = str(r.get("FinInstrmId") or "").strip()
        company = str(r.get("FinInstrmNm") or sym).strip()
        group = str(r.get("SctySrs") or "").strip().upper()
        cmp_price = float(r["cls_c"])
        prev_close = float(r["prev_c"])
        day_high = float(r.get("HghPric") or cmp_price)
        volume = int(float(r.get("TtlTradgVol") or 0))
        turnover_cr = round(float(r["turn_cr"]), 2)
        trades = int(float(r.get("TtlNbOfTxsExctd") or 0))

        high_52w = high_52w_map.get(sym, 0.0)
        if high_52w <= 0:
            continue
        high_52w = max(high_52w, day_high)

        if cmp_price >= 0.95 * high_52w:
            pct_below_52wh = round(((high_52w - cmp_price) / high_52w) * 100.0, 2)
            pct_1d = round(((cmp_price - prev_close) / prev_close) * 100.0, 2) if prev_close > 0 else 0.0
            hit_today = "YES" if day_high >= high_52w * 0.999 else "NEAR"

            wk_avg = int(round(wk_avg_vol_map.get(sym, 0)))
            vol_ratio = round(volume / wk_avg, 2) if wk_avg > 0 else 0.0
            vol_gt_wk = "YES" if vol_ratio > 1.0 else "NO"

            results.append({
                "Code": code,
                "Symbol": sym,
                "Company": company,
                "Group": group,
                "CMP": round(cmp_price, 2),
                "52W_High": round(high_52w, 2),
                "%_Below_52WH": max(0.0, pct_below_52wh),
                "1D_%": pct_1d,
                "Volume": volume,
                "1W_Avg_Vol": wk_avg,
                "Vol_vs_1W": f"{vol_ratio}x" if vol_ratio > 0 else "N/A",
                "Vol_>_1W": vol_gt_wk,
                "Turnover_Cr": turnover_cr,
                "Trades": trades,
                "52WH_Status": hit_today,
            })

results.sort(key=lambda x: (x["%_Below_52WH"], -x["Turnover_Cr"]))

with open("latest_bse_52w_high.md", "w", encoding="utf-8") as f:
    f.write(f"# Pure BSE Stocks-Only 52-Week High Feed — Updated {now_ist}\n")
    f.write(f"**Bhavcopy Date:** {bhav_date_used or 'Unavailable'} | **Active BSE Stocks Scanned:** {total_bse_stocks} | **Stocks Within 5% of 52W High:** {len(results)}\n\n")
    if results:
        f.write(pd.DataFrame(results).to_markdown(index=False) + "\n")
    else:
        f.write("_No rows returned._\n")
