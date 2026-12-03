import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import pandas as pd
import requests

BASE_WEB = "https://bseindia.com"
BASE_API = "https://bseindia.com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": BASE_WEB + "/",
}

MASTER_FILE = "bse_industry_master.csv"
HISTORY_FILE = "bse_52w_history.csv"
OUTPUT_FILE = "bse_52w_high_near.csv"


def get_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get(BASE_WEB + "/", timeout=10)
    except Exception:
        pass
    return s


def fetch_or_load_industry_master(session):
    """Fetches BSE Equity Master with Industry column and caches it locally in the repo."""
    if os.path.exists(MASTER_FILE):
        age_days = (time.time() - os.path.getmtime(MASTER_FILE)) / 86400
        if age_days < 30:
            try:
                df_m = pd.read_csv(MASTER_FILE, dtype={"Code": str})
                if not df_m.empty and "Industry" in df_m.columns:
                    return df_m[["Code", "Industry"]].drop_duplicates("Code")
            except Exception:
                pass

    api_url = BASE_API + "/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active"
    try:
        api_headers = {**HEADERS, "Accept": "application/json, text/plain, */*", "Origin": BASE_WEB}
        resp = session.get(api_url, headers=api_headers, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and len(data) > 0:
                df_raw = pd.DataFrame(data)
                code_col = next((c for c in df_raw.columns if "scrip_cd" in c.lower()), None)
                ind_col = next((c for c in df_raw.columns if "industry" in c.lower()), None)
                if code_col and ind_col:
                    df_master = pd.DataFrame({
                        "Code": df_raw[code_col].astype(str).str.strip(),
                        "Industry": df_raw[ind_col].fillna("Unclassified").astype(str).str.strip(),
                    })
                    df_master["Industry"] = df_master["Industry"].replace({"": "Unclassified", "-": "Unclassified"})
                    df_master.to_csv(MASTER_FILE, index=False)
                    print(f"Updated {MASTER_FILE} with {len(df_master)} scrips.")
                    return df_master.drop_duplicates("Code")
        else:
            print(f"Industry API returned HTTP {resp.status_code} (likely blocked on cloud IP).")
    except Exception as e:
        print(f"Warning: Could not refresh industry master ({e}).")

    if os.path.exists(MASTER_FILE):
        df_m = pd.read_csv(MASTER_FILE, dtype={"Code": str})
        return df_m[["Code", "Industry"]].drop_duplicates("Code")

    return pd.DataFrame(columns=["Code", "Industry"])


def download_udiff_bhavcopy(session, target_date):
    """Downloads BSE UDiFF Bhavcopy for a given date."""
    ymd = target_date.strftime("%Y%m%d")
    d_str = target_date.strftime("%Y-%m-%d")
    bhav_url = BASE_WEB + f"/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    try:
        r = session.get(bhav_url, timeout=15)
        if r.status_code == 200 and len(r.content) > 1000 and b"FinInstrmId" in r.content[:500]:
            df = pd.read_csv(io.BytesIO(r.content))
            return d_str, df
    except Exception:
        pass
    return d_str, None


def update_52w_history(session, latest_dt):
    """
    Maintains a compact rolling 365-day daily high history file (Code, Date, High)
    using BSE UDiFF Bhavcopies so we don't depend on blocked BSE JSON APIs.
    """
    cutoff_str = (latest_dt - timedelta(days=365)).strftime("%Y-%m-%d")

    if os.path.exists(HISTORY_FILE):
        hist_df = pd.read_csv(HISTORY_FILE, dtype={"Code": str, "Date": str, "High": float})
        hist_df = hist_df[hist_df["Date"] >= cutoff_str].copy()
        existing_dates = set(hist_df["Date"].unique())
        # Only check the last 15 days to fill any recent gaps
        days_to_check = 15
    else:
        print("No local 52W history found. Backfilling 365 days of Bhavcopies (first run only)...")
        hist_df = pd.DataFrame(columns=["Code", "Date", "High"])
        existing_dates = set()
        days_to_check = 366

    candidate_dates = []
    for days_back in range(0, days_to_check):
        dt = latest_dt - timedelta(days=days_back)
        if dt.weekday() < 5 and dt.strftime("%Y-%m-%d") not in existing_dates:
            candidate_dates.append(dt)

    new_records = []
    if candidate_dates:
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(download_udiff_bhavcopy, session, dt): dt for dt in candidate_dates}
            for future in as_completed(futures):
                d_str, df_b = future.result()
                if df_b is not None and not df_b.empty and "HghPric" in df_b.columns:
                    sub = pd.DataFrame({
                        "Code": df_b["FinInstrmId"].astype(str).str.strip(),
                        "Date": d_str,
                        "High": pd.to_numeric(df_b["HghPric"], errors="coerce"),
                    }).dropna(subset=["High"])
                    sub = sub[sub["High"] > 0]
                    new_records.append(sub)

    if new_records:
        hist_df = pd.concat([hist_df] + new_records, ignore_index=True)
        hist_df = hist_df[hist_df["Date"] >= cutoff_str]
        hist_df = hist_df.drop_duplicates(subset=["Code", "Date"], keep="last")
        hist_df.to_csv(HISTORY_FILE, index=False)
        print(f"Saved {HISTORY_FILE} ({hist_df['Date'].nunique()} trading days cached).")

    if hist_df.empty:
        raise RuntimeError("Could not build 52-Week High history from Bhavcopy files.")

    df_52w = (
        hist_df.groupby("Code", as_index=False)["High"]
        .max()
        .rename(columns={"High": "52W_High"})
    )
    return df_52w


def main():
    session = get_session()
    industry_df = fetch_or_load_industry_master(session)

    # 1. Fetch last 6 valid trading days of Bhavcopy (for today + 5-day avg volume)
    bhav_list = []
    latest_date_str = None
    latest_dt = None

    ist_now = datetime.utcnow() + timedelta(hours=5, minutes=30)

    for days_back in range(0, 15):
        dt = ist_now - timedelta(days=days_back)
        if dt.weekday() >= 5:
            continue
        d_str, df_b = download_udiff_bhavcopy(session, dt)
        if df_b is not None and not df_b.empty:
            bhav_list.append((d_str, df_b))
            if latest_date_str is None:
                latest_date_str = d_str
                latest_dt = dt
        if len(bhav_list) == 6:
            break

    if not bhav_list:
        raise RuntimeError("Could not fetch recent BSE Bhavcopy files.")

    print(f"Latest Bhavcopy Date: {latest_date_str} | Loaded {len(bhav_list)} trading days.")

    # Latest day dataframe
    _, today_df = bhav_list[0]
    today_df["Code"] = today_df["FinInstrmId"].astype(str).str.strip()

    # Calculate 5-day average volume across previous 5 sessions
    hist_dfs = [df for _, df in bhav_list[1:]] if len(bhav_list) > 1 else [today_df]
    hist_all = pd.concat(hist_dfs, ignore_index=True)
    hist_all["Code"] = hist_all["FinInstrmId"].astype(str).str.strip()
    avg_vol = (
        hist_all.groupby("Code")["TtlTradgVol"]
        .mean()
        .reset_index()
        .rename(columns={"TtlTradgVol": "1W_Avg_Vol"})
    )

    # 2. Compute true 52-Week High from rolling Bhavcopy history
    df_52w_clean = update_52w_history(session, latest_dt)

    # 3. Merge Today's Bhavcopy + 52W High + 5-Day Volume + Industry
    merged = today_df.merge(df_52w_clean, on="Code", how="inner")
    merged = merged.merge(avg_vol, on="Code", how="left")
    merged = merged.merge(industry_df, on="Code", how="left")
    merged["Industry"] = merged["Industry"].fillna("Unclassified")

    # Clean numeric fields
    merged["CMP"] = pd.to_numeric(merged["ClsPric"], errors="coerce")
    merged["PrevClose"] = pd.to_numeric(merged["PrvsClsgPric"], errors="coerce")
    merged["Day_High"] = pd.to_numeric(merged["HghPric"], errors="coerce")
    merged["Volume"] = pd.to_numeric(merged["TtlTradgVol"], errors="coerce").fillna(0)
    merged["Turnover_Cr"] = (pd.to_numeric(merged["TtlTrfVal"], errors="coerce").fillna(0) / 1e7).round(2)
    merged["Trades"] = pd.to_numeric(merged["TtlNbOfTxsExctd"], errors="coerce").fillna(0).astype(int)

    merged = merged[(merged["CMP"] > 0) & (merged["52W_High"] > 0)].copy()

    # Ensure 52W_High includes today's intraday high
    merged["52W_High"] = merged[["52W_High", "Day_High"]].max(axis=1)

    merged["%_Below_52WH"] = (((merged["52W_High"] - merged["CMP"]) / merged["52W_High"]) * 100).round(2)
    merged["1D_%"] = (((merged["CMP"] - merged["PrevClose"]) / merged["PrevClose"]) * 100).round(2)
    merged["52WH_Status"] = merged.apply(
        lambda r: "YES" if r["Day_High"] >= r["52W_High"] or r["%_Below_52WH"] <= 0 else "NEAR",
        axis=1,
    )

    merged["1W_Avg_Vol"] = merged["1W_Avg_Vol"].fillna(merged["Volume"]).round(0)
    merged["Vol_vs_1W"] = (merged["Volume"] / merged["1W_Avg_Vol"].replace(0, float("nan"))).round(2).fillna(0)
    merged["Vol_>_1W"] = merged["Vol_vs_1W"].apply(lambda x: "YES" if x > 1.0 else "NO")

    # Keep stocks within 5% of 52W High
    near_52w = merged[merged["%_Below_52WH"] <= 5.0].copy()
    near_52w = near_52w.sort_values(by=["%_Below_52WH", "Turnover_Cr"], ascending=[True, False])

    name_col = "FinInstrmNm" if "FinInstrmNm" in near_52w.columns else "TckrSymb"
    out_cols = [
        "Code",
        "TckrSymb",
        name_col,
        "Industry",
        "CMP",
