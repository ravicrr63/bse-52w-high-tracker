import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import pandas as pd
import requests

try:
    import yfinance as yf
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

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
MCAP_CACHE_FILE = "bse_mcap_cache.csv"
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
    """Fetches BSE Equity Master with Industry column and caches it locally."""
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
                    return df_master.drop_duplicates("Code")
    except Exception:
        pass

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
    """Maintains a rolling 365-day daily high history file (Code, Date, High)."""
    cutoff_str = (latest_dt - timedelta(days=365)).strftime("%Y-%m-%d")

    if os.path.exists(HISTORY_FILE):
        hist_df = pd.read_csv(HISTORY_FILE, dtype={"Code": str, "Date": str, "High": float})
        hist_df = hist_df[hist_df["Date"] >= cutoff_str].copy()
        existing_dates = set(hist_df["Date"].unique())
        days_to_check = 15
    else:
        print("No local 52W history found. Backfilling 365 days of Bhavcopies...")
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

    return (
        hist_df.groupby("Code", as_index=False)["High"]
        .max()
        .rename(columns={"High": "52W_High"})
    )


def fetch_shares_for_codes(code_symbol_pairs):
    """Fetches & caches total shares via Yahoo Finance (.BO) to compute daily Market Cap in Rs Crores."""
    cache = {}
    if os.path.exists(MCAP_CACHE_FILE):
        try:
            c_df = pd.read_csv(MCAP_CACHE_FILE, dtype={"Code": str})
            for _, row in c_df.iterrows():
                cache[row["Code"]] = (float(row["Shares"]), str(row["Updated"]))
        except Exception:
            pass

    today_str = datetime.utcnow().strftime("%Y-%m-%d")

    def get_shares(item):
        code, sym = item
        if code in cache:
            shares, updated = cache[code]
            try:
                if (datetime.utcnow() - datetime.strptime(updated, "%Y-%m-%d")).days < 30 and shares > 0:
                    return code, shares
            except Exception:
                pass

        for ticker in [f"{code}.BO", f"{sym}.BO"]:
            try:
                info = yf.Ticker(ticker).fast_info
                shares = getattr(info, "shares", None) or 0
                if shares > 0:
                    return code, float(shares)
            except Exception:
                continue
        return code, cache.get(code, (0.0, today_str))[0]

    results = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(get_shares, pair): pair[0] for pair in code_symbol_pairs}
        for future in as_completed(futures):
            c, sh = future.result()
            results[c] = sh
            if sh > 0:
                cache[c] = (sh, today_str)

    if cache:
        pd.DataFrame(
            [{"Code": k, "Shares": v[0], "Updated": v[1]} for k, v in cache.items()]
        ).to_csv(MCAP_CACHE_FILE, index=False)

    return results


def main():
    session = get_session()
    industry_df = fetch_or_load_industry_master(session)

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

    _, today_df = bhav_list[0]
    today_df["Code"] = today_df["FinInstrmId"].astype(str).str.strip()

    hist_dfs = [df for _, df in bhav_list[1:]] if len(bhav_list) > 1 else [today_df]
    hist_all = pd.concat(hist_dfs, ignore_index=True)
    hist_all["Code"] = hist_all["FinInstrmId"].astype(str).str.strip()
    avg_vol = (
        hist_all.groupby("Code")["TtlTradgVol"]
        .mean()
        .reset_index()
        .rename(columns={"TtlTradgVol": "1W_Avg_Vol"})
    )

    df_52w_clean = update_52w_history(session, latest_dt)

    merged = today_df.merge(df_52w_clean, on="Code", how="inner")
    merged = merged.merge(avg_vol, on="Code", how="left")
    merged = merged.merge(industry_df, on="Code", how="left")
    merged["Industry"] = merged["Industry"].fillna("Unclassified")

    merged["CMP"] = pd.to_numeric(merged["ClsPric"], errors="coerce")
    merged["PrevClose"] = pd.to_numeric(merged["PrvsClsgPric"], errors="coerce")
    merged["Day_High"] = pd.to_numeric(merged["HghPric"], errors="coerce")
    merged["Volume"] = pd.to_numeric(merged["TtlTradgVol"], errors="coerce").fillna(0)
    merged["Turnover_Cr"] = (pd.to_numeric(merged["TtlTrfVal"], errors="coerce").fillna(0) / 1e7).round(2)
    merged["Trades"] = pd.to_numeric(merged["TtlNbOfTxsExctd"], errors="coerce").fillna(0).astype(int)

    merged = merged[(merged["CMP"] > 0) & (merged["52W_High"] > 0)].copy()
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

    near_52w = merged[merged["%_Below_52WH"] <= 5.0].copy()

    # Compute Market Cap (in Rs Crores) = (CMP * Total Shares) / 1e7
    pairs = list(zip(near_52w["Code"].astype(str), near_52w["TckrSymb"].astype(str)))
    shares_map = fetch_shares_for_codes(pairs)
    near_52w["Shares"] = near_52w["Code"].map(shares_map).fillna(0)
    near_52w["Market_Cap_Cr"] = ((near_52w["CMP"] * near_52w["Shares"]) / 1e7).round(2)

    near_52w = near_52w.sort_values(by=["%_Below_52WH", "Turnover_Cr"], ascending=[True, False])

    name_col = "FinInstrmNm" if "FinInstrmNm" in near_52w.columns else "TckrSymb"
    out_cols = [
        "Code",
        "TckrSymb",
        name_col,
        "Industry",
        "CMP",
        "Market_Cap_Cr",
        "Day_High",
        "52W_High",
        "%_Below_52WH",
        "52WH_Status",
        "1D_%",
        "Volume",
        "1W_Avg_Vol",
        "Vol_vs_1W",
        "Vol_>_1W",
        "Turnover_Cr",
        "Trades",
    ]
    out_cols = [c for c in out_cols if c in near_52w.columns]

    near_52w[out_cols].to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(near_52w)} stocks near 52W High (with Market_Cap_Cr) to {OUTPUT_FILE} for {latest_date_str}.")


if __name__ == "__main__":
    main()

