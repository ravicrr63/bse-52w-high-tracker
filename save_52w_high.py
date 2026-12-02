import io
import os
import time
from datetime import datetime, timedelta
import pandas as pd
import requests

BASE_WEB = "https://" + "://bseindia.com"
BASE_API = "https://" + "://bseindia.com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": BASE_WEB + "/",
}

MASTER_FILE = "bse_industry_master.csv"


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
        resp = session.get(api_url, timeout=20)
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
    except Exception as e:
        print(f"Warning: Could not refresh industry master ({e}).")

    if os.path.exists(MASTER_FILE):
        df_m = pd.read_csv(MASTER_FILE, dtype={"Code": str})
        return df_m[["Code", "Industry"]].drop_duplicates("Code")

    return pd.DataFrame(columns=["Code", "Industry"])


def download_udiff_bhavcopy(session, target_date):
    """Downloads BSE UDiFF Bhavcopy for a given date."""
    ymd = target_date.strftime("%Y%m%d")
    bhav_url = BASE_WEB + f"/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    try:
        r = session.get(bhav_url, timeout=15)
        if r.status_code == 200 and len(r.content) > 1000 and b"FinInstrmId" in r.content[:500]:
            df = pd.read_csv(io.BytesIO(r.content))
            return df, target_date.strftime("%Y-%m-%d")
    except Exception:
        pass
    return None, None


def fetch_bse_52w_high_table(session):
    """Fetches official BSE 52-Week High data directly from BSE's High/Low API."""
    endpoints = [
        BASE_API + "/BseIndiaAPI/api/HighLow/w?Type=EQ&flag=C&ddlVal=All",
        BASE_API + "/BseIndiaAPI/api/MktRGainerLoserData/w?GLtype=52H&IndxGrp=All&IndxGrpval=All&orderby=all",
    ]
    for hl_url in endpoints:
        try:
            r = session.get(hl_url, timeout=20)
            if r.status_code == 200:
                payload = r.json()
                rows = payload.get("Table", []) if isinstance(payload, dict) else payload
                if rows and isinstance(rows, list):
                    df = pd.DataFrame(rows)
                    code_col = next((c for c in df.columns if "scrip_cd" in c.lower() or "code" in c.lower()), None)
                    high_col = next((c for c in df.columns if "52" in c.lower() and "high" in c.lower()), None)
                    if not high_col:
                        high_col = next((c for c in df.columns if "high" in c.lower()), None)
                    if code_col and high_col:
                        out = pd.DataFrame({
                            "Code": df[code_col].astype(str).str.strip(),
                            "52W_High": pd.to_numeric(df[high_col].astype(str).str.replace(",", ""), errors="coerce"),
                        }).dropna(subset=["52W_High"]).drop_duplicates("Code")
                        if not out.empty:
                            print(f"Fetched {len(out)} 52W High records from BSE API.")
                            return out
        except Exception as e:
            print(f"52W API endpoint warning: {e}")
    return None


def main():
    session = get_session()
    industry_df = fetch_or_load_industry_master(session)

    # 1. Fetch last 6 valid trading days of Bhavcopy (for today + 5-day avg volume)
    bhav_list = []
    latest_date_str = None

    for days_back in range(0, 15):
        dt = datetime.utcnow() + timedelta(hours=5, minutes=30) - timedelta(days=days_back)
        if dt.weekday() >= 5:
            continue
        df_b, d_str = download_udiff_bhavcopy(session, dt)
        if df_b is not None and not df_b.empty:
            bhav_list.append((d_str, df_b))
            if latest_date_str is None:
                latest_date_str = d_str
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

    # 2. Fetch official BSE 52W High data
    df_52w_clean = fetch_bse_52w_high_table(session)
    if df_52w_clean is None or df_52w_clean.empty:
        raise RuntimeError("Could not fetch BSE 52-Week High data from API.")

    # 3. Merge Today's Bhavcopy + 52W High + 5-Day Volume + Industry
    merged = today_df.merge(df_52w_clean, on="Code", how="inner")
    merged = merged.merge(avg_vol, on="Code", how="left")
    merged = merged.merge(industry_df, on="Code", how="left")
    merged["Industry"] = merged["Industry"].fillna("Unclassified")

    # Clean numeric fields
    merged["CMP"] = pd.to_numeric(merged["ClsPric"], errors="coerce")
    merged["PrevClose"] = pd.to_numeric(merged["PrvsClsgPric"], errors="coerce")
    merged["Volume"] = pd.to_numeric(merged["TtlTradgVol"], errors="coerce").fillna(0)
    merged["Turnover_Cr"] = (pd.to_numeric(merged["TtlTrfVal"], errors="coerce").fillna(0) / 1e7).round(2)
    merged["Trades"] = pd.to_numeric(merged["TtlNbOfTxsExctd"], errors="coerce").fillna(0).astype(int)

    merged = merged[(merged["CMP"] > 0) & (merged["52W_High"] > 0)].copy()

    merged["%_Below_52WH"] = (((merged["52W_High"] - merged["CMP"]) / merged["52W_High"]) * 100).round(2)
    merged["1D_%"] = (((merged["CMP"] - merged["PrevClose"]) / merged["PrevClose"]) * 100).round(2)
    merged["52WH_Status"] = merged["%_Below_52WH"].apply(lambda x: "YES" if x <= 0 else "NEAR")

    merged["1W_Avg_Vol"] = merged["1W_Avg_Vol"].fillna(merged["Volume"]).round(0)
    merged["Vol_vs_1W"] = (merged["Volume"] / merged["1W_Avg_Vol"].replace(0, float("nan"))).round(2).fillna(0)
    merged["Vol_>_1W"] = merged["Vol_vs_1W"].apply(lambda x: "YES" if x > 1.0 else "NO")

    # Keep stocks within 5% of 52W High
    near_52w = merged[merged["%_Below_52WH"] <= 5.0].copy()

    out_cols = [
        "Code",
        "TckrSymb",
        "FinInstrmNm",
        "Industry",
        "SctySrs",
        "CMP",
        "52W_High",
        "%_Below_52WH",
        "1D_%",
        "52WH_Status",
        "Volume",
        "1W_Avg_Vol",
        "Vol_vs_1W",
        "Vol_>_1W",
        "Turnover_Cr",
        "Trades",
    ]
    final_df = near_52w[out_cols].rename(
        columns={
            "TckrSymb": "Symbol",
            "FinInstrmNm": "Company",
            "SctySrs": "Group",
        }
    )

    final_df = final_df.sort_values(by=["%_Below_52WH", "Turnover_Cr"], ascending=[True, False]).reset_index(drop=True)
    final_df.insert(0, "Date", latest_date_str)

    # 4. Export Latest CSV, Excel (.xlsx), and Markdown
    final_df.to_csv("latest_bse_52w_high.csv", index=False)
    try:
        final_df.to_excel("latest_bse_52w_high.xlsx", index=False, engine="openpyxl")
    except Exception as e:
        print(f"Excel export skipped ({e}); CSV exported successfully.")

    md_lines = [
        f"# BSE 52-Week High & Near-High Tracker ({latest_date_str})",
        f"- **Total Active Stocks Scanned:** {len(today_df)}",
        f"- **Stocks Within 5% of 52W High:** {len(final_df)}",
        "",
        final_df.head(100).to_markdown(index=False),
    ]
    with open("latest_bse_52w_high.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # 5. Save dated daily snapshot + append to master historical CSV
    os.makedirs("history", exist_ok=True)
    dated_csv = f"history/bse_52w_high_{latest_date_str}.csv"
    final_df.to_csv(dated_csv, index=False)

    master_hist_file = "master_52w_history.csv"
    if os.path.exists(master_hist_file):
        existing_hist = pd.read_csv(master_hist_file, dtype={"Code": str, "Date": str})
                existing_hist = existing_hist[existing_hist["Date"] != latest_date_str]
        combined_hist = pd.concat([existing_hist, final_df], ignore_index=True)
    else:
        combined_hist = final_df.copy()

    combined_hist.to_csv(master_hist_file, index=False)
    print(f"Saved {len(final_df)} rows | Archived {dated_csv} | Master total: {len(combined_hist)} rows.")


if __name__ == "__main__":
    main()
