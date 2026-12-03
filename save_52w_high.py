import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
TODAY_STR = datetime.now(IST).strftime("%Y-%m-%d")

NEAR_CSV = "bse_52w_high_near.csv"
HIST_CSV = "bse_52w_history.csv"
MASTER_CSV = "bse_industry_master.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/csv,text/html,application/xhtml+xml,*/*;q=0.8",
    "Referer": "https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx",
}


def fetch_bse_udiff_bhavcopy():
    """Fetch BSE's official daily UDiFF BhavCopy CSV directly (no API cookies needed)."""
    now_ist = datetime.now(IST)
    for days_back in range(0, 7):
        dt = now_ist - timedelta(days=days_back)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            if resp.status_code == 200 and len(resp.text) > 500 and "<html" not in resp.text[:300].lower():
                from io import StringIO
                df = pd.read_csv(StringIO(resp.text))
                print(f"Fetched BSE BhavCopy for {ymd} ({len(df)} equities)")
                return df, dt.strftime("%Y-%m-%d")
        except Exception as exc:
            print(f"Skipping {ymd}: {exc}")
    raise RuntimeError("Could not download BSE UDiFF BhavCopy CSV for the last 7 days.")


def load_industry_master():
    """Load BSE industry & total shares master if present."""
    if os.path.exists(MASTER_CSV) and os.path.getsize(MASTER_CSV) > 0:
        df = pd.read_csv(MASTER_CSV, dtype={"Scrip_Code": str})
        df["Scrip_Code"] = df["Scrip_Code"].str.strip()
        return df
    return pd.DataFrame(columns=["Scrip_Code", "Industry", "Total_Shares"])


def update_history(today_df, trade_date):
    """Append daily OHLCV to bse_52w_history.csv and compute exact rolling 52W High."""
    snap = today_df[["Scrip_Code", "Open", "Day_High", "Day_Low", "CMP", "Volume"]].copy()
    snap.columns = ["Scrip_Code", "Open", "High", "Low", "Close", "Volume"]
    snap.insert(0, "Date", trade_date)

    if os.path.exists(HIST_CSV) and os.path.getsize(HIST_CSV) > 0:
        hist = pd.read_csv(HIST_CSV, dtype={"Scrip_Code": str, "Date": str})
        hist["Scrip_Code"] = hist["Scrip_Code"].str.strip()
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in hist.columns:
                hist[col] = hist["High"] if col in ["Open", "Low", "Close"] else 0.0
            hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)
        combined = pd.concat([hist, snap], ignore_index=True)
    else:
        combined = snap

    combined = combined.drop_duplicates(subset=["Date", "Scrip_Code"], keep="last")
    combined = combined.sort_values(["Scrip_Code", "Date"]).reset_index(drop=True)

    cutoff = (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
    combined = combined[combined["Date"] >= cutoff]
    combined.to_csv(HIST_CSV, index=False)
    return combined


def compute_52w_and_darvas(hist_df):
    """Compute 52W High + RATNAVEER / URBANCO DarvaX pattern metrics from history."""
    rows = []
    for scrip, grp in hist_df.groupby("Scrip_Code", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        n = len(grp)
        latest = grp.iloc[-1]
        cmp_val = float(latest["Close"])
        today_vol = float(latest["Volume"])
        high_52w = round(float(grp["High"].max()), 2)

        inside_bar = "NA"
        if n >= 2:
            prev = grp.iloc[-2]
            inside_bar = "YES" if (latest["High"] <= prev["High"] and latest["Low"] >= prev["Low"]) else "NO"

        if n >= 6:
            prior_box = grp.iloc[max(0, n - 11) : n - 1]
            box_ceiling = round(float(prior_box["High"].max()), 2)
            box_floor = round(float(prior_box["Low"].min()), 2)
            box_width = round(((box_ceiling - box_floor) / box_ceiling) * 100, 2) if box_ceiling > 0 else 0.0

            runup_win = grp.iloc[max(0, n - 26) : max(1, n - 5)]
            swing_low = float(runup_win["Low"].min())
            runup_20d = round(((box_ceiling - swing_low) / swing_low) * 100, 2) if swing_low > 0 else 0.0

            recent_3d = grp.iloc[max(0, n - 3) :]
            base_10d = grp.iloc[max(0, n - 13) : max(1, n - 3)]
            avg_3d_vol = float(recent_3d["Volume"].mean())
            avg_10d_vol = float(base_10d["Volume"].mean()) if len(base_10d) > 0 else 0.0
            vol_dryup = round(avg_3d_vol / avg_10d_vol, 2) if avg_10d_vol > 0 else 1.0

            tight_base = (runup_20d >= 20.0) and (0 < box_width <= 8.5)
            dist_pct = ((cmp_val - box_ceiling) / box_ceiling) * 100 if box_ceiling > 0 else 0.0

            if tight_base and cmp_val > box_ceiling and today_vol >= (avg_10d_vol * 1.5):
                stage = "STAGE_4_BREAKOUT"
            elif runup_20d >= 20.0 and -1.5 <= dist_pct <= 1.5 and today_vol <= (avg_10d_vol * 0.85):
                stage = "STAGE_3_RETEST"
            elif tight_base and cmp_val <= box_ceiling and vol_dryup <= 0.75:
                stage = "STAGE_2_IN_BOX"
            else:
                stage = "NONE"
        else:
            box_ceiling = round(float(latest["High"]), 2)
            box_floor = round(float(latest["Low"]), 2)
            box_width = 0.0
            runup_20d = 0.0
            vol_dryup = 1.0
            stage = "INSUFFICIENT_HISTORY"

        rows.append({
            "Scrip_Code": scrip,
            "52W_High": high_52w,
            "Runup_20D_%": runup_20d,
            "Box_Width_10D_%": box_width,
            "Box_Ceiling": box_ceiling,
            "Box_Floor": box_floor,
            "Vol_DryUp_Ratio": vol_dryup,
            "Inside_Bar": inside_bar,
            "Pattern_Stage": stage,
        })
    return pd.DataFrame(rows)


def main():
    raw_df, trade_date = fetch_bse_udiff_bhavcopy()

    # Keep Equity series only (exclude debt/ETF/preference if SctySrs exists)
    if "SctySrs" in raw_df.columns:
        raw_df = raw_df[raw_df["SctySrs"].astype(str).str.strip().isin(["A", "B", "T", "X", "XT", "Z", "M", "MT"])].copy()

    col_map = {
        "FinInstrmId": "Scrip_Code",
        "TckrSymb": "Symbol",
        "FinInstrmNm": "Company_Name",
        "OpnPric": "Open",
        "HghPric": "Day_High",
        "LwPric": "Day_Low",
        "ClsPric": "CMP",
        "PrvsClsgPric": "Prev_Close",
        "TtlTradgVol": "Volume",
        "TtlTrfVal": "Turnover_Rs",
    }
    df = raw_df.rename(columns={k: v for k, v in col_map.items() if k in raw_df.columns}).copy()
    df["Scrip_Code"] = df["Scrip_Code"].astype(str).str.strip()

    for c in ["Open", "Day_High", "Day_Low", "CMP", "Prev_Close", "Volume", "Turnover_Rs"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0) if c in df.columns else 0.0

    df = df[df["CMP"] > 0].copy()
    df["1D_%"] = (((df["CMP"] - df["Prev_Close"]) / df["Prev_Close"].replace(0, pd.NA)) * 100).round(2).fillna(0.0)
    df["Turnover_Cr"] = (df["Turnover_Rs"] / 1e7).round(2)

    hist_df = update_history(df, trade_date)
    metrics_df = compute_52w_and_darvas(hist_df)
    df = df.merge(metrics_df, on="Scrip_Code", how="left")

    df["%_Below_52WH"] = (((df["52W_High"] - df["CMP"]) / df["52W_High"].replace(0, pd.NA)) * 100).round(2).fillna(0.0)
    df = df[df["%_Below_52WH"] <= 5.0].copy()
    df["52WH_Status"] = df["%_Below_52WH"].apply(lambda x: "YES" if x <= 0.1 else "NEAR")

    master = load_industry_master()
    df = df.merge(master, on="Scrip_Code", how="left")
    df["Industry"] = df["Industry"].fillna("Unknown")
    df["Total_Shares"] = pd.to_numeric(df["Total_Shares"], errors="coerce").fillna(0.0)
    df["Market_Cap_Cr"] = ((df["CMP"] * df["Total_Shares"]) / 1e7).round(2)

    keep_cols = [
        "Date", "Scrip_Code", "Symbol", "Company_Name", "Industry",
        "CMP", "1D_%", "52W_High", "%_Below_52WH", "52WH_Status",
        "Market_Cap_Cr", "Volume", "Turnover_Cr",
        "Runup_20D_%", "Box_Width_10D_%", "Box_Ceiling", "Box_Floor",
        "Vol_DryUp_Ratio", "Inside_Bar", "Pattern_Stage"
    ]
    df.insert(0, "Date", trade_date)
    for c in keep_cols:
        if c not in df.columns:
            df[c] = ""
    df = df[keep_cols].sort_values(["Pattern_Stage", "1D_%"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(NEAR_CSV, index=False)
    print(f"Saved {len(df)} BSE 52W-high/near stocks to {NEAR_CSV} for {trade_date}")


if __name__ == "__main__":
    main()
