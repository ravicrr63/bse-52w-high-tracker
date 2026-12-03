import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))

NEAR_CSV = "bse_52w_high_near.csv"
HIST_CSV = "bse_52w_history.csv"
MASTER_CSV = "bse_industry_master.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/octet-stream,*/*;q=0.8",
    "Referer": "https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx",
}


def fetch_latest_bse_bhavcopy():
    """Fetch the most recent BSE UDiFF Equity BhavCopy CSV directly."""
    now_ist = datetime.now(IST)
    for offset in range(7):
        dt = now_ist - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            if resp.status_code == 200 and len(resp.content) > 1000:
                from io import BytesIO
                df = pd.read_csv(BytesIO(resp.content))
                if "SctySrs" in df.columns:
                    df = df[df["SctySrs"].astype(str).str.strip().isin(["A", "B", "T", "X", "XT", "Z", "M", "MT"])].copy()
                if not df.empty:
                    trade_date = dt.strftime("%Y-%m-%d")
                    print(f"Fetched BSE BhavCopy for {ymd} ({len(df)} equities)")
                    return df, trade_date
        except Exception:
            continue
    raise RuntimeError("Could not fetch recent BSE BhavCopy CSV")


def load_industry_master():
    """Load local BSE industry and shares master if available."""
    if os.path.exists(MASTER_CSV) and os.path.getsize(MASTER_CSV) > 0:
        df = pd.read_csv(MASTER_CSV, dtype={"Scrip_Code": str})
        df["Scrip_Code"] = df["Scrip_Code"].astype(str).str.strip()
        for col in ["Industry", "Total_Shares"]:
            if col not in df.columns:
                df[col] = "Unknown" if col == "Industry" else 0.0
        return df[["Scrip_Code", "Industry", "Total_Shares"]].drop_duplicates(subset=["Scrip_Code"])
    return pd.DataFrame(columns=["Scrip_Code", "Industry", "Total_Shares"])


def update_history(today_df, trade_date):
    """Append daily OHLCV to bse_52w_history.csv and retain rolling 370 days."""
    snap = today_df[["Scrip_Code", "Open", "Day_High", "Day_Low", "CMP", "Volume"]].copy()
    snap.columns = ["Scrip_Code", "Open", "High", "Low", "Close", "Volume"]
    snap.insert(0, "Date", trade_date)

    if os.path.exists(HIST_CSV) and os.path.getsize(HIST_CSV) > 0:
        hist = pd.read_csv(HIST_CSV, dtype={"Scrip_Code": str, "Date": str})
        hist["Scrip_Code"] = hist["Scrip_Code"].astype(str).str.strip()
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in hist.columns:
                hist[col] = hist["High"] if (col in ["Open", "Low", "Close"] and "High" in hist.columns) else 0.0
            hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)
        combined = pd.concat([hist[["Date", "Scrip_Code", "Open", "High", "Low", "Close", "Volume"]], snap], ignore_index=True)
    else:
        combined = snap

    combined = combined.drop_duplicates(subset=["Date", "Scrip_Code"], keep="last")
    combined = combined.sort_values(["Scrip_Code", "Date"]).reset_index(drop=True)

    cutoff = (datetime.now(IST) - timedelta(days=370)).strftime("%Y-%m-%d")
    combined = combined[combined["Date"] >= cutoff].reset_index(drop=True)
    combined.to_csv(HIST_CSV, index=False)
    return combined


def compute_metrics_from_history(hist_df):
    """Compute rolling 52W High and RATNAVEER / URBANCO DarvaX metrics."""
    rows = []
    for scrip, grp in hist_df.groupby("Scrip_Code", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        n = len(grp)
        latest = grp.iloc[-1]
        cmp_val = float(latest["Close"])
        today_vol = float(latest["Volume"])
        high_52w = round(float(grp["High"].max()), 2)

        if n >= 2:
            prev = grp.iloc[-2]
            inside_bar = "YES" if (latest["High"] <= prev["High"] and latest["Low"] >= prev["Low"]) else "NO"
        else:
            inside_bar = "NA"

        if n >= 6:
            prior_box = grp.iloc[max(0, n - 11) : n - 1]
            box_ceiling = round(float(prior_box["High"].max()), 2)
            box_floor = round(float(prior_box["Low"].min()), 2)
            box_width = round(((box_ceiling - box_floor) / box_ceiling) * 100, 2) if box_ceiling > 0 else 0.0

            runup_window = grp.iloc[max(0, n - 26) : max(1, n - 5)]
            swing_low = float(runup_window["Low"].min())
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
    raw_df, trade_date = fetch_latest_bse_bhavcopy()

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
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Company_Name"] = df["Company_Name"].astype(str).str.strip()

    for col in ["Open", "Day_High", "Day_Low", "CMP", "Prev_Close", "Volume", "Turnover_Rs"]:
        df[col] = pd.to_numeric(df.get(col, 0.0), errors="coerce").fillna(0.0).astype(float)

    df = df[df["CMP"] > 0].copy()

    pct_1d = ((df["CMP"] - df["Prev_Close"]) / df["Prev_Close"].replace(0.0, np.nan)) * 100.0
    df["1D_%"] = pct_1d.fillna(0.0).astype(float).round(2)
    df["Turnover_Cr"] = (df["Turnover_Rs"] / 1e7).astype(float).round(2)

    hist_df = update_history(df, trade_date)
    metrics_df = compute_metrics_from_history(hist_df)

    df = df.merge(metrics_df, on="Scrip_Code", how="left")
    pct_below = ((df["52W_High"] - df["CMP"]) / df["52W_High"].replace(0.0, np.nan)) * 100.0
    df["%_Below_52WH"] = pct_below.fillna(0.0).astype(float).round(2)

    df = df[df["%_Below_52WH"] <= 5.0].copy()
    df["52WH_Status"] = np.where(df["%_Below_52WH"] <= 0.1, "YES", "NEAR")

    master = load_industry_master()
    df = df.merge(master, on="Scrip_Code", how="left")
    df["Industry"] = df["Industry"].fillna("Unknown")
    df["Total_Shares"] = pd.to_numeric(df["Total_Shares"], errors="coerce").fillna(0.0).astype(float)
    df["Market_Cap_Cr"] = ((df["CMP"] * df["Total_Shares"]) / 1e7).astype(float).round(2)

    out_cols = [
        "Date", "Scrip_Code", "Symbol", "Company_Name", "Industry",
        "CMP", "1D_%", "52W_High", "%_Below_52WH", "52WH_Status",
        "Volume", "Turnover_Cr", "Market_Cap_Cr",
        "Runup_20D_%", "Box_Width_10D_%", "Box_Ceiling", "Box_Floor",
        "Vol_DryUp_Ratio", "Inside_Bar", "Pattern_Stage",
    ]
    df.insert(0, "Date", trade_date)
    df = df[[c for c in out_cols if c in df.columns]]
    df = df.sort_values(["Pattern_Stage", "1D_%"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(NEAR_CSV, index=False)
    print(f"Saved {len(df)} rows to {NEAR_CSV} for {trade_date}")


if __name__ == "__main__":
    main()
