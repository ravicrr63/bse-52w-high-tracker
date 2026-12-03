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
    "Accept": "text/csv,application/octet-stream,*/*",
    "Referer": "https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx",
}


def normalize_scrip_col(df):
    """Map any legacy BSE scrip code column name to 'Scrip_Code' cleanly."""
    candidates = [
        "Scrip_Code",
        "FinInstrmId",
        "SCRIP_CD",
        "Scrip_cd",
        "SC_CODE",
        "ScripCode",
        "Code",
    ]
    for col in df.columns:
        if col.strip() in candidates:
            df = df.rename(columns={col: "Scrip_Code"})
            break
    if "Scrip_Code" in df.columns:
        df["Scrip_Code"] = (
            df["Scrip_Code"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )
    return df


def fetch_bhavcopy_for_date(dt_obj, session):
    """Fetch BSE UDiFF BhavCopy CSV for a single date, returning (DataFrame, YYYY-MM-DD) or (None, None)."""
    ymd = dt_obj.strftime("%Y%m%d")
    url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        if resp.status_code == 200 and len(resp.content) > 1000 and b"FinInstrmId" in resp.content[:500]:
            from io import BytesIO
            raw = pd.read_csv(BytesIO(resp.content))
            return raw, dt_obj.strftime("%Y-%m-%d")
    except Exception:
        pass
    return None, None


def standardize_bhavcopy(raw_df, trade_date):
    """Extract clean equity OHLCV rows from BSE UDiFF BhavCopy."""
    df = raw_df.copy()
    if "FinInstrmTp" in df.columns:
        df = df[df["FinInstrmTp"].astype(str).str.strip().isin(["STK", "EQ"])].copy()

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
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df = normalize_scrip_col(df)

    for col in ["Open", "Day_High", "Day_Low", "CMP", "Prev_Close", "Volume", "Turnover_Rs"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    df = df[(df["Scrip_Code"] != "") & (df["CMP"] > 0)].copy()
    df["Date"] = trade_date
    return df


def backfill_and_update_history(session, target_trading_days=30):
    """Ensure bse_52w_history.csv has up to 30 recent trading days of BSE BhavCopy OHLCV."""
    if os.path.exists(HIST_CSV) and os.path.getsize(HIST_CSV) > 0:
        try:
            hist = pd.read_csv(HIST_CSV, dtype=str)
            hist = normalize_scrip_col(hist)
            if "Scrip_Code" not in hist.columns or "Date" not in hist.columns:
                hist = pd.DataFrame()
        except Exception:
            hist = pd.DataFrame()
    else:
        hist = pd.DataFrame()

    if not hist.empty:
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            if c in hist.columns:
                hist[c] = pd.to_numeric(hist[c], errors="coerce").fillna(0.0)
            else:
                hist[c] = pd.to_numeric(hist.get("High", 0.0), errors="coerce").fillna(0.0)
        hist = hist[["Date", "Scrip_Code", "Open", "High", "Low", "Close", "Volume"]].copy()

    existing_dates = set(hist["Date"].unique()) if not hist.empty else set()
    now_ist = datetime.now(IST)

    # Always refresh today/latest trading day, plus backfill missing days if history < target_trading_days
    need_backfill = len(existing_dates) < target_trading_days
    max_lookback_calendar_days = 55 if need_backfill else 7

    new_frames = []
    latest_df = None
    latest_date = None

    for offset in range(max_lookback_calendar_days):
        dt_check = now_ist - timedelta(days=offset)
        if dt_check.weekday() >= 5:
            continue
        date_str = dt_check.strftime("%Y-%m-%d")

        # Skip dates already present unless it's the most recent 2 days (to catch latest settlement)
        if date_str in existing_dates and offset > 1:
            continue

        raw, fetched_date = fetch_bhavcopy_for_date(dt_check, session)
        if raw is not None:
            std = standardize_bhavcopy(raw, fetched_date)
            print(f"Fetched BSE BhavCopy for {fetched_date} ({len(std)} equities)")
            if latest_df is None:
                latest_df = std
                latest_date = fetched_date

            snap = std[["Date", "Scrip_Code", "Open", "Day_High", "Day_Low", "CMP", "Volume"]].copy()
            snap.columns = ["Date", "Scrip_Code", "Open", "High", "Low", "Close", "Volume"]
            new_frames.append(snap)

            total_unique = len(existing_dates.union({f["Date"].iloc[0] for f in new_frames}))
            if not need_backfill and latest_df is not None:
                break
            if total_unique >= target_trading_days:
                break

    if latest_df is None:
        raise RuntimeError("Could not fetch recent BSE BhavCopy CSV files.")

    all_parts = ([hist] if not hist.empty else []) + new_frames
    combined = pd.concat(all_parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Date", "Scrip_Code"], keep="last")
    combined = combined.sort_values(["Scrip_Code", "Date"]).reset_index(drop=True)

    # Keep rolling 370 calendar days
    cutoff = (now_ist - timedelta(days=370)).strftime("%Y-%m-%d")
    combined = combined[combined["Date"] >= cutoff]
    combined.to_csv(HIST_CSV, index=False)
    print(f"Updated {HIST_CSV}: {combined['Date'].nunique()} trading days, {len(combined)} total rows")
    return combined, latest_df, latest_date


def load_industry_master():
    """Load local BSE industry and shares master safely."""
    if os.path.exists(MASTER_CSV) and os.path.getsize(MASTER_CSV) > 0:
        try:
            df = pd.read_csv(MASTER_CSV, dtype=str)
            df = normalize_scrip_col(df)
            if "Scrip_Code" in df.columns:
                if "Industry" not in df.columns:
                    df["Industry"] = "Unknown"
                if "Total_Shares" not in df.columns:
                    df["Total_Shares"] = "0"
                return df[["Scrip_Code", "Industry", "Total_Shares"]].drop_duplicates("Scrip_Code")
        except Exception:
            pass
    return pd.DataFrame(columns=["Scrip_Code", "Industry", "Total_Shares"])


def compute_darvas_metrics(hist_df):
    """Compute rolling 52W High + RATNAVEER / URBANCO DarvaX pattern metrics per scrip."""
    results = []
    for scrip, grp in hist_df.groupby("Scrip_Code", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        n = len(grp)
        latest = grp.iloc[-1]
        cmp_val = float(latest["Close"])
        today_vol = float(latest["Volume"])
        high_52w = round(float(grp["High"].max()), 2)

        if n >= 2:
            prev = grp.iloc[-2]
            inside_bar = (
                "YES"
                if (latest["High"] <= prev["High"] and latest["Low"] >= prev["Low"])
                else "NO"
            )
        else:
            inside_bar = "NA"

        if n >= 6:
            prior_box = grp.iloc[max(0, n - 11) : n - 1]
            box_ceiling = round(float(prior_box["High"].max()), 2)
            box_floor = round(float(prior_box["Low"].min()), 2)
            box_width = (
                round(((box_ceiling - box_floor) / box_ceiling) * 100.0, 2)
                if box_ceiling > 0
                else 0.0
            )

            runup_window = grp.iloc[max(0, n - 26) : max(1, n - 5)]
            swing_low = float(runup_window["Low"].min())
            runup_20d = (
                round(((box_ceiling - swing_low) / swing_low) * 100.0, 2)
                if swing_low > 0
                else 0.0
            )

            recent_3d = grp.iloc[max(0, n - 3) :]
            base_10d = grp.iloc[max(0, n - 13) : max(1, n - 3)]
            avg_3d_vol = float(recent_3d["Volume"].mean())
            avg_10d_vol = float(base_10d["Volume"].mean()) if len(base_10d) > 0 else 0.0
            vol_dryup = round(avg_3d_vol / avg_10d_vol, 2) if avg_10d_vol > 0 else 1.0

            tight_base = (runup_20d >= 20.0) and (0.0 < box_width <= 8.5)
            dist_from_ceiling_pct = (
                ((cmp_val - box_ceiling) / box_ceiling) * 100.0 if box_ceiling > 0 else 0.0
            )

            if tight_base and cmp_val > box_ceiling and today_vol >= (avg_10d_vol * 1.5):
                stage = "STAGE_4_BREAKOUT"
            elif (
                runup_20d >= 20.0
                and -1.5 <= dist_from_ceiling_pct <= 1.5
                and today_vol <= (avg_10d_vol * 0.85)
            ):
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

        results.append(
            {
                "Scrip_Code": scrip,
                "52W_High": high_52w,
                "Runup_20D_%": runup_20d,
                "Box_Width_10D_%": box_width,
                "Box_Ceiling": box_ceiling,
                "Box_Floor": box_floor,
                "Vol_DryUp_Ratio": vol_dryup,
                "Inside_Bar": inside_bar,
                "Pattern_Stage": stage,
            }
        )

    return pd.DataFrame(results)


def main():
    session = requests.Session()
    hist_df, latest_df, trade_date = backfill_and_update_history(session, target_trading_days=30)

    metrics_df = compute_darvas_metrics(hist_df)
    df = latest_df.merge(metrics_df, on="Scrip_Code", how="inner")

    prev_close = df["Prev_Close"].replace(0, np.nan)
    df["1D_%"] = (((df["CMP"] - prev_close) / prev_close) * 100.0).fillna(0.0).astype(float).round(2)

    high_52w = df["52W_High"].replace(0, np.nan)
    df["%_Below_52WH"] = (((high_52w - df["CMP"]) / high_52w) * 100.0).fillna(0.0).astype(float).round(2)

    # Filter stocks within 5% of their 52-week high
    df = df[df["%_Below_52WH"] <= 5.0].copy()
    df["52WH_Status"] = np.where(df["%_Below_52WH"] <= 0.1, "YES", "NEAR")
    df["Turnover_Cr"] = (df["Turnover_Rs"] / 1e7).astype(float).round(2)

    master = load_industry_master()
    df = df.merge(master, on="Scrip_Code", how="left")
    df["Industry"] = df["Industry"].fillna("Unknown")
    df["Total_Shares"] = pd.to_numeric(df["Total_Shares"], errors="coerce").fillna(0.0)
    df["Market_Cap_Cr"] = ((df["CMP"] * df["Total_Shares"]) / 1e7).astype(float).round(2)

    stage_order = {
        "STAGE_4_BREAKOUT": 1,
        "STAGE_3_RETEST": 2,
        "STAGE_2_IN_BOX": 3,
        "NONE": 4,
        "INSUFFICIENT_HISTORY": 5,
    }
    df["_rank"] = df["Pattern_Stage"].map(stage_order).fillna(9)
    df = df.sort_values(["_rank", "1D_%"], ascending=[True, False]).drop(columns=["_rank"]).reset_index(drop=True)

    output_cols = [
        "Date",
        "Scrip_Code",
        "Symbol",
        "Company_Name",
        "Industry",
        "CMP",
        "1D_%",
        "52W_High",
        "%_Below_52WH",
        "52WH_Status",
        "Market_Cap_Cr",
        "Turnover_Cr",
        "Volume",
        "Runup_20D_%",
        "Box_Width_10D_%",
        "Box_Ceiling",
        "Box_Floor",
        "Vol_DryUp_Ratio",
        "Inside_Bar",
        "Pattern_Stage",
    ]
    df = df[[c for c in output_cols if c in df.columns]]
    df.to_csv(NEAR_CSV, index=False)
    print(f"Saved {len(df)} rows to {NEAR_CSV} for {trade_date}")


if __name__ == "__main__":
    main()
