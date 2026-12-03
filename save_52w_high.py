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
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
}


def fetch_bse_52w_data():
    """Fetch BSE 52-week high/near equities from BSE API with resilient headers."""
    url = "https://api.bseindia.com/BseIndiaAPI/api/MktRGainerLoserDataeqto/w"
    params = {
        "GLtype": "52WH",
        "IndxGrp": "AllMkt",
        "IndxGrpval": "AllMkt",
        "orderby": "all",
    }
    session = requests.Session()
    try:
        session.get("https://www.bseindia.com/", headers=HEADERS, timeout=15)
    except Exception:
        pass

    resp = session.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    records = []
    if isinstance(payload, dict):
        for key in ("Table", "Table1", "data"):
            if isinstance(payload.get(key), list) and len(payload[key]) > 0:
                records = payload[key]
                break
    elif isinstance(payload, list):
        records = payload

    if not records:
        raise RuntimeError(f"Empty records returned from BSE API. Keys: {list(payload.keys()) if isinstance(payload, dict) else type(payload)}")

    df = pd.DataFrame(records)
    print(f"Fetched {len(df)} raw rows from BSE API. Columns: {list(df.columns)}")
    return df


def resolve_column(df, candidates, default_val=0.0):
    """Case-insensitive column resolver so BSE API field renames never break the script."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return df[lower_map[cand.lower()]]
    return pd.Series([default_val] * len(df), index=df.index)


def load_industry_master():
    """Load local BSE industry and shares master if available."""
    if os.path.exists(MASTER_CSV):
        df = pd.read_csv(MASTER_CSV, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        if "Scrip_Code" in df.columns:
            df["Scrip_Code"] = df["Scrip_Code"].str.strip()
            for col in ("Industry", "Total_Shares"):
                if col not in df.columns:
                    df[col] = "" if col == "Industry" else "0"
            return df[["Scrip_Code", "Industry", "Total_Shares"]].drop_duplicates("Scrip_Code")
    return pd.DataFrame(columns=["Scrip_Code", "Industry", "Total_Shares"])


def update_history(today_df):
    """Append today's OHLCV snapshot to bse_52w_history.csv and keep last 370 days."""
    snap = today_df[
        ["Scrip_Code", "Open", "Day_High", "Day_Low", "CMP", "Volume"]
    ].copy()
    snap.columns = ["Scrip_Code", "Open", "High", "Low", "Close", "Volume"]
    snap.insert(0, "Date", TODAY_STR)

    if os.path.exists(HIST_CSV) and os.path.getsize(HIST_CSV) > 0:
        hist = pd.read_csv(HIST_CSV, dtype={"Scrip_Code": str, "Date": str})
        hist["Scrip_Code"] = hist["Scrip_Code"].str.strip()
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in hist.columns:
                hist[col] = hist["High"] if col in ["Open", "Low", "Close"] and "High" in hist.columns else 0.0
            hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0.0)
        combined = pd.concat([hist[["Date", "Scrip_Code", "Open", "High", "Low", "Close", "Volume"]], snap], ignore_index=True)
    else:
        combined = snap

    combined = combined.drop_duplicates(subset=["Date", "Scrip_Code"], keep="last")
    combined = combined.sort_values(["Scrip_Code", "Date"]).reset_index(drop=True)

    cutoff = (datetime.now(IST) - timedelta(days=370)).strftime("%Y-%m-%d")
    combined = combined[combined["Date"] >= cutoff]
    combined.to_csv(HIST_CSV, index=False)
    print(f"Updated {HIST_CSV}: {len(combined)} total historical rows.")
    return combined


def compute_darvas_metrics(hist_df):
    """Calculate RATNAVEER / URBANCO style DarvaX pattern metrics per scrip."""
    results = []
    for scrip, grp in hist_df.groupby("Scrip_Code", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        n = len(grp)
        latest = grp.iloc[-1]
        cmp_val = float(latest["Close"])
        today_vol = float(latest["Volume"])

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
                round(((box_ceiling - box_floor) / box_ceiling) * 100, 2)
                if box_ceiling > 0
                else 0.0
            )

            runup_window = grp.iloc[max(0, n - 26) : max(1, n - 5)]
            swing_low = float(runup_window["Low"].min())
            runup_20d = (
                round(((box_ceiling - swing_low) / swing_low) * 100, 2)
                if swing_low > 0
                else 0.0
            )

            recent_3d = grp.iloc[max(0, n - 3) :]
            base_10d = grp.iloc[max(0, n - 13) : max(1, n - 3)]
            avg_3d_vol = float(recent_3d["Volume"].mean())
            avg_10d_vol = float(base_10d["Volume"].mean()) if len(base_10d) > 0 else 0.0
            vol_dryup = round(avg_3d_vol / avg_10d_vol, 2) if avg_10d_vol > 0 else 1.0

            tight_base = (runup_20d >= 20.0) and (0 < box_width <= 8.5)
            dist_from_ceiling_pct = (
                ((cmp_val - box_ceiling) / box_ceiling) * 100 if box_ceiling > 0 else 0.0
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
    raw_df = fetch_bse_52w_data()

    df = pd.DataFrame()
    df["Scrip_Code"] = resolve_column(raw_df, ["scrip_cd", "Scrip_cd", "SCRIP_CD", "scripcode"], "").astype(str).str.strip()
    df["Company_Name"] = resolve_column(raw_df, ["LONG_NAME", "long_name", "CompanyName", "scrip_name"], "").astype(str).str.strip()
    df["Symbol"] = resolve_column(raw_df, ["scripname", "ScripName", "SYMBOL", "short_name"], "").astype(str).str.strip()

    numeric_specs = {
        "CMP": ["ltradert", "LTRADERT", "Close", "ltp"],
        "Change": ["change_val", "CHANGE_VAL", "change"],
        "1D_%": ["change_percent", "CHANGE_PERCENT", "pchange"],
        "52W_High": ["High_52week", "HIGH_52WEEK", "52week_high", "High52"],
        "52W_Low": ["Low_52week", "LOW_52WEEK", "52week_low", "Low52"],
        "Open": ["Open_Rate", "OPEN_RATE", "open"],
        "Day_High": ["High_Rate", "HIGH_RATE", "high"],
        "Day_Low": ["Low_Rate", "LOW_RATE", "low"],
        "Volume": ["trd_vol", "TRD_VOL", "volume", "No_of_Shares"],
        "Turnover_Lakhs": ["trd_val", "TRD_VAL", "turnover"],
    }

    for target_col, candidates in numeric_specs.items():
        series = resolve_column(raw_df, candidates, 0.0)
        df[target_col] = pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0.0)

    df = df[df["Scrip_Code"] != ""].copy()
    df = df[df["52W_High"] > 0].copy()

    df["%_Below_52WH"] = (((df["52W_High"] - df["CMP"]) / df["52W_High"]) * 100).round(2)
    df = df[df["%_Below_52WH"] <= 5.0].copy()
    df["52WH_Status"] = df["%_Below_52WH"].apply(lambda x: "YES" if x <= 0.1 else "NEAR")
    df["Turnover_Cr"] = (df["Turnover_Lakhs"] / 100.0).round(2)

    master = load_industry_master()
    df = df.merge(master, on="Scrip_Code", how="left")
    df["Industry"] = df["Industry"].fillna("Unknown")
    df["Total_Shares"] = pd.to_numeric(df["Total_Shares"], errors="coerce").fillna(0.0)
    df["Market_Cap_Cr"] = ((df["CMP"] * df["Total_Shares"]) / 1e7).round(2)

    hist_df = update_history(df)
    darvas_df = compute_darvas_metrics(hist_df)
    df = df.merge(darvas_df, on="Scrip_Code", how="left")

    df.insert(0, "Date", TODAY_STR)
    df = df.sort_values(["Pattern_Stage", "1D_%"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(NEAR_CSV, index=False)
    print(f"SUCCESS: Saved {len(df)} rows to {NEAR_CSV} on {TODAY_STR}")


if __name__ == "__main__":
    main()
