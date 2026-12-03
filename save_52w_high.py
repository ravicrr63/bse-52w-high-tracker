import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from io import StringIO
import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
TODAY_STR = datetime.now(IST).strftime("%Y-%m-%d")

NEAR_CSV = "bse_52w_high_near.csv"
HIST_CSV = "bse_52w_history.csv"
MASTER_CSV = "bse_industry_master.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/octet-stream,*/*",
    "Referer": "https://www.bseindia.com/",
}

VALID_EQUITY_GROUPS = {"A", "B", "T", "X", "XT", "Z", "M", "MT", "MS"}

# Catch concatenated & spaced ETF/MF/Index/Debt/Gold/Silver/Liquid/SGB/REIT names
JUNK_NAME_PATTERN = re.compile(
    r"("
    r"ETF|EXCHANGE\s*TRADED|MUTUAL\s*FUND|INDEX\s*FUND|LIQUID|GILT|GOLD|SILVER|"
    r"BEES|NIFTY|SENSEX|NEXT\s*50|MIDCAP|SMALLCAP|MOMENTUM|ALPHA|LOW\s*VOL|QUALITY|"
    r"VALUE\s*20|NV20|CONSUMPTION|INFRA|PHARMA\s*ETF|IT\s*ETF|BANK\s*ETF|PSU\s*BANK|"
    r"AUTO\s*ETF|FMCG\s*ETF|HEALTHCARE\s*ETF|COMMODITIES|MULTICAP|FLEXICAP|ELSS|"
    r"BHARAT\s*22|CPSE|BOND|DEBENTURE|NCD|SGB|SOVEREIGN\s*GOLD|REIT|INVIT|"
    r"WARRANT|RIGHTS|PARTLY\s*PAID|PREFERENCE|PREF\b|TRUST|TREASURY|G-SEC|SDL|T-BILL|"
    r"AMC\b|ASSET\s*MANAGEMENT|FUND\b|FOF\b|PLAN\b|GROWTH\b|IDCW|DIVIDEND\s*OPTION|"
    r"DIRECT\s*PLAN|REGULAR\s*PLAN|MATURITY|SERIES\s*[0-9IVX]+|TRANCHE"
    r")",
    flags=re.IGNORECASE,
)

# Catch BSE/NSE ETF & fund ticker patterns (e.g., NIFTYBEES, ICICIB22, SETFNIF50, LIQUIDCASE, GROWWLIQID, HDFCSML250, MOGSEC, SGBMAR31IV)
JUNK_SYMBOL_PATTERN = re.compile(
    r"("
    r"BEES|ETF|IETF|SETF|NETF|KOTAK|ICICI|HDFC|SBI|AXIS|UTI|NIPPON|MOTILAL|MIRAE|"
    r"EDELWEISS|DSP|ABSL|BIRLA|TATA|QUANT|GROWW|ZERODHA|ANGEL|BANDHAN|LICMF|BARODA|"
    r"CANARA|FRANKLIN|HSBC|INVESCO|MAHINDRA|PGIM|PPFAS|SUNDARAM|UNION|WHITE|"
    r"LIQUID|LIQID|CASE|GOLD|SILVER|SILV|GILT|GSEC|BOND|SGB|REIT|INVIT|"
    r"NIFTY|SENSEX|MIDCAP|SMLCAP|SMALLCAP|NEXT50|NN50|NV20|MOM[0-9]+|ALPHA|"
    r"LOWVOL|QUAL|BANK|PSUBNK|IT\b|AUTO|FMCG|PHARMA|HEALTH|INFRA|CONSUM|"
    r"CPSE|B22|-RE$|PP$|[0-9]{2,4}(G|D|RG|DG)?$"
    r")",
    flags=re.IGNORECASE,
)


def normalize_scrip_col(df):
    """Standardize any legacy BSE scrip code column to Scrip_Code."""
    if df is None or df.empty:
        return df
    candidates = ["Scrip_Code", "FinInstrmId", "SCRIP_CD", "Scrip_cd", "SC_CODE", "ScripCode", "Code"]
    for col in candidates:
        if col in df.columns:
            if col != "Scrip_Code":
                df = df.rename(columns={col: "Scrip_Code"})
            break
    if "Scrip_Code" in df.columns:
        df["Scrip_Code"] = (
            df["Scrip_Code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        )
    return df


def is_valid_operating_company(df):
    """Strictly filter out ETFs, mutual funds, liquid funds, bonds, SGBs, REITs, InvITs, and warrants."""
    mask = pd.Series(True, index=df.index)

    # 1. ISIN filter: Indian operating companies ALWAYS start with INE (INF = Mutual Funds / ETFs / InvITs / REITs, IN0/IN9 = Govt/Partly paid)
    if "ISIN" in df.columns:
        isin = df["ISIN"].astype(str).str.strip().str.upper()
        has_isin = (isin != "") & (isin != "NAN") & (isin != "NONE")
        mask &= (~has_isin) | isin.str.startswith("INE")

    # 2. Instrument Type filter if present in UDiFF BhavCopy
    if "FinInstrmTp" in df.columns:
        inst_tp = df["FinInstrmTp"].astype(str).str.strip().str.upper()
        has_tp = (inst_tp != "") & (inst_tp != "NAN") & (inst_tp != "NONE")
        mask &= (~has_tp) | inst_tp.isin({"STK", "EQ"})

    # 3. BSE Group filter: keep standard equity trading groups
    if "Group" in df.columns:
        grp = df["Group"].astype(str).str.strip().str.upper()
        has_grp = (grp != "") & (grp != "NAN") & (grp != "NONE")
        mask &= (~has_grp) | grp.isin(VALID_EQUITY_GROUPS)

    # 4. Company Name keyword filter (handles both spaced and concatenated names)
    if "Company_Name" in df.columns:
        cname = df["Company_Name"].astype(str).str.strip()
        mask &= ~cname.str.contains(JUNK_NAME_PATTERN, na=False)

    # 5. Symbol pattern filter
    if "Symbol" in df.columns:
        sym = df["Symbol"].astype(str).str.strip()
        mask &= ~sym.str.contains(JUNK_SYMBOL_PATTERN, na=False)

    return df[mask].copy()


def fetch_bhavcopy_for_date(dt):
    """Download BSE UDiFF BhavCopy CSV for a specific date."""
    ymd = dt.strftime("%Y%m%d")
    url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
    resp = requests.get(url, headers=HEADERS, timeout=20)
    if resp.status_code != 200 or len(resp.content) < 500:
        return None
    raw = pd.read_csv(StringIO(resp.text))
    if raw.empty:
        return None

    col_map = {
        "FinInstrmId": "Scrip_Code",
        "TckrSymb": "Symbol",
        "FinInstrmNm": "Company_Name",
        "ISIN": "ISIN",
        "SctySrs": "Group",
        "OpnPric": "Open",
        "HghPric": "High",
        "LwPric": "Low",
        "ClsPric": "Close",
        "LastPric": "Last",
        "PrvsClsgPric": "Prev_Close",
        "TtlTradgVol": "Volume",
        "TtlTrfVal": "Turnover_Rs",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns}).copy()
    df = normalize_scrip_col(df)
    if "Scrip_Code" not in df.columns:
        return None

    for c in ["Open", "High", "Low", "Close", "Prev_Close", "Volume", "Turnover_Rs"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        else:
            df[c] = 0.0

    df["Date"] = dt.strftime("%Y-%m-%d")
    df = df[(df["Close"] > 0) & (df["Volume"] > 0)].copy()
    df = is_valid_operating_company(df)
    return df


def fetch_latest_and_backfill():
    """Fetch latest BSE BhavCopy and auto-backfill last 30 trading days if history is short."""
    existing_hist = pd.DataFrame()
    if os.path.exists(HIST_CSV) and os.path.getsize(HIST_CSV) > 10:
        try:
            existing_hist = pd.read_csv(HIST_CSV, dtype={"Scrip_Code": str, "Date": str})
            existing_hist = normalize_scrip_col(existing_hist)
            if not {"Date", "Scrip_Code", "Close"}.issubset(existing_hist.columns):
                existing_hist = pd.DataFrame()
        except Exception:
            existing_hist = pd.DataFrame()

    existing_dates = set(existing_hist["Date"].unique()) if not existing_hist.empty else set()
    target_days = 30 if len(existing_dates) < 25 else 5

    fetched_frames = []
    latest_df = None
    latest_date = None

    cursor = datetime.now(IST)
    checked = 0
    while len(fetched_frames) < target_days and checked < 65:
        if cursor.weekday() < 5:
            d_str = cursor.strftime("%Y-%m-%d")
            if latest_df is None or d_str not in existing_dates:
                day_df = fetch_bhavcopy_for_date(cursor)
                if day_df is not None and not day_df.empty:
                    if latest_df is None:
                        latest_df = day_df.copy()
                        latest_date = d_str
                        print(f"Fetched latest BSE BhavCopy for {d_str} ({len(day_df)} valid equities)")
                    if d_str not in existing_dates:
                        fetched_frames.append(day_df[["Date", "Scrip_Code", "Open", "High", "Low", "Close", "Volume"]])
        cursor -= timedelta(days=1)
        checked += 1

    if latest_df is None:
        raise RuntimeError("Could not fetch recent BSE BhavCopy files.")

    if fetched_frames:
        new_hist = pd.concat(fetched_frames, ignore_index=True)
        hist = pd.concat([existing_hist, new_hist], ignore_index=True) if not existing_hist.empty else new_hist
    else:
        hist = existing_hist

    for c in ["Open", "High", "Low", "Close", "Volume"]:
        hist[c] = pd.to_numeric(hist[c], errors="coerce").fillna(0.0)

    # Purge any previously saved junk scrip codes from history
    valid_scrips = set(latest_df["Scrip_Code"].unique())
    hist = hist[hist["Scrip_Code"].isin(valid_scrips)].copy()

    hist = hist.drop_duplicates(subset=["Date", "Scrip_Code"], keep="last")
    hist = hist.sort_values(["Scrip_Code", "Date"]).reset_index(drop=True)

    cutoff = (datetime.now(IST) - timedelta(days=370)).strftime("%Y-%m-%d")
    hist = hist[hist["Date"] >= cutoff].copy()
    hist.to_csv(HIST_CSV, index=False)
    return latest_df, latest_date, hist


def fetch_yf_meta(row):
    """Fetch Market_Cap_Cr and Industry for a single BSE equity via yfinance."""
    scrip = str(row["Scrip_Code"]).strip()
    sym = str(row.get("Symbol", "")).strip()
    candidates = []
    if sym and sym.upper() != "NAN":
        candidates.append(f"{sym}.BO")
    candidates.append(f"{scrip}.BO")

    for ticker_str in candidates:
        try:
            info = yf.Ticker(ticker_str).info
            if not isinstance(info, dict) or not info:
                continue
            qtype = str(info.get("quoteType", "")).upper()
            if qtype in {"ETF", "MUTUALFUND", "INDEX", "CURRENCY"}:
                return scrip, -1.0, "JUNK_ETF"
            long_name = str(info.get("longName", "") or info.get("shortName", ""))
            if JUNK_NAME_PATTERN.search(long_name):
                return scrip, -1.0, "JUNK_ETF"
            mcap = info.get("marketCap") or 0
            ind = info.get("industry") or info.get("sector") or "Unclassified"
            if mcap and float(mcap) > 0:
                return scrip, round(float(mcap) / 1e7, 2), str(ind)
        except Exception:
            continue
    return scrip, 0.0, "Unclassified"


def enrich_market_cap_and_industry(df):
    """Populate Market_Cap_Cr and Industry using local cache + yfinance fallback."""
    master = pd.DataFrame(columns=["Scrip_Code", "Market_Cap_Cr", "Industry"])
    if os.path.exists(MASTER_CSV) and os.path.getsize(MASTER_CSV) > 10:
        try:
            master = pd.read_csv(MASTER_CSV, dtype={"Scrip_Code": str})
            master = normalize_scrip_col(master)
            for col in ["Market_Cap_Cr", "Industry"]:
                if col not in master.columns:
                    master[col] = 0.0 if col == "Market_Cap_Cr" else "Unclassified"
            master["Market_Cap_Cr"] = pd.to_numeric(master["Market_Cap_Cr"], errors="coerce").fillna(0.0)
            master["Industry"] = master["Industry"].fillna("Unclassified").astype(str)
            master = master[["Scrip_Code", "Market_Cap_Cr", "Industry"]].drop_duplicates("Scrip_Code", keep="last")
        except Exception:
            master = pd.DataFrame(columns=["Scrip_Code", "Market_Cap_Cr", "Industry"])

    merged = df.merge(master, on="Scrip_Code", how="left")
    merged["Market_Cap_Cr"] = merged["Market_Cap_Cr"].fillna(0.0)
    merged["Industry"] = merged["Industry"].fillna("Unclassified")

    missing = merged[merged["Market_Cap_Cr"] == 0.0][["Scrip_Code", "Symbol"]].drop_duplicates("Scrip_Code")
    if not missing.empty:
        print(f"Fetching Market Cap & Industry for {len(missing)} uncached stocks...")
        updates = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(fetch_yf_meta, r) for _, r in missing.iterrows()]
            for fut in as_completed(futures):
                updates.append(fut.result())

        upd_df = pd.DataFrame(updates, columns=["Scrip_Code", "Market_Cap_Cr", "Industry"])
        master = pd.concat([master, upd_df], ignore_index=True).drop_duplicates("Scrip_Code", keep="last")
        master.to_csv(MASTER_CSV, index=False)

        df = df.merge(master[["Scrip_Code", "Market_Cap_Cr", "Industry"]], on="Scrip_Code", how="left")
    else:
        df = merged

    # Drop any Yahoo-confirmed ETFs/Mutual Funds (-1.0 flag) AND any Unclassified 0-mcap non-equity instruments
    df = df[df["Market_Cap_Cr"] >= 0.0].copy()
    df["Market_Cap_Cr"] = df["Market_Cap_Cr"].fillna(0.0).round(2)
    df["Industry"] = df["Industry"].fillna("Unclassified")
    return df


def compute_darvas_metrics(hist_df):
    """Calculate RATNAVEER / URBANCO DarvaX pattern metrics per scrip."""
    results = []
    for scrip, grp in hist_df.groupby("Scrip_Code", sort=False):
        grp = grp[grp["Volume"] > 0].sort_values("Date").reset_index(drop=True)
        n = len(grp)
        if n == 0:
            continue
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

            pre_3d = grp.iloc[max(0, n - 4) : n - 1]
            base_10d = grp.iloc[max(0, n - 14) : max(1, n - 4)]
            avg_pre3_vol = float(pre_3d["Volume"].mean()) if len(pre_3d) > 0 else 0.0
            avg_base_vol = float(base_10d["Volume"].mean()) if len(base_10d) > 0 else 0.0

            vol_dryup = round(avg_pre3_vol / avg_base_vol, 2) if avg_base_vol > 0 else 1.0
            vol_surge = round(today_vol / avg_base_vol, 2) if avg_base_vol > 0 else 1.0

            tight_base = (runup_20d >= 20.0) and (0.0 < box_width <= 8.5)
            dist_pct = ((cmp_val - box_ceiling) / box_ceiling) * 100.0 if box_ceiling > 0 else 0.0

            if tight_base and cmp_val > box_ceiling and vol_surge >= 1.5:
                stage = "STAGE_4_BREAKOUT"
            elif runup_20d >= 20.0 and -1.5 <= dist_pct <= 1.5 and vol_surge <= 0.85:
                stage = "STAGE_3_RETEST"
            elif tight_base and cmp_val <= box_ceiling and vol_dryup <= 0.80:
                stage = "STAGE_2_IN_BOX"
            else:
                stage = "NONE"
        else:
            box_ceiling = round(float(latest["High"]), 2)
            box_floor = round(float(latest["Low"]), 2)
            box_width = 0.0
            runup_20d = 0.0
            vol_dryup = 1.0
            vol_surge = 1.0
            stage = "INSUFFICIENT_HISTORY"

        results.append(
            {
                "Scrip_Code": scrip,
                "Runup_20D_%": runup_20d,
                "Box_Width_10D_%": box_width,
                "Box_Ceiling": box_ceiling,
                "Box_Floor": box_floor,
                "Vol_DryUp_Ratio": vol_dryup,
                "Vol_Surge_Ratio": vol_surge,
                "Inside_Bar": inside_bar,
                "Pattern_Stage": stage,
            }
        )
    return pd.DataFrame(results)


def main():
    latest_df, trade_date, hist_df = fetch_latest_and_backfill()

    high_52w = (
        hist_df.groupby("Scrip_Code", as_index=False)["High"]
        .max()
        .rename(columns={"High": "52W_High"})
    )

    df = latest_df.rename(columns={"Close": "CMP"}).merge(high_52w, on="Scrip_Code", how="left")
    df["52W_High"] = df[["52W_High", "High"]].max(axis=1)

    prev_safe = df["Prev_Close"].replace(0.0, np.nan)
    high_safe = df["52W_High"].replace(0.0, np.nan)

    df["1D_%"] = (((df["CMP"] - df["Prev_Close"]) / prev_safe) * 100.0).fillna(0.0).astype(float).round(2)
    df["%_Below_52WH"] = (((df["52W_High"] - df["CMP"]) / high_safe) * 100.0).fillna(0.0).astype(float).round(2)

    df = df[df["%_Below_52WH"] <= 5.0].copy()
    df["52WH_Status"] = np.where(df["%_Below_52WH"] <= 0.10, "YES", "NEAR")
    df["Turnover_Cr"] = (df["Turnover_Rs"] / 1e7).astype(float).round(2)

    df = enrich_market_cap_and_industry(df)

    # Final safety sweep: drop rows that still lack both Market Cap and Industry (typically unlisted/ETF/bond remnants)
    df = df[~((df["Market_Cap_Cr"] == 0.0) & (df["Industry"] == "Unclassified"))].copy()

    darvas_df = compute_darvas_metrics(hist_df[hist_df["Scrip_Code"].isin(df["Scrip_Code"])])
    df = df.merge(darvas_df, on="Scrip_Code", how="left")

    df["Date"] = trade_date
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
        "Vol_Surge_Ratio",
        "Inside_Bar",
        "Pattern_Stage",
    ]
    for col in output_cols:
        if col not in df.columns:
            df[col] = ""

    df[output_cols].to_csv(NEAR_CSV, index=False)
    print(f"Saved {len(df)} clean operating equities to {NEAR_CSV} for {trade_date}")


if __name__ == "__main__":
    main()
