import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
OUTPUT_MD = "bse_52w_high_near.md"

MIN_MCAP_CR = 500.0
MAX_MCAP_CR = 30000.0
MIN_TURNOVER_CR = 0.90
MAX_PCT_BELOW_52WH = 8.0

JUNK_KEYWORDS = (
    "ETF", "BEES", "NIFTY", "SENSEX", "GOLD", "SILVER", "LIQUID",
    "GILT", "BOND", "DEBENTURE", "NCD", "PREF", "WARRANT", "REIT",
    "INVIT", "MUTUAL", "FUND", "INDEX", "SDL", "TBILL", "SGB"
)

JUNK_INDUSTRIES = {
    "Asset Management",
    "Shell Companies",
    "Closed-End Fund - Equity",
    "Closed-End Fund - Debt",
    "Exchange Traded Fund",
}


def get_bse_udiff_bhavcopy(target_date: datetime):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.bseindia.com/",
    }
    for offset in range(7):
        dt = target_date - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code == 200 and len(resp.content) > 1000:
                df = pd.read_csv(io.BytesIO(resp.content))
                return df, dt.strftime("%Y-%m-%d")
        except Exception:
            pass

        zip_url = f"https://www.bseindia.com/download/BhavCopy/Equity/EQ{dt.strftime('%d%m%y')}_CSV.ZIP"
        try:
            resp = requests.get(zip_url, headers=headers, timeout=20)
            if resp.status_code == 200 and len(resp.content) > 1000:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_name = zf.namelist()[0]
                    df = pd.read_csv(zf.open(csv_name))
                    return df, dt.strftime("%Y-%m-%d")
        except Exception:
            continue

    raise RuntimeError("Could not download BSE BhavCopy CSV for the last 7 days.")


def normalize_bhavcopy(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {}
    for c in df.columns:
        cu = c.strip().upper()
        if cu in ("FININSTRMID", "SC_CODE"):
            col_map[c] = "Scrip_Code"
        elif cu in ("TCKRSYMB", "SC_NAME"):
            col_map[c] = "Symbol"
        elif cu in ("FININSTRMNM", "SC_FULLNM"):
            col_map[c] = "Company_Name"
        elif cu in ("FININSTRMTP", "SC_TYPE"):
            col_map[c] = "Instrument_Type"
        elif cu in ("SCTYSRS", "SC_GROUP"):
            col_map[c] = "Series"
        elif cu in ("CLSPRIC", "CLOSE", "LAST"):
            col_map[c] = "CMP"
        elif cu in ("PRVSCLSGPRIC", "PREVCLOSE"):
            col_map[c] = "Prev_Close"
        elif cu in ("HGHPRIC", "HIGH"):
            col_map[c] = "Day_High"
        elif cu in ("LWPRIC", "LOW"):
            col_map[c] = "Day_Low"
        elif cu in ("TTLTRADGVOL", "NO_OF_SHRS"):
            col_map[c] = "Volume"
        elif cu in ("TTLTRFVAL", "NET_TURNOV"):
            col_map[c] = "Turnover_Raw"
        elif cu in ("52WKHIGH", "YRHIGH", "HGH52WK"):
            col_map[c] = "BSE_52W_High"

    df = df.rename(columns=col_map).copy()
    if "Company_Name" not in df.columns:
        df["Company_Name"] = df["Symbol"]
    if "Instrument_Type" in df.columns:
        df = df[df["Instrument_Type"].astype(str).str.upper().isin(["STK", "EQ", "EQUITY"])]
    if "Series" in df.columns:
        df = df[~df["Series"].astype(str).str.upper().isin(["Z", "ZP", "MT", "IT"])]

    df["Scrip_Code"] = df["Scrip_Code"].astype(str).str.strip()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Company_Name"] = df["Company_Name"].astype(str).str.strip()

    for col in ["CMP", "Prev_Close", "Day_High", "Day_Low", "Volume", "Turnover_Raw", "BSE_52W_High"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["CMP", "Volume"]).copy()
    df = df[(df["CMP"] > 10.0) & (df["Volume"] > 0)].copy()

    if "Turnover_Raw" in df.columns and df["Turnover_Raw"].notna().any():
        df["Turnover_Cr"] = (df["Turnover_Raw"] / 1e7).round(2)
    else:
        df["Turnover_Cr"] = ((df["CMP"] * df["Volume"]) / 1e7).round(2)

    df = df[df["Turnover_Cr"] >= MIN_TURNOVER_CR].copy()
    df["1D_%"] = np.where(
        df["Prev_Close"] > 0,
        ((df["CMP"] - df["Prev_Close"]) / df["Prev_Close"]) * 100.0,
        0.0,
    ).round(2)

    mask_junk = df["Symbol"].str.upper().str.contains("|".join(JUNK_KEYWORDS), regex=True) | (
        df["Company_Name"].str.upper().str.contains("|".join(JUNK_KEYWORDS), regex=True)
    )
    return df[~mask_junk].reset_index(drop=True)


def fetch_yf_meta(symbol: str):
    for suffix in (".NS", ".BO"):
        ticker = f"{symbol}{suffix}"
        try:
            tk = yf.Ticker(ticker)
            info = tk.fast_info
            mcap = getattr(info, "market_cap", None)
            full_info = tk.info
            if mcap is None:
                mcap = full_info.get("marketCap")
            industry = full_info.get("industry", "Unknown")
            if mcap:
                mcap_cr = round(float(mcap) / 1e7, 2)
                return symbol, mcap_cr, industry or "Unknown"
        except Exception:
            continue
    return symbol, None, "Unknown"


def extract_ticker_hist(bulk_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if bulk_df is None or bulk_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(bulk_df.columns, pd.MultiIndex):
            if ticker in bulk_df.columns.get_level_values(0):
                sub = bulk_df[ticker].dropna(how="all")
                return sub if not sub.empty else pd.DataFrame()
        elif "Close" in bulk_df.columns:
            return bulk_df.dropna(how="all")
    except Exception:
        pass
    return pd.DataFrame()


def compute_closing_darvax_metrics(
    hist_df: pd.DataFrame,
    current_close: float,
    current_vol: float,
    bse_52w_high: float = None,
):
    """
    Computes DarvaX box boundaries, widths, and breakout stages strictly on daily
    CLOSING prices (Close), preferring NSE (.NS) corporate-action-adjusted history
    with BSE (.BO) fallback so rights/split stocks like RATNAVEER are never dropped.
    """
    if hist_df is None or hist_df.empty or "Close" not in hist_df.columns:
        return None

    closes = hist_df["Close"].dropna()
    vols = hist_df["Volume"].dropna()
    if len(closes) < 15:
        return None

    hist_close_max = float(closes.max())
    if bse_52w_high is not None and pd.notna(bse_52w_high) and bse_52w_high > 0:
        high_52w = round(float(max(min(hist_close_max, bse_52w_high), current_close)), 2)
    else:
        high_52w = round(float(max(hist_close_max, current_close)), 2)

    pct_below_52wh = round(((high_52w - current_close) / high_52w) * 100.0, 2)
    if pct_below_52wh > MAX_PCT_BELOW_52WH:
        return None

    status_52wh = "YES" if current_close >= high_52w * 0.999 else "NEAR"

    prior_closes = closes.iloc[-11:-1] if len(closes) >= 11 else closes.iloc[:-1]
    prior_vols = vols.iloc[-11:-1] if len(vols) >= 11 else vols.iloc[:-1]
    if len(prior_closes) < 5:
        return None

    box_ceiling = round(float(prior_closes.max()), 2)
    box_floor = round(float(prior_closes.min()), 2)
    box_width_10d = round(((box_ceiling - box_floor) / box_ceiling) * 100.0, 2) if box_ceiling > 0 else 999.0

    last_5_closes = closes.iloc[-5:]
    close_width_5d = (
        round(((float(last_5_closes.max()) - float(last_5_closes.min())) / float(last_5_closes.max())) * 100.0, 2)
        if float(last_5_closes.max()) > 0
        else 999.0
    )

    close_20d_ago = float(closes.iloc[-21]) if len(closes) >= 21 else float(closes.iloc[0])
    runup_20d = round(((current_close - close_20d_ago) / close_20d_ago) * 100.0, 2) if close_20d_ago > 0 else 0.0

    avg_vol_10d = float(prior_vols.mean()) if len(prior_vols) > 0 else 0.0
    min_vol_10d = float(prior_vols.min()) if len(prior_vols) > 0 else 0.0
    vol_dryup = round(avg_vol_10d / min_vol_10d, 2) if min_vol_10d > 0 else 1.0
    vol_surge = round(float(current_vol) / avg_vol_10d, 2) if avg_vol_10d > 0 else 1.0

    inside_bar = "NO"
    if len(hist_df) >= 2 and "High" in hist_df.columns and "Low" in hist_df.columns:
        prev_h = float(hist_df["High"].iloc[-2])
        prev_l = float(hist_df["Low"].iloc[-2])
        curr_h = float(hist_df["High"].iloc[-1])
        curr_l = float(hist_df["Low"].iloc[-1])
        if curr_h <= prev_h and curr_l >= prev_l:
            inside_bar = "YES"

    pattern_stage = "NONE"
    if runup_20d <= 65.0 and box_width_10d <= 14.0:
        if current_close > box_ceiling and vol_surge >= 1.5:
            pattern_stage = "STAGE_4_BREAKOUT"
        elif current_close >= box_ceiling * 0.985 and current_close >= box_floor:
            pattern_stage = "STAGE_3_RETEST"
        elif box_width_10d <= 10.0 or close_width_5d <= 3.0:
            pattern_stage = "STAGE_2_COIL"

    return {
        "52W_High": high_52w,
        "%_Below_52WH": pct_below_52wh,
        "52WH_Status": status_52wh,
        "Runup_20D_%": runup_20d,
        "Box_Width_10D_%": box_width_10d,
        "Close_Width_5D_%": close_width_5d,
        "Box_Ceiling": box_ceiling,
        "Box_Floor": box_floor,
        "Vol_DryUp_Ratio": vol_dryup,
        "Vol_Surge_Ratio": vol_surge,
        "Inside_Bar": inside_bar,
        "Pattern_Stage": pattern_stage,
    }


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No qualifying rows today._\n"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[c]) if pd.notna(row[c]) else "" for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main():
    now_ist = datetime.now(IST)
    raw_df, trade_date = get_bse_udiff_bhavcopy(now_ist)
    df = normalize_bhavcopy(raw_df)
    if df.empty:
        raise RuntimeError("No liquid equities found after BhavCopy normalization.")

    meta_rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = {ex.submit(fetch_yf_meta, sym): sym for sym in df["Symbol"].unique()}
        for fut in as_completed(futures):
            meta_rows.append(fut.result())

    meta_df = pd.DataFrame(meta_rows, columns=["Symbol", "Market_Cap_Cr", "Industry"])
    df = df.merge(meta_df, on="Symbol", how="left")

    df = df[
        (df["Market_Cap_Cr"] >= MIN_MCAP_CR)
        & (df["Market_Cap_Cr"] <= MAX_MCAP_CR)
        & (~df["Industry"].isin(JUNK_INDUSTRIES))
    ].copy()

    if df.empty:
        raise RuntimeError("No equities matched Market Cap Rs 500 Cr - Rs 30,000 Cr.")

    symbols = df["Symbol"].tolist()
    ns_tickers = [f"{s}.NS" for s in symbols]
    bo_tickers = [f"{s}.BO" for s in symbols]

    hist_ns = yf.download(
        tickers=ns_tickers,
        period="1y",
        interval="1d",
        group_by="ticker",
        threads=True,
        progress=False,
    )
    hist_bo = yf.download(
        tickers=bo_tickers,
        period="1y",
        interval="1d",
        group_by="ticker",
        threads=True,
        progress=False,
    )

    records = []
    for _, row in df.iterrows():
        sym = row["Symbol"]
        sub_hist = extract_ticker_hist(hist_ns, f"{sym}.NS")
        if sub_hist.empty or len(sub_hist["Close"].dropna()) < 15:
            sub_hist = extract_ticker_hist(hist_bo, f"{sym}.BO")
        if sub_hist.empty:
            continue

        bse_52w = row["BSE_52W_High"] if "BSE_52W_High" in row and pd.notna(row["BSE_52W_High"]) else None
        metrics = compute_closing_darvax_metrics(
            sub_hist,
            float(row["CMP"]),
            float(row["Volume"]),
            bse_52w_high=bse_52w,
        )
        if not metrics:
            continue

        records.append({
            "Date": trade_date,
            "Scrip_Code": row["Scrip_Code"],
            "Symbol": sym,
            "Company_Name": row["Company_Name"][:30],
            "Industry": row["Industry"],
            "CMP": round(float(row["CMP"]), 2),
            "1D_%": row["1D_%"],
            "52W_High": metrics["52W_High"],
            "%_Below_52WH": metrics["%_Below_52WH"],
            "52WH_Status": metrics["52WH_Status"],
            "Market_Cap_Cr": row["Market_Cap_Cr"],
            "Turnover_Cr": row["Turnover_Cr"],
            "Volume": int(row["Volume"]),
            "Runup_20D_%": metrics["Runup_20D_%"],
            "Box_Width_10D_%": metrics["Box_Width_10D_%"],
            "Close_Width_5D_%": metrics["Close_Width_5D_%"],
            "Box_Ceiling": metrics["Box_Ceiling"],
            "Box_Floor": metrics["Box_Floor"],
            "Vol_DryUp_Ratio": metrics["Vol_DryUp_Ratio"],
            "Vol_Surge_Ratio": metrics["Vol_Surge_Ratio"],
            "Inside_Bar": metrics["Inside_Bar"],
            "Pattern_Stage": metrics["Pattern_Stage"],
        })

    out_df = pd.DataFrame(records)
    if out_df.empty:
        raise RuntimeError("No stocks within 8% of 52W High found today.")

    stage_order = {"STAGE_4_BREAKOUT": 1, "STAGE_3_RETEST": 2, "STAGE_2_COIL": 3, "NONE": 4}
    out_df["_rank"] = out_df["Pattern_Stage"].map(stage_order).fillna(4)
    out_df = out_df.sort_values(["_rank", "1D_%"], ascending=[True, False]).drop(columns=["_rank"]).reset_index(drop=True)

    sec1_df = out_df[out_df["Pattern_Stage"] != "NONE"].copy()

    md_output = (
        f"# BSE 52-Week High & Closing-Price DarvaX Tracker ({trade_date})\n\n"
        f"- **Trade Date:** {trade_date}\n"
        f"- **Box Basis:** Daily Closing Price (`Close` — NSE Adjusted History with BSE Fallback, Intraday Wicks Excluded)\n"
        f"- **Universe Filter:** Operating Equities | Market Cap Rs {int(MIN_MCAP_CR)} Cr – Rs {int(MAX_MCAP_CR):,} Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr | <= {int(MAX_PCT_BELOW_52WH)}% from 52WH\n"
        f"- **Clean Near-52W-High Equities (Section 2):** {len(out_df)}\n"
        f"- **Active Closing-Price DarvaX Setups (Section 1):** {len(sec1_df)}\n\n"
        f"## 1. Active Closing-Price DarvaX Pattern Setups (Rs {int(MIN_MCAP_CR)} Cr – Rs {int(MAX_MCAP_CR):,} Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr)\n\n"
        + df_to_markdown(sec1_df)
        + f"\n## 2. All Clean Near-52W-High Operating Equities (Rs {int(MIN_MCAP_CR)} Cr – Rs {int(MAX_MCAP_CR):,} Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr)\n\n"
        + df_to_markdown(out_df)
    )

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md_output)
    print(f"Saved {OUTPUT_MD} for {trade_date}: {len(out_df)} total, {len(sec1_df)} DarvaX setups.")


if __name__ == "__main__":
    main()
