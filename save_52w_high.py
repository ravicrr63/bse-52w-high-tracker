import os
import re
import io
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import requests
import yfinance as yf

# ==============================================================================
# BSE 52-Week High & DarvaX Tracker (v15 - Fix KeyError: 'CMP' & 52WH Fallback)
# ==============================================================================
# Fixes in v15:
# 1. Resolves `KeyError: 'CMP'` caused by pandas column re-assignment / empty
#    filtering when BSE UDiFF BhavCopy omits `HghPric52Wk` (52-week high).
# 2. Dynamically detects BhavCopy column names (case-insensitive) and falls back
#    to 1-year `yfinance` (`.BO`) high if the BhavCopy lacks a 52W High column.
# 3. Keeps strict Rs 500 Cr to Rs 30,000 Cr Market Cap and Rs 0.90 Cr Turnover
#    filtering for both Section 1 and Section 2, stripping all junk rows.
# ==============================================================================

MIN_MCAP_CR = 500.0
MAX_MCAP_CR = 30000.0
MIN_TURNOVER_CR = 0.90
MAX_PCT_BELOW_52WH = 5.0
LOOKBACK_DAYS = 370  # Full 1-year lookback so 52W High is always accurate

JUNK_INDUSTRY_KEYWORDS = [
    "shell", "etf", "mutual fund", "exchange traded", "closed-end",
    "liquid fund", "index fund", "gold", "silver", "bond", "debt fund"
]

JUNK_NAME_PATTERNS = re.compile(
    r"\b(ETF|NIFTY|SENSEX|BEES|LIQUID|GILT|BHARAT\s*22|CPSE|FMP|SERIES|TRANCHE|REIT|INVIT)\b",
    re.IGNORECASE
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx",
}


def get_latest_bse_bhavcopy(max_lookback=10):
    """Fetch the most recent BSE UDiFF BhavCopy CSV directly from static download CDN."""
    session = requests.Session()
    session.headers.update(HEADERS)
    today = datetime.now()

    for i in range(max_lookback):
        dt = today - timedelta(days=i)
        if dt.weekday() >= 5:
            continue
        date_str = dt.strftime("%Y%m%d")
        trade_date = dt.strftime("%Y-%m-%d")
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{date_str}_F_0000.CSV"
        try:
            resp = session.get(url, timeout=25)
            if resp.status_code == 200 and len(resp.content) > 1000:
                df = pd.read_csv(io.BytesIO(resp.content))
                df.columns = [str(c).strip() for c in df.columns]
                return df, trade_date
        except Exception:
            continue
    raise RuntimeError("Could not download recent BSE UDiFF BhavCopy.")


def find_col(df, candidates):
    """Case-insensitive column finder for BSE UDiFF BhavCopy variations."""
    col_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def is_clean_operating_equity(symbol, company_name, industry="Unknown"):
    """Return True only for genuine operating companies (no Shell, ETF, Fund, or junk)."""
    sym = str(symbol).strip()
    name = str(company_name).strip()
    ind = str(industry).lower().strip()

    if not sym or sym.lower() == "nan":
        return False
    if any(kw in ind for kw in JUNK_INDUSTRY_KEYWORDS):
        return False
    if JUNK_NAME_PATTERNS.search(name) or JUNK_NAME_PATTERNS.search(sym):
        return False
    return True


def fetch_yf_metadata(symbol):
    """Fetch Market Cap (in Rs Cr) and Industry from Yahoo Finance (.BO)."""
    try:
        tk = yf.Ticker(f"{symbol}.BO")
        info = tk.info or {}
        mcap_raw = info.get("marketCap") or 0
        if not mcap_raw:
            fast = getattr(tk, "fast_info", None)
            if fast:
                mcap_raw = getattr(fast, "market_cap", 0) or 0
        mcap_cr = float(mcap_raw) / 1e7 if mcap_raw else 0.0
        industry = str(info.get("industry") or info.get("sector") or "Unknown").strip()
        return round(mcap_cr, 2), industry
    except Exception:
        return 0.0, "Unknown"


def compute_darvax_metrics(cmp_price, prev_close, today_vol, bhav_52wh, hist_df):
    """Compute 52W High, 20D runup, 10D Darvas box, volume ratios, and Pattern_Stage."""
    if hist_df is None or len(hist_df) < 15:
        return None

    hist_df = hist_df.dropna(subset=["High", "Low", "Close", "Volume"]).copy()
    if len(hist_df) < 15:
        return None

    closes = hist_df["Close"].values
    highs = hist_df["High"].values
    lows = hist_df["Low"].values
    vols = hist_df["Volume"].values

    # Determine accurate 52-week high (use BhavCopy 52WH if valid, else 1Y rolling high from yfinance)
    yf_52wh = float(np.max(highs[-252:])) if len(highs) >= 252 else float(np.max(highs))
    high_52w = max(float(bhav_52wh), cmp_price) if bhav_52wh > 0 else max(yf_52wh, cmp_price)
    if high_52w <= 0:
        return None

    pct_below_52wh = round((high_52w - cmp_price) / high_52w * 100.0, 2)
    if pct_below_52wh < 0.0 or pct_below_52wh > MAX_PCT_BELOW_52WH:
        return None

    status_52wh = "YES" if pct_below_52wh <= 0.05 else "NEAR"

    # 20D Runup
    base_idx = max(0, len(closes) - 21)
    base_close = closes[base_idx]
    runup_20d = ((cmp_price - base_close) / base_close * 100.0) if base_close > 0 else 0.0

    # Prior 10 trading sessions
    prior_highs = highs[-11:-1] if len(highs) >= 11 else highs[:-1]
    prior_lows = lows[-11:-1] if len(lows) >= 11 else lows[:-1]
    prior_vols = vols[-11:-1] if len(vols) >= 11 else vols[:-1]

    if len(prior_highs) < 5:
        return None

    box_ceiling = float(np.max(prior_highs))
    box_floor = float(np.min(prior_lows))
    box_width_pct = ((box_ceiling - box_floor) / box_ceiling * 100.0) if box_ceiling > 0 else 999.0

    avg_vol_20d = float(np.mean(vols[-21:-1])) if len(vols) >= 21 else float(np.mean(prior_vols))
    min_vol_5d = float(np.min(prior_vols[-5:])) if len(prior_vols) >= 5 else float(np.min(prior_vols))
    avg_vol_10d = float(np.mean(prior_vols))

    vol_dryup_ratio = round(avg_vol_20d / min_vol_5d, 2) if min_vol_5d > 0 else 1.0
    vol_surge_ratio = round(today_vol / avg_vol_10d, 2) if avg_vol_10d > 0 else 1.0

    prev_high = float(prior_highs[-1])
    prev_low = float(prior_lows[-1])
    today_high = float(hist_df["High"].iloc[-1])
    today_low = float(hist_df["Low"].iloc[-1])
    inside_bar = "YES" if (today_high <= prev_high and today_low >= prev_low) else "NO"

    pattern_stage = "NONE"
    if box_width_pct <= 16.0:
        if cmp_price > box_ceiling and vol_surge_ratio >= 1.5 and cmp_price > prev_close:
            pattern_stage = "STAGE_4_BREAKOUT"
        elif (box_ceiling * 0.985) <= cmp_price <= (box_ceiling * 1.015):
            pattern_stage = "STAGE_3_RETEST"
        elif box_width_pct <= 10.0 and box_floor <= cmp_price <= box_ceiling:
            pattern_stage = "STAGE_2_COIL"

    return {
        "52W_High": round(high_52w, 2),
        "%_Below_52WH": pct_below_52wh,
        "52WH_Status": status_52wh,
        "Runup_20D_%": round(runup_20d, 2),
        "Box_Width_10D_%": round(box_width_pct, 2),
        "Box_Ceiling": round(box_ceiling, 2),
        "Box_Floor": round(box_floor, 2),
        "Vol_DryUp_Ratio": vol_dryup_ratio,
        "Vol_Surge_Ratio": vol_surge_ratio,
        "Inside_Bar": inside_bar,
        "Pattern_Stage": pattern_stage,
    }


def df_to_markdown_table(df):
    """Convert DataFrame to clean GitHub-flavored Markdown table without float TypeErrors."""
    if df.empty:
        return "_No qualifying stocks found for today._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "/").strip() for c in cols]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def main():
    bhav_df, trade_date = get_latest_bse_bhavcopy()

    # Resolve UDiFF BhavCopy columns safely
    col_id = find_col(bhav_df, ["FinInstrmId", "SC_CODE"])
    col_sym = find_col(bhav_df, ["TckrSymb", "SC_NAME"])
    col_name = find_col(bhav_df, ["FinInstrmNm", "SC_NAME"])
    col_cls = find_col(bhav_df, ["ClsPric", "CLOSE"])
    col_prev = find_col(bhav_df, ["PrvsClsgPric", "PREVCLOSE"])
    col_52wh = find_col(bhav_df, ["HghPric52Wk", "52WkHgh", "52W_HIGH"])
    col_vol = find_col(bhav_df, ["TtlTradgVol", "NO_OF_SHRS"])
    col_val = find_col(bhav_df, ["TtlTrfVal", "NET_TURNOV"])
    col_srs = find_col(bhav_df, ["SctySrs", "SC_GROUP"])

    if not col_id or not col_cls or not col_val:
        raise KeyError(f"Missing expected BhavCopy columns. Found: {list(bhav_df.columns)}")

    clean_bhav = pd.DataFrame()
    clean_bhav["Scrip_Code"] = pd.to_numeric(bhav_df[col_id], errors="coerce").fillna(0).astype(int)
    clean_bhav["Symbol"] = bhav_df[col_sym].fillna("").astype(str).str.strip() if col_sym else ""
    clean_bhav["Company_Name"] = bhav_df[col_name].fillna(clean_bhav["Symbol"]).astype(str).str.strip() if col_name else clean_bhav["Symbol"]
    clean_bhav["CMP"] = pd.to_numeric(bhav_df[col_cls], errors="coerce")
    clean_bhav["Prev_Close"] = pd.to_numeric(bhav_df[col_prev], errors="coerce") if col_prev else clean_bhav["CMP"]
    clean_bhav["Bhav_52WH"] = pd.to_numeric(bhav_df[col_52wh], errors="coerce").fillna(0.0) if col_52wh else 0.0
    clean_bhav["Volume"] = pd.to_numeric(bhav_df[col_vol], errors="coerce").fillna(0).astype(int) if col_vol else 0
    clean_bhav["Turnover_Cr"] = pd.to_numeric(bhav_df[col_val], errors="coerce").fillna(0.0) / 1e7

    if col_srs:
        srs_vals = bhav_df[col_srs].fillna("").astype(str).str.strip()
        clean_bhav = clean_bhav[srs_vals.isin(["A", "B", "T", "X", "XT", "EQ"])].copy()

    # Pre-filter by Liquidity (>= 0.90 Cr) and positive CMP
    candidates = clean_bhav[
        (clean_bhav["Turnover_Cr"] >= MIN_TURNOVER_CR) &
        (clean_bhav["CMP"] > 0)
    ].copy()

    # If BhavCopy includes a valid 52W High column, pre-filter <= 5% below 52WH right away
    if (candidates["Bhav_52WH"] > 0).any():
        pct_diff = (candidates["Bhav_52WH"] - candidates["CMP"]) / candidates["Bhav_52WH"] * 100.0
        candidates = candidates[(candidates["Bhav_52WH"] > 0) & (pct_diff >= -0.05) & (pct_diff <= MAX_PCT_BELOW_52WH)].copy()

    # Initial name/symbol junk scrub
    candidates = candidates[
        candidates.apply(lambda r: is_clean_operating_equity(r["Symbol"], r["Company_Name"]), axis=1)
    ].copy()

    if candidates.empty:
        print(f"No liquid candidates found on {trade_date}.")
        return

    candidates["1D_%"] = np.where(
        candidates["Prev_Close"] > 0,
        ((candidates["CMP"] - candidates["Prev_Close"]) / candidates["Prev_Close"] * 100.0).round(2),
        0.0
    )
    candidates["Turnover_Cr"] = candidates["Turnover_Cr"].round(2)

    # Fetch Market Cap & Industry via yfinance and enforce 500 Cr <= MCap <= 30,000 Cr
    valid_candidates = []
    for _, row in candidates.iterrows():
        mcap_cr, industry = fetch_yf_metadata(row["Symbol"])
        if not (MIN_MCAP_CR <= mcap_cr <= MAX_MCAP_CR):
            continue
        if not is_clean_operating_equity(row["Symbol"], row["Company_Name"], industry):
            continue
        row_dict = row.to_dict()
        row_dict["Market_Cap_Cr"] = mcap_cr
        row_dict["Industry"] = industry
        valid_candidates.append(row_dict)

    filtered_df = pd.DataFrame(valid_candidates)

    # Batch download 1-year OHLCV history for 52WH verification + DarvaX metrics
    hist_data = {}
    if not filtered_df.empty:
        tickers = [f"{sym}.BO" for sym in filtered_df["Symbol"].unique()]
        raw_hist = yf.download(tickers, period=f"{LOOKBACK_DAYS}d", group_by="ticker", progress=False, threads=True)
        for sym in filtered_df["Symbol"].unique():
            tk = f"{sym}.BO"
            try:
                sub = raw_hist[tk] if len(tickers) > 1 else raw_hist
                if not sub.empty:
                    hist_data[sym] = sub
            except Exception:
                continue

    enriched_rows = []
    for _, row in filtered_df.iterrows():
        metrics = compute_darvax_metrics(
            row["CMP"], row["Prev_Close"], row["Volume"], row["Bhav_52WH"], hist_data.get(row["Symbol"])
        )
        if metrics is None:
            continue

        rec = {
            "Date": trade_date,
            "Scrip_Code": row["Scrip_Code"],
            "Symbol": row["Symbol"],
            "Company_Name": str(row["Company_Name"])[:30],
            "Industry": row["Industry"],
            "CMP": round(row["CMP"], 2),
            "1D_%": row["1D_%"],
            "52W_High": metrics["52W_High"],
            "%_Below_52WH": metrics["%_Below_52WH"],
            "52WH_Status": metrics["52WH_Status"],
            "Market_Cap_Cr": row["Market_Cap_Cr"],
            "Turnover_Cr": row["Turnover_Cr"],
            "Volume": row["Volume"],
            "Runup_20D_%": metrics["Runup_20D_%"],
            "Box_Width_10D_%": metrics["Box_Width_10D_%"],
            "Box_Ceiling": metrics["Box_Ceiling"],
            "Box_Floor": metrics["Box_Floor"],
            "Vol_DryUp_Ratio": metrics["Vol_DryUp_Ratio"],
            "Vol_Surge_Ratio": metrics["Vol_Surge_Ratio"],
            "Inside_Bar": metrics["Inside_Bar"],
            "Pattern_Stage": metrics["Pattern_Stage"],
        }
        enriched_rows.append(rec)

    final_df = pd.DataFrame(enriched_rows)

    if not final_df.empty:
        stage_priority = {"STAGE_4_BREAKOUT": 1, "STAGE_3_RETEST": 2, "STAGE_2_COIL": 3, "NONE": 4}
        final_df["_stage_rank"] = final_df["Pattern_Stage"].map(stage_priority).fillna(5)
        final_df = final_df.sort_values(by=["_stage_rank", "1D_%"], ascending=[True, False]).drop(columns=["_stage_rank"])
        darvax_df = final_df[final_df["Pattern_Stage"].isin(["STAGE_4_BREAKOUT", "STAGE_3_RETEST", "STAGE_2_COIL"])].copy()
    else:
        darvax_df = pd.DataFrame()

    md_lines = [
        f"# BSE 52-Week High & DarvaX Tracker ({trade_date})",
        "",
        f"- **Trade Date:** {trade_date}",
        f"- **Universe Filter:** Operating Equities | Market Cap Rs {int(MIN_MCAP_CR):,} Cr – Rs {int(MAX_MCAP_CR):,} Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr | <= {MAX_PCT_BELOW_52WH:.0f}% from 52WH",
        f"- **Clean Near-52W-High Equities (Section 2):** {len(final_df)}",
        f"- **Active DarvaX Pattern Setups (Section 1):** {len(darvax_df)}",
        "",
        f"## 1. Active DarvaX Pattern Setups (Rs 500 Cr – Rs 30,000 Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr)",
        "",
        df_to_markdown_table(darvax_df),
        "",
        f"## 2. All Clean Near-52W-High Operating Equities (Rs 500 Cr – Rs 30,000 Cr | Turnover >= Rs {MIN_TURNOVER_CR:.2f} Cr)",
        "",
        df_to_markdown_table(final_df),
        ""
    ]

    output_path = "bse_52w_high_near.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"Saved {output_path} for {trade_date}: {len(darvax_df)} DarvaX setups, {len(final_df)} clean equities.")


if __name__ == "__main__":
    main()
