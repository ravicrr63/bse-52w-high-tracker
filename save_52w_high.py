import os
import re
import io
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import requests
import yfinance as yf

# ==============================================================================
# BSE 52-Week High & DarvaX Tracker (v14 - Akamai-Safe BhavCopy + yfinance Fix)
# ==============================================================================
# Fixes in v14:
# 1. Eliminates the 403 Forbidden error from `api.bseindia.com` on GitHub Actions
#    by using BSE BhavCopy columns (`FinInstrmId`, `TckrSymb`, `FinInstrmNm`)
#    directly and fetching Market Cap + Industry via `yfinance` (`.BO`).
# 2. Keeps strict Rs 500 Cr to Rs 30,000 Cr Market Cap and Rs 0.90 Cr Turnover
#    filtering for both Section 1 and Section 2.
# 3. Strips all junk rows (Shell Companies, ETFs/Funds, INSUFFICIENT_HISTORY,
#    illiquid rows, and NaN rows).
# ==============================================================================

MIN_MCAP_CR = 500.0
MAX_MCAP_CR = 30000.0
MIN_TURNOVER_CR = 0.90
MAX_PCT_BELOW_52WH = 5.0
LOOKBACK_DAYS = 45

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
                return df, trade_date
        except Exception:
            continue
    raise RuntimeError("Could not download recent BSE UDiFF BhavCopy.")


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
    """Fetch Market Cap (in Rs Cr) and Industry from Yahoo Finance (.BO) without hitting blocked BSE APIs."""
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


def compute_darvax_metrics(cmp_price, prev_close, today_vol, hist_df):
    """Compute 20D runup, 10D Darvas box, volume dry-up/surge, and Pattern_Stage."""
    if hist_df is None or len(hist_df) < 15:
        return None

    hist_df = hist_df.dropna(subset=["High", "Low", "Close", "Volume"]).copy()
    if len(hist_df) < 15:
        return None

    closes = hist_df["Close"].values
    highs = hist_df["High"].values
    lows = hist_df["Low"].values
    vols = hist_df["Volume"].values

    base_idx = max(0, len(closes) - 21)
    base_close = closes[base_idx]
    runup_20d = ((cmp_price - base_close) / base_close * 100.0) if base_close > 0 else 0.0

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

    # Extract all required fields directly from BSE UDiFF BhavCopy (no blocked BSE API calls)
    bhav_df["Scrip_Code"] = pd.to_numeric(bhav_df["FinInstrmId"], errors="coerce").fillna(0).astype(int)
    bhav_df["Symbol"] = bhav_df.get("TckrSymb", "").fillna("").astype(str).str.strip()
    bhav_df["Company_Name"] = bhav_df.get("FinInstrmNm", bhav_df["Symbol"]).fillna("").astype(str).str.strip()
    bhav_df["CMP"] = pd.to_numeric(bhav_df["ClsPric"], errors="coerce")
    bhav_df["Prev_Close"] = pd.to_numeric(bhav_df["PrvsClsgPric"], errors="coerce")
    bhav_df["52W_High"] = pd.to_numeric(bhav_df.get("HghPric52Wk", bhav_df.get("52WkHgh", 0)), errors="coerce")
    bhav_df["Volume"] = pd.to_numeric(bhav_df["TtlTradgVol"], errors="coerce").fillna(0).astype(int)
    bhav_df["Turnover_Cr"] = pd.to_numeric(bhav_df["TtlTrfVal"], errors="coerce").fillna(0.0) / 1e7

    if "SctySrs" in bhav_df.columns:
        bhav_df = bhav_df[bhav_df["SctySrs"].isin(["A", "B", "T", "X", "XT"])].copy()

    # Pre-filter by Liquidity (>= 0.90 Cr) and 52W High Proximity (<= 5%) before querying yfinance
    candidates = bhav_df[
        (bhav_df["Turnover_Cr"] >= MIN_TURNOVER_CR) &
        (bhav_df["CMP"] > 0) &
        (bhav_df["52W_High"] > 0)
    ].copy()

    candidates["%_Below_52WH"] = ((candidates["52W_High"] - candidates["CMP"]) / candidates["52W_High"] * 100.0).round(2)
    candidates = candidates[
        (candidates["%_Below_52WH"] >= 0.0) &
        (candidates["%_Below_52WH"] <= MAX_PCT_BELOW_52WH)
    ].copy()

    # Initial name/symbol junk scrub
    candidates = candidates[
        candidates.apply(lambda r: is_clean_operating_equity(r["Symbol"], r["Company_Name"]), axis=1)
    ].copy()

    candidates["1D_%"] = ((candidates["CMP"] - candidates["Prev_Close"]) / candidates["Prev_Close"] * 100.0).round(2)
    candidates["52WH_Status"] = np.where(candidates["%_Below_52WH"] <= 0.05, "YES", "NEAR")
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

    # Batch download 45-day OHLCV history for DarvaX metrics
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
            row["CMP"], row["Prev_Close"], row["Volume"], hist_data.get(row["Symbol"])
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
            "52W_High": round(row["52W_High"], 2),
            "%_Below_52WH": row["%_Below_52WH"],
            "52WH_Status": row["52WH_Status"],
            "Market_Cap_Cr": row["Market_Cap_Cr"],
            "Turnover_Cr": row["Turnover_Cr"],
            "Volume": row["Volume"],
            **metrics,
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
