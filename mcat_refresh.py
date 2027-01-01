#!/usr/bin/env python3
"""
MCAT Data Refresh — Daily Macro + Price Pipeline
=================================================
Fetches VIX, SPX, BTC, USDJPY, M2 from free APIs.
Computes BTC 200MA, SPX 200MA, MQS tier classification.
Outputs JSON for Cloudflare KV storage.

Run locally:  python mcat_refresh.py --local
Run in CI:    python mcat_refresh.py   (writes to Cloudflare KV)

Environment variables (for CI):
  CF_ACCOUNT_ID     — Cloudflare account ID
  CF_API_TOKEN      — Cloudflare API token
  CF_KV_NAMESPACE   — KV namespace ID
  FRED_API_KEY      — FRED API key (free, https://fred.stlouisfed.org)
"""

import json
import os
import sys
import time
from datetime import datetime, date, timezone, timedelta

# ── Dependencies ──────────────────────────────────────────────
# pip install yfinance requests scipy
import yfinance as yf
import requests
import numpy as np
from scipy import stats as scipy_stats


# Custom JSON encoder for numpy types
# NaN and Inf are not valid JSON — convert to None (serializes as null)
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if (v != v or v == float('inf') or v == float('-inf')) else v
        if isinstance(obj, (np.ndarray,)):
            return [None if (isinstance(x, float) and (x != x or x == float('inf') or x == float('-inf'))) else x
                    for x in obj.tolist()]
        return super().default(obj)


# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# CoinGecko IDs — Dr. Bob's watchlist
CG_IDS = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "XRP":  "ripple",
    "QNT":  "quant-network",
    "TAO":  "bittensor",
    "CC":   "canton-network",
    "XLM":  "stellar",
    "HBAR": "hedera-hashgraph",
    "XDC":  "xdce-crowd-sale",
    "ALGO": "algorand",
    "IOTA": "iota",
    "AERO": "aerodrome-finance",
    "FLR":  "flare-networks",
    "ZORA": "zora",
    "CRO":  "crypto-com-chain",
}

CG_BASE = "https://api.coingecko.com/api/v3"
# CoinGecko demo key comes from the GitHub secret COINGECKO_API_KEY. Never write the value here: this repo is public.
CG_API_KEY = os.environ.get("COINGECKO_API_KEY", "").strip()
if not CG_API_KEY:
    print("  WARNING: COINGECKO_API_KEY is not set; CoinGecko calls will run without a key")
CG_HEADERS = {"x-cg-demo-api-key": CG_API_KEY} if CG_API_KEY else {}
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

# KV key names
KV_KEY_LIVE = "mcat_live_data"
KV_KEY_STATES = "mcat_asset_states"
# Daily Total3 history, US$ billions, one value per UTC day. Kept in KV only.
# CoinGecko's terms allow personal use, not republishing: never copy it into an output or a log.
KV_KEY_TOTAL3 = "mcat_total3_daily"


# ═══════════════════════════════════════════════════════════════
#  DATA FETCHERS
# ═══════════════════════════════════════════════════════════════

def fetch_vix():
    """Fetch current VIX from Yahoo Finance."""
    print("  Fetching VIX...")
    try:
        vix = yf.download("^VIX", period="5d", progress=False)
        if vix.empty:
            raise ValueError("VIX data empty")
        # Handle multi-level columns from yfinance
        if hasattr(vix.columns, 'levels') and len(vix.columns.levels) > 1:
            vix.columns = vix.columns.droplevel(1)
        last = vix.iloc[-1]
        val = float(last["Close"])
        date_str = str(vix.index[-1].date())
        print(f"    VIX = {val:.1f} ({date_str})")
        return {"value": round(val, 1), "date": date_str, "source": "yahoo"}
    except Exception as e:
        print(f"    ⚠️ VIX fetch failed: {e}")
        return {"value": None, "date": None, "source": "yahoo", "error": str(e)}


def fetch_fear_greed():
    """Fetch the Crypto Fear & Greed Index from alternative.me (free API).

    Market-wide 0-100 sentiment indicator. INFORMATIONAL ONLY — does NOT
    participate in tier classification, signal logic, confidence scoring, or
    position sizing (see BUILD_BRIEF_FG_DASHBOARD.md / RF-045). Graceful on
    failure: returns a null payload and never halts the pipeline.
    """
    print("  Fetching Fear & Greed Index...")
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=30)
        r.raise_for_status()
        entry = r.json()["data"][0]
        value = int(entry["value"])
        classification = entry["value_classification"]
        ts_iso = datetime.fromtimestamp(
            int(entry["timestamp"]), tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"    Fear & Greed = {value} ({classification})")
        return {
            "value": value,
            "classification": classification,
            "timestamp": ts_iso,
            "fetched_at": fetched_at,
        }
    except Exception as e:
        print(f"    ⚠️ Fear & Greed fetch failed: {e}")
        return {
            "value": None,
            "classification": "unavailable",
            "timestamp": None,
            "fetched_at": fetched_at,
        }


def fetch_spx():
    """Fetch SPX price + compute 200-day MA."""
    print("  Fetching SPX (S&P 500)...")
    try:
        spx = yf.download("^GSPC", period="300d", progress=False)
        if spx.empty:
            raise ValueError("SPX data empty")
        if hasattr(spx.columns, 'levels') and len(spx.columns.levels) > 1:
            spx.columns = spx.columns.droplevel(1)
        closes = spx["Close"].dropna()
        current = float(closes.iloc[-1])
        date_str = str(spx.index[-1].date())

        # 200-day MA
        if len(closes) >= 200:
            ma200 = float(closes.tail(200).mean())
        else:
            ma200 = float(closes.mean())

        above = current > ma200
        pct = round((current - ma200) / ma200 * 100, 1)
        print(f"    SPX = {current:.0f}, 200MA = {ma200:.0f}, {'above' if above else 'below'} ({pct:+.1f}%)")
        return {
            "value": round(current, 0),
            "ma200": round(ma200, 0),
            "above_ma200": above,
            "pct_from_ma200": pct,
            "date": date_str
        }
    except Exception as e:
        print(f"    ⚠️ SPX fetch failed: {e}")
        return {"value": None, "ma200": None, "above_ma200": None, "pct_from_ma200": None, "date": None, "error": str(e)}


def fetch_btc_macro():
    """Fetch BTC price + compute 200-day MA from CoinGecko."""
    print("  Fetching BTC 200-day history from CoinGecko...")
    try:
        url = f"{CG_BASE}/coins/bitcoin/market_chart?vs_currency=usd&days=250"
        r = requests.get(url, headers=CG_HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        prices = [p[1] for p in data["prices"]]
        current = prices[-1]

        if len(prices) >= 200:
            ma200 = sum(prices[-200:]) / 200
        else:
            ma200 = sum(prices) / len(prices)

        above = current > ma200
        pct = round((current - ma200) / ma200 * 100, 1)
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        print(f"    BTC = ${current:,.0f}, 200MA = ${ma200:,.0f}, {'above' if above else 'below'} ({pct:+.1f}%)")
        return {
            "value": round(current, 0),
            "ma200": round(ma200, 0),
            "above_ma200": above,
            "pct_from_ma200": pct,
            "date": date_str
        }
    except Exception as e:
        print(f"    ⚠️ BTC macro fetch failed: {e}")
        return {"value": None, "ma200": None, "above_ma200": None, "pct_from_ma200": None, "date": None, "error": str(e)}


def fetch_usdjpy():
    """Fetch USDJPY + compute 20-day change."""
    print("  Fetching USDJPY...")
    try:
        fx = yf.download("USDJPY=X", period="30d", progress=False)
        if fx.empty:
            raise ValueError("USDJPY data empty")
        if hasattr(fx.columns, 'levels') and len(fx.columns.levels) > 1:
            fx.columns = fx.columns.droplevel(1)
        closes = fx["Close"].dropna()
        current = float(closes.iloc[-1])
        date_str = str(fx.index[-1].date())

        # 20-day change
        if len(closes) >= 20:
            prev20 = float(closes.iloc[-20])
            change_20d = round((current - prev20) / prev20 * 100, 1)
        else:
            change_20d = 0.0

        # Yen unwind detection: USDJPY dropped >= 3% in 20 days
        yen_unwind = change_20d <= -3.0

        print(f"    USDJPY = {current:.1f}, 20d change = {change_20d:+.1f}%, unwind = {yen_unwind}")
        return {
            "value": round(current, 1),
            "change_20d_pct": change_20d,
            "yen_unwind": yen_unwind,
            "date": date_str
        }
    except Exception as e:
        print(f"    ⚠️ USDJPY fetch failed: {e}")
        return {"value": None, "change_20d_pct": None, "yen_unwind": False, "date": None, "error": str(e)}


def fetch_m2():
    """Fetch M2 Money Supply from FRED API."""
    print("  Fetching M2 from FRED...")
    fred_key = os.environ.get("FRED_API_KEY", "")
    if not fred_key:
        print("    ⚠️ FRED_API_KEY not set — skipping M2")
        return {
            "value": None, "yoy_pct": None, "date": None,
            "expanding": False, "contracting": False,
            "error": "FRED_API_KEY not configured"
        }
    try:
        # Fetch last 14 months to compute YoY
        end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        start = (datetime.now(timezone.utc) - timedelta(days=450)).strftime("%Y-%m-%d")
        params = {
            "series_id": "M2SL",
            "api_key": fred_key,
            "file_type": "json",
            "observation_start": start,
            "observation_end": end,
            "sort_order": "desc",
            "limit": 14
        }
        r = requests.get(FRED_BASE, params=params, timeout=30)
        r.raise_for_status()
        obs = r.json().get("observations", [])

        if len(obs) < 2:
            raise ValueError("Not enough M2 data points")

        # Most recent
        latest = obs[0]
        latest_val = float(latest["value"])
        latest_date = latest["date"]

        # Find value ~12 months prior
        yoy_val = None
        for o in obs:
            d = datetime.strptime(o["date"], "%Y-%m-%d")
            diff = (datetime.strptime(latest_date, "%Y-%m-%d") - d).days
            if 330 <= diff <= 400:
                yoy_val = float(o["value"])
                break

        if yoy_val:
            yoy_pct = round((latest_val - yoy_val) / yoy_val * 100, 1)
        else:
            yoy_pct = None

        expanding = yoy_pct > 2.0 if yoy_pct is not None else False
        contracting = yoy_pct < 0.0 if yoy_pct is not None else False

        print(f"    M2 = ${latest_val:,.0f}B, YoY = {yoy_pct}%, expanding={expanding}")
        return {
            "value": round(latest_val, 0),
            "yoy_pct": yoy_pct,
            "date": latest_date,
            "expanding": expanding,
            "contracting": contracting
        }
    except Exception as e:
        print(f"    ⚠️ M2 fetch failed: {e}")
        return {"value": None, "yoy_pct": None, "date": None, "expanding": False, "contracting": False, "error": str(e)}


def fetch_crypto_prices():
    """Fetch all crypto prices in a single CoinGecko call."""
    print("  Fetching crypto prices from CoinGecko...")
    try:
        ids = ",".join(CG_IDS.values())
        url = f"{CG_BASE}/simple/price?ids={ids}&vs_currencies=usd&include_24hr_change=true"
        r = requests.get(url, headers=CG_HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()

        prices = {}
        for ticker, cg_id in CG_IDS.items():
            if cg_id in data and "usd" in data[cg_id]:
                prices[ticker] = {
                    "price": data[cg_id]["usd"],
                    "change_24h": round(data[cg_id].get("usd_24h_change", 0) or 0, 1)
                }
                print(f"    {ticker}: ${data[cg_id]['usd']:,.4f} ({prices[ticker]['change_24h']:+.1f}%)")
            else:
                print(f"    ⚠️ {ticker}: not found in response")
                prices[ticker] = {"price": None, "change_24h": None}

        return prices
    except Exception as e:
        print(f"    ⚠️ Crypto price fetch failed: {e}")
        return {t: {"price": None, "change_24h": None} for t in CG_IDS}




# ═══════════════════════════════════════════════════════════════
#  FIX K (2026-06-11): MARKET-CONTEXT DESCRIPTORS
#  Six informational indicators (RF-045 pattern: descriptor-only —
#  ZERO participation in tiers, signals, confidence, or sizing).
#  Every fetch is graceful-fail and can never halt the pipeline.
# ═══════════════════════════════════════════════════════════════

def fetch_global_market():
    """BTC dominance and Total3 (all crypto minus BTC and ETH, US$ billions)
    from one CoinGecko /global call. Either value is None if it cannot be read."""
    out = {"btc_dominance": None, "total3": None}
    try:
        r = requests.get(f"{CG_BASE}/global", headers=CG_HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()["data"]
        share = data["market_cap_percentage"]
        pct = share["btc"]
        print(f"    BTC dominance = {pct:.1f}%")
        out["btc_dominance"] = round(float(pct), 1)
        total = float(data["total_market_cap"]["usd"])
        t3 = total * (1 - (float(share["btc"]) + float(share["eth"])) / 100) / 1e9
        if 0 < t3 < float("inf"):
            out["total3"] = t3
            print(f"    Total3 = ${t3:,.0f}B")
    except Exception as e:
        print(f"    ⚠️ Global market fetch failed: {e}")
    return out


# ── ALTCOIN MARKET (Total3) — background panel, January 2027 ──
# Display only. It never reaches tiers, signals, confidence, sizing or exits:
# a low reading has not led to better returns (RF-048).
TOTAL3_KEEP_DAYS = 400      # history kept in KV
TOTAL3_MAX_GAP_DAYS = 10    # a gap this short is filled with a straight line; a longer one blanks the number


def total3_believable(live, last, gap_days):
    """Is this move possible? Wider than every real move since 2018 for gaps up to
    10 days (1 day: 0.64x to 1.21x; 10 days: 0.54x to 1.68x)."""
    lo, hi = (0.6, 1.4) if gap_days <= 1 else (0.5, 1.8) if gap_days <= 10 else (0.4, 2.5)
    return lo < live / last < hi


def total3_confirmed(live, pending, now):
    """An unlikely value is accepted only when a later run, 3 hours to 4 days on, agrees within 10%.
    compute_total3 never holds a value beyond 0.3x to 3x, so nothing wilder can be confirmed."""
    if not pending:
        return False
    age = now - datetime.fromisoformat(pending["at"])
    return timedelta(hours=3) <= age <= timedelta(days=4) and 0.9 < live / pending["v"] < 1.1


def total3_window(daily, today, days):
    """The last `days` daily values ending today, oldest first. None when the
    history is too short or has a gap longer than TOTAL3_MAX_GAP_DAYS."""
    start = today - timedelta(days=days - 1)
    known = sorted(d for d in daily if d <= today)
    before = [d for d in known if d <= start]
    if not before or known[-1] != today:
        return None
    known = [before[-1]] + [d for d in known if d > start]
    for a, b in zip(known, known[1:]):
        if (b - a).days - 1 > TOTAL3_MAX_GAP_DAYS:
            return None
    xs = [(d - start).days for d in known]
    return [float(v) for v in np.interp(range(days), xs, [daily[d] for d in known])]


def compute_total3(live, stored, now):
    """Pure function, no network. live = Total3 now (US$ billions) or None;
    stored = the KV value or None. Returns (results to publish, KV value to write or None)."""
    out = {"status": "ok", "as_of": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "size_b": None,
           "chg_1d_pct": None, "chg_7d_pct": None,
           "chg_30d_pct": None, "vs_200d_pct": None, "from_1y_high_pct": None,
           "cycle_20": None, "cycle_40": None}
    if live is None:
        out["status"] = "no_live"
        return out, None
    today = now.date()
    daily = {}
    for k, v in ((stored or {}).get("daily") or {}).items():
        d = date.fromisoformat(k)
        if d <= today and v and float(v) > 0:
            daily[d] = float(v)
    if not daily:
        # A failed read and a missing key look the same. Never start a new history here: that would erase the old one.
        # The size is not shown either: with no history there is nothing to check it against.
        out["status"] = "no_history"
        return out, None
    last = max(daily)
    pending = stored.get("pending")
    believable = total3_believable(live, daily[last], (today - last).days)
    confirmed = not believable and total3_confirmed(live, pending, now)
    if not believable and not confirmed:
        out["status"] = "checking"     # not shown, not added to the history; a later run settles it
        if not 0.3 < live / daily[last] < 3:
            return out, None           # too far off to be accepted without a person looking
        if pending and 0.9 < live / pending["v"] < 1.1 and now - datetime.fromisoformat(pending["at"]) < timedelta(hours=3):
            return out, None           # same odd value again within 3 hours: keep the first time stamp
        return out, {**stored, "pending": {"at": now.isoformat(), "v": round(live, 3)}}
    if confirmed or today not in daily:  # the first reading of each UTC day is kept
        daily[today] = live
    cutoff = today - timedelta(days=TOTAL3_KEEP_DAYS)
    write = {k: v for k, v in stored.items() if k != "pending"}
    write["daily"] = {d.isoformat(): round(daily[d], 3) for d in sorted(daily) if d > cutoff}
    # Every accepted reading of the last 3 days, with its time. The cards show a 24-hour change, so this must too.
    recent = []
    for at, v in stored.get("recent") or []:
        age_h = (now - datetime.fromisoformat(at)).total_seconds() / 3600
        if 0 < age_h <= 72:
            recent.append((at, v, age_h))
    write["recent"] = [[at, v] for at, v, _ in recent][-40:] + [[now.isoformat(), round(live, 3)]]
    out["size_b"] = round(live, 1)

    day_ago = [(abs(age_h - 24), v) for _, v, age_h in recent if 20 <= age_h <= 28]
    if day_ago:
        out["chg_1d_pct"] = round((live / min(day_ago)[1] - 1) * 100, 1)
    w = total3_window(daily, today, 8)
    if w:
        out["chg_7d_pct"] = round((live / w[0] - 1) * 100, 1)
    w = total3_window(daily, today, 31)
    if w:
        out["chg_30d_pct"] = round((live / w[0] - 1) * 100, 1)
    w = total3_window(daily, today, 200)
    if w:
        out["vs_200d_pct"] = round((live / (sum(w[1:] + [live]) / 200) - 1) * 100, 1)
    w = total3_window(daily, today, 365)
    if w:
        out["from_1y_high_pct"] = round((live / max(w + [live]) - 1) * 100, 1)
    w = total3_window(daily, today, 250)
    if w:
        # Same series the coins use: 250 daily values, then the price now.
        for period, key in ((20, "cycle_20"), (40, "cycle_40")):
            pct = calc_dpo_percentile_series(calc_raw_dpo_array(w + [live], period=period))
            out[key] = _h_clean(pct[-1], 1)   # never NaN: NaN in KV breaks the Worker
    return out, write


def fetch_total3_context(live, local_mode=False):
    """Read the history from KV, compute the panel numbers, save today's value. Never raises."""
    try:
        stored = None if local_mode else read_kv_key(KV_KEY_TOTAL3)
        out, write = compute_total3(live, stored, datetime.now(timezone.utc))
        if write is not None:
            write_kv_key(KV_KEY_TOTAL3, write)
        print(f"    Total3 panel: {out['status']}")
        return out
    except Exception as e:
        print(f"    ⚠️ Total3 panel failed: {e}")
        return {"status": "error"}


def fetch_ath_context():
    """Per-asset ATH stats via CoinGecko /coins/markets — ONE call for all assets.
    Returns {ticker: {ath, ath_change_pct, ath_date, days_since_ath}}."""
    out = {t: {"ath": None, "ath_change_pct": None, "ath_date": None, "days_since_ath": None}
           for t in CG_IDS}
    try:
        ids = ",".join(CG_IDS.values())
        url = f"{CG_BASE}/coins/markets?vs_currency=usd&ids={ids}&per_page=250"
        r = requests.get(url, headers=CG_HEADERS, timeout=30)
        r.raise_for_status()
        by_id = {row.get("id"): row for row in r.json()}
        today = datetime.now(timezone.utc).date()
        for ticker, cg_id in CG_IDS.items():
            row = by_id.get(cg_id)
            if not row:
                continue
            ath = row.get("ath")
            chg = row.get("ath_change_percentage")
            ad = row.get("ath_date")
            days = None
            if ad:
                try:
                    days = (today - datetime.fromisoformat(ad.replace("Z", "+00:00")).date()).days
                except (ValueError, TypeError):
                    pass
            out[ticker] = {
                "ath": _h_clean(ath, 6),
                "ath_change_pct": _h_clean(chg, 1),
                "ath_date": ad[:10] if isinstance(ad, str) else None,
                "days_since_ath": days,
            }
        got = sum(1 for v in out.values() if v["ath"] is not None)
        print(f"    ATH context: {got}/{len(CG_IDS)} assets")
    except Exception as e:
        print(f"    ⚠️ ATH context fetch failed: {e}")
    return out


def compute_pi_cycle(closes):
    """Pi Cycle Top proximity from daily closes (needs >= 350 points).
    Classic definition: top signal when 111DMA crosses ABOVE 2x350DMA.
    Returns gap of the 111DMA below the trigger line, as a percentage."""
    try:
        if closes is None or len(closes) < 350:
            return {"ma111": None, "ma350x2": None, "gap_pct": None,
                    "crossed": None, "note": "insufficient history"}
        arr = np.asarray(closes, dtype=float)
        ma111 = float(np.mean(arr[-111:]))
        ma350x2 = float(np.mean(arr[-350:]) * 2.0)
        gap_pct = round((ma350x2 - ma111) / ma350x2 * 100.0, 1)
        crossed = bool(ma111 >= ma350x2)
        return {"ma111": round(ma111, 0), "ma350x2": round(ma350x2, 0),
                "gap_pct": gap_pct, "crossed": crossed, "note": None}
    except Exception as e:
        return {"ma111": None, "ma350x2": None, "gap_pct": None,
                "crossed": None, "note": str(e)}


def fetch_btc_365d_closes():
    """365 days of BTC daily closes for Pi Cycle (one extra CG call, 429-tolerant)."""
    for attempt in range(2):
        try:
            url = f"{CG_BASE}/coins/bitcoin/market_chart?vs_currency=usd&days=365"
            r = requests.get(url, headers=CG_HEADERS, timeout=30)
            if r.status_code == 429 and attempt == 0:
                print("    ⏳ Pi Cycle fetch rate-limited, waiting 12s...")
                time.sleep(12)
                continue
            r.raise_for_status()
            return [p[1] for p in r.json()["prices"]]
        except Exception as e:
            print(f"    ⚠️ BTC 365d fetch failed: {e}")
            return None
    return None


# Commonly-used heuristic bands. Display labels ONLY — these are base-rate
# context descriptors, not predictions, gates, or sizing inputs (RF-045).
def classify_mvrv_z(v):
    if v is None: return "unavailable"
    if v < 0: return "historic bottom zone"
    if v < 2: return "low"
    if v < 7: return "mid-range"
    return "historic top zone"

def classify_nupl(v):
    if v is None: return "unavailable"
    if v < 0: return "capitulation zone"
    if v < 0.25: return "hope/fear"
    if v < 0.5: return "optimism"
    if v < 0.75: return "belief/greed"
    return "euphoria (top zone)"

def classify_puell(v):
    if v is None: return "unavailable"
    if v < 0.5: return "miner capitulation zone"
    if v < 1.0: return "low"
    if v < 4.0: return "mid-range"
    return "historic top zone"


def _bg_latest_value(payload, *keys):
    """Defensively extract the most recent numeric value from a BGeometrics
    response (list-of-dicts or dict). Tries the given keys in order."""
    try:
        row = payload[-1] if isinstance(payload, list) and payload else payload
        if not isinstance(row, dict):
            return None
        for k in keys:
            if k in row and row[k] is not None:
                return float(row[k])
        for k, v in row.items():  # fallback: first numeric non-date field
            if k.lower() not in ("d", "date", "time", "timestamp", "unixts") :
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
    except Exception:
        pass
    return None


def fetch_onchain_descriptors():
    """BTC on-chain trio via the BGeometrics free API (key in BGEOMETRICS_API_KEY).
    3 calls/day vs a 15/day free tier. Fully graceful: missing key or any
    failure -> null values, pipeline continues."""
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"mvrv_z": None, "mvrv_z_band": "unavailable",
           "nupl": None, "nupl_band": "unavailable",
           "puell": None, "puell_band": "unavailable",
           "fetched_at": fetched_at, "error": None}
    api_key = os.environ.get("BGEOMETRICS_API_KEY", "")
    if not api_key:
        out["error"] = "BGEOMETRICS_API_KEY not configured"
        print("    ⚠️ BGEOMETRICS_API_KEY not set — skipping on-chain trio")
        return out
    # Auth format (Bearer) and /v1/ base CONFIRMED from bgeometrics.com 2026-06-11.
    # COWORK: verify the three exact metric paths against the live docs at
    # https://api.bgeometrics.com/scalar.html BEFORE committing (e.g. mvrv-zscore
    # vs mvrv), adjust ONLY the path strings if they differ, then live-smoke-test each once.
    endpoints = {
        "mvrv_z": ("/v1/mvrv-zscore", ("mvrvZscore", "mvrv_zscore", "value")),
        "nupl":   ("/v1/nupl",        ("nupl", "value")),
        "puell":  ("/v1/puell-multiple", ("puellMultiple", "puell_multiple", "value")),
    }
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    for name, (path, keys) in endpoints.items():
        try:
            r = requests.get(f"https://api.bgeometrics.com{path}",
                             headers=headers, timeout=30)
            r.raise_for_status()
            val = _bg_latest_value(r.json(), *keys)
            out[name] = _h_clean(val, 3)
            print(f"    {name} = {out[name]}")
        except Exception as e:
            print(f"    ⚠️ {name} fetch failed: {e}")
            out["error"] = (out["error"] or "") + f"{name}:{e}; "
    out["mvrv_z_band"] = classify_mvrv_z(out["mvrv_z"])
    out["nupl_band"] = classify_nupl(out["nupl"])
    out["puell_band"] = classify_puell(out["puell"])
    return out


def build_descriptors(local_mode=False):
    """Assemble the Fix K descriptor payload. Never raises."""
    print("  Fetching market-context descriptors (Fix K)...")
    desc = {"fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    market = fetch_global_market()
    desc["btc_dominance"] = market["btc_dominance"]
    desc["total3"] = fetch_total3_context(market["total3"], local_mode)
    time.sleep(3)
    desc["ath"] = fetch_ath_context()
    time.sleep(3)
    desc["pi_cycle"] = compute_pi_cycle(fetch_btc_365d_closes())
    desc["onchain"] = fetch_onchain_descriptors()
    return desc


# ═══════════════════════════════════════════════════════════════
#  DPO PERCENTILE RANK NORMALIZATION (V6 C1)
# ═══════════════════════════════════════════════════════════════

def calc_dpo_percentile_series(dpo_raw_array):
    """
    Percentile rank normalization for a raw DPO array.
    For each value, computes: what percentage of all prior observations were <= this value.
    Returns numpy array on 0-100 scale. Expanding window (uses all history up to current point).
    Minimum 10 observations before producing output.

    This is the entry/exit normalization — used for signal detection (PC<12)
    and two-stage exit (OH>90, TP<60).

    Uses scipy.stats.percentileofscore with kind='rank'. Numpy-only input/output.
    """
    n = len(dpo_raw_array)
    result = np.full(n, np.nan)
    vals = []
    for i in range(n):
        v = dpo_raw_array[i]
        if np.isnan(v):
            continue
        vals.append(v)
        if len(vals) < 10:
            continue
        arr = np.array(vals)
        result[i] = scipy_stats.percentileofscore(arr, v, kind='rank')
    return result


def calc_raw_dpo_array(prices_list, period=7):
    """
    Compute raw (unnormalized) DPO array for a given period.
    DPO = Close - SMA(period, shifted back period/2+1 bars)
    Returns numpy array with NaN for insufficient data points.
    """
    prices = np.array(prices_list, dtype=float)
    n = len(prices)

    sma = np.full(n, np.nan)
    for i in range(period - 1, n):
        sma[i] = np.mean(prices[i - period + 1:i + 1])

    shift = period // 2 + 1
    dpo = np.full(n, np.nan)
    for i in range(shift + period - 1, n):
        dpo[i] = prices[i] - sma[i - shift]

    return dpo


# ═══════════════════════════════════════════════════════════════
#  1D DPO (DETRENDED PRICE OSCILLATOR) — Period 7
# ═══════════════════════════════════════════════════════════════

def calc_dpo_normalized(prices_list, period=7, min_periods=60):
    """
    Calculate the normalized DPO oscillator value (0–100 scale).

    DPO = Close - SMA(period, shifted back period/2+1 bars)
    Then normalized to 0-100 using rolling min/max with min_periods.

    Args:
        prices_list: list of daily closing prices (oldest first)
        period: DPO lookback period (default 7 for 1D swing)
        min_periods: minimum history for rolling normalization (default 60)

    Returns:
        float: current DPO value on 0-100 scale, or None if insufficient data
    """
    if len(prices_list) < period + min_periods:
        return None

    prices = np.array(prices_list, dtype=float)
    n = len(prices)

    # Compute SMA
    sma = np.full(n, np.nan)
    for i in range(period - 1, n):
        sma[i] = np.mean(prices[i - period + 1:i + 1])

    # DPO = Close - SMA shifted back (period // 2 + 1) bars
    shift = period // 2 + 1
    dpo = np.full(n, np.nan)
    for i in range(shift + period - 1, n):
        dpo[i] = prices[i] - sma[i - shift]

    # Rolling normalization to 0-100 scale
    # Use a window equal to the full available history with min_periods
    valid_dpo = []
    for i in range(n):
        if not np.isnan(dpo[i]):
            valid_dpo.append(dpo[i])

    if len(valid_dpo) < min_periods:
        return None

    # Use all available DPO values for min/max (rolling with expanding window)
    dpo_min = min(valid_dpo)
    dpo_max = max(valid_dpo)

    if dpo_max == dpo_min:
        return 50.0  # flat market

    current_dpo = valid_dpo[-1]
    normalized = (current_dpo - dpo_min) / (dpo_max - dpo_min) * 100
    return round(max(0, min(100, normalized)), 1)


def fetch_1d_dpo(cg_id, ticker_label="", retries=1):
    """
    Fetch 250 days of price history from CoinGecko and compute DPOs.
    V6: Returns both min/max final values AND raw DPO arrays for percentile rank.
    Retries once on 429 with a 12-second backoff.
    """
    label = ticker_label or cg_id
    for attempt in range(retries + 1):
        try:
            url = f"{CG_BASE}/coins/{cg_id}/market_chart?vs_currency=usd&days=250"
            r = requests.get(url, headers=CG_HEADERS, timeout=30)
            if r.status_code == 429 and attempt < retries:
                wait = 12
                print(f"    ⏳ {label}: rate limited, waiting {wait}s (retry {attempt+1})...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            prices = [p[1] for p in data["prices"]]

            if len(prices) < 70:
                print(f"    ⚠️ {label}: only {len(prices)} price points, need 70+")
                return {"value": None, "dpo_1w": None, "dpo_2w": None, "hurst": None, "in_buy_zone": False,
                        "raw_dpo7": None, "raw_dpo20": None, "raw_dpo40": None, "prices": None,
                        "error": f"insufficient data ({len(prices)} points)"}

            # Min/max normalization (existing)
            dpo_val = calc_dpo_normalized(prices, period=7, min_periods=60)
            dpo_1w = calc_dpo_normalized(prices, period=20, min_periods=60)
            dpo_2w = calc_dpo_normalized(prices, period=40, min_periods=60)
            hurst_val = compute_hurst(prices, window=90)

            # V6 C2: Compute raw DPO arrays for percentile rank (computed in main loop)
            raw_dpo7 = calc_raw_dpo_array(prices, period=7)
            raw_dpo20 = calc_raw_dpo_array(prices, period=20)
            raw_dpo40 = calc_raw_dpo_array(prices, period=40)

            if dpo_val is None:
                print(f"    ⚠️ {label}: DPO computation returned None")
                return {"value": None, "dpo_1w": None, "dpo_2w": None, "hurst": None, "in_buy_zone": False,
                        "raw_dpo7": None, "raw_dpo20": None, "raw_dpo40": None, "prices": None,
                        "error": "DPO computation failed"}

            in_buy = dpo_val < 20
            h_str = f", H={hurst_val:.3f}" if hurst_val is not None else ""
            print(f"    {label}: 1D DPO = {dpo_val:.1f}, 1W = {dpo_1w}, 2W = {dpo_2w}{h_str} {'← BUY ZONE' if in_buy else ''}")
            return {"value": dpo_val, "dpo_1w": dpo_1w, "dpo_2w": dpo_2w, "hurst": hurst_val, "in_buy_zone": in_buy,
                    "raw_dpo7": raw_dpo7, "raw_dpo20": raw_dpo20, "raw_dpo40": raw_dpo40, "prices": prices}

        except Exception as e:
            if attempt < retries:
                print(f"    ⏳ {label}: error, retrying in 12s...")
                time.sleep(12)
                continue
            print(f"    ⚠️ {label}: 1D DPO fetch failed: {e}")
            return {"value": None, "dpo_1w": None, "dpo_2w": None, "hurst": None, "in_buy_zone": False,
                    "raw_dpo7": None, "raw_dpo20": None, "raw_dpo40": None, "prices": None,
                    "error": str(e)}


# Swing signal exit rules by asset
SWING_EXIT_RULES = {
    "QNT": "fixed-14", "ETH": "fixed-14", "ETC": "fixed-14", "LINK": "fixed-14",
    "XRP": "trend-80", "HBAR": "trend-80", "SOL": "trend-80", "TAO": "trend-80",
    "BNB": "fixed-21"
}


def classify_swing_signal(ticker, dpo_1d, btc_dpo_1d, mqs_tier):
    """
    5-step swing signal decision tree.

    Returns dict with state, confidence, exit_rule, sizing.
    States: INACTIVE, BLOCKED, ACTIVE_HIGH, ACTIVE_STD
    """
    in_buy = dpo_1d is not None and dpo_1d < 20
    btc_cobottom = btc_dpo_1d is not None and btc_dpo_1d < 20
    is_green = mqs_tier == "GREEN"

    if not in_buy:
        return {
            "state": "INACTIVE",
            "dpo_1d": dpo_1d,
            "btc_dpo_1d": btc_dpo_1d,
            "confidence": None,
            "exit_rule": None,
            "sizing": None
        }

    if is_green:
        return {
            "state": "BLOCKED",
            "dpo_1d": dpo_1d,
            "btc_dpo_1d": btc_dpo_1d,
            "confidence": None,
            "exit_rule": None,
            "sizing": None,
            "reason": "MQS GREEN — swing signals skipped in calm markets"
        }

    exit_rule = SWING_EXIT_RULES.get(ticker, "fixed-14")

    if btc_cobottom:
        return {
            "state": "ACTIVE_HIGH",
            "dpo_1d": dpo_1d,
            "btc_dpo_1d": btc_dpo_1d,
            "confidence": "HIGH",
            "exit_rule": exit_rule,
            "sizing": "full"
        }
    else:
        return {
            "state": "ACTIVE_STD",
            "dpo_1d": dpo_1d,
            "btc_dpo_1d": btc_dpo_1d,
            "confidence": "STANDARD",
            "exit_rule": exit_rule,
            "sizing": "half"
        }


# ═══════════════════════════════════════════════════════════════
#  HURST EXPONENT — Regime Detection
# ═══════════════════════════════════════════════════════════════

def compute_hurst(prices, window=90):
    """
    Compute Hurst exponent using Rescaled Range (R/S) method.
    H < 0.5 = mean-reverting (DPO works well), H > 0.5 = trending (DPO less reliable).
    """
    if len(prices) < window + 1:
        return None

    log_returns = np.diff(np.log(prices[-window - 1:]))

    mean = np.mean(log_returns)
    deviations = log_returns - mean
    cumulative = np.cumsum(deviations)
    R = np.max(cumulative) - np.min(cumulative)
    S = np.std(log_returns, ddof=1)

    if S == 0 or R == 0:
        return None

    RS = R / S
    H = np.log(RS) / np.log(window)
    return round(H, 4)


def classify_hurst(H):
    """
    Classify Hurst into regime bands.
    Returns: (regime_label, confidence_multiplier)
    """
    if H is None:
        return 'UNKNOWN', 0.75
    if H < 0.45:
        return 'STRONG_REVERSION', 1.0
    elif H < 0.50:
        return 'REVERSION', 1.0
    elif H < 0.55:
        return 'NEUTRAL', 0.75
    elif H < 0.60:
        return 'MILD_TREND', 0.5
    else:
        return 'STRONG_TREND', 0.25


# ═══════════════════════════════════════════════════════════════
#  TREND COMPUTATION (V6 C7)
# ═══════════════════════════════════════════════════════════════

def compute_weekly_rsi(prices_daily, period=14):
    """
    Compute 14-period RSI on weekly-resampled prices.
    Returns the most recent weekly RSI value (float 0-100), or None if insufficient data.
    RSI measures momentum exhaustion — independent from DPO's structural deviation.
    No new dependencies — pure Python math.
    """
    if len(prices_daily) < (period + 1) * 7:
        return None

    # Resample to weekly (take last value per 7-day block)
    weekly_prices = []
    for i in range(0, len(prices_daily) - 6, 7):
        weekly_prices.append(prices_daily[min(i + 6, len(prices_daily) - 1)])

    if len(weekly_prices) < period + 1:
        return None

    # Compute weekly changes
    changes = []
    for i in range(1, len(weekly_prices)):
        changes.append(weekly_prices[i] - weekly_prices[i - 1])

    # Initial average gain/loss over first N periods
    gains = [max(c, 0) for c in changes[:period]]
    losses = [abs(min(c, 0)) for c in changes[:period]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    # Smoothed RSI (Wilder's method) for remaining periods
    for c in changes[period:]:
        gain = max(c, 0)
        loss = abs(min(c, 0))
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return round(rsi, 1)


def compute_trend(dpo_pct_array, lookback=5):
    """
    Compute trend from last N percentile rank DPO values.
    Returns 'up', 'down', or 'flat'.
    """
    valid = dpo_pct_array[~np.isnan(dpo_pct_array)]
    if len(valid) < lookback:
        return 'flat'
    last_n = valid[-lookback:]
    delta = last_n[-1] - last_n[0]
    if delta > 3:
        return 'up'
    elif delta < -3:
        return 'down'
    else:
        return 'flat'


# ═══════════════════════════════════════════════════════════════
#  AUTOMATION ENGINE — Signal Detection, Cycle Phases, Exits
# ═══════════════════════════════════════════════════════════════

DEFAULT_STATE = {
    'signal_active': False,
    'signal_date': None,
    'signal_days_ago': 0,
    'cluster_days': 0,
    'cluster_last_date': None,   # Fix O: date-aware clustering (12h cadence safe)
    'dpo20_at_day5': None,
    'right_translation': None,
    'rt_check_date': None,
    'cycle_phase': 'WAITING',
    'prev_phase': 'WAITING',
    'was_overheated': False,
    'exit_level': None,
    'peak_dpo40': None,
    'peak_dpo40_date': None,
    'entry_price': None,          # V6 C4: price at signal fire for stop-loss
    're_entry_state': 'ELIGIBLE',  # V6 C5: ELIGIBLE | BLOCKED | RESET_PENDING
}


# The UTC date on which this run started. A run that starts at 23:58 finishes after
# midnight; its readings still belong to the day it started.
RUN_DATE = None


def run_today():
    return RUN_DATE or date.today()


def detect_signal(asset_state, dpo20_today, dpo40_today, current_price=None):
    """
    V6 C3: Signal detection using percentile rank normalization.
    Both DPO-20 and DPO-40 must be below 12th percentile for 2+ consecutive days.
    C4: Stores entry_price on new signal.
    C5: Respects re_entry_state gate.
    """
    THRESHOLD = 12  # V6: percentile rank threshold (was 20 for min/max)
    MIN_CLUSTER = 2
    COOLDOWN_DAYS = 30

    # V6 C5: Re-entry gate — blocked assets cannot fire new signals
    if asset_state.get('re_entry_state', 'ELIGIBLE') != 'ELIGIBLE':
        # Still track cluster_days for state consistency
        both_below = (dpo20_today is not None and dpo40_today is not None
                      and dpo20_today < THRESHOLD and dpo40_today < THRESHOLD)
        if both_below:
            # Fix O: one increment per calendar day, at any run cadence
            if asset_state.get('cluster_last_date') != run_today().isoformat():
                asset_state['cluster_days'] = asset_state.get('cluster_days', 0) + 1
                asset_state['cluster_last_date'] = run_today().isoformat()
        else:
            asset_state['cluster_days'] = 0
            asset_state['cluster_last_date'] = None
        if asset_state.get('signal_active') and asset_state.get('signal_date'):
            asset_state['signal_days_ago'] = (run_today() - date.fromisoformat(asset_state['signal_date'])).days
        return asset_state

    both_below = (dpo20_today is not None and dpo40_today is not None
                  and dpo20_today < THRESHOLD and dpo40_today < THRESHOLD)
    today = run_today()

    if both_below:
        # Fix O (2026-06-11): date-aware cluster — increments at most once per
        # calendar day so MIN_CLUSTER means DAYS of compression at any run
        # cadence. Any non-compressed observation still resets to 0 (strict).
        if asset_state.get('cluster_last_date') != today.isoformat():
            asset_state['cluster_days'] = asset_state.get('cluster_days', 0) + 1
            asset_state['cluster_last_date'] = today.isoformat()

        if asset_state['cluster_days'] >= MIN_CLUSTER:
            # Check 30-day cooldown
            last_signal = asset_state.get('signal_date')
            if last_signal:
                days_since = (today - date.fromisoformat(last_signal)).days
                if days_since < COOLDOWN_DAYS:
                    if asset_state.get('signal_active'):
                        asset_state['signal_days_ago'] = days_since
                    return asset_state

            if not asset_state.get('signal_active'):
                # NEW SIGNAL FIRED
                signal_start = today - timedelta(days=asset_state['cluster_days'] - 1)
                asset_state['signal_active'] = True
                asset_state['signal_date'] = signal_start.isoformat()
                asset_state['dpo20_at_day5'] = None
                asset_state['right_translation'] = None
                asset_state['rt_check_date'] = None
                asset_state['exit_level'] = None
                asset_state['peak_dpo40'] = dpo40_today
                asset_state['was_overheated'] = False
                asset_state['entry_price'] = current_price  # V6 C4: Store for stop-loss
                asset_state['re_entry_state'] = 'ELIGIBLE'  # V6 C5: Initialize
    else:
        asset_state['cluster_days'] = 0
        asset_state['cluster_last_date'] = None

    if asset_state.get('signal_active') and asset_state.get('signal_date'):
        asset_state['signal_days_ago'] = (today - date.fromisoformat(asset_state['signal_date'])).days

    return asset_state


def check_right_translation(asset_state, dpo20_today):
    """
    Store DPO-20 at day 5, evaluate at day 20. Computed once per signal.
    +45.6 percentage points EV difference between RT YES vs NO.
    """
    if not asset_state.get('signal_active') or not asset_state.get('signal_date'):
        return asset_state

    days_since = asset_state.get('signal_days_ago', 0)

    # Store DPO-20 at day 5 (±1 day tolerance)
    if days_since in [4, 5, 6] and asset_state.get('dpo20_at_day5') is None:
        asset_state['dpo20_at_day5'] = dpo20_today

    # Evaluate at day 20 (±1 day tolerance)
    if days_since in [19, 20, 21] and asset_state.get('right_translation') is None:
        day5_value = asset_state.get('dpo20_at_day5')
        if day5_value is not None:
            asset_state['right_translation'] = (dpo20_today > day5_value)
            asset_state['rt_check_date'] = run_today().isoformat()

    return asset_state


def update_cycle_phase(asset_state, dpo20_today, dpo40_today):
    """
    7-state machine: WAITING, EARLY_SIGNAL, ACCUMULATION, RISING,
    OVERHEATED, COOLING, TOPPED. Call daily after detect_signal() and
    check_right_translation().

    V6: Thresholds updated for percentile rank normalization.
    """
    prev = asset_state.get('cycle_phase', 'WAITING')
    was_oh = asset_state.get('was_overheated', False)
    signal_active = asset_state.get('signal_active', False)

    # Guard against None values
    d20 = dpo20_today if dpo20_today is not None else 50.0
    d40 = dpo40_today if dpo40_today is not None else 50.0

    # V6: OH threshold 90 (was 80 for min/max)
    if d40 > 90 or d20 > 90:
        new_phase = 'OVERHEATED'
        was_oh = True

    # V6: TP threshold 60 (matches two-stage exit)
    elif was_oh and d40 < 60 and d20 < 60:
        new_phase = 'TOPPED'
        was_oh = False

    elif was_oh and (d40 >= 60 or d20 >= 60):
        new_phase = 'COOLING'

    # V6: ACCUMULATION threshold 12 (matches PC<12 entry)
    elif d20 < 12 and d40 < 12:
        new_phase = 'ACCUMULATION'

    # V6: EARLY_SIGNAL threshold 15 (proportional adjustment from 25)
    elif d20 < 15 or d40 < 15:
        new_phase = 'EARLY_SIGNAL'

    # RISING threshold kept at 30 — may need calibration for percentile rank
    elif signal_active and prev in ('ACCUMULATION', 'EARLY_SIGNAL', 'RISING') and d20 > 30:
        new_phase = 'RISING'

    else:
        new_phase = 'WAITING'

    # TOPPED → WAITING = cycle officially over
    if prev == 'TOPPED' and new_phase == 'WAITING':
        asset_state['signal_active'] = False

    asset_state['prev_phase'] = prev
    asset_state['cycle_phase'] = new_phase
    asset_state['was_overheated'] = was_oh

    return asset_state


def update_exit_level(asset_state, dpo20_today, dpo40_today, symbol, current_price=None):
    """
    V6 C6: Two-stage exit framework using percentile rank normalization.

    Stage 1: OVERHEATED — EITHER DPO exceeds 90th percentile.
             This is a STATE TRANSITION, NOT an exit. Sets was_overheated = True.

    Stage 2: TAKE_PROFITS — BOTH DPOs cool below 60th percentile
             AFTER was_overheated is True. This IS the actual exit.

    Also: 20% stop-loss from entry price (C4).
    Also: 120-day stale timeout (handled in update_re_entry_state).
    """
    if not asset_state.get('signal_active'):
        asset_state['exit_level'] = None
        return asset_state

    d20 = dpo20_today if dpo20_today is not None else 50.0
    d40 = dpo40_today if dpo40_today is not None else 50.0

    # V6 C4: Stop-loss check — 20% below entry price
    entry_price = asset_state.get('entry_price')
    if entry_price and current_price and current_price <= entry_price * 0.80:
        asset_state['exit_level'] = 'STOPPED_OUT'
        asset_state['signal_active'] = False
        return asset_state

    was_oh = asset_state.get('was_overheated', False)

    # Track peak DPO40 continuously while a signal is active.
    # (Bug 5 fix 2026-06-09: previously only updated inside the >90 block,
    # so peaks went stale during RISING — e.g. ETH peak 27.0 vs live 85.9.)
    peak = asset_state.get('peak_dpo40') or 0
    if d40 > peak:
        asset_state['peak_dpo40'] = d40
        asset_state['peak_dpo40_date'] = run_today().isoformat()

    # Stage 1: Check for OVERHEATED state transition
    # EITHER DPO exceeding 90th percentile triggers the flag
    if d20 > 90 or d40 > 90:
        asset_state['was_overheated'] = True
        was_oh = True

    # Stage 2: TAKE_PROFITS — only fires AFTER overheated flag is set
    if was_oh and d20 < 60 and d40 < 60:
        asset_state['exit_level'] = 'TAKE_PROFITS'
        asset_state['signal_active'] = False
        return asset_state

    # If overheated but not yet cooled — mark as overheated (informational, NOT an exit)
    if was_oh:
        asset_state['exit_level'] = 'OVERHEATED'  # Display only — signal stays active
        return asset_state

    # No exit condition met
    asset_state['exit_level'] = None
    return asset_state


def update_re_entry_state(asset_state, dpo20_pct_today, dpo40_pct_today):
    """
    V6 C5: 3-state machine preventing cascade re-entries.
    ELIGIBLE → signal can fire
    BLOCKED → signal just exited, waiting for DPOs to rise above 12
    RESET_PENDING → DPOs have risen, waiting for them to drop below 12 again
    """
    THRESHOLD = 12
    state = asset_state.get('re_entry_state', 'ELIGIBLE')
    exit_level = asset_state.get('exit_level')

    # Detect exit → BLOCKED
    if exit_level in ('STOPPED_OUT', 'TAKE_PROFITS') and state == 'ELIGIBLE':
        state = 'BLOCKED'

    # Stale timeout → BLOCKED (120-day timeout)
    if asset_state.get('signal_active') and asset_state.get('signal_days_ago', 0) >= 120:
        asset_state['signal_active'] = False
        asset_state['exit_level'] = 'STALE'
        state = 'BLOCKED'

    # BLOCKED → RESET_PENDING when both DPOs rise above threshold
    if state == 'BLOCKED':
        d20 = dpo20_pct_today if dpo20_pct_today is not None else 50.0
        d40 = dpo40_pct_today if dpo40_pct_today is not None else 50.0
        if d20 >= THRESHOLD and d40 >= THRESHOLD:
            state = 'RESET_PENDING'

    # RESET_PENDING → ELIGIBLE when both DPOs drop below threshold
    elif state == 'RESET_PENDING':
        d20 = dpo20_pct_today if dpo20_pct_today is not None else 50.0
        d40 = dpo40_pct_today if dpo40_pct_today is not None else 50.0
        if d20 < THRESHOLD and d40 < THRESHOLD:
            state = 'ELIGIBLE'

    asset_state['re_entry_state'] = state
    return asset_state


# ═══════════════════════════════════════════════════════════════
#  FIX H (2026-06-10): EXIT-TIMING INSTRUMENTATION
#  CORE research agenda #2 — measure oscillator deflation speed.
#  Pure observation layer: appends events to asset_state['event_log']
#  (capped at 30/asset, persists through signal close). Never alters
#  signal, exit, phase, or sizing logic.
# ═══════════════════════════════════════════════════════════════

def _h_clean(v, nd=1):
    """NaN-safe rounding for KV serialization (never write NaN to KV)."""
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def log_signal_events(state, pre, dpo20_pct, dpo40_pct, current_price=None):
    """
    Fix H: detect state transitions by diffing pre/post automation state;
    append structured events to state['event_log']. Also tracks OVERHEATED
    *episodes* independent of signals — deflation is measurable on any
    asset, positioned or not (e.g. XLM June 2026).
    """
    today = date.today().isoformat()   # the clock, not run_today(): the alert step compares it with the day of publishing
    log = state.setdefault('event_log', [])
    d20 = _h_clean(dpo20_pct)
    d40 = _h_clean(dpo40_pct)
    px = _h_clean(current_price, 6)

    # --- ENTRY: signal fired this run ---
    if state.get('signal_active') and not pre.get('signal_active'):
        state['oh_date'] = None
        log.append({
            'type': 'ENTRY', 'date': state.get('signal_date') or today,
            'dpo20_pct': d20, 'dpo40_pct': d40, 'price': px,
        })

    # --- OH TRANSITION: was_overheated flipped this run ---
    if state.get('was_overheated') and not pre.get('was_overheated'):
        state['oh_date'] = today
        days_since_entry = None
        if state.get('signal_active') and state.get('signal_date'):
            days_since_entry = (date.today() - date.fromisoformat(state['signal_date'])).days
        log.append({
            'type': 'OH_TRANSITION', 'date': today,
            'dpo20_pct': d20, 'dpo40_pct': d40, 'price': px,
            'days_since_entry': days_since_entry,
        })

    # --- EXIT: signal closed this run (TP / stop / stale / cycle end) ---
    if pre.get('signal_active') and not state.get('signal_active'):
        days_since_entry = None
        if pre.get('signal_date'):
            days_since_entry = (date.today() - date.fromisoformat(pre['signal_date'])).days
        days_since_oh = None
        if state.get('oh_date'):
            days_since_oh = (date.today() - date.fromisoformat(state['oh_date'])).days
        entry_px = _h_clean(state.get('entry_price'), 6)
        pct_vs_entry = None
        if entry_px and px:
            pct_vs_entry = round((px / entry_px - 1.0) * 100, 2)
        log.append({
            'type': 'EXIT',
            'exit_kind': state.get('exit_level') or 'CYCLE_END',
            'date': today,
            'dpo20_pct': d20, 'dpo40_pct': d40, 'price': px,
            'days_since_entry': days_since_entry,
            'days_since_oh': days_since_oh,
            'peak_dpo40': _h_clean(state.get('peak_dpo40')),
            'peak_dpo40_date': state.get('peak_dpo40_date'),
            'entry_price': entry_px,
            'pct_vs_entry': pct_vs_entry,
        })

    # --- OH EPISODE tracking (signal-independent deflation measurement) ---
    d20n = dpo20_pct if dpo20_pct is not None and not (isinstance(dpo20_pct, float) and np.isnan(dpo20_pct)) else 50.0
    d40n = dpo40_pct if dpo40_pct is not None and not (isinstance(dpo40_pct, float) and np.isnan(dpo40_pct)) else 50.0
    ep = state.get('oh_episode')
    if ep is None and (d20n > 90 or d40n > 90):
        state['oh_episode'] = {
            'start_date': today, 'start_dpo20': d20, 'start_dpo40': d40,
            'peak_dpo40': d40, 'peak_dpo40_date': today,
            'signal_active_at_start': bool(state.get('signal_active')),
        }
    elif ep is not None:
        if d40 is not None and (ep.get('peak_dpo40') is None or d40 > ep['peak_dpo40']):
            ep['peak_dpo40'] = d40
            ep['peak_dpo40_date'] = today
        if d20n < 60 and d40n < 60:
            days_total = None
            days_from_peak = None
            try:
                days_total = (date.today() - date.fromisoformat(ep['start_date'])).days
                if ep.get('peak_dpo40_date'):
                    days_from_peak = (date.today() - date.fromisoformat(ep['peak_dpo40_date'])).days
            except (ValueError, TypeError):
                pass
            log.append({
                'type': 'OH_EPISODE_END', 'date': today,
                'start_date': ep.get('start_date'),
                'peak_dpo40': ep.get('peak_dpo40'),
                'peak_dpo40_date': ep.get('peak_dpo40_date'),
                'end_dpo20': d20, 'end_dpo40': d40, 'price': px,
                'days_start_to_end': days_total,
                'days_peak_to_end': days_from_peak,
                'signal_active_at_start': ep.get('signal_active_at_start'),
            })
            state['oh_episode'] = None

    # --- NEAR-MISS episode tracking (Fix I; threshold-precision agenda #1) ---
    # Opens when either oscillator compresses below 15 with no active signal;
    # records the minimum both reached; closes (one event) when both recover
    # above 17 (hysteresis), or with fired=True if a signal fires.
    nm = state.get('nm_episode')
    if not state.get('signal_active'):
        if nm is None and (d20n < 15 or d40n < 15):
            state['nm_episode'] = {
                'start_date': today, 'min_dpo20': d20, 'min_dpo20_date': today,
                'min_dpo40': d40, 'min_dpo40_date': today,
            }
        elif nm is not None:
            if d20 is not None and (nm.get('min_dpo20') is None or d20 < nm['min_dpo20']):
                nm['min_dpo20'] = d20
                nm['min_dpo20_date'] = today
            if d40 is not None and (nm.get('min_dpo40') is None or d40 < nm['min_dpo40']):
                nm['min_dpo40'] = d40
                nm['min_dpo40_date'] = today
            if d20n >= 17 and d40n >= 17:
                days_nm = None
                try:
                    days_nm = (date.today() - date.fromisoformat(nm['start_date'])).days
                except (ValueError, TypeError, KeyError):
                    pass
                log.append({
                    'type': 'NEAR_MISS_END', 'date': today,
                    'start_date': nm.get('start_date'),
                    'min_dpo20': nm.get('min_dpo20'), 'min_dpo20_date': nm.get('min_dpo20_date'),
                    'min_dpo40': nm.get('min_dpo40'), 'min_dpo40_date': nm.get('min_dpo40_date'),
                    'end_dpo20': d20, 'end_dpo40': d40,
                    'days_in_zone': days_nm, 'fired': False,
                })
                state['nm_episode'] = None
    else:
        if nm is not None:
            log.append({
                'type': 'NEAR_MISS_END', 'date': today,
                'start_date': nm.get('start_date'),
                'min_dpo20': nm.get('min_dpo20'), 'min_dpo20_date': nm.get('min_dpo20_date'),
                'min_dpo40': nm.get('min_dpo40'), 'min_dpo40_date': nm.get('min_dpo40_date'),
                'end_dpo20': d20, 'end_dpo40': d40,
                'days_in_zone': None, 'fired': True,
            })
            state['nm_episode'] = None

    # Cap log size (KV hygiene)
    state['event_log'] = log[-30:]
    return state


def process_asset_automation(symbol, dpo7_minmax, dpo20_minmax, dpo40_minmax,
                             dpo7_pct, dpo20_pct, dpo40_pct,
                             trend_1w, trend_2w,
                             current_price=None, prev_state=None):
    """
    V6: Run full automation pipeline for one asset. ORDER MATTERS.
    Now receives BOTH normalizations. Uses percentile rank for logic,
    min/max for backward-compatible display fields.
    prev_state comes from KV read; None (a coin never seen before) starts from DEFAULT_STATE.
    """
    if prev_state is None:
        state = {**DEFAULT_STATE}
    else:
        state = prev_state

    # --- Fix H: snapshot pre-automation state for event detection ---
    _pre = {
        'signal_active': state.get('signal_active', False),
        'was_overheated': state.get('was_overheated', False),
        'signal_date': state.get('signal_date'),
    }

    # Run automation pipeline in order — all logic uses PERCENTILE RANK values
    state = detect_signal(state, dpo20_pct, dpo40_pct, current_price)
    state = check_right_translation(state, dpo20_pct)
    # Fix N (2026-06-11): exit level MUST be evaluated BEFORE the phase machine —
    # update_cycle_phase clears was_overheated on the cool-down day, which made
    # TAKE_PROFITS unreachable and left the C5 re-entry gate permanently disengaged
    # for TP-class exits (found by the Fix M test suite's first run).
    state = update_exit_level(state, dpo20_pct, dpo40_pct, symbol, current_price)
    state = update_cycle_phase(state, dpo20_pct, dpo40_pct)
    state = update_re_entry_state(state, dpo20_pct, dpo40_pct)  # V6 C5: after exit level

    # --- Fix H: exit-timing instrumentation (observation only) ---
    state = log_signal_events(state, _pre, dpo20_pct, dpo40_pct, current_price)

    # Min/max values — backward-compatible display fields (existing KV field names)
    state['dpo_7'] = round(dpo7_minmax, 1) if dpo7_minmax is not None else None
    state['dpo_1w'] = round(dpo20_minmax, 1) if dpo20_minmax is not None else None
    state['dpo_2w'] = round(dpo40_minmax, 1) if dpo40_minmax is not None else None

    # V6 C8: Percentile rank values — new KV fields
    state['dpo7_pct'] = round(dpo7_pct, 1) if dpo7_pct is not None and not np.isnan(dpo7_pct) else None
    state['dpo20_pct'] = round(dpo20_pct, 1) if dpo20_pct is not None and not np.isnan(dpo20_pct) else None
    state['dpo40_pct'] = round(dpo40_pct, 1) if dpo40_pct is not None and not np.isnan(dpo40_pct) else None

    # V6 C7: Trend fields
    state['trend_1w'] = trend_1w
    state['trend_2w'] = trend_2w

    return state


# ═══════════════════════════════════════════════════════════════
#  MQS TIER CLASSIFICATION (macro_score_v3 / M65)
# ═══════════════════════════════════════════════════════════════

def classify_mqs(vix_val, btc_above_200ma, spx_co_bottom, yen_unwind, m2_expanding, m2_contracting):
    """
    MQS Lookup Table (M65) — first match wins.
    Returns dict with tier, rule, description, sizing info.
    """
    vix = vix_val if vix_val is not None else 21.0  # fallback
    bull = btc_above_200ma
    bear = not bull
    co_bot = spx_co_bottom
    yen_uw = yen_unwind
    m2_exp = m2_expanding
    m2_con = m2_contracting

    # Rule 1: VIX >45 → GREEN capitulation
    if vix > 45:
        tier, rule, name = "GREEN", 1, "VIX >45 capitulation"
        ev, hit, n, sizing = 111.7, 100, 4, "80–100%"

    # Rule 2: SPX co-bottom + VIX <30 → RED
    elif co_bot and vix < 30:
        tier, rule, name = "RED", 2, "SPX co-bottom + VIX <30"
        ev, hit, n, sizing = 7.8, 55, 11, "20–25%"

    # Rule 3: VIX 20-30 + BTC bear → RED
    elif vix >= 20 and vix <= 30 and bear:
        tier, rule, name = "RED", 3, "VIX 20–30 + BTC bear"
        ev, hit, n, sizing = 15.3, 65, 34, "20–25%"

    # Rule 4: VIX 20-30 + BTC bull → AMBER
    elif vix >= 20 and vix <= 30 and bull:
        tier, rule, name = "AMBER", 4, "VIX 20–30 + BTC bull"
        ev, hit, n, sizing = 28.4, 79, 29, "50–60%"

    # Rule 5: VIX 30-45 → AMBER
    elif vix > 30 and vix <= 45:
        tier, rule, name = "AMBER", 5, "VIX 30–45"
        ev, hit, n, sizing = 27.6, 73, 15, "50–60%"

    # Rule 6: VIX <20 + BTC bear + no co-bottom → RED
    # V6 D2: demoted from AMBER — 12.5% hit rate, -13.8% avg in walk-forward
    elif vix < 20 and bear and not co_bot:
        tier, rule, name = "RED", 6, "VIX <20 + BTC bear (demoted v6)"
        ev, hit, n, sizing = 26.5, 75, 20, "20–30%"

    # Rule 7: VIX <20 + BTC bull + no co-bottom → GREEN (Calm)
    elif vix < 20 and bull and not co_bot:
        tier, rule, name = "GREEN", 7, "VIX <20 + BTC bull (Calm)"
        ev, hit, n, sizing = 155.5, 58, 40, "70–80%"

        # Override 8: Yen unwind → downgrade to AMBER
        if yen_uw:
            tier, rule, name = "AMBER", 8, "GREEN + yen unwind override"
            ev, hit, n, sizing = 19.5, 65, 8, "50–60%"
        # Override 9: M2 expanding → premium GREEN
        elif m2_exp:
            tier, rule, name = "GREEN", 9, "GREEN + M2 expanding (premium)"
            ev, hit, n, sizing = 207.9, 62, 16, "70–80%"
        # Override 10: M2 contracting → size as AMBER
        elif m2_con:
            tier, rule, name = "GREEN", 10, "GREEN + M2 contracting (reduced)"
            ev, hit, n, sizing = 10.9, 50, 10, "50–60%"

    else:
        # Fallback — should not normally reach here
        tier, rule, name = "AMBER", 0, "Unclassified (fallback)"
        ev, hit, n, sizing = 20.0, 65, 0, "40–50%"

    return {
        "tier": tier,
        "rule": f"Rule {rule}",
        "rule_number": rule,
        "description": name,
        "ev_90d": ev,
        "hit_rate": hit,
        "sample_n": n,
        "sizing": sizing
    }


def compute_confidence(dpo_both_below_20, btc_above_200ma, spx_above_200ma, right_translation="pending"):
    """Confidence score: 4 possible points."""
    score = 0
    components = {}

    components["dpo_both_below_20"] = dpo_both_below_20
    if dpo_both_below_20:
        score += 1

    components["btc_above_200ma"] = btc_above_200ma
    if btc_above_200ma:
        score += 1

    components["spx_above_200ma"] = spx_above_200ma
    if spx_above_200ma:
        score += 1

    components["right_translation"] = right_translation
    if right_translation == True:
        score += 1

    return {"score": score, "max": 4, "components": components}


def detect_vix_boundary(vix_val):
    """Detect if VIX is near a critical threshold."""
    if vix_val is None:
        return {"near_boundary": False, "note": "VIX data unavailable"}

    notes = []
    near = False

    if 18.0 <= vix_val <= 22.0:
        near = True
        if vix_val < 20:
            notes.append(
                f"VIX at {vix_val:.1f} — near the 20 threshold. "
                f"Tier may flip to RED if VIX closes above 20."
            )
        else:
            notes.append(
                f"VIX at {vix_val:.1f} — near the 20 threshold. "
                f"Tier may flip to AMBER if VIX closes below 20."
            )

    if 28.0 <= vix_val <= 32.0:
        near = True
        notes.append(f"VIX at {vix_val:.1f} — near the 30 threshold (AMBER/extreme boundary).")

    if 43.0 <= vix_val <= 47.0:
        near = True
        notes.append(f"VIX at {vix_val:.1f} — near the 45 threshold (capitulation GREEN trigger).")

    return {
        "near_boundary": near,
        "note": " ".join(notes) if notes else "VIX stable, not near any threshold."
    }


# ═══════════════════════════════════════════════════════════════
#  CLOUDFLARE KV WRITER
# ═══════════════════════════════════════════════════════════════

def write_to_kv(data):
    """Write JSON to Cloudflare KV via REST API."""
    return write_kv_key(KV_KEY_LIVE, data)


def read_kv_key(key):
    """Read a JSON value from Cloudflare KV. Returns None on failure."""
    account_id = os.environ.get("CF_ACCOUNT_ID")
    api_token = os.environ.get("CF_API_TOKEN")
    namespace_id = os.environ.get("CF_KV_NAMESPACE")

    if not all([account_id, api_token, namespace_id]):
        return None

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values/{key}"
    )
    headers = {"Authorization": f"Bearer {api_token}"}

    try:
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code == 404:
            return None  # Key doesn't exist yet
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"    ⚠️ KV read ({key}) failed: {e}")
        return None


def write_kv_key(key, data):
    """Write JSON to a specific Cloudflare KV key."""
    account_id = os.environ.get("CF_ACCOUNT_ID")
    api_token = os.environ.get("CF_API_TOKEN")
    namespace_id = os.environ.get("CF_KV_NAMESPACE")

    if not all([account_id, api_token, namespace_id]):
        print(f"\n⚠️  Cloudflare credentials not configured — skipping KV write ({key}).")
        print("    Set CF_ACCOUNT_ID, CF_API_TOKEN, CF_KV_NAMESPACE as environment variables.")
        return False

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values/{key}"
    )
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    try:
        r = requests.put(url, headers=headers, data=json.dumps(data, cls=NumpyEncoder), timeout=30)
        r.raise_for_status()
        result = r.json()
        if result.get("success"):
            print(f"\n✅ Written to KV ({key}) successfully.")
            return True
        else:
            print(f"\n❌ KV write ({key}) failed: {result.get('errors', 'unknown')}")
            return False
    except Exception as e:
        print(f"\n❌ KV write ({key}) error: {e}")
        return False


class MemoryUnavailable(Exception):
    """The stored signal states could not be read or saved. The run must stop."""


def looks_like_states(states):
    """True if this is a dictionary holding a state for more than half of the tracked coins."""
    return isinstance(states, dict) and 2 * sum(isinstance(states.get(t), dict) for t in CG_IDS) > len(CG_IDS)


def read_states(tries=3, wait=20):
    """Read the stored signal states. A failed, empty or wrong read is never taken for a
    first run: after `tries` attempts it raises, before the states or the page data are
    written. (On 2026-09-19 one failed read restarted all 15 coins from old starting values.)"""
    for attempt in range(1, tries + 1):
        states = read_kv_key(KV_KEY_STATES)
        if looks_like_states(states):
            return states
        print(f"    ⚠️ Signal states not read (try {attempt} of {tries})")
        if attempt < tries:
            time.sleep(wait)
    raise MemoryUnavailable("the stored signal states could not be read, or are incomplete. They and the page data were left as they were.")


def save_states(states, tries=3, wait=20):
    """Save the signal states. If they cannot be saved, the run stops before publishing,
    so the dashboard never shows a state that the next run will not remember."""
    for attempt in range(1, tries + 1):
        if write_kv_key(KV_KEY_STATES, states):
            return
        print(f"    ⚠️ Signal states not saved (try {attempt} of {tries})")
        if attempt < tries:
            time.sleep(wait)
    raise MemoryUnavailable("the signal states could not be saved. Nothing was published.")


# ═══════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_pipeline(local_mode=False):
    """Run the full data refresh pipeline."""
    global RUN_DATE
    now = datetime.now(timezone.utc)
    RUN_DATE = now.date()
    print(f"\n{'='*60}")
    print(f"  MCAT Data Refresh Pipeline")
    print(f"  {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"  Mode: {'LOCAL (file output)' if local_mode else 'CI (Cloudflare KV)'}")
    print(f"{'='*60}\n")

    errors = []

    # ── Fetch all data ────────────────────────────────────────
    print("[1/5] Macro indicators...")
    vix = fetch_vix()
    time.sleep(1)  # rate limit courtesy

    spx = fetch_spx()
    time.sleep(1)

    usdjpy = fetch_usdjpy()
    time.sleep(2)  # CoinGecko rate limit

    fear_greed = fetch_fear_greed()
    descriptors = build_descriptors(local_mode)  # Fix K — informational only
    time.sleep(1)

    print("\n[2/5] BTC 200-day data...")
    btc = fetch_btc_macro()
    time.sleep(2)

    print("\n[3/5] M2 Money Supply...")
    m2 = fetch_m2()
    time.sleep(1)

    print("\n[4/5] Crypto prices...")
    prices = fetch_crypto_prices()

    # ── Fetch 1D DPO for BTC + all assets ─────────────────────
    print("\n[4b/5] Computing 1D DPO (swing signal)...")
    time.sleep(2)  # CoinGecko rate limit

    # BTC 1D DPO — reuse the 250-day data already fetched for BTC macro
    try:
        url = f"{CG_BASE}/coins/bitcoin/market_chart?vs_currency=usd&days=250"
        r = requests.get(url, headers=CG_HEADERS, timeout=30)
        r.raise_for_status()
        btc_prices = [p[1] for p in r.json()["prices"]]
        btc_dpo_val = calc_dpo_normalized(btc_prices, period=7, min_periods=60)
        btc_dpo_1w = calc_dpo_normalized(btc_prices, period=20, min_periods=60)
        btc_dpo_2w = calc_dpo_normalized(btc_prices, period=40, min_periods=60)
        btc_hurst = compute_hurst(btc_prices, window=90)
        # V6 C2: Raw DPO arrays for percentile rank
        btc_raw7 = calc_raw_dpo_array(btc_prices, period=7)
        btc_raw20 = calc_raw_dpo_array(btc_prices, period=20)
        btc_raw40 = calc_raw_dpo_array(btc_prices, period=40)
        btc_dpo = {"value": btc_dpo_val, "dpo_1w": btc_dpo_1w, "dpo_2w": btc_dpo_2w, "hurst": btc_hurst,
                    "in_buy_zone": btc_dpo_val is not None and btc_dpo_val < 20,
                    "raw_dpo7": btc_raw7, "raw_dpo20": btc_raw20, "raw_dpo40": btc_raw40, "prices": btc_prices}
        print(f"    BTC: 1D DPO = {btc_dpo_val:.1f}, 1W = {btc_dpo_1w}, 2W = {btc_dpo_2w} {'← BUY ZONE' if btc_dpo['in_buy_zone'] else ''}")
    except Exception as e:
        print(f"    ⚠️ BTC 1D DPO failed: {e}")
        btc_dpo = {"value": None, "dpo_1w": None, "dpo_2w": None, "hurst": None, "in_buy_zone": False,
                    "raw_dpo7": None, "raw_dpo20": None, "raw_dpo40": None, "prices": None, "error": str(e)}
    btc_dpo_val = btc_dpo.get("value")

    # All other assets — rate-limited with retry
    asset_dpos = {"BTC": btc_dpo}
    for ticker, cg_id in CG_IDS.items():
        if ticker == "BTC":
            continue
        time.sleep(6)  # CoinGecko free tier: generous spacing with API key
        asset_dpos[ticker] = fetch_1d_dpo(cg_id, ticker)

    # ── Track fetch errors ────────────────────────────────────
    for name, obj in [("VIX", vix), ("SPX", spx), ("BTC", btc), ("USDJPY", usdjpy), ("M2", m2)]:
        if obj.get("error"):
            errors.append(f"{name}: {obj['error']}")

    # ── Classify MQS tier ─────────────────────────────────────
    print("\n[5/5] Computing MQS tier...")

    btc_above = btc.get("above_ma200", False)
    spx_above = spx.get("above_ma200", False)
    # SPX co-bottom: SPX below 200MA (proxy — in production, check ±30d of signal)
    spx_co_bottom = not spx_above if spx.get("above_ma200") is not None else False
    yen_unwind = usdjpy.get("yen_unwind", False)
    m2_expanding = m2.get("expanding", False)
    m2_contracting = m2.get("contracting", False)

    mqs = classify_mqs(
        vix_val=vix.get("value"),
        btc_above_200ma=btc_above,
        spx_co_bottom=spx_co_bottom,
        yen_unwind=yen_unwind,
        m2_expanding=m2_expanding,
        m2_contracting=m2_contracting
    )

    # VIX boundary detection
    vix_boundary = detect_vix_boundary(vix.get("value"))
    mqs["vix_near_boundary"] = vix_boundary["near_boundary"]
    mqs["vix_boundary_note"] = vix_boundary["note"]

    # Confidence score
    # DPO both below 20 — this comes from the dashboard, not from this pipeline.
    # For now, we set it as True based on the current state (signal date Feb 13, cycle active).
    # The dashboard will override this with its own live DPO calculation.
    confidence = compute_confidence(
        dpo_both_below_20=True,  # Dashboard overrides this
        btc_above_200ma=btc_above,
        spx_above_200ma=spx_above,
        right_translation="pending"  # Manual assessment
    )

    print(f"\n  MQS Result: {mqs['tier']} ({mqs['description']})")
    print(f"  Confidence: {confidence['score']}/{confidence['max']}")
    print(f"  VIX Boundary: {'⚠️ YES' if vix_boundary['near_boundary'] else 'No'}")
    if errors:
        print(f"\n  ⚠️ Fetch errors ({len(errors)}):")
        for e in errors:
            print(f"    • {e}")

    # ── Assemble output JSON ──────────────────────────────────
    # Classify swing signals for each asset
    swing_signals = {}
    for ticker in CG_IDS:
        dpo_val = asset_dpos.get(ticker, {}).get("value")
        swing_signals[ticker] = classify_swing_signal(ticker, dpo_val, btc_dpo_val, mqs["tier"])

    active_swings = [t for t, s in swing_signals.items() if s["state"].startswith("ACTIVE")]
    if active_swings:
        print(f"\n  🔔 Active swing signals: {', '.join(active_swings)}")
    else:
        print(f"\n  No active swing signals.")

    # ── Automation: Signal Detection, Cycle Phases, Exits ─────
    print("\n[6/6] Running automation engine...")

    # Read previous asset states from KV (single key)
    prev_states = None
    if not local_mode:
        # If the stored entry is ever truly lost, put it back from "asset_states" in the
        # last good brain_data.json on GitHub. There is no automatic restart from nothing.
        prev_states = read_states()
    elif os.path.exists("mcat_asset_states.json"):
        try:
            with open("mcat_asset_states.json") as f:
                prev_states = json.load(f)
        except Exception:
            prev_states = None

    if prev_states is None:
        print("    No previous states — starting every coin from the defaults (local test only)")

    asset_states = {}
    for ticker in CG_IDS:
        dpo_data = asset_dpos.get(ticker, {})
        dpo7 = dpo_data.get("value")
        dpo20 = dpo_data.get("dpo_1w")
        dpo40 = dpo_data.get("dpo_2w")
        current_price_val = prices.get(ticker, {}).get("price")

        # V6 C2: Compute percentile rank from raw DPO arrays
        raw7 = dpo_data.get("raw_dpo7")
        raw20 = dpo_data.get("raw_dpo20")
        raw40 = dpo_data.get("raw_dpo40")

        dpo7_pct_today = None
        dpo20_pct_today = None
        dpo40_pct_today = None
        trend_1w_val = 'flat'
        trend_2w_val = 'flat'

        if raw20 is not None and raw40 is not None:
            pct7_series = calc_dpo_percentile_series(raw7) if raw7 is not None else np.array([])
            pct20_series = calc_dpo_percentile_series(raw20)
            pct40_series = calc_dpo_percentile_series(raw40)

            # Get today's percentile rank value (last non-NaN)
            valid7 = pct7_series[~np.isnan(pct7_series)]
            valid20 = pct20_series[~np.isnan(pct20_series)]
            valid40 = pct40_series[~np.isnan(pct40_series)]

            dpo7_pct_today = float(valid7[-1]) if len(valid7) > 0 else None
            dpo20_pct_today = float(valid20[-1]) if len(valid20) > 0 else None
            dpo40_pct_today = float(valid40[-1]) if len(valid40) > 0 else None

            # V6 C7: Compute trends from percentile rank series
            trend_1w_val = compute_trend(pct20_series)
            trend_2w_val = compute_trend(pct40_series)

            if dpo20_pct_today is not None:
                dpo40_str = f"{dpo40_pct_today:.1f}" if dpo40_pct_today is not None else "?"
                print(f"    {ticker}: PC20={dpo20_pct_today:.1f}, PC40={dpo40_str}, trend={trend_1w_val}/{trend_2w_val}")

        # Get previous state for this asset (None for a coin never seen before)
        prev = prev_states.get(ticker) if prev_states else None
        if prev_states and prev is None:
            print(f"    ⚠️ {ticker}: no stored state, starting from the defaults (expected only for a newly added coin)")

        # FALLBACK: If fetch failed, carry forward yesterday's DPO values
        fetch_failed = (dpo7 is None)
        if fetch_failed and prev is not None:
            fallback_7 = prev.get('dpo_7')
            fallback_20 = prev.get('dpo_1w')
            fallback_40 = prev.get('dpo_2w')
            if fallback_7 is not None:
                dpo7 = fallback_7
                dpo20 = fallback_20
                dpo40 = fallback_40
                print(f"    {ticker}: Using yesterday's DPO values (fetch failed)")
            # Also carry forward percentile rank values on fetch failure
            if dpo20_pct_today is None and prev.get('dpo20_pct') is not None:
                dpo7_pct_today = prev.get('dpo7_pct')
                dpo20_pct_today = prev.get('dpo20_pct')
                dpo40_pct_today = prev.get('dpo40_pct')
                trend_1w_val = prev.get('trend_1w', 'flat')
                trend_2w_val = prev.get('trend_2w', 'flat')
                print(f"    {ticker}: Using yesterday's percentile rank values (fetch failed)")

        state = process_asset_automation(
            ticker, dpo7, dpo20, dpo40,
            dpo7_pct_today, dpo20_pct_today, dpo40_pct_today,
            trend_1w_val, trend_2w_val,
            current_price=current_price_val, prev_state=prev
        )

        # Track fetch status
        state['fetch_failed'] = fetch_failed
        if not fetch_failed:
            state['last_fresh_fetch'] = date.today().isoformat()
        else:
            state['last_fresh_fetch'] = prev.get('last_fresh_fetch') if prev else None

        # Hurst regime detection
        hurst_val = dpo_data.get("hurst")
        if hurst_val is None and prev is not None:
            hurst_val = prev.get('hurst_90')  # carry forward on fetch failure
        regime, h_conf = classify_hurst(hurst_val)
        state['hurst_90'] = hurst_val
        state['hurst_regime'] = regime
        state['hurst_confidence'] = h_conf

        # Weekly RSI — momentum exhaustion indicator (informational, not a gate)
        price_list = dpo_data.get("prices")
        if price_list and len(price_list) > 0:
            state['weekly_rsi'] = compute_weekly_rsi(price_list)
        elif prev is not None:
            state['weekly_rsi'] = prev.get('weekly_rsi')  # carry forward on fetch failure
        else:
            state['weekly_rsi'] = None

        asset_states[ticker] = state

        # Log significant states
        phase = state.get('cycle_phase', 'WAITING')
        if phase != 'WAITING':
            sig_date = state.get('signal_date', '?')
            days = state.get('signal_days_ago', 0)
            rt = state.get('right_translation')
            exit_lv = state.get('exit_level')
            rt_str = f"RT={'YES' if rt else 'NO'}" if rt is not None else "RT=pending"
            exit_str = f" EXIT={exit_lv}" if exit_lv else ""
            print(f"    {ticker}: {phase} (signal {sig_date}, day {days}, {rt_str}{exit_str})")

    # --- Fix I: honest portfolio confidence (replaces hardcoded placeholder) ---
    # Mirrors the dashboard's logic on the BTC anchor: percentile <12 both when
    # available, else min/max <20 both. (Field name kept for compatibility.)
    _btc_s = asset_states.get('BTC', {})
    _b20p, _b40p = _btc_s.get('dpo20_pct'), _btc_s.get('dpo40_pct')
    if _b20p is not None and _b40p is not None:
        _dpo_both = (_b20p < 12 and _b40p < 12)
    else:
        _b1w, _b2w = _btc_s.get('dpo_1w'), _btc_s.get('dpo_2w')
        _dpo_both = (_b1w is not None and _b2w is not None and _b1w < 20 and _b2w < 20)
    confidence = compute_confidence(
        dpo_both_below_20=_dpo_both,
        btc_above_200ma=btc_above,
        spx_above_200ma=spx_above,
        right_translation="pending"
    )
    print(f"  Confidence (honest recompute): {confidence['score']}/{confidence['max']} (BTC dpo component: {_dpo_both})")

    # Write asset states to KV
    if not local_mode:
        save_states(asset_states)
    with open("mcat_asset_states.json", "w") as f:
        json.dump(asset_states, f, indent=2, cls=NumpyEncoder)

    # Strip raw DPO arrays before writing to KV.
    # raw_dpo7/20/40 and prices contain NaN (invalid JSON) and are not needed
    # by the dashboard — it only reads computed scalar values (value, dpo_1w, dpo_2w, hurst).
    _STRIP = {'raw_dpo7', 'raw_dpo20', 'raw_dpo40', 'prices'}
    def _strip_raw(d):
        if not isinstance(d, dict):
            return d
        return {k: v for k, v in d.items() if k not in _STRIP}

    output = {
        "last_updated": now.isoformat(),
        "stale": len(errors) > 2,  # Mark stale if >2 sources failed
        "fetch_errors": errors,
        "macro": {
            "vix": vix,
            "spx": spx,
            "btc": btc,
            "usdjpy": usdjpy,
            "m2": m2,
            "btc_1d_dpo": _strip_raw(btc_dpo)
        },
        "fear_greed_index": fear_greed,
        "descriptors": descriptors,
        "mqs": mqs,
        "confidence": confidence,
        "prices": {t: p["price"] for t, p in prices.items()},
        "price_changes_24h": {t: p["change_24h"] for t, p in prices.items()},
        "asset_dpo_1d": {t: _strip_raw(d) for t, d in asset_dpos.items()},
        "swing_signals": swing_signals,
        "asset_states": asset_states
    }

    # ── Output ────────────────────────────────────────────────
    if local_mode:
        out_path = "mcat_live_data.json"
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, cls=NumpyEncoder)
        print(f"\n✅ Local output: {out_path} ({os.path.getsize(out_path):,} bytes)")
    else:
        write_to_kv(output)

    # Also save locally as backup regardless
    with open("mcat_live_data.json", "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'='*60}")
    print(f"  Pipeline complete.")
    print(f"  Tier: {mqs['tier']} | VIX: {vix.get('value', '?')} | BTC: ${btc.get('value', '?'):,.0f}")
    print(f"{'='*60}\n")

    return output


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    local = "--local" in sys.argv
    try:
        run_pipeline(local_mode=local)
    except MemoryUnavailable as e:
        print(f"\n❌ RUN STOPPED: {e}")
        sys.exit(1)   # a failed run is not published; the last good data stays
