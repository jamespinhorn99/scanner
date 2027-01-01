"""4H EMA 20/50 (plus 1H and 30-minute trend score) + COT scanner.  Output: scanner_results.json (load it in the dashboard). COT also gives 1 month and 3 month changes and how unusual they are (z_*).

pip install yfinance pandas cot_reports
python scanner.py            # run on demand
Schedule it (cron / Task Scheduler) every 4 hours; COT is published twice a week (Wednesdays and Fridays).
"""
import io, json, os, time, requests, datetime as dt
import numpy as np, pandas as pd, yfinance as yf, cot_reports as cot

# symbol -> (market, yfinance ticker, COT market-name substring, invert COT?)
# invert=True when the futures contract is the foreign currency and the pair quotes USD first.
WATCH = {
    "EURUSD": ("Forex",   "EURUSD=X", "EURO FX - ",         False),
    "GBPUSD": ("Forex",   "GBPUSD=X", "BRITISH POUND",      False),
    "AUDUSD": ("Forex",   "AUDUSD=X", "AUSTRALIAN DOLLAR",  False),
    "NZDUSD": ("Forex",   "NZDUSD=X", "NZ DOLLAR",          False),
    "USDJPY": ("Forex",   "JPY=X",    "JAPANESE YEN",       True),
    "USDCAD": ("Forex",   "CAD=X",    "CANADIAN DOLLAR",    True),
    "USDCHF": ("Forex",   "CHF=X",    "SWISS FRANC",        True),
    "EURJPY": ("Forex",   "EURJPY=X", "EURO FX - ",         False),
    "GBPJPY": ("Forex",   "GBPJPY=X", "BRITISH POUND",      False),
    "AUDJPY": ("Forex",   "AUDJPY=X", "AUSTRALIAN DOLLAR",  False),
    "NZDJPY": ("Forex",   "NZDJPY=X", "NZ DOLLAR",          False),
    "CADJPY": ("Forex",   "CADJPY=X", "CANADIAN DOLLAR",    False),
    "CHFJPY": ("Forex",   "CHFJPY=X", "SWISS FRANC",        False),
    "XAUUSD": ("Metals",  "GC=F",     "GOLD - COMMODITY",   False),
    "XAGUSD": ("Metals",  "SI=F",     "SILVER - COMMODITY", False),
    "HG":     ("Metals",  "HG=F",     "COPPER",             False),
    "ES":     ("Futures", "ES=F",     "E-MINI S&P 500",     False),
    "NQ":     ("Futures", "NQ=F",     "NASDAQ MINI",        False),
    "YM":     ("Futures", "YM=F",     "DJIA",               False),
    "RTY":    ("Futures", "RTY=F",    "RUSSELL E-MINI",     False),
    "ZN":     ("Futures", "ZN=F",     "UST 10Y NOTE",       False),
    "CL":     ("Futures", "CL=F",     "WTI-PHYSICAL",       False),
    "BTC":    ("Crypto",  "BTC-USD",  "BITCOIN - CHICAGO",  False),
}
CLOSED_CANDLES_ONLY = True   # True: ignore the 4H candle still forming, so every cross is confirmed
COT_NEUTRAL = 3.0   # net position under this % of open interest counts as neutral (a starting guess, worth testing)
LONG_PCT, SHORT_PCT = 60, 40   # COT percentile thresholds for a bullish / bearish bias
# Trend score = the 20/50 EMA state on three timeframes, blended. Each timeframe gives +1 (20 above 50) or -1 (20 below 50).
TF_WEIGHTS = {"4h": 1, "1h": 0.00, "30m": 0.00}   # share of the trend score from each timeframe (should add up to 1)
FRESH_BARS = {"4h": 3, "1h": 4, "30m": 6}         # a cross this many closed candles old, or newer, counts as fresh
FRESH_BONUS = 0   # a fresh cross scores 1.0, an older one scores 1 minus this (0.8). Set 0 to switch the bonus off


def load_cot(years=4):
    now = dt.date.today().year
    frames = []
    for y in range(now - years, now + 1):   # one spare year, so early January still has plenty of history
        try:
            frames.append(cot.cot_year(y, cot_report_type="legacy_fut"))
        except Exception as ex:
            if y != now:   # only the new year's file may be missing (it isn't published until the first report of the year)
                raise
            print(f"COT {y} not published yet: {ex}")
    df = pd.concat(frames)
    df["date"] = pd.to_datetime(df["As of Date in Form YYYY-MM-DD"])
    df["net"] = df["Noncommercial Positions-Long (All)"] - df["Noncommercial Positions-Short (All)"]
    df["oi"] = df["Open Interest (All)"]
    return one_per_week(df).sort_values("date")


def one_per_week(df):
    """COT now comes out twice a week. Keep the newest report plus the one nearest to each whole week before it,
    so that counts of reports (156 = 3 years, 4 = 1 month, 13 = 3 months) still mean weeks."""
    dates = pd.DatetimeIndex(df["date"].dropna().unique()).sort_values()
    latest = dates[-1]
    weeks = (latest - dates[0]).days // 7 + 1
    keep = {dates[np.abs(dates - (latest - pd.Timedelta(weeks=k))).argmin()] for k in range(weeks)}
    return df[df["date"].isin(keep)]


def usd_share_series(df):
    """US dollar index futures: net speculator position as % of open interest, weekly. None if that market is not in the data."""
    names = df["Market and Exchange Names"].str.upper()
    d = df[(names.str.contains("USD INDEX") | names.str.contains("U.S. DOLLAR INDEX")) & ~names.str.contains("CONSOLIDATED")]
    if d.empty:
        return None
    g = d.groupby("date")
    return (g["net"].sum() / g["oi"].sum() * 100).tail(156)


def market_share_series(df, key):
    """Net speculator position as % of open interest, weekly, for the market whose name starts with key (None if not found)."""
    names = df["Market and Exchange Names"].str.upper()
    d = df[names.str.startswith(key.upper()) & ~names.str.contains("CONSOLIDATED")]
    if d.empty:
        return None
    g = d.groupby("date")
    return (g["net"].sum() / g["oi"].sum() * 100).tail(156)


def cot_stats(df, key, invert, against=None):
    """against="USD" (the 7 USD pairs) or a market name such as YEN_KEY (the yen crosses): the COT share, percentile and changes are
    built from the base currency AND the other side's futures, averaged: (base share - other share) / 2, so a bullish base currency
    and a bearish other currency both push the pair up."""
    names = df["Market and Exchange Names"].str.upper()
    d = df[names.str.startswith(key.upper()) & ~names.str.contains("CONSOLIDATED")]
    g = d.groupby("date")
    s, oi = g["net"].sum().tail(156), g["oi"].sum().tail(156)   # ~3 years of weekly data
    if len(s) < 20:
        return None
    net, prev = int(s.iloc[-1]), int(s.iloc[-2])
    pct = round(float((s <= net).mean() * 100))
    share_s = s / oi * 100                                # net position as % of open interest, every week
    usd_note = {}
    if against:
        u = usd_share_series(df) if against == "USD" else market_share_series(df, against)
        if u is None:
            print(f"COT: {against} futures not found, using the base market alone")
        else:
            both = pd.concat([share_s, u], axis=1, join="inner").dropna()
            if len(both) >= 20 and both.index[-1] == s.index[-1]:
                usd_note = {"foreign_share": round(float(share_s.iloc[-1]), 1),
                            ("usd_share" if against == "USD" else "jpy_share"): round(float(u.iloc[-1]), 1)}   # raw values, not flipped
                share_s = (both.iloc[:, 0] - both.iloc[:, 1]) / 2
                pct = round(float((share_s <= share_s.iloc[-1]).mean() * 100))
            else:
                print(f"COT: {against} data too short or out of date, using the base market alone")
    share = round(float(share_s.iloc[-1]), 1)
    out = {"net": net, "change": net - prev, "pct": pct, "share": share, "asof": str(s.index[-1].date()), **usd_note}
    # changes over 1 month (4 reports back) and 1 quarter (13 reports back); "sharechg" is in percentage points of open interest
    for tag, k in (("1w", 1), ("1m", 4), ("3m", 13)):
        out["sharechg_" + tag] = round(float(share_s.iloc[-1] - share_s.iloc[-1 - k]), 1)
        if tag != "1w":
            out["change_" + tag] = int(s.iloc[-1] - s.iloc[-1 - k])
            out["asof_" + tag] = str(s.index[-1 - k].date())   # the report date the change is measured from
        sd = share_s.diff(k).dropna().std()   # how big this market's usual change is over the same window
        out["z_" + tag] = round(float(out["sharechg_" + tag] / sd), 2) if sd and sd > 0 else 0.0   # today's change in units of that usual change
    weekly = share_s.diff().dropna().tail(52)   # last 52 weekly changes (1 year), for the dashboard bar chart
    out["weekly"] = [round(float(v), 1) for v in weekly]
    out["weekly_net"] = [round(float(v), 1) for v in share_s.loc[weekly.index]]   # net position (% of open interest) in those same weeks
    out["weekly_dates"] = [str(d.date()) for d in weekly.index]
    if invert:   # the futures contract is the foreign currency, so flip everything for pairs that quote USD first
        for k2 in ("net", "change", "pct", "share", "sharechg_1w", "sharechg_1m", "sharechg_3m", "change_1m", "change_3m", "z_1w", "z_1m", "z_3m"):
            out[k2] = 100 - out[k2] if k2 == "pct" else -out[k2]
        out["weekly"] = [-v for v in out["weekly"]]
        out["weekly_net"] = [-v for v in out["weekly_net"]]
    return out


def tf_state(close):
    """EMA 20/50 on one price series. Returns (True if the 20 is above the 50, closed candles since the last cross)."""
    up = close.ewm(span=20, adjust=False).mean() > close.ewm(span=50, adjust=False).mean()
    ch = np.flatnonzero(up.values[1:] != up.values[:-1])   # positions where the state flipped
    return bool(up.iloc[-1]), int(len(up) - 2 - ch[-1]) if len(ch) else int(len(up) - 1)


def tf_score(is_up, since, tf):
    """-1..1 for one timeframe: the state, with a bonus if the cross is fresh."""
    fresh = since <= FRESH_BARS[tf]
    return (1 if is_up else -1) * ((1 - FRESH_BONUS) + (FRESH_BONUS if fresh else 0))


def closed_only(close, minutes):
    """Drop the candle that is still forming."""
    if CLOSED_CANDLES_ONLY and close.index[-1] + pd.Timedelta(minutes=minutes) > pd.Timestamp.now(tz=close.index.tz):
        return close.iloc[:-1]
    return close


def extra_tf_states(ticker, h):
    """1H state (from the hourly data already downloaded) and 30-minute state. A timeframe that fails is simply left out."""
    out = {}
    try:
        out["1h"] = tf_state(closed_only(h["Close"].squeeze().dropna(), 60))
    except Exception as ex:
        print(f"1h trend skip {ticker}: {ex}")
    try:   # Yahoo only keeps about 60 days of 30-minute data, plenty for a 20/50 EMA
        m = yf.download(ticker, period="60d", interval="30m", progress=False, auto_adjust=True)
        out["30m"] = tf_state(closed_only(m["Close"].squeeze().dropna(), 30))
    except Exception as ex:
        print(f"30m trend skip {ticker}: {ex}")
    return out


def ema_stats(ticker, extra=True):
    h = yf.download(ticker, period="730d", interval="1h", progress=False, auto_adjust=True)
    if h.empty:
        return None
    close = h["Close"].squeeze().resample("4h").last().dropna()
    if CLOSED_CANDLES_ONLY and close.index[-1] + pd.Timedelta(hours=4) > pd.Timestamp.now(tz=close.index.tz):
        close = close.iloc[:-1]   # drop the unfinished 4H candle
    fast, slow = close.ewm(span=20, adjust=False).mean(), close.ewm(span=50, adjust=False).mean()
    up = fast > slow
    flips = up.ne(up.shift()).iloc[1:]
    bars_since = int(len(up) - 1 - flips[flips].index.map(up.index.get_loc).max())
    res = {"state": "bull" if up.iloc[-1] else "bear", "since": bars_since,
            "gap": round(float((fast.iloc[-1] - slow.iloc[-1]) / slow.iloc[-1] * 100), 3),
            "price": round(float(close.iloc[-1]), 5),
            "chart": [round(float(x), 5) for x in close.tail(120)],
            "ema20": [round(float(x), 5) for x in fast.tail(120)],
            "ema50": [round(float(x), 5) for x in slow.tail(120)],
            "ema200": [round(float(x), 5) for x in close.ewm(span=200, adjust=False).mean().tail(120)]}  # last 120 four-hour closes for the dashboard
    c1 = h["Close"].squeeze().dropna()   # percent change over the last 24 hours, from the latest hourly price
    prior = c1[c1.index <= c1.index[-1] - pd.Timedelta(hours=24)]
    if len(prior):
        res["chg24"] = round(float((c1.iloc[-1] / prior.iloc[-1] - 1) * 100), 2)
    if extra:   # 3-timeframe trend score, -100..100 (positive = bullish). Missing timeframes are left out and the weights re-balanced
        tfs = {"4h": (bool(up.iloc[-1]), bars_since), **extra_tf_states(ticker, h)}
        w = sum(TF_WEIGHTS[k] for k in tfs)
        res["trend_score"] = round(100 * sum(TF_WEIGHTS[k] * tf_score(u, n, k) for k, (u, n) in tfs.items()) / w)
        res["tf"] = {k: {"state": "bull" if u else "bear", "since": n} for k, (u, n) in tfs.items()}
    return res


# ---------- macro: rate differentials, real rates, data surprises ----------
# FRED series IDs (free, no key). I couldn't test them live: if one fails or stops updating,
# the script prints "rates skip" and you can swap in another ID from fred.stlouisfed.org.
# Each currency has a list of series to try in order; the first one that loads AND is recent is used (see first_fresh
# below). The OECD series on FRED sometimes stop or lag, so there are central-bank and growth-rate fallbacks.
# "rate:" means the series is already a year-on-year % change. The log prints "economy skip" for every one that fails.
RATE_IDS = {"USD": ["IR3TIB01USM156N", "DGS3MO", "FEDFUNDS"], "EUR": ["IR3TIB01EZM156N", "ECBDFR", "IRSTCI01EZM156N"],
            "GBP": ["IR3TIB01GBM156N", "IRSTCI01GBM156N"], "JPY": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],
            "AUD": ["IR3TIB01AUM156N", "IRSTCI01AUM156N"], "CAD": ["IR3TIB01CAM156N", "IRSTCI01CAM156N"],
            "CHF": ["IR3TIB01CHM156N", "IRSTCI01CHM156N"], "NZD": ["IR3TIB01NZM156N", "IRSTCI01NZM156N"]}
CPI_IDS = {"USD": ["CPIAUCSL"], "EUR": ["CP0000EZ19M086NEST", "CP0000EZ20M086NEST", "rate:CPALTT01EZM659N"],
           "GBP": ["GBRCPIALLMINMEI", "rate:CPALTT01GBM659N"], "JPY": ["JPNCPIALLMINMEI", "rate:CPALTT01JPM659N"],
           "AUD": ["AUSCPIALLQINMEI", "rate:CPALTT01AUQ659N"], "CAD": ["CANCPIALLMINMEI", "rate:CPALTT01CAM659N"],
           "CHF": ["CHECPIALLMINMEI", "rate:CPALTT01CHM659N"], "NZD": ["NZLCPIALLQINMEI", "rate:CPALTT01NZQ659N"]}
PAIRS = {"EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "AUDUSD": ("AUD", "USD"), "NZDUSD": ("NZD", "USD"),
         "USDJPY": ("USD", "JPY"), "USDCAD": ("USD", "CAD"), "USDCHF": ("USD", "CHF"),
         "EURJPY": ("EUR", "JPY"), "GBPJPY": ("GBP", "JPY"), "AUDJPY": ("AUD", "JPY"),
         "NZDJPY": ("NZD", "JPY"), "CADJPY": ("CAD", "JPY"), "CHFJPY": ("CHF", "JPY")}
YEN_KEY = "JAPANESE YEN"   # COT market used for the yen side of the yen crosses
# BIS (Bank for International Settlements) is tried LAST for every currency, after the FRED series above fail or are out of date.
# Policy rates: dataset WS_CBPOL. Inflation: dataset WS_LONG_CPI, code 771 = year-on-year % change.
BIS_AREA = {"USD": "US", "EUR": "XM", "GBP": "GB", "JPY": "JP", "AUD": "AU", "CAD": "CA", "CHF": "CH", "NZD": "NZ"}
for _c, _a in BIS_AREA.items():
    RATE_IDS[_c].append(f"bis:WS_CBPOL/M.{_a}")
    if _c not in ("USD", "EUR"):
        CPI_IDS[_c].append(f"rate:bis:WS_LONG_CPI/M.{_a}.771")
clip = lambda x: max(-1.0, min(1.0, float(x)))


def fred(sid):
    """Download one FRED series. Uses FRED's official free API when the FRED_API_KEY secret is set (cloud servers like
    GitHub Actions are often blocked on the plain CSV link with HTTP 403), and falls back to the CSV link otherwise."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        for attempt in range(3):
            try:
                r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                                 params={"series_id": sid, "api_key": key, "file_type": "json"}, timeout=30)
                r.raise_for_status()
                obs = r.json()["observations"]
                s = pd.to_numeric(pd.Series([o["value"] for o in obs]), errors="coerce")   # "." means no value
                s.index = pd.to_datetime([o["date"] for o in obs])
                return s.dropna()
            except Exception:
                if attempt == 2:
                    break   # give up on the API and try the CSV link below
                time.sleep(3 * (attempt + 1))
    for attempt in range(3):   # FRED sometimes refuses or times out; wait a moment and try again
        try:
            d = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(d.iloc[:, 0])
    return s.dropna()


def us_yields():
    """US Treasury yields (2, 5 and 10 year, daily from FRED) with changes in basis points and a recent history for the
    Yields tab. If the download fails, the last good copy saved in scanner_results.json is reused."""
    try:
        rows = []
        for sid, label in (("DGS2", "US 2-year"), ("DGS5", "US 5-year"), ("DGS10", "US 10-year")):
            ser = fred(sid)
            def chg(n):
                return round(float(ser.iloc[-1] - ser.iloc[-1 - n]) * 100, 1) if len(ser) > n else None
            rows.append({"id": sid, "label": label, "level": round(float(ser.iloc[-1]), 3),
                         "chg_1d": chg(1), "chg_1w": chg(5), "chg_1m": chg(21),
                         "history": [round(float(x), 3) for x in ser.iloc[-126:]],
                         "asof": ser.index[-1].date().isoformat()})
        return {"rows": rows, "spread_2s10s": round((rows[2]["level"] - rows[0]["level"]) * 100, 1),
                "asof": max(r["asof"] for r in rows)}
    except Exception as ex:
        print(f"yields skip: {ex}")
    try:
        old = json.load(open("scanner_results.json")).get("yields")
        if old:
            print(f"yields: using saved copy from {old.get('asof')}")
            return old
    except Exception:
        pass
    return None


def fed_dots():
    """Fed dot plot: the median projected fed funds rate at each year end (Fed Summary of Economic Projections, from FRED),
    set against today's target rate. Shows how many 0.25 point cuts or hikes the Fed's own dots point to. If the download
    fails, the last good copy saved in scanner_results.json is reused."""
    try:
        med = fred("FEDTARMD")
        try:
            cur = (float(fred("DFEDTARU").iloc[-1]) + float(fred("DFEDTARL").iloc[-1])) / 2
        except Exception:
            cur = float(fred("DFF").iloc[-1])
        try:
            hi, lo = fred("FEDTARRH"), fred("FEDTARRL")
        except Exception:
            hi = lo = None
        try:
            lr = float(fred("FEDTARMDLR").iloc[-1])
        except Exception:
            lr = None
        yr, pts = dt.date.today().year, []
        for d, v in med.items():
            if d.year >= yr:
                p = {"year": int(d.year), "median": round(float(v), 3), "cuts": round((cur - float(v)) / 0.25, 1)}
                if hi is not None and d in hi.index and d in lo.index:
                    p["high"], p["low"] = round(float(hi[d]), 3), round(float(lo[d]), 3)
                pts.append(p)
        if not pts:
            raise ValueError("no projections found")
        return {"current": round(cur, 3), "longer_run": None if lr is None else round(lr, 3), "points": pts[:4],
                "asof": dt.date.today().isoformat()}
    except Exception as ex:
        print(f"fed dots skip: {ex}")
    try:
        old = json.load(open("scanner_results.json")).get("fed_dots")
        if old:
            print(f"fed dots: using saved copy from {old.get('asof')}")
            return old
    except Exception:
        pass
    return None


# Release names in releases.csv that carry a new central bank rate, and the headline inflation rows (year on year).
# Add a word here if one of your rate rows uses a different name.
RATE_WORDS = ("interest rate decision", "policy rate", "cash rate", "overnight rate", "federal funds rate",
              "refinancing rate", "bank rate")
INFL_NAMES = ("cpi y/y", "cpi flash y/y")


def from_releases(path="releases.csv"):
    """Newest central bank rate and newest headline inflation per currency, read from the rows you already enter in releases.csv.
    Returns two dicts: {currency: (value, date)} for rates and for inflation."""
    try:
        d = pd.read_csv(path, parse_dates=["date"])
    except Exception:
        return {}, {}
    d = d.dropna(subset=["actual"]).sort_values("date")
    ind = d["indicator"].astype(str).str.lower().str.strip()
    pol = d[ind.apply(lambda x: any(w in x for w in RATE_WORDS))].groupby("currency").tail(1)
    inf = d[ind.isin(INFL_NAMES)].groupby("currency").tail(1)
    return ({r.currency: (float(r.actual), r.date) for r in pol.itertuples()},
            {r.currency: (float(r.actual), r.date) for r in inf.itertuples()})


def ccy_rates():
    """Short-term rate and real rate (rate minus CPI inflation, year on year) per currency, with freshness checks.
    Order of preference: the newest rate decision / CPI in releases.csv first, downloaded series (FRED, ECB, BIS) as the backup."""
    out = {}
    try:   # last good rates = the ones saved in the previous scanner_results.json
        saved = json.load(open("scanner_results.json")).get("rates", {})
    except Exception:
        saved = {}
    pol, rel_infl = from_releases()
    today = pd.Timestamp.today()
    for c in RATE_IDS:
        try:
            if c in pol:   # newest central bank decision you entered beats any downloaded series
                nom, asof = pol[c]
                rid, rold = "releases.csv", (today - asof).days > 100   # flagged old if no decision entered for 100+ days
            else:
                r = first_fresh(RATE_IDS[c], f"{c} rate")
                if not r:
                    raise ValueError("no recent rate series found")
                rs, _, rid, _, rold = r
                nom, asof = float(rs.iloc[-1]), rs.index[-1]
            infl = cid = cdate = None
            cold = False
            k = first_fresh(CPI_IDS[c], f"{c} inflation")
            if k:
                cs, n, cid, crate, cold = k
                infl = float(cs.iloc[-1]) if crate else float((cs.iloc[-1] / cs.iloc[-1 - n] - 1) * 100)
                cdate = cs.index[-1]
            if c in rel_infl and (infl is None or (rel_infl[c][1] - cdate).days > 30):   # releases.csv has a newer CPI reading
                infl, rdate = rel_infl[c]
                cid, cold = "releases.csv", (today - rdate).days > 90
            if infl is None:
                raise ValueError("no recent inflation series found")
            out[c] = {"nom": nom, "real": nom - infl, "infl": round(infl, 2), "asof": str(pd.Timestamp(asof).date()),
                      "rate_series": rid, "cpi_series": cid, "old": bool(rold or cold)}
        except Exception as ex:
            print(f"rates skip {c}: {ex}")
            if c in saved:   # fetch failed: reuse the last good values and mark them as old
                out[c] = dict(saved[c], old=True, cached=True)
                print(f"rates {c}: using saved values from {saved[c].get('asof')}")
    return out


TIPS_ASOF = None   # date of the real yield in use (today if just downloaded, older if reused from the saved file)


def us_real_yield():
    global TIPS_ASOF
    """US 10y TIPS real yield: latest level and change over ~20 trading days.
    If the download fails, the last good values saved in scanner_results.json are reused so the macro score for
    stock indices, gold, silver and bonds does not drop to n/a."""
    try:
        s = fred("DFII10")
        TIPS_ASOF = dt.date.today().isoformat()
        return float(s.iloc[-1]), float(s.iloc[-1] - s.iloc[-21])
    except Exception as ex:
        print(f"real yield skip: {ex}")
    try:
        t = json.load(open("scanner_results.json")).get("tips")
        if t:
            TIPS_ASOF = t.get("asof")
            print(f"real yield: using saved values from {TIPS_ASOF}")
            return float(t["level"]), float(t["chg"])
    except Exception:
        pass
    return None


US_INFLATION_WORDS = "cpi|ppi|pce|price index|hourly earnings"   # US releases in releases.csv whose name contains one of these count as inflation
INDEX_BETA = {"RTY": (1.25, 1.5)}   # (real yield, US growth) multipliers: Russell 2000 reacts more to both than other indices (1.0 = same as the rest)
IMPACT_WEIGHTS = {"high": 1.0, "medium": 0.5, "low": 1 / 6}   # how much each release counts, by the "impact" column in releases.csv. A blank or missing impact counts as high (1.0)
US_JOBS_WORDS = "non-farm|payroll|unemployment|jolts|employment change|adp"   # US releases whose name contains one of these count as jobs data
JOBS_SHARE = 0.5   # share of the US growth score that comes from jobs releases; the rest comes from all other growth releases (0.5 = half and half)
INFL_SHARE = 0.5   # stock index score = US growth surprise minus this share of the US inflation surprise


def surprises(path="releases.csv"):
    """Score data releases per currency, -1..1. Needs releases.csv (see template):
    date,currency,indicator,actual,forecast,direction,impact   (direction: 1 if higher is bullish, -1 if bearish; impact: high, medium or low)
    Each release gets a score from -1 to +1: the miss (actual - forecast) in units of that indicator's typical miss,
    capped so one big miss cannot dominate. LATEST ONLY: for each currency and indicator only the most recent release
    counts (a new unemployment rate replaces the old one, a new CPI replaces the old CPI) and nothing fades or expires.
    A high-impact release counts fully; medium counts half as much and low one sixth as much (see IMPACT_WEIGHTS). A currency's score is the
    weighted average of those latest releases, pulled toward 0 when there are only a few of them."""
    try:
        d = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        return {}
    if d.empty:
        return {}
    for col in ("actual", "forecast", "direction"):   # releases.csv can hold numbers as text; force them to real numbers (unreadable ones become blank)
        d[col] = pd.to_numeric(d[col].astype(str).str.replace(",", "").str.replace("%", "").str.strip(), errors="coerce")
    d = d.dropna(subset=["actual", "forecast", "direction"])   # skip rows that are still unusable
    if d.empty:
        return {}
    # one name for every central bank rate row, so a new decision replaces the old one whatever it is called
    is_rate = d["indicator"].astype(str).str.lower().apply(lambda x: any(w in x for w in RATE_WORDS))
    d.loc[is_rate, "indicator"] = "Interest Rate Decision"
    d["err"] = d["actual"] - d["forecast"]
    sd = d.groupby("indicator")["err"].transform(lambda s: s.std() if len(s) >= 4 else float("nan"))
    scale = sd.fillna(d["forecast"].abs() * 0.1).clip(lower=0.2)   # typical miss; 10% of the forecast until an indicator has 4+ entries
    d["pts"] = (d["direction"] * d["err"] / scale).clip(-1, 1)
    if "impact" in d.columns:   # high counts fully, medium counts half and low one sixth; blank or unknown impact counts as high
        d["w"] = d["impact"].astype(str).str.strip().str.lower().map(IMPACT_WEIGHTS).fillna(1.0)
    else:
        d["w"] = 1.0
    d["wpts"] = d["pts"] * d["w"]
    d = d.sort_values("date").groupby(["currency", "indicator"]).tail(1)   # keep only the newest release of each indicator
    out = {c: clip(g["wpts"].sum() / (g["w"].sum() + 2)) for c, g in d.groupby("currency")}
    # US data split in two for the stock indices: growth/jobs releases and inflation releases (hot inflation is bad for stocks)
    usd = d[d["currency"] == "USD"]
    name = usd["indicator"].str.lower()
    infl = usd[name.str.contains(US_INFLATION_WORDS)]
    grow = usd[~name.str.contains(US_INFLATION_WORDS) & ~name.str.contains("interest rate")]
    if len(grow):
        jn = grow["indicator"].str.lower().str.contains(US_JOBS_WORDS)
        jobs, other = grow[jn], grow[~jn]
        avg = lambda g: g["wpts"].sum() / (g["w"].sum() + 2)   # same pull toward 0 as before when there are few releases
        if len(jobs) and len(other):   # jobs and the other growth releases each get their fixed share
            out["USD_growth"] = clip(JOBS_SHARE * avg(jobs) + (1 - JOBS_SHARE) * avg(other))
        else:
            out["USD_growth"] = clip(avg(grow))
    if len(infl):
        out["USD_infl"] = clip(infl["wpts"].sum() / (infl["w"].sum() + 2))
    return out


# ---------- economy scorecard: growth, jobs and data surprises per currency ----------
# Each input has a list of FRED series to try in order. The first one that loads AND is up to date is used, so a
# dead or renamed series just falls through to the next. The OECD "MEI" series (e.g. euro area unemployment, industrial
# production) stopped updating on FRED, which is why the first version showed so many gaps. Growth is now real GDP.
# Not every ID below is confirmed live: the log prints "economy skip" for every one that fails.
ECON = {
    "USD": {"growth": ["GDPC1"], "jobs": ["UNRATE"]},
    "EUR": {"growth": ["CLVMNACSCAB1GQEA19", "CLVMNACSCAB1GQEA20", "NGDPRSAXDCEZQ"],
            "jobs": ["ecb:LFSI/M.I9.S.UNEHRT.TOTAL0.15_74.T", "LRHUTTTTEA20M156S"]},
    "GBP": {"growth": ["NGDPRSAXDCGBQ", "CLVMNACSCAB1GQUK"], "jobs": ["LRHUTTTTGBM156S", "LRUNTTTTGBM156S"]},
    "JPY": {"growth": ["NGDPRSAXDCJPQ", "JPNRGDPEXP"], "jobs": ["LRHUTTTTJPM156S", "LRUNTTTTJPM156S"]},
    "AUD": {"growth": ["NGDPRSAXDCAUQ"], "jobs": ["LRHUTTTTAUM156S", "LRUNTTTTAUM156S"]},
    "CAD": {"growth": ["NGDPRSAXDCCAQ"], "jobs": ["LRUNTTTTCAM156S", "LRHUTTTTCAM156S"]},
    "CHF": {"growth": ["NGDPRSAXDCCHQ", "CLVMNACSCAB1GQCH"], "jobs": ["LRUN74TTCHQ156S", "LRUN74TTCHQ156N", "LRUNTTTTCHQ156S", "LRHUTTTTCHQ156S", "LRHUTTTTCHM156S"]},
    "NZD": {"growth": ["NGDPRSAXDCNZQ", "rate:NZLGDPRQPSMEI"], "jobs": ["LRHUTTTTNZQ156S", "LRUNTTTTNZQ156S"]},
}
# Prefixes: "ecb:" loads from the European Central Bank's free data API instead of FRED (the FRED euro area unemployment
# series is frozen). "rate:" marks a series that is already a year-on-year growth rate, not an index level.
ECON_W = {"growth": 0.35, "jobs": 0.35, "momentum": 0.3, "surprise": 0.2}   # weights, re-balanced over whatever is available
ECON_RELEASES_FIRST = True   # True: a currency with releases in releases.csv (latest release of each indicator) is scored from those alone; FRED growth/jobs/momentum
                             #       stays in the background and is used for any currency with no recent releases.
                             # False: always blend FRED growth, jobs and momentum with releases.csv.


def ecb(path):
    d = pd.read_csv(f"https://data-api.ecb.europa.eu/service/data/{path}?format=csvdata")
    s = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    s.index = pd.to_datetime(d["TIME_PERIOD"])
    return s.dropna()


def bis(path):
    r = requests.get(f"https://stats.bis.org/api/v1/data/{path}", params={"format": "csv", "startPeriod": "2023-01"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    s = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    s.index = pd.to_datetime(d["TIME_PERIOD"])
    return s.dropna().sort_index()


def first_fresh(ids, label):
    """Return (series, points per year, id, is_rate, old) for the first series that loads and isn't out of date."""
    for sid in ids:
        try:
            rate = sid.startswith("rate:")
            name = sid.split(":", 1)[1] if rate else sid
            s = bis(name[4:]) if name.startswith("bis:") else ecb(name[4:]) if name.startswith("ecb:") else fred(name)
            gap = s.index.to_series().diff().dt.days.median()
            n = 4 if gap > 60 else 12   # quarterly or monthly
            age = (pd.Timestamp.today() - s.index[-1]).days   # dates are period starts, so quarterly data looks older
            if age > (240 if name.startswith("bis:") else 420 if n == 4 else 150):   # BIS inflation can lag a few months (e.g. Australia)
                raise ValueError(f"last data {s.index[-1].date()}, out of date")
            return s, n, name, rate, age > (250 if n == 4 else 100)
        except Exception as ex:
            print(f"economy skip {label} {sid}: {ex}")
    return None


def economy(surp):
    """Per currency: growth, jobs and surprise scores (-1..1) and an overall score -100..100."""
    out = {}
    for c, ids in ECON.items():
        if ECON_RELEASES_FIRST and c in surp:   # releases take over: recent releases against forecast, -1..1 scaled to -100..100
            out[c] = {"surprise": {"score": round(float(surp[c]), 2)}, "n": 1, "score": round(100 * float(surp[c])), "source": "releases"}
            continue
        comp, mom, mom_scores = {}, {}, []
        r = first_fresh(ids["growth"], f"{c} growth")
        if r:
            s, n, sid, rate, old = r
            g = float(s.iloc[-1]) if rate else float((s.iloc[-1] / s.iloc[-1 - n] - 1) * 100)
            comp["growth"] = {"value": round(g, 2), "score": round(clip(g / 3), 2), "asof": str(s.index[-1].date()),
                              "series": sid, "old": old}
            prev = float(s.iloc[-2]) if rate else float((s.iloc[-2] / s.iloc[-2 - n] - 1) * 100)
            accel = round(g - prev, 2)   # is growth speeding up or slowing down versus the previous reading?
            mom["growth_accel"] = accel
            mom_scores.append(clip(accel / 1.0))
        r = first_fresh(ids["jobs"], f"{c} jobs")
        if r:
            s, n, sid, rate, old = r
            u, chg = float(s.iloc[-1]), float(s.iloc[-1] - s.iloc[-1 - n])
            comp["jobs"] = {"value": round(u, 1), "change": round(chg, 2), "score": round(clip(-chg), 2),
                            "asof": str(s.index[-1].date()), "series": sid, "old": old}
            k = 3 if n == 12 else 1   # latest 3 months (monthly data) or latest quarter
            recent = round(u - float(s.iloc[-1 - k]), 2)
            mom["jobs_recent"] = recent
            mom_scores.append(clip(-recent / 0.5))
        if mom_scores:   # automatic stand-in for data surprises: is the economy improving or worsening lately?
            comp["momentum"] = {**mom, "score": round(sum(mom_scores) / len(mom_scores), 2)}
        if c in surp:
            comp["surprise"] = {"score": round(float(surp[c]), 2)}
        tw = sum(ECON_W[k] for k in comp)
        out[c] = {**comp, "n": len(comp), "source": "FRED",
                  "score": round(100 * sum(ECON_W[k] * v["score"] for k, v in comp.items()) / tw) if tw else None}
    return out


def macro(sym, rates, surp, tips, econ=None):
    """Macro score -100..100 (positive = bullish for the instrument)."""
    if sym in PAIRS:
        b, q = PAIRS[sym]
        if b not in rates or q not in rates:
            return None
        rd, rr = rates[b]["nom"] - rates[q]["nom"], rates[b]["real"] - rates[q]["real"]
        eb, eq = [((econ or {}).get(c) or {}).get("score") for c in (b, q)]
        if eb is not None and eq is not None:
            # economy score (growth, jobs, momentum and release surprises) difference, tied into the macro score
            ed = eb - eq
            s = 0.3 * clip(rd / 2) + 0.3 * clip(rr / 2) + 0.4 * clip(ed / 50)
            return {"macro_score": round(100 * s), "rate_diff": round(rd, 2), "real_diff": round(rr, 2), "econ_diff": round(ed)}
        s = 0.35 * clip(rd / 2) + 0.35 * clip(rr / 2) + 0.3 * clip(surp.get(b, 0) - surp.get(q, 0))
        return {"macro_score": round(100 * s), "rate_diff": round(rd, 2), "real_diff": round(rr, 2)}
    if sym == "BTC":
        return btc_macro(tips, surp)
    if sym == "CL":
        return oil_macro(surp)
    if tips is None or sym == "HG":
        return None
    level, chg = tips
    us = surp.get("USD", 0)
    if sym in ("XAUUSD", "XAGUSD"):   # gold likes falling and low real yields, and a weak dollar
        s = 0.5 * clip(-chg / 0.3) + 0.3 * clip(-level / 2) + 0.2 * clip(-us)
    elif sym == "ZN":     # bond prices rise when real yields fall and US data softens
        s = 0.6 * clip(-chg / 0.3) + 0.4 * clip(-us)
    else:                 # equity index futures: falling real yields and firm US growth help, hot US inflation hurts
        gr, inf = surp.get("USD_growth", us), surp.get("USD_infl", 0)
        yb, gb = INDEX_BETA.get(sym, (1.0, 1.0))
        s = 0.6 * clip(yb * -chg / 0.3) + 0.4 * clip(gb * gr - INFL_SHARE * inf)
        return {"macro_score": round(100 * s), "note": f"US real 10y {level:.2f}%, {chg:+.2f} in 20d. US growth data {gr:+.2f}, inflation data {inf:+.2f}"}
    return {"macro_score": round(100 * s), "note": f"US real 10y {level:.2f}%, {chg:+.2f} in 20d"}


def oil_macro(surp):
    """Oil macro score -100..100: EIA inventory surprise (rows with currency OIL in releases.csv) and the US dollar."""
    parts, notes = [], []   # (weight, value -1..1)
    if "OIL" in surp:
        inv = clip(2 * surp["OIL"])
        parts.append((0.6, inv))
        notes.append(f"inventory surprise {inv:+.2f}")
    try:   # weaker broad dollar is bullish for oil
        d = fred("DTWEXBGS")
        chg = float((d.iloc[-1] / d.iloc[-21] - 1) * 100)
        parts.append((0.4, clip(-chg / 1.5)))
        notes.append(f"dollar {chg:+.1f}% in 20d")
    except Exception as ex:
        print(f"oil dollar skip: {ex}")
    if not parts:
        return None
    return {"macro_score": round(100 * sum(w * v for w, v in parts) / sum(w for w, _ in parts)), "note": "Oil: " + ", ".join(notes)}


def btc_macro(tips, surp):
    """Bitcoin macro score -100..100 (positive = bullish). Bitcoin has no data releases of its own, so it is scored from the
    conditions it tends to follow: real yields, the dollar, liquidity and risk appetite, plus a small share for US data surprises.
    Each input is -1..1. An input that fails to load is left out and the weights are re-balanced over the rest."""
    W = {"real": 0.25, "dollar": 0.25, "liquidity": 0.20, "risk": 0.20, "data": 0.10}   # starting guesses, worth testing
    parts, notes = {}, []
    if tips:   # falling real yields are bullish
        parts["real"] = clip(-tips[1] / 0.3)
        notes.append(f"real 10y {tips[1]:+.2f} in 20d")
    try:   # weaker broad dollar is bullish
        s = fred("DTWEXBGS")
        chg = float((s.iloc[-1] / s.iloc[-21] - 1) * 100)
        parts["dollar"] = clip(-chg / 1.5)
        notes.append(f"dollar {chg:+.1f}% in 20d")
    except Exception as ex:
        print(f"btc dollar skip: {ex}")
    liq = []   # growing Fed balance sheet (13 weeks) and growing M2 money supply (12 months) are bullish
    try:
        w = fred("WALCL")
        wchg = float((w.iloc[-1] / w.iloc[-14] - 1) * 100)
        liq.append(clip(wchg / 1.0))
        notes.append(f"Fed balance sheet {wchg:+.1f}% in 13w")
    except Exception as ex:
        print(f"btc Fed balance sheet skip: {ex}")
    try:
        m = fred("M2SL")
        yoy = float((m.iloc[-1] / m.iloc[-13] - 1) * 100)
        liq.append(clip((yoy - 4) / 4))
        notes.append(f"M2 {yoy:+.1f}% y/y")
    except Exception as ex:
        print(f"btc M2 skip: {ex}")
    if liq:
        parts["liquidity"] = sum(liq) / len(liq)
    risk = []   # falling VIX and the Nasdaq above its 50-day average are bullish
    try:
        v = yf.download("^VIX", period="3mo", interval="1d", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
        vchg = float(v.iloc[-1] / v.iloc[-21] - 1)
        risk.append(clip(-vchg / 0.25))
        notes.append(f"VIX {v.iloc[-1]:.1f}")
    except Exception as ex:
        print(f"btc VIX skip: {ex}")
    try:
        n = yf.download("^IXIC", period="1y", interval="1d", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
        risk.append(1.0 if n.iloc[-1] > n.rolling(50).mean().iloc[-1] else -1.0)
    except Exception as ex:
        print(f"btc Nasdaq skip: {ex}")
    if risk:
        parts["risk"] = sum(risk) / len(risk)
    gr = surp.get("USD_growth")
    if gr is not None:   # firm US growth helps, hot US inflation hurts (same idea as the stock indices)
        parts["data"] = clip(gr - INFL_SHARE * surp.get("USD_infl", 0))
    if not parts:
        return None
    tw = sum(W[k] for k in parts)
    return {"macro_score": round(100 * sum(W[k] * v for k, v in parts.items()) / tw), "note": "; ".join(notes)}


# ---------- currency strength (counts toward the forex pair score, see W_STRENGTH) ----------
STRENGTH_ORDER = ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"]   # standard quoting order


def currency_strength():
    """Average price change of each currency against the other 7 (all 28 crosses), over 24 hours and 5 days."""
    pairs = [(a, b) for i, a in enumerate(STRENGTH_ORDER) for b in STRENGTH_ORDER[i + 1:]]
    tick = [f"{a}{b}=X" for a, b in pairs]
    px = yf.download(tick, period="30d", interval="1h", progress=False, auto_adjust=True)["Close"]
    px = px.resample("4h").last().dropna(how="all").ffill()
    if CLOSED_CANDLES_ONLY and px.index[-1] + pd.Timedelta(hours=4) > pd.Timestamp.now(tz=px.index.tz):
        px = px.iloc[:-1]   # drop the unfinished 4H candle
    out = {}
    for name, n in (("d1", 6), ("d5", 30)):      # 6 four-hour bars = 24h, 30 bars = about 5 trading days
        s = dict.fromkeys(STRENGTH_ORDER, 0.0)
        for (a, b), t in zip(pairs, tick):
            if t not in px:
                continue
            r = float(px[t].iloc[-1] / px[t].iloc[-1 - n] - 1) * 100
            if r == r:                            # skip missing data
                s[a] += r / 7
                s[b] -= r / 7
        out[name] = {c: round(v, 3) for c, v in s.items()}
    return out


def strength_gap(sym, st):
    """Places between the two currencies in the 24h ranking (positive: first currency ranks higher)."""
    if sym not in PAIRS or not st:
        return {}
    b, q = PAIRS[sym]
    rank = sorted(st["d1"], key=st["d1"].get, reverse=True)
    return {"strength_gap": rank.index(q) - rank.index(b)}


# Strength for indices and metals: there is no currency basket to rank, so each market is ranked against its peers by its 24-hour change.
# The strongest peer counts as "strength up", the weakest as "strength down", the ones in between as neutral. It feeds the same
# strength slot of the score (W_STRENGTH) as the forex pairs. Remove a symbol from a list if you do not want it ranked.
STRENGTH_GROUPS = {"Indices": ["ES", "NQ", "YM", "RTY"], "Metals": ["XAUUSD", "XAGUSD", "HG"]}


def group_strength(rows):
    """Adds strength_gap (+4 strongest, -4 weakest, 0 in between: the same scale the score already reads for forex), strength_rank
    (for example "1 of 4") and strength_group to each market in STRENGTH_GROUPS, using the 24-hour change already measured per market."""
    by = {r["symbol"]: r for r in rows}
    for name, members in STRENGTH_GROUPS.items():
        got = sorted([m for m in members if m in by and by[m].get("chg24") is not None], key=lambda m: by[m]["chg24"], reverse=True)
        n = len(got)
        if n < 2:
            continue
        for p, m in enumerate(got):
            pos = (n - 1 - 2 * p) / (n - 1)   # +1 for the strongest, -1 for the weakest
            by[m]["strength_gap"] = 4 if pos >= 0.5 else -4 if pos <= -0.5 else 0
            by[m]["strength_rank"] = f"{p + 1} of {n}"
            by[m]["strength_group"] = name


# ---------- DXY (US dollar index) scorecard: shown as its own row, never counted in any pair's score ----------
# Macro for the dollar is built from the macro scores the scanner already worked out for the dollar's biggest partners
# (euro, yen, pound, Canadian dollar, Swiss franc), using their weights in the real index. A pair where the dollar is the
# second currency (EURUSD, GBPUSD) is flipped, because a bullish EURUSD is a bearish dollar. Sweden (about 4%) is not in the scanner.
DXY_BASKET = {"EURUSD": (0.576, -1), "USDJPY": (0.136, 1), "GBPUSD": (0.119, -1), "USDCAD": (0.091, 1), "USDCHF": (0.036, 1)}
DXY_COT_KEYS = ("USD INDEX", "U.S. DOLLAR INDEX")   # market-name starts to look for in the COT data


def dxy_row(cot_df, rows, st):
    """One scanner row for the dollar index with the same fields as every other row (trend on 3 timeframes, COT, macro, strength).
    Returns None if the price or the COT data is missing. Call it after the pair rows and the strength have been built."""
    e = ema_stats("DX-Y.NYB")
    if not e:
        return None
    c = None
    for key in DXY_COT_KEYS:
        c = cot_stats(cot_df, key, False)
        if c:
            break
    if not c:
        print("dxy: US dollar index futures not found in the COT data, row skipped")
        return None
    row = {"symbol": "DXY", "market": "Forex", **e, **{"cot_" + k: v for k, v in c.items()}}
    by = {r["symbol"]: r for r in rows}
    num = den = 0.0
    for sym, (w, sg) in DXY_BASKET.items():
        m = (by.get(sym) or {}).get("macro_score")
        if m is not None:
            num, den = num + w * sg * m, den + w
    if den:
        row["macro_score"] = round(num / den)
        row["note"] = f"Dollar macro from {round(100 * den)}% of the index basket (EUR, JPY, GBP, CAD, CHF)"
    if st and "USD" in st.get("d1", {}):   # USD place in the 24-hour currency ranking, on the same +4 / 0 / -4 scale as the other rows
        p = sorted(st["d1"], key=st["d1"].get, reverse=True).index("USD")
        pos = (len(st["d1"]) - 1 - 2 * p) / (len(st["d1"]) - 1)
        row["strength_gap"] = 4 if pos >= 0.5 else -4 if pos <= -0.5 else 0
        row["strength_rank"] = f"{p + 1} of {len(st['d1'])}"
        row["strength_group"] = "Currencies"
    return row


# ---------- scan log: saves every instrument's scores once per 4-hour candle so they can be backtested later ----------
LOG_FILE = "scan_log.csv"
LOG_COLS = ["slot", "symbol", "market", "price", "state", "since", "gap", "cot_pct", "cot_share", "cot_z_1m", "cot_z_3m",
            "macro_score", "rate_diff", "real_diff", "econ_diff", "strength_gap",
            "base_release", "quote_release", "usd_release", "usd_growth", "usd_infl",
            "trend_score", "state_1h", "since_1h", "state_30m", "since_30m",
            "trend_part", "cot_part", "macro_part", "strength_part", "total_score"]


def log_scan(rows, surp):
    """Append one line per instrument to scan_log.csv, once per 4-hour slot (the 30-minute scans in between are skipped)."""
    try:
        slot = pd.Timestamp.utcnow().floor("4h").strftime("%Y-%m-%d %H:%M")
        old = pd.read_csv(LOG_FILE) if os.path.exists(LOG_FILE) else None
        if old is not None and slot in set(old["slot"].astype(str)):
            return
        out = []
        for r in rows:
            b, q = PAIRS.get(r["symbol"], (None, None))
            tf = r.get("tf") or {}
            line = {"slot": slot, "symbol": r["symbol"], "market": r["market"], "price": r.get("price"),
                    "state": r.get("state"), "since": r.get("since"), "gap": r.get("gap"),
                    "cot_pct": r.get("cot_pct"), "cot_share": r.get("cot_share"),
                    "cot_z_1m": r.get("cot_z_1m"), "cot_z_3m": r.get("cot_z_3m"),
                    "macro_score": r.get("macro_score"), "rate_diff": r.get("rate_diff"),
                    "real_diff": r.get("real_diff"), "econ_diff": r.get("econ_diff"),
                    "strength_gap": r.get("strength_gap"),
                    "base_release": surp.get(b) if b else None, "quote_release": surp.get(q) if q else None,
                    "usd_release": surp.get("USD"), "usd_growth": surp.get("USD_growth"), "usd_infl": surp.get("USD_infl"),
                    "trend_score": r.get("trend_score"),
                    "state_1h": (tf.get("1h") or {}).get("state"), "since_1h": (tf.get("1h") or {}).get("since"),
                    "state_30m": (tf.get("30m") or {}).get("state"), "since_30m": (tf.get("30m") or {}).get("since")}
            try:   # the four sub-scores (-1 to +1) and the total, so other weightings can be tested on the same data
                tr, cs, md, sd = score_parts(r)
                line.update({"trend_part": tr, "cot_part": round(float(cs), 4), "macro_part": md,
                             "strength_part": sd, "total_score": round(float(overall(r)), 1)})
            except Exception as ex:
                print(f"score log skip {r['symbol']}: {ex}")
            out.append(line)
        if out:
            if old is not None and list(old.columns) != LOG_COLS:   # new columns were added: rewrite the old rows with blanks in them
                old.reindex(columns=LOG_COLS).to_csv(LOG_FILE, index=False)
            pd.DataFrame(out, columns=LOG_COLS).to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
            print(f"{len(out)} lines added to {LOG_FILE} (slot {slot})")
    except Exception as ex:
        print(f"log skip: {ex}")


# ---------- phone alerts (ntfy): the same overall score and Long / Short / Strong labels as the dashboard ----------
ALERT_STATE = "alert_state.json"   # remembers each instrument's last label so you are only alerted when it changes
ALERT_COOLDOWN_H = 4               # at most one alert per instrument in this many hours (stops buzzing when a score hovers near a line)
W_TREND, W_MACRO, W_STRENGTH, W_COT = 40, 30, 15, 15           # must match the dashboard (index.html)
MACRO_W_LOW = {"BTC": 15}                                       # Bitcoin's macro counts for less
COT_W_LOW, COT_LOW = 7.5, {"XAUUSD", "ES", "NQ", "YM", "RTY"}   # gold and stock indices: COT counts for less
STRONG_AT, NORMAL_AT = 80, 55                                   # score needed for "Strong" and for plain "Long" / "Short"
COT_T, COT_N, MACRO_M = (40, 60), 3, 25
sgn = lambda x: int(x > 0) - int(x < 0)


def _cdir(r):
    sh = r.get("cot_share")
    s = sh if sh is not None else (99 if r["cot_pct"] >= COT_T[1] else -99 if r["cot_pct"] <= COT_T[0] else 0)
    return 1 if s >= COT_N else -1 if s <= -COT_N else 0


def _cmom(r):
    if r.get("cot_z_1m") is None:
        return None
    s, z = 0.0, []
    for tag, w in (("1w", .2), ("1m", .4), ("3m", .4)):
        v = r.get("cot_z_" + tag)
        if v is None:
            continue
        s += w * max(-1, min(1, v / 2))
        z.append(v)
    agree = all(v > 0 for v in z) or all(v < 0 for v in z)
    return s if agree else s * .5


def _cscore(r):
    m = _cmom(r)
    if m is None:
        return _cdir(r)
    p, sh = (r["cot_pct"] - 50) / 50, r.get("cot_share")
    pos = p if sh is None else .5 * np.tanh(sh / 15) + .5 * p
    h = 1 if r["cot_pct"] >= 90 else -1 if r["cot_pct"] <= 10 else 0
    crowd = 0 if (h and sh is not None and sgn(sh) != h) else h
    s = .6 * pos + .4 * m
    if crowd and s * crowd > 0:
        s *= .7
    return max(-1, min(1, s))


def score_parts(r):
    """Trend, COT, macro and strength sub-scores, each -1..1 (None if that part is unavailable)."""
    tr = r["trend_score"] / 100 if r.get("trend_score") is not None else (1 if r["state"] == "bull" else -1)
    md = sd = None
    if r.get("macro_score") is not None:
        md = 1 if r["macro_score"] >= MACRO_M else -1 if r["macro_score"] <= -MACRO_M else 0
    if r.get("strength_gap") is not None:
        sd = 1 if r["strength_gap"] >= 4 else -1 if r["strength_gap"] <= -4 else 0
    return tr, _cscore(r), md, sd


def overall(r):
    """Overall score, -100..100, the same sum as score() in the dashboard."""
    tr, cs, md, sd = score_parts(r)
    cw = COT_W_LOW if r["symbol"] in COT_LOW else W_COT
    w, s = W_TREND + cw, W_TREND * tr + cw * cs
    if md is not None:
        mw = MACRO_W_LOW.get(r["symbol"], W_MACRO)
        w, s = w + mw, s + mw * md
    if sd is not None:
        w, s = w + W_STRENGTH, s + W_STRENGTH * sd
    return 100 * s / w


def alert_level(r):
    """+2 Long, +3 Strong long, -2 Short, -3 Strong short, 0 for Mixed or Weak (same labels as the dashboard)."""
    sc, t = overall(r), (1 if r["state"] == "bull" else -1)
    if sc == 0 or (sc > 0) != (t > 0):
        return 0, sc
    a, few = abs(sc), r.get("macro_score") is None and r.get("strength_gap") is None
    n = 3 if (a >= STRONG_AT and not few) else 2 if a >= NORMAL_AT else 1
    return (t * n if n >= 2 else 0), sc


def send_alerts(rows):
    """Send a phone notification when an instrument's label moves up to Long / Short / Strong. The topic name is read from the
    NTFY_TOPIC secret (never written in this file). The very first run only saves the current labels and sends nothing."""
    topic = os.environ.get("NTFY_TOPIC")
    try:
        old = json.load(open(ALERT_STATE))
        first = False
    except Exception:
        old, first = {}, True
    new, now = {}, dt.datetime.utcnow()
    for r in rows:
        try:
            lvl, sc = alert_level(r)
        except Exception as ex:
            print(f"alert skip {r.get('symbol')}: {ex}")
            continue
        prev = old.get(r["symbol"], {})
        last = prev.get("alerted")
        new[r["symbol"]] = {"level": lvl, "alerted": last}
        went_up = lvl != 0 and (abs(lvl) > abs(prev.get("level", 0)) or sgn(lvl) != sgn(prev.get("level", 0)))
        cooled = not last or (now - dt.datetime.fromisoformat(last)).total_seconds() > ALERT_COOLDOWN_H * 3600
        if first or not went_up or not cooled or not topic:
            continue
        label = ("STRONG " if abs(lvl) == 3 else "") + ("LONG" if lvl > 0 else "SHORT")
        crosses = []
        if r.get("since") is not None and r["since"] <= FRESH_BARS["4h"]:
            crosses.append(f"4H cross {r['since']} bars ago")
        for k, v in (r.get("tf") or {}).items():
            if k != "4h" and v["since"] <= FRESH_BARS[k]:
                crosses.append(f"{k.upper()} cross {v['since']} bars ago")
        body = f"{r['symbol']} score {round(sc):+d}" + (f", {', '.join(crosses)}" if crosses else "")
        try:
            requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=15,
                          headers={"Title": f"{r['symbol']} {label}", "Tags": "chart_with_upwards_trend" if lvl > 0 else "chart_with_downwards_trend"})
            new[r["symbol"]]["alerted"] = now.isoformat(timespec="seconds")
            print(f"alert sent: {r['symbol']} {label}")
        except Exception as ex:
            print(f"alert send failed {r['symbol']}: {ex}")
    json.dump(new, open(ALERT_STATE, "w"), indent=1)


def main():
    cot_df, rows = load_cot(), []
    rates, surp, tips = ccy_rates(), surprises(), us_real_yield()
    fed = fed_dots()
    yields = us_yields()
    try:
        econ = economy(surp)
    except Exception as ex:
        print(f"economy skip: {ex}")
        econ = {}
    try:
        st = currency_strength()
    except Exception as ex:
        print(f"strength skip: {ex}")
        st = {}
    for sym, (mkt, tick, key, inv) in WATCH.items():
        try:
            e, c = ema_stats(tick), cot_stats(cot_df, key, inv, against=None if sym not in PAIRS else "USD" if "USD" in PAIRS[sym] else YEN_KEY)
            if e and c:
                rows.append({"symbol": sym, "market": mkt, **e, **{"cot_" + k: v for k, v in c.items()},
                             **(macro(sym, rates, surp, tips, econ) or {}), **strength_gap(sym, st)})
        except Exception as ex:
            print(f"skip {sym}: {ex}")
    try:
        group_strength(rows)
    except Exception as ex:
        print(f"group strength skip: {ex}")
    dxy = None
    try:   # DXY scorecard row (display only: it is not part of any pair's score)
        d = dxy_row(cot_df, rows, st)
        if d:
            rows.append(d)
            dxy = {k: d[k] for k in ("state", "since", "gap", "price")}
    except Exception as ex:
        print(f"dxy row skip: {ex}")
    if dxy is None:   # scorecard not possible: fall back to the plain 4H 20/50 EMA check
        try:
            dx = ema_stats("DX-Y.NYB", extra=False)
            dxy = {k: dx[k] for k in ("state", "since", "gap", "price")} if dx else None
        except Exception as ex:
            print(f"dxy skip: {ex}")
    out = {"generated": dt.datetime.utcnow().isoformat(timespec="minutes") + "Z",
           "thresholds": [SHORT_PCT, LONG_PCT], "closed_only": CLOSED_CANDLES_ONLY, "cot_neutral": COT_NEUTRAL, "strength": st, "dxy": dxy, "economy": econ, "fed_dots": fed, "yields": yields, "tips": ({"level": tips[0], "chg": tips[1], "asof": TIPS_ASOF} if tips else None), "rates": {c: dict(d, real=round(d["real"], 2)) for c, d in rates.items()}, "rows": rows}
    json.dump(out, open("scanner_results.json", "w"), indent=1)
    log_scan(rows, surp)
    send_alerts(rows)
    print(f"{len(rows)} instruments written to scanner_results.json")


if __name__ == "__main__":
    main()
