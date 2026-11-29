"""Backtest of the TREND, STRENGTH and MACRO pieces of the scanner score.   Run:  python signals_backtest.py
Needs the same packages as the scanner and an internet connection. Put it in the same folder as scanner.py.
Writes signals_backtest_details.csv and prints three sections:

 1. TREND     4H 20/50 EMA direction on every 4H bar (about 2 years of data, all instruments).
              Also split by how long ago the cross happened, because the dashboard treats old and fresh crosses the same.
 2. STRENGTH  forex pairs only. The 24h currency-strength gap rule from the dashboard (gap of 4+ places = +1 / -1).
 3. MACRO     daily data, many years. (a) forex: interest-rate difference and real-rate difference only,
              (b) gold, silver, bonds, indices: change in the US 10-year real yield.
              NOT testable: the economy score and releases.csv surprises (no history is stored), so macro here is a partial test.

How to read the tables:
  hit_%     how often price moved the way the signal said
  chance_%  the hit rate you would get by luck, given how many calls were long and how many were short and how often each
            instrument went up in that sample. Markets that drift up flatter a mostly-long signal, so compare hit_% with chance_%.
  edge_%    hit_% minus chance_%. Above about +2 on a big sample is interesting; near 0 means no information.
  avg_%     average price move in the signal's direction, in percent, before costs
If a pair's signal points the same way for the whole sample (all long or all short), hit_% equals chance_% by construction and
edge_% shows 0.0: that signal is only a bet on drift, so judge it by avg_% and by whether the calls flip direction at all.
Overlapping windows make neighbouring observations look like separate evidence when they are not, so only trust clear,
repeated results across several horizons."""
import sys, time, datetime as dt
import numpy as np, pandas as pd
try:
    import scanner as sc
except ImportError:
    import scanner_18 as sc

BARS = {"1d": 6, "5d": 30, "10d": 60}          # horizons for the 4H tests, in 4-hour bars
DAYS = {"1m": 20, "3m": 60}                     # horizons for the daily macro tests, in trading days
STRENGTH_GAP = 4                                # same rule as the dashboard
MACRO_AT = 25                                   # same rule as the dashboard (macro score beyond +/-25 counts)
RATE_LAG, CPI_LAG = 30, 45                      # days after the period start before a monthly figure is assumed published
clip = lambda x: np.clip(x, -1, 1)


# ---------- helpers ----------
def forward(close, h):
    """Percent change from each close to the close h steps later (no overlap with the past, uses only later data)."""
    return (close.shift(-h) / close - 1) * 100


def stats(g):
    """One summary row for a set of signals (+1 / -1 / 0) and forward returns. g needs columns: symbol, sig, ret."""
    x = g[["symbol", "sig", "ret"]].dropna()
    x = x[x.sig != 0]
    if len(x) < 30:
        return {"calls": len(x), "hit_%": np.nan, "chance_%": np.nan, "edge_%": np.nan, "avg_%": np.nan, "long_%": np.nan}
    d = np.sign(x.sig) * x.ret
    up = x.groupby("symbol")["ret"].transform(lambda v: (v > 0).mean())      # how often this instrument rose in the sample
    hit = (d > 0).mean() * 100
    chance = np.where(x.sig > 0, up, 1 - up).mean() * 100                      # hit rate expected by luck, instrument by instrument
    return {"calls": len(x), "hit_%": round(hit, 1), "chance_%": round(chance, 1), "edge_%": round(hit - chance, 1),
            "avg_%": round(d.mean(), 3), "long_%": round((x.sig > 0).mean() * 100)}


def table(df, group_cols):
    """Summary table per group and horizon from a long dataframe with columns: symbol, sig, horizon, ret."""
    rows = []
    for keys, g in df.groupby(group_cols + ["horizon"], sort=False, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(group_cols + ["horizon"], keys)), **stats(g)})
    return pd.DataFrame(rows)


def hourly(ticker):
    h = sc.yf.download(ticker, period="729d", interval="1h", progress=False, auto_adjust=True)
    if h.empty:
        return None
    return h["Close"].squeeze().resample("4h").last().dropna()


# ---------- 1. trend ----------
def trend_rows(sym, mkt, close):
    fast, slow = close.ewm(span=20, adjust=False).mean(), close.ewm(span=50, adjust=False).mean()
    up = fast > slow
    run = up.ne(up.shift()).cumsum()
    since = up.groupby(run).cumcount()                     # bars since the last cross
    sig = pd.Series(np.where(up, 1.0, -1.0), index=close.index)
    sig.iloc[:200] = np.nan                                # let the EMAs settle
    age = pd.cut(since, [-1, 5, 30, 10 ** 6], labels=["fresh 0-5 bars", "6-30 bars", "31+ bars"])
    out = []
    for name, h in BARS.items():
        out.append(pd.DataFrame({"symbol": sym, "market": mkt, "age": age, "sig": sig, "horizon": name, "ret": forward(close, h)}))
    return pd.concat(out).dropna(subset=["sig", "ret"])


# ---------- 2. currency strength ----------
def strength_gaps(px):
    """Same maths as the scanner: each currency's average 24h move against the other 7; gap = places between the two currencies."""
    pairs = [(a, b) for i, a in enumerate(sc.STRENGTH_ORDER) for b in sc.STRENGTH_ORDER[i + 1:]]
    r = (px / px.shift(6) - 1) * 100
    s = pd.DataFrame(0.0, index=px.index, columns=sc.STRENGTH_ORDER)
    for a, b in pairs:
        t = f"{a}{b}=X"
        if t in r:
            v = r[t].fillna(0.0)
            s[a] += v / 7
            s[b] -= v / 7
    rank = s.rank(axis=1, ascending=False, method="first")
    return rank


def strength_rows(rank, closes):
    out = []
    for sym, (b, q) in sc.PAIRS.items():
        if sym not in closes:
            continue
        c = closes[sym]
        gap = (rank[q] - rank[b]).reindex(c.index)
        sig = pd.Series(np.where(gap >= STRENGTH_GAP, 1.0, np.where(gap <= -STRENGTH_GAP, -1.0, 0.0)), index=c.index)
        for name, h in BARS.items():
            out.append(pd.DataFrame({"symbol": sym, "sig": sig, "horizon": name, "ret": forward(c, h)}))
    return pd.concat(out).dropna() if out else pd.DataFrame()


# ---------- 3. macro ----------
def daily_close(tick, start):
    d = sc.yf.download(tick, start=start, auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    return d


def stitched(ids, kind, index):
    """Daily series of 'what was known on each day' for one currency. Tries every FRED id in order; the first one with a value wins on each day."""
    out = None
    for sid in ids:
        rate = sid.startswith("rate:")
        name = sid.split(":", 1)[1] if rate else sid
        if name.startswith(("bis:", "ecb:")):
            continue                                       # only plain FRED series are used in this test
        try:
            s = sc.fred(name)
        except Exception as ex:
            print("  no data", name, ex)
            continue
        if kind == "cpi" and not rate:
            n = 4 if s.index.to_series().diff().dt.days.median() > 60 else 12
            s = (s / s.shift(n) - 1) * 100
        s = s.dropna()
        daily_series = s.index.to_series().diff().dt.days.median() <= 5
        lag = 1 if daily_series else (CPI_LAG if kind == "cpi" else RATE_LAG)
        s.index = s.index + pd.Timedelta(days=lag)
        s = s[~s.index.duplicated()].reindex(s.index.union(index)).ffill(limit=130).reindex(index)
        out = s if out is None else out.combine_first(s)
    return out


def macro_fx_rows(start):
    out = []
    for sym, (b, q) in sc.PAIRS.items():
        t = sc.WATCH[sym][1]
        try:
            c = daily_close(t, start)
        except Exception as ex:
            print("no prices", sym, ex)
            continue
        if len(c) < 300:
            continue
        nom, real = {}, {}
        for cur in (b, q):
            n, i = stitched(sc.RATE_IDS[cur], "rate", c.index), stitched(sc.CPI_IDS[cur], "cpi", c.index)
            if n is None or i is None:
                print("  macro skip", sym, "missing", cur)
                break
            nom[cur], real[cur] = n, n - i
        else:
            rd, rr = nom[b] - nom[q], real[b] - real[q]
            score = 100 * (0.5 * clip(rd / 2) + 0.5 * clip(rr / 2))
            sig = pd.Series(np.where(score >= MACRO_AT, 1.0, np.where(score <= -MACRO_AT, -1.0, 0.0)), index=c.index)
            sig[score.isna()] = np.nan
            print("  macro", sym, "signals from", sig.dropna().index.min().date() if sig.notna().any() else "-", "to", sig.dropna().index.max().date() if sig.notna().any() else "-")
            for name, h in DAYS.items():
                out.append(pd.DataFrame({"symbol": sym, "sig": sig, "horizon": name, "ret": forward(c, h)}))
    return pd.concat(out).dropna() if out else pd.DataFrame()


def macro_real_yield_rows(start):
    try:
        tips = sc.fred("DFII10")
    except Exception as ex:
        print("real yield data failed:", ex)
        return pd.DataFrame()
    out = []
    for sym in ("XAUUSD", "XAGUSD", "ZN", "ES", "NQ", "YM", "RTY"):
        try:
            c = daily_close(sc.WATCH[sym][1], start)
        except Exception as ex:
            print("no prices", sym, ex)
            continue
        lv = tips.shift(1).reindex(c.index, method="ffill")          # yesterday's level: no peeking
        chg = lv - lv.shift(20)
        if sym in ("XAUUSD", "XAGUSD"):
            s = (0.5 * clip(-chg / 0.3) + 0.3 * clip(-lv / 2)) / 0.8
        elif sym == "ZN":
            s = clip(-chg / 0.3)
        else:
            yb = sc.INDEX_BETA.get(sym, (1.0, 1.0))[0]
            s = clip(yb * -chg / 0.3)
        s = 100 * s
        sig = pd.Series(np.where(s >= MACRO_AT, 1.0, np.where(s <= -MACRO_AT, -1.0, 0.0)), index=c.index)
        sig[s.isna()] = np.nan
        for name, h in DAYS.items():
            out.append(pd.DataFrame({"symbol": sym, "sig": sig, "horizon": name, "ret": forward(c, h)}))
    return pd.concat(out).dropna() if out else pd.DataFrame()


# ---------- main ----------
def show(title, t):
    print("\n" + title)
    print(t.to_string(index=False) if len(t) else "  (no data)")


def main():
    pd.set_option("display.width", 220)
    years = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    start = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    details = []

    print("Downloading 4H data for the trend test...")
    closes, mk = {}, {}
    for sym, (mkt, tick, key, inv) in sc.WATCH.items():
        try:
            c = hourly(tick)
            if c is not None and len(c) > 400:
                closes[sym], mk[sym] = c, mkt
        except Exception as ex:
            print("no prices for", sym, ex)
    tr = pd.concat([trend_rows(s, mk[s], c) for s, c in closes.items()])
    tr["test"] = "trend"
    details.append(tr)
    show("1. TREND, all instruments pooled", table(tr.assign(all="all"), ["all"]))
    show("   TREND by market", table(tr, ["market"]))
    show("   TREND by age of the cross (does a fresh cross matter?)", table(tr.dropna(subset=["age"]), ["age"]))
    show("   TREND by instrument, 5d horizon", table(tr[tr.horizon == "5d"], ["symbol"]))

    print("\nDownloading the 28 currency crosses for the strength test...")
    try:
        pairs = [(a, b) for i, a in enumerate(sc.STRENGTH_ORDER) for b in sc.STRENGTH_ORDER[i + 1:]]
        tick = [f"{a}{b}=X" for a, b in pairs]
        px = sc.yf.download(tick, period="729d", interval="1h", progress=False, auto_adjust=True)["Close"]
        px = px.resample("4h").last().dropna(how="all").ffill()
        rank = strength_gaps(px)
        st = strength_rows(rank, {s: c for s, c in closes.items() if s in sc.PAIRS})
        st["test"] = "strength"
        details.append(st)
        show("2. STRENGTH (gap of 4+ places), 7 USD pairs pooled", table(st.assign(all="all"), ["all"]))
        show("   STRENGTH by pair, 5d horizon", table(st[st.horizon == "5d"], ["symbol"]))
    except Exception as ex:
        print("strength test failed:", ex)

    print("\nDownloading rate, inflation and real-yield history for the macro tests (this is the slow part)...")
    mf = macro_fx_rows(start)
    if len(mf):
        mf["test"] = "macro_fx"
        details.append(mf)
        show("3a. MACRO forex (rate and real-rate difference only), pooled", table(mf.assign(all="all"), ["all"]))
        show("    MACRO forex by pair", table(mf, ["symbol"]))
    ry = macro_real_yield_rows(start)
    if len(ry):
        ry["test"] = "macro_real_yield"
        details.append(ry)
        show("3b. MACRO real-yield change, pooled", table(ry.assign(all="all"), ["all"]))
        show("    MACRO real-yield by instrument", table(ry, ["symbol"]))

    pd.concat(details).to_csv("signals_backtest_details.csv", index=False)
    print("\nHow to read it: edge_% is hit_% minus chance_%. Near 0 = the piece tells you nothing about what price does next.")
    print("Be careful with small 'calls' numbers and with results that appear on one horizon only.")


if __name__ == "__main__":
    main()
