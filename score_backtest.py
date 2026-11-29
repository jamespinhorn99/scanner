"""Combined-score backtest in R multiples.   Run:  python score_backtest.py
Needs signals_backtest.py, cot_backtest_2.py and scanner.py in the same folder, plus an internet connection.

WHAT IT DOES (plain English)
 * Looks at the 7 USD forex pairs on 4H candles for about 2 years, once a day (every 6th candle).
 * At each of those moments it rebuilds what your dashboard would have shown: trend, currency strength, COT and a macro score
   (macro = interest-rate and real-rate difference only, because older releases.csv data does not exist).
 * It then "takes a trade" in the trend direction with a stop of 1.5 x the 4H ATR and a target of 2R, 3R and 5R, and walks forward
   candle by candle until the stop or target is hit (or 10 days pass). If one candle touches both, it counts the stop first.
 * Results are grouped by (a) the dashboard tag Strong / Normal / Weak and (b) how many of the other three pieces agree with the trend.

HOW TO READ IT
  win_%       how often the target was hit
  breakeven_% win rate needed just to break even at that RR  (= 100 / (1 + RR): 33% at 2R, 25% at 3R, 17% at 5R)
  avg_R       average result per trade in R (1R = the amount risked). Positive = the group made money before costs
  base_R      what the same days would have paid with a coin-flip direction (average of the long and the short trade)
  edge_R      avg_R minus base_R, the part that comes from the signal and not from drift
  se_R        rough error bar on avg_R. If edge_R is not clearly bigger than 2 x se_R, treat it as noise
Trades overlap in time (a trade lasts up to 10 days but a new one is sampled daily), so se_R is optimistic. Costs are not included:
a typical forex spread is roughly 0.03 to 0.08R at this stop size."""
import sys
import numpy as np, pandas as pd
import signals_backtest as sb
import cot_backtest_2 as cb
sc = sb.sc

STOP_ATR = 1.5                 # stop distance in 4H ATRs
RRS = (2, 3, 5)                # target distances in multiples of the stop
MAX_BARS = 60                  # give up after 10 days
STEP = 6                       # one snapshot per day (6 x 4H candles)
W_TREND, W_MACRO, W_STRENGTH, W_COT = 40, 25, 20, 15
STRONG_AT, NORMAL_AT = 85, 55
MACRO_AT = 25


def ohlc4h(ticker):
    h = sc.yf.download(ticker, period="729d", interval="1h", progress=False, auto_adjust=True)
    if h.empty:
        return None
    g = lambda k: h[k].squeeze()
    d = pd.DataFrame({"H": g("High").resample("4h").max(), "L": g("Low").resample("4h").min(), "C": g("Close").resample("4h").last()}).dropna()
    return d if len(d) > 400 else None


def atr14(d):
    pc = d["C"].shift()
    tr = pd.concat([d["H"] - d["L"], (d["H"] - pc).abs(), (d["L"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean()


def asof(series, bars, lag_days=0):
    """Value of a naive-dated series as known at each bar time (forward-filled, no peeking)."""
    s = series.dropna().copy()
    s.index = pd.DatetimeIndex(s.index) + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated()].sort_index()
    t = bars.tz_convert("UTC").tz_localize(None) if bars.tz is not None else bars
    out = s.reindex(t, method="ffill")
    # do not carry a number forward for more than 200 days (data that stopped updating)
    age = pd.Series(s.index, index=s.index).reindex(t, method="ffill")
    stale = (pd.Series(t, index=t) - age) > pd.Timedelta(days=200)
    out[stale.values] = np.nan
    out.index = bars
    return out


def macro_score(sym, start, close_index):
    b, q = sc.PAIRS[sym]
    c = sb.daily_close(sc.WATCH[sym][1], start)
    nom, real = {}, {}
    for cur in (b, q):
        n, i = sb.stitched(sc.RATE_IDS[cur], "rate", c.index), sb.stitched(sc.CPI_IDS[cur], "cpi", c.index)
        if n is None or i is None:
            return None
        nom[cur], real[cur] = n, n - i
    rd, rr = nom[b] - nom[q], real[b] - real[q]
    return 100 * (0.5 * sb.clip(rd / 2) + 0.5 * sb.clip(rr / 2))


def simulate(H, L, C, i, d, r, rr):
    entry = C[i]
    stop, tgt = entry - d * r, entry + d * rr * r
    for j in range(i + 1, i + MAX_BARS + 1):
        if d > 0:
            hs, ht = L[j] <= stop, H[j] >= tgt
        else:
            hs, ht = H[j] >= stop, L[j] <= tgt
        if hs:
            return -1.0
        if ht:
            return float(rr)
    return (C[i + MAX_BARS] - entry) * d / r


def build(sym, ohlc, rank, cot_series, macro_series):
    d = ohlc
    close = d["C"]
    up = close.ewm(span=20, adjust=False).mean() > close.ewm(span=50, adjust=False).mean()
    trend = pd.Series(np.where(up, 1.0, -1.0), index=d.index)
    b, q = sc.PAIRS[sym]
    gap = (rank[q] - rank[b]).reindex(d.index)
    sdir = pd.Series(np.where(gap >= 4, 1.0, np.where(gap <= -4, -1.0, 0.0)), index=d.index)
    sdir[gap.isna()] = np.nan
    cot = asof(cot_series, d.index, lag_days=4) if cot_series is not None else pd.Series(np.nan, index=d.index)
    mac = asof(macro_series.shift(1), d.index) if macro_series is not None else pd.Series(np.nan, index=d.index)
    mdir = pd.Series(np.where(mac >= MACRO_AT, 1.0, np.where(mac <= -MACRO_AT, -1.0, 0.0)), index=d.index)
    mdir[mac.isna()] = np.nan
    atr = atr14(d)
    ext = trend * (close - close.ewm(span=20, adjust=False).mean()) / atr          # how far price sits beyond the 20 EMA, in ATRs, in the trend direction
    since = up.groupby(up.ne(up.shift()).cumsum()).cumcount()                       # 4H candles since the last 20/50 cross
    H, L, C = d["H"].values, d["L"].values, d["C"].values
    rows = []
    for i in range(200, len(d) - MAX_BARS - 1, STEP):
        if not np.isfinite(atr.iloc[i]) or atr.iloc[i] <= 0 or np.isnan(sdir.iloc[i]) or np.isnan(cot.iloc[i]):
            continue
        t, s_, c_, m_ = trend.iloc[i], sdir.iloc[i], cot.iloc[i], mdir.iloc[i]
        w, tot = W_TREND + W_COT, W_TREND * t + W_COT * c_
        w, tot = w + W_STRENGTH, tot + W_STRENGTH * s_
        if not np.isnan(m_):
            w, tot = w + W_MACRO, tot + W_MACRO * m_
        score = 100 * tot / w
        tag = "Mixed" if score == 0 or (score > 0) != (t > 0) else ("Strong" if abs(score) >= STRONG_AT else "Normal" if abs(score) >= NORMAL_AT else "Weak")
        agree = None
        if not np.isnan(m_):
            agree = int(m_ == t) + int(s_ == t) + int(np.sign(c_) == t and abs(c_) >= 0.25)
        r = STOP_ATR * atr.iloc[i]
        row = {"symbol": sym, "date": d.index[i], "dir": t, "score": round(score, 1), "tag": tag, "agree": agree, "ext": round(float(ext.iloc[i]), 2), "since": int(since.iloc[i])}
        for rr in RRS:
            row[f"long_{rr}"] = simulate(H, L, C, i, 1, r, rr)
            row[f"short_{rr}"] = simulate(H, L, C, i, -1, r, rr)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, by):
    out = []
    for keys, g in df.groupby(by, sort=True, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for rr in RRS:
            took = np.where(g["dir"] > 0, g[f"long_{rr}"], g[f"short_{rr}"])
            base = (g[f"long_{rr}"] + g[f"short_{rr}"]) / 2
            n = len(g)
            if n < 20:
                out.append({**dict(zip(by, keys)), "RR": rr, "trades": n})
                continue
            out.append({**dict(zip(by, keys)), "RR": rr, "trades": n, "win_%": round((took >= rr - 1e-9).mean() * 100, 1),
                        "breakeven_%": round(100 / (1 + rr), 1), "avg_R": round(took.mean(), 3), "base_R": round(base.mean(), 3),
                        "edge_R": round(took.mean() - base.mean(), 3), "se_R": round(took.std() / np.sqrt(n), 3)})
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 220)
    print("Downloading COT history...")
    cot_df = sc.load_cot(6)
    start = (pd.Timestamp.today() - pd.DateOffset(years=4)).strftime("%Y-%m-%d")
    print("Downloading 4H candles for the 7 pairs and the 28 crosses...")
    pairs = [(a, b) for i, a in enumerate(sc.STRENGTH_ORDER) for b in sc.STRENGTH_ORDER[i + 1:]]
    px = sc.yf.download([f"{a}{b}=X" for a, b in pairs], period="729d", interval="1h", progress=False, auto_adjust=True)["Close"]
    rank = sb.strength_gaps(px.resample("4h").last().dropna(how="all").ffill())
    frames = []
    for sym, (b, q) in sc.PAIRS.items():
        mkt, tick, key, inv = sc.WATCH[sym]
        try:
            d = ohlc4h(tick)
            if d is None:
                print("no prices", sym)
                continue
            hist = cb.cot_history(cot_df, key, inv)
            cs = pd.Series({k: cb.new_signal(r) for k, r in hist.iterrows()}) if hist is not None else None
            ms = macro_score(sym, start, d.index)
            print(sym, "candles", len(d), "| COT", "ok" if cs is not None else "missing", "| macro", "ok" if ms is not None else "missing")
            frames.append(build(sym, d, rank, cs, ms))
        except Exception as ex:
            print("skipped", sym, ex)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv("score_backtest_details.csv", index=False)
    print(f"\n{len(df)} daily snapshots, {df['date'].min().date()} to {df['date'].max().date()}; macro available on {df['agree'].notna().mean() * 100:.0f}% of them")
    df["all"] = "every day, trade the trend"
    print("\nA. BASELINE: trade the trend direction every day, no other filter")
    print(summarise(df, ["all"]).to_string(index=False))
    print("\nB. BY DASHBOARD TAG (Mixed = no trade, so not shown)")
    print(summarise(df[df.tag != "Mixed"], ["tag"]).to_string(index=False))
    a = df.dropna(subset=["agree"]).copy()
    a["others_agreeing"] = a["agree"].astype(int).astype(str) + " of 3 agree with trend"
    print("\nC. BY HOW MANY OF MACRO / STRENGTH / COT AGREE WITH THE TREND (rows with macro data only; '3 of 3' = all present together)")
    print(summarise(a.sort_values("agree"), ["others_agreeing"]).to_string(index=False))
    df["extension"] = pd.cut(df["ext"], [-99, 0, 1, 2, 99], labels=["a. pullback (below 20 EMA)", "b. 0-1 ATR beyond", "c. 1-2 ATR beyond", "d. 2+ ATR beyond"])
    df["cross_age"] = pd.cut(df["since"], [-1, 5, 30, 90, 10 ** 6], labels=["a. 0-5 candles", "b. 6-30", "c. 31-90", "d. 91+ candles"])
    print("\nD1. ARE STRONG / ALL-AGREE DAYS LATE OR EXTENDED?  Average distance beyond the 20 EMA (ATRs) and candles since the cross")
    t = df[df.tag != "Mixed"].groupby("tag")[["ext", "since"]].mean().round(2)
    t["median_since"] = df[df.tag != "Mixed"].groupby("tag")["since"].median()
    print(t.to_string())
    a = df.dropna(subset=["agree"])
    t2 = a.groupby(a["agree"].astype(int))[["ext", "since"]].mean().round(2)
    t2["median_since"] = a.groupby(a["agree"].astype(int))["since"].median()
    t2.index.name = "others agreeing"
    print(t2.to_string())
    print("\nD2. RESULTS BY HOW EXTENDED PRICE IS (trade in trend direction, any tag)")
    print(summarise(df, ["extension"]).to_string(index=False))
    print("\nD3. RESULTS BY CANDLES SINCE THE CROSS (any tag)")
    print(summarise(df, ["cross_age"]).to_string(index=False))
    df["strong_group"] = np.where(df.tag == "Strong", "Strong", "Not Strong")
    print("\nD4. STRONG vs NOT STRONG WITHIN EACH EXTENSION BUCKET (3R only): is Strong still worse once extension is the same?")
    print(summarise(df[df.tag != "Mixed"], ["extension", "strong_group"]).query("RR == 3").to_string(index=False))
    print("\nRemember: edge_R needs to be clearly larger than 2 x se_R, and groups with few trades prove nothing.")


if __name__ == "__main__":
    main()
