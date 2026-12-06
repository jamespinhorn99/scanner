"""COT extremes backtest. Question: when COT positioning is crowded (very extreme) and points the same way as the COT score,
is it better to trim the COT score (what the scanner does now), leave it alone, or boost it when the trend agrees?

Run it from the repo (GitHub Actions: cot-extremes workflow). It uses scanner.py for the COT maths, rebuilds the COT score
week by week using only data available at the time, and measures what the price did afterwards.
Output: cot_extremes_results.txt (also printed in the Actions log).

Simplifications to keep in mind: entry is the close of the first trading day after the Friday release; the trend is a DAILY 20/50 EMA
(the scanner uses 4H/1H/30m); weekly observations overlap at the 2 and 4 week horizons, so read the numbers as a guide, not proof.
"""
import datetime as dt
import numpy as np, pandas as pd, yfinance as yf, cot_reports as cot
import scanner as sc

YEARS = 10                # years of COT history to download (the first 3 years only warm up the 3-year percentile)
WARMUP_WEEKS = 120        # weeks of history needed before a week is scored
HORIZONS = (1, 2, 4)      # weeks after entry
THRESH = 0.25             # same line the dashboard uses for "COT bullish / bearish"
MIN_N = 30                # fewer observations than this are flagged as too few to trust
sgn = lambda x: int(x > 0) - int(x < 0)


def load_cot_history(years):
    frames = []
    for y in range(dt.date.today().year - years + 1, dt.date.today().year + 1):
        try:
            frames.append(cot.cot_year(y, cot_report_type="legacy_fut"))
        except Exception as ex:
            print(f"COT {y} skipped: {ex}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["As of Date in Form YYYY-MM-DD"])
    df["net"] = df["Noncommercial Positions-Long (All)"] - df["Noncommercial Positions-Short (All)"]
    df["oi"] = df["Open Interest (All)"]
    return df.sort_values("date").reset_index(drop=True)


def cscore_variants(r, trend):
    """COT score three ways. A = the scanner today (trim 30% when crowded in the score's direction). C = no trim.
    B = boost 30% when crowded in the score's direction AND the trend agrees (still trimmed when the trend disagrees).
    Also returns the untrimmed score and the crowded flag."""
    m = sc._cmom(r)
    if m is None:
        d = sc._cdir(r)
        return d, d, d, d, 0
    p, sh = (r["cot_pct"] - 50) / 50, r.get("cot_share")
    pos = p if sh is None else .5 * np.tanh(sh / 15) + .5 * p
    h = 1 if r["cot_pct"] >= 90 else -1 if r["cot_pct"] <= 10 else 0
    crowd = 0 if (h and sh is not None and sgn(sh) != h) else h
    base = .6 * pos + .4 * m
    clip = lambda x: max(-1.0, min(1.0, x))
    hot = bool(crowd) and base * crowd > 0
    a = clip(base * .7) if hot else clip(base)
    c = clip(base)
    b = clip(base * 1.3) if (hot and trend == sgn(base)) else a
    return a, b, c, base, (crowd if hot else 0)


def weekly_scores(df, sym, key, inv, against, ticker_px):
    """One row per COT week for one instrument: the three COT scores, the trend, and the forward price returns."""
    names = df["Market and Exchange Names"].str.upper()
    mask = names.str.startswith(key.upper()).to_numpy()
    if against == "USD":
        mask = mask | (names.str.contains("USD INDEX") | names.str.contains("U.S. DOLLAR INDEX")).to_numpy()
    elif against:
        mask = mask | names.str.startswith(against.upper()).to_numpy()
    sub = df[mask]
    base_names = sub["Market and Exchange Names"].str.upper()
    dates = sorted(sub[base_names.str.startswith(key.upper())]["date"].unique())
    px = ticker_px
    if px is None or len(px) < 300:
        return []
    up = px.ewm(span=20, adjust=False).mean() > px.ewm(span=50, adjust=False).mean()
    rows = []
    for t in dates[WARMUP_WEEKS:]:
        st = sc.cot_stats(sub[sub["date"] <= t], key, inv, against)
        if not st:
            continue
        r = {"cot_" + k: v for k, v in st.items()}
        t = pd.Timestamp(t)
        i = px.index.searchsorted(t + pd.Timedelta(days=6))      # first trading day after the Friday release
        if i >= len(px) or i < 51:
            continue
        trend = 1 if up.iloc[i - 1] else -1
        a, b, c, base, crowd = cscore_variants(r, trend)
        row = {"symbol": sym, "asof": t, "trend": trend, "A": a, "B": b, "C": c, "base": base, "crowd": crowd}
        for h in HORIZONS:
            j = px.index.searchsorted(px.index[i] + pd.Timedelta(days=7 * h))
            row[f"r{h}"] = (float(px.iloc[j] / px.iloc[i] - 1) * 100) if j < len(px) else np.nan
        rows.append(row)
    return rows


def summarise(sel, sign_col, label):
    """Average return (in the direction of the signal) and hit rate at each horizon."""
    parts = []
    for h in HORIZONS:
        d = (sel[f"r{h}"] * np.sign(sel[sign_col])).dropna()
        parts.append(f"{h}w: avg {d.mean():+.2f}%  hit {100 * (d > 0).mean():.0f}%" if len(d) else f"{h}w: n/a")
    flag = "  (too few to trust)" if len(sel) < MIN_N else ""
    return f"{label:<34} n={len(sel):<5} " + " | ".join(parts) + flag


def run(df, get_px):
    rows = []
    for sym, (mkt, tick, key, inv) in sc.WATCH.items():
        against = None if sym not in sc.PAIRS else "USD" if "USD" in sc.PAIRS[sym] else sc.YEN_KEY
        try:
            got = weekly_scores(df, sym, key, inv, against, get_px(tick))
        except Exception as ex:
            print(f"skip {sym}: {ex}")
            continue
        for g in got:
            g["market"] = mkt
        print(f"{sym}: {len(got)} weeks scored")
        rows += got
    obs = pd.DataFrame(rows)
    if obs.empty:
        return "No observations: check the Actions log for skipped instruments."
    out = [f"COT extremes backtest, {obs['asof'].min().date()} to {obs['asof'].max().date()}, {obs['symbol'].nunique()} instruments, {len(obs)} weekly observations", ""]
    for grp, sub in (("ALL", obs), ("FOREX", obs[obs["market"] == "Forex"]), ("OTHER (metals, futures, crypto)", obs[obs["market"] != "Forex"])):
        if sub.empty:
            continue
        out += [f"=== {grp} ===", "1) Which COT version made the better signals? (a signal = COT score at or beyond +/-0.25)"]
        for v, name in (("A", "A trim at extremes (today)"), ("B", "B boost when trend agrees"), ("C", "C no extremes rule")):
            out.append(summarise(sub[sub[v].abs() >= THRESH], v, name))
        out += ["", "2) Crowded positioning in the COT score's direction vs normal COT signals (returns taken in that direction)"]
        ext = sub[sub["crowd"] != 0]
        out.append(summarise(ext[ext["trend"] == np.sign(ext["base"])], "base", "crowded, trend agrees"))
        out.append(summarise(ext[ext["trend"] != np.sign(ext["base"])], "base", "crowded, trend against"))
        nor = sub[(sub["crowd"] == 0) & (sub["base"].abs() >= THRESH)]
        out.append(summarise(nor[nor["trend"] == np.sign(nor["base"])], "base", "not crowded, trend agrees"))
        out.append(summarise(nor[nor["trend"] != np.sign(nor["base"])], "base", "not crowded, trend against"))
        out.append("")
    out += ["How to read it: avg is the average % move in the direction the COT score pointed, and hit is how often that was a gain.",
            "If 'crowded' beats 'not crowded', extremes deserve more weight; if it is worse, keep trimming (or trim more)."]
    return "\n".join(out)


def main():
    df = load_cot_history(YEARS)

    def get_px(tick):
        px = yf.download(tick, period="max", interval="1d", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
        if px.index.tz is not None:
            px.index = px.index.tz_localize(None)
        return px

    text = run(df, get_px)
    print(text)
    open("cot_extremes_results.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
