"""Trade the 4H 20/50 EMA cross from entry to the opposite cross.   Run:  python cross_to_cross.py
Needs score_backtest.py, signals_backtest.py, cot_backtest_2.py and scanner.py in the same folder, plus an internet connection.

THE RULE BEING TESTED
  Enter at the close of the candle where the 20 EMA crosses the 50 EMA (long on a bullish cross, short on a bearish one).
  Hold with no stop and no target until the opposite cross, then exit at that candle's close and flip.
  This is the way a trend signal is normally traded: losers are cut by the next cross and winners run until the trend ends.
  The last, still-open trade of each instrument is left out. About 2 years of 4H candles, all instruments in your scanner. Costs are not included.

HOW TO READ IT
  avg_%       average gain per trade in percent of price (this is the number you asked about)
  win_%       share of trades that made money;  avg_win_% / avg_loss_% the typical size of winners and losers
  PF          profit factor = total gains / total losses (above 1 = made money)
  avg_ATR     average gain per trade measured in 4H ATRs, so a 1% move in a quiet market and in a wild market can be compared
  days        average time the trade was held
  top10_share share of all the gains that came from the best 10% of trades (high = it depends on a few big winners)
Trades are few (a few dozen per instrument), so averages are noisy: se_% is a rough error bar. Be careful reading anything under about 100 trades."""
import numpy as np, pandas as pd
import score_backtest as sbk

sc = sbk.sc


def cross_trades(sym, mkt, d):
    close = d["C"]
    fast, slow = close.ewm(span=20, adjust=False).mean(), close.ewm(span=50, adjust=False).mean()
    up = (fast > slow).values
    atr = sbk.atr14(d).values
    c = close.values
    idx = d.index
    flips = [i for i in range(201, len(d)) if up[i] != up[i - 1]]          # first 200 candles let the EMAs settle
    rows = []
    for a, b in zip(flips[:-1], flips[1:]):                                  # entry at flip a, exit at the next flip b
        direction = 1.0 if up[a] else -1.0
        gain = direction * (c[b] / c[a] - 1) * 100
        a_pct = atr[a] / c[a] * 100 if np.isfinite(atr[a]) and atr[a] > 0 else np.nan
        rows.append({"symbol": sym, "market": mkt, "entry": idx[a], "dir": direction, "days": (idx[b] - idx[a]).total_seconds() / 86400,
                     "gain_%": gain, "gain_atr": gain / a_pct if a_pct == a_pct else np.nan})
    return rows


def summary(g):
    w, l = g[g["gain_%"] > 0]["gain_%"], g[g["gain_%"] <= 0]["gain_%"]
    n = len(g)
    if n < 5:
        return {"trades": n}
    gains = g["gain_%"].sort_values(ascending=False)
    pos = gains[gains > 0].sum()
    top = gains.iloc[:max(1, n // 10)]
    return {"trades": n, "win_%": round(len(w) / n * 100, 1), "avg_win_%": round(w.mean(), 2) if len(w) else np.nan,
            "avg_loss_%": round(l.mean(), 2) if len(l) else np.nan, "avg_%": round(g["gain_%"].mean(), 3),
            "se_%": round(g["gain_%"].std() / np.sqrt(n), 3), "median_%": round(g["gain_%"].median(), 3),
            "PF": round(w.sum() / abs(l.sum()), 2) if len(l) and l.sum() != 0 else np.nan,
            "avg_ATR": round(g["gain_atr"].mean(), 2), "days": round(g["days"].mean(), 1),
            "top10_share": round(top[top > 0].sum() / pos * 100) if pos > 0 else np.nan}


def table(df, by):
    rows = []
    for keys, g in df.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **summary(g)})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    rows = []
    print("Downloading 4H candles for every instrument in your scanner...")
    for sym, (mkt, tick, key, inv) in sc.WATCH.items():
        try:
            d = sbk.ohlc4h(tick)
            if d is None:
                print("no prices", sym)
                continue
            rows += cross_trades(sym, mkt, d)
        except Exception as ex:
            print("skipped", sym, ex)
    df = pd.DataFrame(rows)
    df.to_csv("cross_to_cross_details.csv", index=False)
    df["all"] = "all instruments"
    df["side"] = np.where(df["dir"] > 0, "long", "short")
    print(f"\n{len(df)} completed trades, {df['entry'].min().date()} to {df['entry'].max().date()}")
    print("\n1. ALL INSTRUMENTS, enter on the cross and exit on the opposite cross")
    print(table(df, ["all"]).to_string(index=False))
    print("\n2. BY MARKET")
    print(table(df, ["market"]).to_string(index=False))
    print("\n3. LONG vs SHORT")
    print(table(df, ["side"]).to_string(index=False))
    print("\n4. BY INSTRUMENT")
    print(table(df, ["symbol"]).to_string(index=False))
    print("\nIf avg_% is within about 2 x se_% of zero, the signal has not shown a gain you can tell apart from luck.")


if __name__ == "__main__":
    main()
