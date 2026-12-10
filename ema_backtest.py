"""4H trend backtest: 20/50 EMA state vs price-vs-200-EMA vs both-agree.

For every 4H candle it records three signals, then measures what price did over the next
1, 3 and 5 days (6, 18 and 30 four-hour candles).

  A = 20/50   : +1 if the 20 EMA is above the 50 EMA, else -1   (what the scanner uses now)
  B = 200     : +1 if price is above the 200 EMA, else -1
  C = both    : +1 / -1 only when A and B agree, otherwise 0 (no position)

A signal is "right" when price moved in its direction. Overlapping samples would make the
results look more certain than they are, so each horizon only uses every Nth candle
(no overlap).

Run:  python ema_backtest.py
Output: prints a summary, writes ema_backtest_results.csv and ema_backtest_summary.md
"""
import sys
import numpy as np, pandas as pd, yfinance as yf

# same symbols and Yahoo tickers as scanner.py
TICKERS = {
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "AUDUSD": "AUDUSD=X", "NZDUSD": "NZDUSD=X",
    "USDJPY": "JPY=X", "USDCAD": "CAD=X", "USDCHF": "CHF=X",
    "EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X", "AUDJPY": "AUDJPY=X",
    "NZDJPY": "NZDJPY=X", "CADJPY": "CADJPY=X", "CHFJPY": "CHFJPY=X",
    "XAUUSD": "GC=F", "XAGUSD": "SI=F", "HG": "HG=F",
    "ES": "ES=F", "NQ": "NQ=F", "YM": "YM=F", "RTY": "RTY=F", "ZN": "ZN=F", "CL": "CL=F",
    "BTC": "BTC-USD",
}
HORIZONS = {"1 day": 6, "3 days": 18, "5 days": 30}   # in 4H candles
WARMUP = 250   # skip the first candles so the 200 EMA has settled
SIGNALS = ["A 20/50", "B 200", "C both agree"]


def load_4h(ticker):
    """Hourly data (Yahoo keeps about 2 years) turned into 4H closes, like scanner.py."""
    h = yf.download(ticker, period="730d", interval="1h", progress=False, auto_adjust=True)
    if h is None or h.empty:
        return None
    return h["Close"].squeeze().resample("4h").last().dropna()


def make_signals(close):
    e20 = close.ewm(span=20, adjust=False).mean()
    e50 = close.ewm(span=50, adjust=False).mean()
    e200 = close.ewm(span=200, adjust=False).mean()
    a = np.where(e20 > e50, 1, -1)
    b = np.where(close > e200, 1, -1)
    c = np.where(a == b, a, 0)
    return pd.DataFrame({"A 20/50": a, "B 200": b, "C both agree": c}, index=close.index)


def test_symbol(sym, close):
    sig = make_signals(close).iloc[WARMUP:]
    rows = []
    for hname, h in HORIZONS.items():
        fwd = (close.shift(-h) / close - 1).reindex(sig.index) * 100   # % move over the next h candles
        d = sig.copy()
        d["fwd"] = fwd
        d = d.dropna().iloc[::h]   # no overlapping samples
        for s in SIGNALS:
            x = d[d[s] != 0]
            if len(x) == 0:
                continue
            signed = x[s] * x["fwd"]
            rows.append({"symbol": sym, "horizon": hname, "signal": s, "samples": len(x),
                         "hit_rate": round(float((signed > 0).mean() * 100), 1),
                         "avg_move_pct": round(float(signed.mean()), 3),
                         "sum_move_pct": round(float(signed.sum()), 2)})
    # how often each signal flips (fewer flips = fewer whipsaws)
    flips = {s: int((sig[s].diff().abs() > 0).sum()) for s in SIGNALS}
    # when A and B disagree, which one was right over the next 3 days?
    h = HORIZONS["3 days"]
    fwd = (close.shift(-h) / close - 1).reindex(sig.index) * 100
    dis = sig[sig["A 20/50"] != sig["B 200"]].copy()
    dis["fwd"] = fwd.reindex(dis.index)
    dis = dis.dropna().iloc[::h]
    dis_row = {"symbol": sym, "disagree_samples": len(dis),
               "A_right": int(((dis["A 20/50"] * dis["fwd"]) > 0).sum()),
               "B_right": int(((dis["B 200"] * dis["fwd"]) > 0).sum())}
    return rows, flips, dis_row


def main():
    all_rows, flip_rows, dis_rows = [], [], []
    for sym, tick in TICKERS.items():
        try:
            close = load_4h(tick)
            if close is None or len(close) < WARMUP + 100:
                print(f"skip {sym}: not enough data")
                continue
            rows, flips, dis = test_symbol(sym, close)
            all_rows += rows
            flip_rows.append({"symbol": sym, **flips})
            dis_rows.append(dis)
            print(f"done {sym}: {len(close)} four-hour candles")
        except Exception as ex:
            print(f"skip {sym}: {ex}")

    if not all_rows:
        print("No results.")
        sys.exit(1)

    res = pd.DataFrame(all_rows)
    res.to_csv("ema_backtest_results.csv", index=False)

    # overall, all symbols pooled (each sample counts once)
    res["hits"] = res["hit_rate"] / 100 * res["samples"]
    res["sum_w"] = res["avg_move_pct"] * res["samples"]
    tot = res.groupby(["horizon", "signal"]).agg(samples=("samples", "sum"), hits=("hits", "sum"),
                                                  sum_w=("sum_w", "sum")).reset_index()
    tot["hit_rate_%"] = (tot["hits"] / tot["samples"] * 100).round(1)
    tot["avg_move_%"] = (tot["sum_w"] / tot["samples"]).round(3)
    tot = tot[["horizon", "signal", "samples", "hit_rate_%", "avg_move_%"]]
    tot["horizon"] = pd.Categorical(tot["horizon"], list(HORIZONS), ordered=True)
    tot = tot.sort_values(["horizon", "signal"])

    flips = pd.DataFrame(flip_rows)[SIGNALS].mean().round(0)
    dis = pd.DataFrame(dis_rows)
    a_right, b_right, n = dis["A_right"].sum(), dis["B_right"].sum(), dis["disagree_samples"].sum()

    lines = ["# 20/50 vs 200 EMA backtest (4H candles)", "",
             "Hit rate = how often price moved the way the signal said. Avg move = average % move "
             "in the signal's direction (positive is good). C only counts candles where A and B agree.", ""]
    for hname in HORIZONS:
        lines.append(f"## Next {hname}")
        lines.append("```\n" + tot[tot["horizon"] == hname].drop(columns="horizon").to_string(index=False) + "\n```")
        lines.append("")
    lines.append("## Flips per symbol (average, about 2 years of data)")
    for s in SIGNALS:
        lines.append(f"- {s}: {int(flips[s])}")
    lines.append("")
    lines.append("## When 20/50 and 200 disagree (next 3 days)")
    lines.append(f"- Samples: {int(n)}")
    if n:
        lines.append(f"- 20/50 was right: {int(a_right)} ({a_right / n * 100:.1f}%)")
        lines.append(f"- 200 EMA was right: {int(b_right)} ({b_right / n * 100:.1f}%)")
    lines.append("")
    lines.append("Reading it: a hit rate near 50% means no edge. Differences of a few points on a few "
                 "hundred samples are within noise. Past results do not guarantee future ones.")
    text = "\n".join(lines)
    print("\n" + text)
    open("ema_backtest_summary.md", "w").write(text)


if __name__ == "__main__":
    main()
