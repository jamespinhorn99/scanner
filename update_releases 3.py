"""
update_releases.py


1. Downloads this week's Forex Factory calendar (free public feed).
2. Adds upcoming/new events to releases_pending.csv with the ACTUAL left blank.
3. Moves any pending row where you have typed an actual into releases.csv.


scanner.py is not touched. It keeps reading releases.csv as before.
"""
import csv
import json
import os
import re
import sys
import urllib.request
from datetime import date, datetime, timedelta


FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
RELEASES = "releases.csv"
PENDING = "releases_pending.csv"
HEADER = ["date", "currency", "indicator", "actual", "forecast", "direction", "impact"]


# ---- settings you can change ----
CURRENCIES = {"USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"}
IMPACTS = {"High", "Medium", "Low"}  # all impact levels are added to releases_pending.csv
HIGH_ONLY = set()                      # empty = no currency is limited to red (High) events only
DROP_BLANK_AFTER_DAYS = 14            # old rows still without an actual are cleaned out
# Higher number = bad for the currency (direction -1)
LOWER_IS_BETTER = ("unemployment", "claimant", "jobless")
# ---------------------------------




def clean_number(text):
    """'0.3%' -> '0.3', '165K' -> '165.0', '-4.7' -> '-4.7'. Returns None if not a plain number."""
    if text is None:
        return None
    t = str(text).strip().replace(",", "")
    t = re.sub(r"[%KMBTkmbt]$", "", t)
    try:
        return str(float(t))
    except ValueError:
        return None




def direction_for(indicator):
    name = indicator.lower()
    return "-1" if any(w in name for w in LOWER_IS_BETTER) else "1"




def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("date")]




def key(row):
    return (row["date"].strip(), row["currency"].strip(), row["indicator"].strip().lower())




def fetch_feed():
    req = urllib.request.Request(FEED_URL, headers={"User-Agent": "Mozilla/5.0 (scanner)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError("Unexpected feed format")
    return data




def write_pending(rows):
    with open(PENDING, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})




def append_releases(rows):
    if not rows:
        return
    needs_newline = False
    if os.path.exists(RELEASES) and os.path.getsize(RELEASES) > 0:
        with open(RELEASES, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) not in (b"\n", b"\r")
    with open(RELEASES, "a", newline="", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})




def add_impact_column():
    """One-time upgrade: if releases.csv has no impact column yet, add it (old rows stay blank, which counts as high)."""
    rows = read_rows(RELEASES)
    if not rows or "impact" in rows[0]:
        return
    with open(RELEASES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})
    print("Added an impact column to releases.csv (old rows left blank = counted as high)")




def main():
    add_impact_column()
    releases = read_rows(RELEASES)
    pending = read_rows(PENDING)
    known = {key(r) for r in releases}


    # Step 1: move pending rows that now have an actual into releases.csv
    moved, still_pending = [], []
    for r in pending:
        if key(r) in known:
            continue  # already in releases.csv, drop the duplicate
        actual = (r.get("actual") or "").strip()
        if actual:
            cleaned = clean_number(actual)
            if cleaned is None:
                print(f"Could not read actual '{actual}' for {r['indicator']}; leaving it in pending")
                still_pending.append(r)
                continue
            r["actual"] = cleaned
            moved.append(r)
            known.add(key(r))
        else:
            still_pending.append(r)
    append_releases(moved)


    # Step 2: pull the feed and add new events (actual left blank)
    added = 0
    try:
        feed = fetch_feed()
    except Exception as e:
        print(f"Feed download failed ({e}); skipping the add step")
        feed = []


    pending_keys = {key(r) for r in still_pending}
    for ev in feed:
        allowed = {"High"} if ev.get("country") in HIGH_ONLY else IMPACTS
        if ev.get("country") not in CURRENCIES or ev.get("impact") not in allowed:
            continue
        forecast = clean_number(ev.get("forecast"))
        if forecast is None:
            continue  # no usable forecast means no surprise can be worked out
        row = {
            "date": str(ev.get("date", ""))[:10],
            "currency": ev["country"],
            "indicator": str(ev.get("title", "")).strip(),
            "actual": "",
            "forecast": forecast,
            "direction": direction_for(str(ev.get("title", ""))),
            "impact": str(ev.get("impact", "")).strip().lower(),   # "high", "medium" or "low", used by scanner.py to weight the release
        }
        if not row["date"] or not row["indicator"]:
            continue
        k = key(row)
        if k in known or k in pending_keys:
            continue
        still_pending.append(row)
        pending_keys.add(k)
        added += 1


    # Step 3: tidy old blank rows, sort, save
    cutoff = (date.today() - timedelta(days=DROP_BLANK_AFTER_DAYS)).isoformat()
    still_pending = [r for r in still_pending if (r.get("actual") or r["date"] >= cutoff)]
    still_pending.sort(key=lambda r: (r["date"], r["currency"]))
    write_pending(still_pending)


    print(f"Moved to releases.csv: {len(moved)} | New pending rows: {added} | Pending total: {len(still_pending)}")




if __name__ == "__main__":
    main()
