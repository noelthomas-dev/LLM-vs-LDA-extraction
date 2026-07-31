#!/usr/bin/env python3
"""
Harvest GDELT English news headlines about the 2021 Suez Canal blockage.
Window: 2021-03-01 .. 2021-04-30 (matches PortWatch ground-truth window).
Documents = article titles (headlines). Adaptive slicing on high-volume days,
within-day title dedup, rate-limited. Saves incrementally.
Output: /Users/mac/data/raw/suez_corpus.csv
"""
import urllib.request, urllib.parse, json, time, csv, re, sys, datetime

UA = {"User-Agent": "Mozilla/5.0 (academic-research; suez-lda-vs-llm)"}
BASE = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = '("Suez Canal" OR "Ever Given") sourcelang:english'
OUT = "data/raw/suez_corpus.csv"       # relative to project root
LOG = "data/raw/harvest.log"
SLEEP = 15         # gentle pace: far fewer calls, spaced out, to avoid GDELT's cumulative penalty
COOLDOWN = 300     # upfront silence to let any existing rate-limit penalty clear
VOL_OUT = "data/raw/gdelt_daily_news_volume.csv"
MAXREC = 250       # GDELT hard cap per call

def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

class Throttled(Exception):
    pass

def get(params, tries=8):
    url = BASE + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                body = r.read().decode(errors="replace").strip()
            # GDELT returns its rate-limit notice as PLAIN TEXT with HTTP 200 --
            # detect it and back off instead of silently treating the day as empty.
            if not body.startswith("{"):
                raise Throttled(body[:80])
            return json.loads(body)
        except Throttled as t:
            time.sleep(SLEEP + 8 * (i + 1)); continue
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(SLEEP + 8 * (i + 1)); continue
            raise
        except Exception:
            time.sleep(SLEEP); continue
    log(f"  !! gave up on {params.get('startdatetime')} (persistent throttle)")
    return None   # None = real failure (distinct from a genuine empty day)

def norm(t):
    return re.sub(r"\s+", " ", (t or "").strip().lower())

def fetch_slice(start, end):
    time.sleep(SLEEP)
    r = get({"query": QUERY, "mode": "artlist", "maxrecords": str(MAXREC),
             "format": "json", "sort": "hybridrel",
             "startdatetime": start, "enddatetime": end})
    if r is None:
        return None                      # propagate real failure
    return r.get("articles", [])

def day_iter():
    d = datetime.date(2021, 3, 1)
    end = datetime.date(2021, 4, 30)
    while d <= end:
        yield d
        d += datetime.timedelta(days=1)

def harvest_day(d):
    """Returns (rows, ok). ok=False means a real throttle failure -> retry later.
    One call/day, capped at 250 relevance-ranked headlines (no hourly slicing)."""
    ds = d.strftime("%Y%m%d")
    arts = fetch_slice(ds + "000000", ds + "235959")
    if arts is None:
        return [], False
    # within-day dedup on normalized title
    seen, rows = set(), []
    for a in arts:
        key = norm(a.get("title"))
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append({
            "date": d.isoformat(),
            "seendate": a.get("seendate", ""),
            "title": a.get("title", ""),
            "domain": a.get("domain", ""),
            "sourcecountry": a.get("sourcecountry", ""),
            "url": a.get("url", ""),
        })
    return rows, True

def main():
    open(LOG, "w").close()
    log(f"cooling down {COOLDOWN}s to clear any rate-limit penalty before starting...")
    time.sleep(COOLDOWN)

    # --- bonus: full daily news-volume curve in a single call (auxiliary signal) ---
    log("fetching daily news-volume timeline (1 call)...")
    time.sleep(SLEEP)
    tl = get({"query": QUERY, "mode": "timelinevolraw", "format": "json",
              "startdatetime": "20210301000000", "enddatetime": "20210430235959"})
    if tl:
        by_day = {}
        for p in tl["timeline"][0]["data"]:
            by_day[p["date"][:8]] = by_day.get(p["date"][:8], 0) + p["value"]
        with open(VOL_OUT, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "news_article_count"])
            for k in sorted(by_day):
                w.writerow([f"{k[:4]}-{k[4:6]}-{k[6:]}", by_day[k]])
        log(f"  saved daily news-volume series -> {VOL_OUT}")

    fields = ["date", "seendate", "title", "domain", "sourcecountry", "url"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    total = 0
    per_day = {}
    failed = []
    for d in day_iter():
        rows, ok = harvest_day(d)
        if not ok:
            failed.append(d)
            log(f"  {d.isoformat()}: THROTTLED -> queued for backfill")
            continue
        with open(OUT, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerows(rows)
        per_day[d.isoformat()] = len(rows)
        total += len(rows)
        log(f"  {d.isoformat()}: {len(rows)} distinct headlines (running total {total})")

    # ---- automatic backfill pass for throttled days (with extra cool-down) ----
    rounds = 0
    while failed and rounds < 4:
        rounds += 1
        log(f"== backfill round {rounds}: {len(failed)} day(s) to retry ==")
        time.sleep(30)                           # long cool-down before retrying
        still = []
        for d in failed:
            rows, ok = harvest_day(d)
            if not ok:
                still.append(d); continue
            with open(OUT, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerows(rows)
            per_day[d.isoformat()] = len(rows); total += len(rows)
            log(f"  [backfill] {d.isoformat()}: {len(rows)} distinct headlines")
        failed = still

    log(f"DONE. {total} distinct headlines across {len(per_day)} days -> {OUT}")
    if per_day:
        peak = max(per_day, key=per_day.get)
        log(f"peak day {peak} = {per_day[peak]}")
    if failed:
        log(f"!! STILL MISSING after backfill: {[d.isoformat() for d in failed]}")
    else:
        log("all 61 days collected, no gaps")

if __name__ == "__main__":
    main()
