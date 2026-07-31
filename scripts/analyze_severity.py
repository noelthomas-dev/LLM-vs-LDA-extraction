#!/usr/bin/env python3
"""
FIX #2 and #4 — the honest correlation module.

For any daily severity series it reports, against BOTH ground-truth variables:
  - Pearson AND Spearman (never Pearson alone)   [fix #2]
  - a lead/lag scan (-5..+5 days)
  - a bootstrap 95% CI on Pearson (small-N honest)  [stats posture]
and it always prints the NEWS-VOLUME baseline for comparison  [fix #4].

Importable: report_series(name, series_dict). Runnable: reports every LDA variant now
(the LLM variants get added by the same function once llm_daily_severity*.csv exist).
"""
import csv, math
import numpy as np

GT = "data/ground_truth/portwatch_suez_transits_daily.csv"
VOL = "data/raw/gdelt_daily_news_volume.csv"          # full news volume
RELC = "results/relevance_daily_counts.csv"           # filtered news volume (n_relevant)

def load_gt():
    cap, nt = {}, {}
    for r in csv.DictReader(open(GT)):
        cap[r["date"]] = float(r["capacity"]); nt[r["date"]] = float(r["n_total"])
    return cap, nt

def _align(series, gt):
    days = sorted(d for d in series if d in gt)
    return days, np.array([series[d] for d in days]), np.array([gt[d] for d in days])

def pearson(a, b): return float(np.corrcoef(a, b)[0, 1])
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def boot_ci(a, b, n=5000):
    idx = np.arange(len(a)); rng = np.random.default_rng(42); rs = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if np.std(a[s]) == 0 or np.std(b[s]) == 0: continue
        rs.append(pearson(a[s], b[s]))
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return float(lo), float(hi)

def best_lag(series, gt, rng=5):
    days = sorted(d for d in series if d in gt)
    di = {d: i for i, d in enumerate(days)}
    sv = {d: series[d] for d in days}; gv = {d: gt[d] for d in days}
    best = (0, 0.0)
    order = list(days)
    for lag in range(-rng, rng + 1):
        pairs = []
        for i, d in enumerate(order):
            j = i + lag
            if 0 <= j < len(order):
                pairs.append((sv[order[i]], gv[order[j]]))
        if len(pairs) > 10:
            a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
            if np.std(a) and np.std(b):
                r = pearson(a, b)
                if abs(r) > abs(best[1]): best = (lag, r)
    return best

def report_series(name, series):
    cap, nt = load_gt()
    print(f"\n=== {name} ===")
    for gtname, gt in [("capacity", cap), ("n_total", nt)]:
        days, a, b = _align(series, gt)
        if np.std(a) == 0:
            print(f"  vs {gtname}: [flat series]"); continue
        p, s = pearson(a, b), spearman(a, b)
        lo, hi = boot_ci(a, b)
        lag, lr = best_lag(series, gt)
        print(f"  vs {gtname} (n={len(days)}): Pearson {p:+.3f} [95% CI {lo:+.3f},{hi:+.3f}]  "
              f"Spearman {s:+.3f}  best-lag {lag:+d}d r={lr:+.3f}")

def main():
    cap, nt = load_gt()
    # baselines (fix #4): full and filtered news volume
    volf = {r["date"]: float(r["news_article_count"]) for r in csv.DictReader(open(VOL))}
    volr = {r["date"]: float(r["n_relevant"]) for r in csv.DictReader(open(RELC))}
    report_series("BASELINE: news volume (full)", volf)
    report_series("BASELINE: news volume (relevant only)", volr)

    specs = [
        ("LDA severity — full corpus (raw, no floor)", "results/lda_daily_severity.csv", "lda_severity"),
        ("LDA severity — full corpus (off-topic floored)", "results/lda_daily_severity_floored.csv", "lda_severity"),
        ("LDA severity — filtered corpus", "results/lda_daily_severity_filtered.csv", "lda_severity"),
        ("LLM severity — full corpus (self-abstains)", "results/llm_daily_severity.csv", "llm_severity"),
        ("LLM severity — filtered corpus", "results/llm_daily_severity_filtered.csv", "llm_severity"),
    ]
    for label, path, col in specs:
        try:
            series = {r["date"]: float(r[col]) for r in csv.DictReader(open(path))}
            report_series(label, series)
        except FileNotFoundError:
            print(f"\n[skip] {path} not built yet")

if __name__ == "__main__":
    main()
