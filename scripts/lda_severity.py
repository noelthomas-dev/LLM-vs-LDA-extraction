#!/usr/bin/env python3
"""
Build the daily LDA severity series in THREE variants (fixes #1 and #3):
  full     : every doc, topic-weighted severity            (raw LDA — no floor; its real limitation)
  floored  : off-topic docs (neutral gate) forced to sev=1 (LDA given the same low-risk floor the LLM has)
  filtered : only gate-relevant docs, topic-weighted        (condition (b): both methods see the same filtered set)

Per-doc severity = Σ topic_weight[t] * topic_severity[t]; daily = mean over that day's docs.
Inputs : results/lda_doc_topics.csv, results/lda_topic_labels.csv
Output : results/lda_daily_severity.csv, _floored.csv, _filtered.csv
"""
import csv, os
from collections import defaultdict
from relevance_gate import GATE          # reuse the SAME neutral gate as fix #1

DOC = "results/lda_doc_topics.csv"
LAB = "results/lda_topic_labels.csv"
FLOOR = 1.0                              # low-risk floor value

def main():
    sev = {int(r["topic"]): float(r["severity"]) for r in csv.DictReader(open(LAB))}
    K = len(sev)
    rows = list(csv.DictReader(open(DOC)))

    per_day = {"full": defaultdict(list), "floored": defaultdict(list), "filtered": defaultdict(list)}
    for r in rows:
        w = [float(r[f"topic_{t}"]) for t in range(K)]
        s = sum(w[t] * sev[t] for t in range(K))
        d = r["date"]
        relevant = bool(GATE.search(r["clean_title"] or ""))
        per_day["full"][d].append(s)
        per_day["floored"][d].append(s if relevant else FLOOR)
        if relevant:
            per_day["filtered"][d].append(s)

    out = {"full": "results/lda_daily_severity.csv",
           "floored": "results/lda_daily_severity_floored.csv",
           "filtered": "results/lda_daily_severity_filtered.csv"}
    for variant, path in out.items():
        pd = per_day[variant]
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "lda_severity", "n_docs"])
            for d in sorted(pd):
                vals = pd[d]
                w.writerow([d, sum(vals) / len(vals), len(vals)]) if vals else None
        import statistics as st
        allv = [v for d in pd for v in pd[d]]
        daily = [sum(pd[d]) / len(pd[d]) for d in pd if pd[d]]
        print(f"{variant:9s}: {len(daily)} days | daily sev {min(daily):.3f}-{max(daily):.3f} "
              f"(sd {st.pstdev(daily):.3f}) | {len(allv)} docs")
    print("saved ->", ", ".join(out.values()))

if __name__ == "__main__":
    main()
