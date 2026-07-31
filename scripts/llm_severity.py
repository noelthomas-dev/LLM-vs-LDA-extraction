#!/usr/bin/env python3
"""
Aggregate LLM per-doc severity to daily series, in the two principled conditions:
  full     : mean LLM severity over ALL docs — the LLM floors junk itself (condition a: abstention is a real LLM capability)
  filtered : mean over NEUTRAL-GATE-relevant docs only (condition b: both methods see the same filtered set)

Note: the filtered set uses the SAME neutral keyword gate as the LDA side (relevance_gate.GATE),
NOT the LLM's own `relevant` flag — otherwise the fair condition re-imports the abstention confound.

Input : results/llm_doc_labels.csv
Output: results/llm_daily_severity.csv, results/llm_daily_severity_filtered.csv
"""
import csv
from collections import defaultdict
from relevance_gate import GATE

IN = "results/llm_doc_labels.csv"

def main():
    rows = list(csv.DictReader(open(IN)))
    full, filt = defaultdict(list), defaultdict(list)
    n_llm_offtopic = 0
    for r in rows:
        sev = float(r["severity"]); d = r["date"]
        full[d].append(sev)
        if r["relevant"].lower() in ("true", "1"):
            pass
        else:
            n_llm_offtopic += 1
        if GATE.search(r["clean_title"] or ""):
            filt[d].append(sev)

    for name, pd, path in [("full", full, "results/llm_daily_severity.csv"),
                           ("filtered", filt, "results/llm_daily_severity_filtered.csv")]:
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "llm_severity", "n_docs"])
            for d in sorted(pd):
                v = pd[d]
                if v:
                    w.writerow([d, sum(v) / len(v), len(v)])
        import statistics as st
        daily = [sum(pd[d]) / len(pd[d]) for d in pd if pd[d]]
        print(f"{name:9s}: {len(daily)} days | daily sev {min(daily):.3f}-{max(daily):.3f} "
              f"(sd {st.pstdev(daily):.3f})")
    print(f"LLM flagged {n_llm_offtopic}/{len(rows)} docs as not-relevant (its own abstention)")
    print("saved -> results/llm_daily_severity.csv, results/llm_daily_severity_filtered.csv")

if __name__ == "__main__":
    main()
