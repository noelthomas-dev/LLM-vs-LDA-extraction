#!/usr/bin/env python3
"""
FIX #1 — neutral relevance gate (independent of BOTH LDA and the LLM).

Defines whether a headline is on-topic for the Suez supply-chain disruption using a
fixed, transparent keyword rule — NOT either method's own judgment — so the
filtered corpus can't smuggle the abstention confound back in.

Outputs:
  data/processed/corpus_relevance.csv     (every doc + relevant_gate 0/1)
  data/processed/suez_corpus_filtered.csv (relevant docs only; same schema as clean corpus)
  results/relevance_daily_counts.csv      (per-day total vs relevant doc counts + filtered news volume)

Usage: ./.venv/bin/python scripts/relevance_gate.py
"""
import csv, re, os
from collections import Counter

IN = "data/processed/suez_corpus_clean.csv"
OUT_REL = "data/processed/corpus_relevance.csv"
OUT_FILT = "data/processed/suez_corpus_filtered.csv"
OUT_COUNTS = "results/relevance_daily_counts.csv"

# Fixed, documented keyword rule. A headline is on-topic if it mentions the vessel,
# the waterway, or any core shipping / supply-chain term. Deliberately simple so it
# is one sentence to describe and reproducible.
GATE = re.compile(r"""\b(
    suez | ever\s?given | evergreen | canal | ship | shipping | vessel | cargo | container |
    freight | port | blockage | blocked | block | stuck | aground | grounded | refloat |
    strand | maritime | tanker | trade | supply\s?chain | logistic | goods | backlog |
    reroute | rerouting | divert | cape\s?of\s?good\s?hope | tugboat | salvage | waterway |
    chokepoint | oil\s?price | shortage )\b""", re.I | re.X)

def main():
    rows = list(csv.DictReader(open(IN)))
    fields = list(rows[0].keys())
    for i, r in enumerate(rows):
        r["doc_id"] = i
        r["relevant_gate"] = 1 if GATE.search(r["clean_title"] or "") else 0

    os.makedirs("results", exist_ok=True)
    # full corpus + gate flag
    with open(OUT_REL, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "relevant_gate"] + fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # filtered corpus (relevant only) — the "both methods see it" condition (b)
    filt = [r for r in rows if r["relevant_gate"] == 1]
    with open(OUT_FILT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in filt:
            w.writerow({k: r[k] for k in fields})
    # per-day counts + filtered news volume (the fair baseline on condition b)
    tot = Counter(r["date"] for r in rows)
    rel = Counter(r["date"] for r in rows if r["relevant_gate"] == 1)
    with open(OUT_COUNTS, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["date", "n_docs", "n_relevant", "frac_relevant"])
        for d in sorted(tot):
            w.writerow([d, tot[d], rel[d], round(rel[d] / tot[d], 3)])

    n, k = len(rows), len(filt)
    print(f"total docs {n} | relevant {k} ({k/n*100:.0f}%) | dropped {n-k}")
    for lbl, lo, hi in [("Mar 1-22", "2021-03-01", "2021-03-22"),
                        ("Mar 23-31", "2021-03-23", "2021-03-31"),
                        ("Apr 1-30", "2021-04-01", "2021-04-30")]:
        seg = [r for r in rows if lo <= r["date"] <= hi]
        rr = sum(r["relevant_gate"] for r in seg)
        print(f"  {lbl}: {rr}/{len(seg)} relevant ({rr/len(seg)*100:.0f}%)")
    print(f"\nsaved -> {OUT_REL}, {OUT_FILT}, {OUT_COUNTS}")

if __name__ == "__main__":
    main()
