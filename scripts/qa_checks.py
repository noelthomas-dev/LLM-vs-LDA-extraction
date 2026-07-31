#!/usr/bin/env python3
"""
Day 13-14 QA: (1) confirm both methods ran on the identical doc set,
(2) confirm no hallucinated LLM categories, (3) spot-check ~50 LLM outputs
(saved) + automated sanity signals. All free (no API).
"""
import csv, random
from collections import Counter

CATS = {"Port/Terminal Congestion & Delay","Freight Rate & Cost Escalation",
        "Vessel Rerouting & Capacity Loss","Inventory & Goods Shortage",
        "Regulatory, Legal & Geopolitical Risk","Downstream Economic/Market Impact",
        "Off-topic / Not supply-chain"}

llm = {int(r["doc_id"]): r for r in csv.DictReader(open("results/llm_doc_labels.csv"))}
lda_docs = list(csv.DictReader(open("results/lda_doc_topics.csv")))
proc = list(csv.DictReader(open("data/processed/suez_corpus_clean.csv")))

# (1) identical doc set: LLM covers processed corpus; LDA uses non-empty lda_tokens
proc_ids = {i for i,r in enumerate(proc) if r.get("clean_title","").strip()}
lda_n = len(lda_docs)
print("=== identical doc set ===")
print(f"processed docs: {len(proc)} | LLM-labeled: {len(llm)} | LDA-usable rows: {lda_n}")
print(f"LLM covers all processed docs: {proc_ids <= set(llm)} "
      f"(LDA drops {len(proc_ids)-lda_n} empty-token doc(s) — expected)")

# (2) hallucinated categories
bad = [d for d,r in llm.items() if r["category"] not in CATS]
print(f"\n=== category validity ===\nhallucinated/invalid categories: {len(bad)} (of {len(llm)})")
print("category distribution:", dict(Counter(r["category"][:22] for r in llm.values()).most_common()))

# (3) automated sanity signals
import re
blk = re.compile(r"\b(block|aground|stuck|stranded|refloat|wedged|jam)\b", re.I)
b_docs = [r for r in llm.values() if blk.search(r["clean_title"])]
b_hi = sum(1 for r in b_docs if int(r["severity"]) >= 4)
print(f"\n=== sanity ===")
print(f"blockage-word headlines: {len(b_docs)} | severity>=4: {b_hi/len(b_docs)*100:.0f}%")
offtopic = sum(1 for r in llm.values() if r["relevant"].lower() in ("false","0"))
print(f"LLM abstained (not-relevant): {offtopic} ({offtopic/len(llm)*100:.0f}%)")

# save 50-doc spot-check sample
random.seed(7)
samp = random.sample(list(llm.values()), 50)
with open("results/llm_spotcheck_50.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["date","category","severity","relevant","clean_title"])
    for r in samp: w.writerow([r["date"],r["category"],r["severity"],r["relevant"],r["clean_title"]])
print("\n=== 8 sample labels (full 50 -> results/llm_spotcheck_50.csv) ===")
for r in samp[:8]:
    print(f"  sev{r['severity']} {r['category'][:26]:26s} | {r['clean_title'][:60]}")
