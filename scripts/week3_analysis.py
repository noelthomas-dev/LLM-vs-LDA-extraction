#!/usr/bin/env python3
"""
Week 3 Day 15-16 (topic agreement) + Day 20 (qualitative examples). Free, no API.

Topic agreement: per-doc LDA category (dominant topic -> canonical taxonomy) vs LLM category,
on the filtered corpus (fair). Also quantifies the abstention asymmetry (LDA cannot say Off-topic).
Qualitative: auto-selects divergence cases illustrating LLM nuance vs LDA bag-of-words.
"""
import csv
from collections import Counter, defaultdict
from relevance_gate import GATE

# LDA topic (k=7) -> canonical taxonomy category (remap of the drifted coder1 labels)
TOPIC2CAT = {
    0: "Inventory & Goods Shortage",
    1: "Vessel Rerouting & Capacity Loss",
    2: "Regulatory, Legal & Geopolitical Risk",
    3: "Downstream Economic/Market Impact",     # oil/price/china/russia/market
    4: "Downstream Economic/Market Impact",
    5: "Port/Terminal Congestion & Delay",
    6: "Port/Terminal Congestion & Delay",
}
SEV = {int(r["topic"]): float(r["severity"]) for r in csv.DictReader(open("results/lda_topic_labels.csv"))}
K = len(SEV)

# rebuild doc_id -> lda row (lda_doc_topics is in processed-corpus non-empty-token order)
proc = list(csv.DictReader(open("data/processed/suez_corpus_clean.csv")))
lda_rows = list(csv.DictReader(open("results/lda_doc_topics.csv")))
lda_ids = [i for i, r in enumerate(proc) if r.get("lda_tokens", "").strip()]  # aligns to run_lda load order (non-empty tokens)
assert len(lda_ids) == len(lda_rows), (len(lda_ids), len(lda_rows))
lda = {}
for did, row in zip(lda_ids, lda_rows):
    dom = int(row["dominant_topic"])
    w = [float(row[f"topic_{t}"]) for t in range(K)]
    lda[did] = {"cat": TOPIC2CAT[dom], "sev": sum(w[t] * SEV[t] for t in range(K)),
                "title": row["clean_title"], "date": row["date"]}

llm = {int(r["doc_id"]): r for r in csv.DictReader(open("results/llm_doc_labels.csv"))}

# ---- abstention asymmetry (full corpus) ----
both = [d for d in lda if d in llm]
llm_off = sum(1 for d in both if llm[d]["category"] == "Off-topic / Not supply-chain")
print(f"=== abstention asymmetry (full, n={len(both)}) ===")
print(f"LLM labels Off-topic: {llm_off} ({llm_off/len(both)*100:.0f}%) | LDA labels Off-topic: 0 (cannot abstain)")

# ---- topic-agreement confusion matrix on FILTERED corpus ----
filt = [d for d in both if GATE.search(lda[d]["title"] or "") and llm[d]["category"] != "Off-topic / Not supply-chain"]
agree = sum(1 for d in filt if lda[d]["cat"] == llm[d]["category"])
print(f"\n=== topic agreement (filtered, both assign a risk category, n={len(filt)}) ===")
print(f"exact category agreement: {agree}/{len(filt)} = {agree/len(filt)*100:.0f}%")
cats = ["Port/Terminal Congestion & Delay","Freight Rate & Cost Escalation","Vessel Rerouting & Capacity Loss",
        "Inventory & Goods Shortage","Regulatory, Legal & Geopolitical Risk","Downstream Economic/Market Impact"]
ab = lambda c: {"Port/Terminal Congestion & Delay":"Port","Freight Rate & Cost Escalation":"Freight",
    "Vessel Rerouting & Capacity Loss":"Vessel","Inventory & Goods Shortage":"Invtry",
    "Regulatory, Legal & Geopolitical Risk":"Regul","Downstream Economic/Market Impact":"Downstr"}.get(c,"?")
print("\nrows=LDA, cols=LLM (counts):")
print(f"{'LDA\\LLM':8s}" + "".join(f"{ab(c):>8s}" for c in cats))
for lc in cats:
    row = Counter(llm[d]["category"] for d in filt if lda[d]["cat"] == lc)
    if sum(row.values()) == 0: continue
    print(f"{ab(lc):8s}" + "".join(f"{row.get(c,0):8d}" for c in cats))
print("(LDA never uses Freight Rate; LLM distributes across all — see counts)")

# ---- qualitative divergence examples (Day 20) ----
print("\n=== qualitative examples (LLM vs LDA divergence) ===")
# A) LLM abstains, LDA forces a risk category (off-topic junk on event days)
ex_a = [d for d in both if llm[d]["category"]=="Off-topic / Not supply-chain" and lda[d]["sev"]>=4]
# B) big severity gap where LLM low, LDA high (LLM saw it's not severe)
gap = sorted(both, key=lambda d: lda[d]["sev"] - float(llm[d]["severity"]), reverse=True)
for tag, ds in [("LLM abstains, LDA forces high risk", ex_a[:2]), ("LLM low / LDA high severity", gap[:2])]:
    for d in ds:
        print(f"  [{tag}] LLM={llm[d]['category'][:16]}/sev{llm[d]['severity']} LDA={lda[d]['cat'][:16]}/sev{lda[d]['sev']:.1f}")
        print(f"     \"{lda[d]['title'][:90]}\"")
