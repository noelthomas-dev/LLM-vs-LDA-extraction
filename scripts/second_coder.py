#!/usr/bin/env python3
"""
Second coding of the LDA topics: labels each topic's top words with category + severity,
blind to the original (human) coder's labels.

Coder 2 is Claude Opus 4.8, the SAME LLM used for extraction (llm_extract.py), so this is
NOT an independent human check.

Reports inter-coder agreement (category exact %, Cohen's kappa, severity exact/+-1/Pearson).
Categories are compared here as RAW label strings, giving 2/7 agreement. The paper first maps
both codings to the shared six-category taxonomy, giving 3/7 (kappa 0.28).

Calls the Anthropic API (needs ANTHROPIC_API_KEY; costs money).
Writes results/lda_topic_labels_coder2.csv.
"""
import csv, json, sys
import anthropic

CATS = ["Port/Terminal Congestion & Delay","Freight Rate & Cost Escalation",
        "Vessel Rerouting & Capacity Loss","Inventory & Goods Shortage",
        "Regulatory, Legal & Geopolitical Risk","Downstream Economic/Market Impact"]

SYS = ("You are labeling TOPICS from LDA applied to March 2021 Suez Canal news headlines. "
       "Given a topic's top words, assign the single best supply-chain risk category and a "
       "severity 1-5 (5=severe active disruption, 1=negligible).\nCategories: " + "; ".join(CATS) +
       '.\nRespond ONLY as JSON: {{"category":"<one category>","severity":<1-5>}}')

def main():
    topics = list(csv.DictReader(open("results/lda_topics_k7.csv")))
    mine = {int(r["topic"]): r for r in csv.DictReader(open("results/lda_topic_labels.csv"))}
    client = anthropic.Anthropic()
    rows = []
    for t in topics:
        tid = int(t["topic"])
        r = client.messages.create(model="claude-opus-4-8", max_tokens=100,
            system=[{"type":"text","text":SYS}],
            messages=[{"role":"user","content":f"Topic top words: {t['top_words']}"}])
        o = json.loads(next(b.text for b in r.content if b.type=="text").strip())
        rows.append({"topic":tid,"category":o["category"],"severity":o["severity"]})
        print(f"  T{tid}: coder2={o['category'][:24]} sev{o['severity']} | "
              f"coder1={mine[tid]['category'][:24]} sev{mine[tid]['severity']}")
    with open("results/lda_topic_labels_coder2.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["topic","category","severity"]); w.writeheader(); w.writerows(rows)

    # agreement
    K=len(rows)
    cat_agree=sum(1 for r in rows if r["category"]==mine[r["topic"]]["category"])
    sev_exact=sum(1 for r in rows if r["severity"]==int(mine[r["topic"]]["severity"]))
    sev_close=sum(1 for r in rows if abs(r["severity"]-int(mine[r["topic"]]["severity"]))<=1)
    # Cohen's kappa for category
    from collections import Counter
    c1=[mine[r["topic"]]["category"] for r in rows]; c2=[r["category"] for r in rows]
    po=cat_agree/K
    p1=Counter(c1); p2=Counter(c2)
    pe=sum((p1[c]/K)*(p2[c]/K) for c in set(c1)|set(c2))
    kappa=(po-pe)/(1-pe) if pe<1 else float("nan")
    import numpy as np
    s1=[int(mine[r["topic"]]["severity"]) for r in rows]; s2=[r["severity"] for r in rows]
    sr=float(np.corrcoef(s1,s2)[0,1]) if len(set(s1))>1 and len(set(s2))>1 else float("nan")
    print(f"\nINTER-CODER AGREEMENT (k={K} topics):")
    print(f"  category exact: {cat_agree}/{K} ({po*100:.0f}%) | Cohen's kappa: {kappa:+.2f}")
    print(f"  severity exact: {sev_exact}/{K} | within +/-1: {sev_close}/{K} | Pearson: {sr:+.2f}")

if __name__=="__main__":
    main()
