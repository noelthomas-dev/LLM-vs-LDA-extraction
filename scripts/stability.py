#!/usr/bin/env python3
"""
LLM severity STABILITY / test-retest (Day 13-14 insurance).
Re-labels a random 150-doc sample and compares to the labels already in llm_doc_labels.csv:
  - category exact-agreement %
  - severity exact / within-1 %
  - Pearson of run1 vs run2 severity
Usage: ./.venv/bin/python scripts/stability.py
"""
import csv, json, random, time
import anthropic
import llm_extract as L
import llm_collect as C

def main():
    docs = L.load_docs()
    run1 = {int(r["doc_id"]): r for r in csv.DictReader(open("results/llm_doc_labels.csv"))}
    random.seed(42)
    sample = random.sample([d for d in docs if d["doc_id"] in run1], 100)

    client = anthropic.Anthropic()
    b = client.messages.batches.create(requests=L.build_requests(sample))
    print(f"stability batch {b.id} | {len(sample)} docs", flush=True)
    while True:
        s = client.messages.batches.retrieve(b.id)
        if s.processing_status == "ended":
            break
        print("  ", s.processing_status, s.request_counts.succeeded, flush=True)
        time.sleep(30)

    cat_ok = sev_ok = sev_close = n = 0
    s1, s2 = [], []
    for res in client.messages.batches.results(b.id):
        if res.result.type != "succeeded":
            continue
        did = int(res.custom_id.split("-")[1])
        text = next((bl.text for bl in res.result.message.content if bl.type == "text"), "")
        o = C.salvage(text)
        if not o or did not in run1:
            continue
        r1 = run1[did]; n += 1
        if o["category"] == r1["category"]:
            cat_ok += 1
        d = abs(o["severity"] - int(r1["severity"]))
        sev_ok += (d == 0); sev_close += (d <= 1)
        s1.append(int(r1["severity"])); s2.append(o["severity"])
    import numpy as np
    r = float(np.corrcoef(s1, s2)[0, 1]) if len(set(s1)) > 1 and len(set(s2)) > 1 else float("nan")
    print(f"\nSTABILITY (n={n}):")
    print(f"  category exact agreement: {cat_ok/n*100:.1f}%")
    print(f"  severity exact: {sev_ok/n*100:.1f}% | within +/-1: {sev_close/n*100:.1f}%")
    print(f"  severity Pearson (run1 vs run2): {r:+.3f}")

if __name__ == "__main__":
    main()
