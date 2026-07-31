#!/usr/bin/env python3
"""
Recover results from an already-COMPLETED Message Batch (no re-run, no re-cost).
Parses each result defensively so one malformed JSON string can't abort the collection.

Usage: ./.venv/bin/python scripts/llm_collect.py <batch_id>
"""
import csv, json, os, sys, re
import anthropic

IN = "data/processed/suez_corpus_clean.csv"
OUT = "results/llm_doc_labels.csv"
CATEGORIES = [
    "Port/Terminal Congestion & Delay", "Freight Rate & Cost Escalation",
    "Vessel Rerouting & Capacity Loss", "Inventory & Goods Shortage",
    "Regulatory, Legal & Geopolitical Risk", "Downstream Economic/Market Impact",
    "Off-topic / Not supply-chain",
]

def load_docs():
    rows = list(csv.DictReader(open(IN)))
    return {i: {"date": r["date"], "title": r["clean_title"]}
            for i, r in enumerate(rows) if r.get("clean_title", "").strip()}

def norm_cat(cat):
    """Map a returned category to the canonical taxonomy (plain-JSON output isn't enum-constrained)."""
    if cat in CATEGORIES:
        return cat
    for c in CATEGORIES:                       # tolerate truncation / minor variation
        if c.startswith(cat[:15]) or cat.startswith(c[:15]):
            return c
    return "Off-topic / Not supply-chain"

def salvage(text):
    """Return dict or None. Tolerates truncated/malformed JSON; normalizes category."""
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        cat = next((c for c in CATEGORIES if c in text), None)
        m = re.search(r'"severity"\s*:\s*([1-5])', text)
        rel = re.search(r'"relevant"\s*:\s*(true|false)', text)
        if cat and m:
            obj = {"category": cat, "severity": int(m.group(1)),
                   "relevant": (rel.group(1) == "true") if rel else True}
    if not obj or "category" not in obj or "severity" not in obj:
        return None
    obj["category"] = norm_cat(obj["category"])
    obj.setdefault("relevant", True)
    return obj

def main():
    bid = sys.argv[1]
    client = anthropic.Anthropic()
    docs = load_docs()
    os.makedirs("results", exist_ok=True)
    fields = ["date", "doc_id", "category", "severity", "relevant", "clean_title"]
    ok = errored = bad = 0
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for res in client.messages.batches.results(bid):
            doc_id = int(res.custom_id.split("-")[1])
            d = docs.get(doc_id)
            if res.result.type != "succeeded":
                errored += 1; continue
            text = next((b.text for b in res.result.message.content if b.type == "text"), "")
            obj = salvage(text)
            if not obj:
                bad += 1; continue
            w.writerow({"date": d["date"], "doc_id": doc_id, "category": obj["category"],
                        "severity": obj["severity"], "relevant": obj["relevant"],
                        "clean_title": d["title"]})
            ok += 1
    print(f"recovered {ok} | api-errored {errored} | unparseable {bad} -> {OUT}")

if __name__ == "__main__":
    main()
