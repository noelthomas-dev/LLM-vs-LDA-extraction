#!/usr/bin/env python3
"""
Gap-fill ONLY the doc_ids missing from results/llm_doc_labels.csv (never re-runs done docs).
Batches API, 1 headline/request, defensive parse, APPENDS to the existing labels file.

Usage: ./.venv/bin/python scripts/llm_gapfill.py
"""
import csv, json, os, sys, time
import anthropic
import llm_extract as L          # reuse MODEL, SYSTEM, SCHEMA, load_docs, build_requests
import llm_collect as C          # reuse salvage()

OUT = "results/llm_doc_labels.csv"

def main():
    docs = L.load_docs()                       # list of {doc_id,date,title}
    by_id = {d["doc_id"]: d for d in docs}
    done = set()
    if os.path.exists(OUT):
        done = {int(r["doc_id"]) for r in csv.DictReader(open(OUT))}
    missing = [d for d in docs if d["doc_id"] not in done]
    print(f"corpus {len(docs)} | already labeled {len(done)} | to fill {len(missing)}")
    if not missing:
        print("nothing to fill — corpus complete."); return

    # rough cost guard (Opus 4.8 batch @ 50%): ~470 in + ~40 out tokens/req
    est = len(missing) * (470 * 2.5 + 40 * 12.5) / 1e6
    print(f"estimated cost: ~${est:.2f} (batch, 50% off)")

    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=L.build_requests(missing))
    bid = batch.id
    print(f"batch {bid} submitted | status {batch.processing_status}", flush=True)
    while True:
        b = client.messages.batches.retrieve(bid)
        rc = b.request_counts
        print(f"  {b.processing_status} ok={rc.succeeded} err={rc.errored} proc={rc.processing}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(30)

    fields = ["date", "doc_id", "category", "severity", "relevant", "clean_title"]
    ok = err = bad = 0
    with open(OUT, "a", newline="") as fh:            # APPEND
        w = csv.DictWriter(fh, fieldnames=fields)
        for res in client.messages.batches.results(bid):
            doc_id = int(res.custom_id.split("-")[1])
            d = by_id.get(doc_id)
            if res.result.type != "succeeded":
                err += 1; continue
            text = next((bl.text for bl in res.result.message.content if bl.type == "text"), "")
            obj = C.salvage(text)
            if not obj:
                bad += 1; continue
            w.writerow({"date": d["date"], "doc_id": doc_id, "category": obj["category"],
                        "severity": obj["severity"], "relevant": obj["relevant"],
                        "clean_title": d["title"]})
            ok += 1
    total = len(done) + ok
    print(f"filled {ok} | api-errored {err} | unparseable {bad}")
    print(f"corpus now {total}/{len(docs)} labeled ({total/len(docs)*100:.0f}%)", flush=True)

if __name__ == "__main__":
    main()
