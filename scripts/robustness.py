#!/usr/bin/env python3
"""
Day 19 robustness: re-label a 900-doc sample with a REWORDED (semantically identical) prompt,
and check the result is not an artifact of prompt wording:
  - per-doc severity agreement vs the original prompt (exact / +-1 / Pearson)
  - category agreement
  - daily-severity correlation vs PortWatch on this sample, original-prompt vs reworded-prompt
Writes results/llm_robustness.txt.
"""
import csv, json, random, time
import numpy as np
import anthropic
import llm_collect as C

CATS = ["Port/Terminal Congestion & Delay","Freight Rate & Cost Escalation","Vessel Rerouting & Capacity Loss",
        "Inventory & Goods Shortage","Regulatory, Legal & Geopolitical Risk","Downstream Economic/Market Impact",
        "Off-topic / Not supply-chain"]

# REWORDED prompt — same taxonomy + 1-5 scale, different phrasing/structure.
SYS_ALT = (
    "Task: you are given ONE news headline from around the 2021 Suez Canal blockage "
    "(the Ever Given grounded and blocked the canal, 23-29 March 2021). Decide which supply-chain "
    "risk theme it best fits and how serious a disruption it signals.\n"
    "Themes: " + "; ".join(CATS) + ".\n"
    "Seriousness scale: 5 = major active disruption; 4 = serious; 3 = moderate; 2 = slight/speculative; "
    "1 = none, or the headline is unrelated to the Suez supply-chain event.\n"
    "Base your judgment strictly on the wording of the headline. Reply with ONLY this JSON: "
    '{{"category":"<one theme, copied exactly>","severity":<1-5 integer>,"relevant":<true|false>}}'
)

def main():
    orig = {int(r["doc_id"]): r for r in csv.DictReader(open("results/llm_doc_labels.csv"))}
    docs = [{"doc_id": did, "date": r["date"], "title": r["clean_title"]} for did, r in orig.items()]
    random.seed(123)
    sample = random.sample(docs, 900)
    reqs = [{"custom_id": f"doc-{d['doc_id']}", "params": {
                "model": "claude-opus-4-8", "max_tokens": 120,
                "system": [{"type": "text", "text": SYS_ALT, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": f"Headline: {d['title']}"}]}}
            for d in sample]

    client = anthropic.Anthropic()
    b = client.messages.batches.create(requests=reqs)
    print(f"robustness batch {b.id} | 900 docs (reworded prompt)", flush=True)
    while True:
        s = client.messages.batches.retrieve(b.id)
        if s.processing_status == "ended": break
        print("  ", s.processing_status, s.request_counts.succeeded, flush=True); time.sleep(30)

    gt = {r["date"]: (float(r["capacity"]), float(r["n_total"]))
          for r in csv.DictReader(open("data/ground_truth/portwatch_suez_transits_daily.csv"))}
    alt = {}
    for res in client.messages.batches.results(b.id):
        if res.result.type != "succeeded": continue
        did = int(res.custom_id.split("-")[1])
        o = C.salvage(next((bl.text for bl in res.result.message.content if bl.type == "text"), ""))
        if o: alt[did] = o

    ids = [d for d in alt if d in orig]
    cat_ok = sum(1 for d in ids if alt[d]["category"] == orig[d]["category"])
    s_o = [int(orig[d]["severity"]) for d in ids]; s_a = [alt[d]["severity"] for d in ids]
    exact = sum(1 for a,b_ in zip(s_a,s_o) if a==b_); close = sum(1 for a,b_ in zip(s_a,s_o) if abs(a-b_)<=1)
    r = float(np.corrcoef(s_o, s_a)[0,1])

    def daily_corr(sevmap):
        from collections import defaultdict
        pd = defaultdict(list)
        for d in ids: pd[orig[d]["date"]].append(float(sevmap[d]))
        ser = {dt: sum(v)/len(v) for dt,v in pd.items()}
        days = sorted(dt for dt in ser if dt in gt)
        a = np.array([ser[dt] for dt in days])
        out = []
        for i in (0,1):
            bb = np.array([gt[dt][i] for dt in days]); out.append(np.corrcoef(a,bb)[0,1])
        return out, len(days)
    (o_cap,o_nt),nd = daily_corr({d:orig[d]["severity"] for d in ids})
    (a_cap,a_nt),_  = daily_corr({d:alt[d]["severity"] for d in ids})

    lines = [
        f"ROBUSTNESS (reworded prompt, n={len(ids)} of 900):",
        f"  category agreement: {cat_ok/len(ids)*100:.1f}%",
        f"  severity exact {exact/len(ids)*100:.1f}% | within +/-1 {close/len(ids)*100:.1f}% | Pearson {r:+.3f}",
        f"  daily corr vs capacity (n={nd}): original {o_cap:+.3f}  reworded {a_cap:+.3f}",
        f"  daily corr vs n_total: original {o_nt:+.3f}  reworded {a_nt:+.3f}",
    ]
    print("\n".join(lines))
    open("results/llm_robustness.txt","w").write("\n".join(lines)+"\n")

if __name__ == "__main__":
    main()
