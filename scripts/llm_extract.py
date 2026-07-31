#!/usr/bin/env python3
"""
Week 2, Day 10-12 — LLM risk/severity extraction via the Message Batches API.

Why batches + one-headline-per-request:
  - Reliable: a single-item request can't under-generate (the failure mode of multi-item batches).
  - Cheap: Batches API bills at 50% of standard rates.
  - Hands-off: Anthropic processes asynchronously; we submit, poll, collect.

Model: claude-opus-4-8 (fixed; recorded). One fixed, cached system prompt.
Structured output => category constrained to the taxonomy, severity to 1-5, plus a relevance flag.

Auth: reads ANTHROPIC_API_KEY from the environment.
Input : data/processed/suez_corpus_clean.csv (clean_title)
Output: results/llm_doc_labels.csv (date, doc_id, category, severity, relevant, clean_title)

Usage: ./.venv/bin/python scripts/llm_extract.py
"""
import csv, json, os, time
import anthropic

MODEL = "claude-opus-4-8"
IN = "data/processed/suez_corpus_clean.csv"
OUT = "results/llm_doc_labels.csv"
PROMPT_LOG = "results/llm_prompt.txt"

CATEGORIES = [
    "Port/Terminal Congestion & Delay",
    "Freight Rate & Cost Escalation",
    "Vessel Rerouting & Capacity Loss",
    "Inventory & Goods Shortage",
    "Regulatory, Legal & Geopolitical Risk",
    "Downstream Economic/Market Impact",
    "Off-topic / Not supply-chain",
]

SYSTEM = f"""You are a supply-chain risk analyst labeling a single short NEWS HEADLINE about the March 2021 Suez Canal blockage (the container ship Ever Given ran aground, blocking the canal Mar 23-29 2021).

Assign exactly one risk category and a severity score to the headline.

CATEGORIES:
1. Port/Terminal Congestion & Delay — the physical blockage, grounding, refloating, vessel backlog, canal closure, traffic jams.
2. Freight Rate & Cost Escalation — shipping costs, freight rates, insurance, tariffs.
3. Vessel Rerouting & Capacity Loss — ships diverting (e.g. Cape of Good Hope), lost capacity, schedule disruption.
4. Inventory & Goods Shortage — stockouts, delayed goods, empty shelves, specific commodities stuck.
5. Regulatory, Legal & Geopolitical Risk — compensation, vessel seizure, liability, authorities, geopolitics.
6. Downstream Economic/Market Impact — effect on global trade, GDP, markets, supply chains broadly.
7. Off-topic / Not supply-chain — headline is not about the Suez disruption or its supply-chain effects.

SEVERITY (integer 1-5):
5 = severe, active, large-scale disruption. 4 = significant. 3 = moderate/developing. 2 = minor/speculative. 1 = negligible, or off-topic.

Judge only from the headline text; do not infer beyond it. Label sarcasm/jokes by their actual supply-chain content (usually low).

Respond with ONLY a compact JSON object and nothing else:
{{"category":"<exactly one category name from the list above>","severity":<integer 1-5>,"relevant":<true|false>}}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": CATEGORIES},
        "severity": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "relevant": {"type": "boolean"},
    },
    "required": ["category", "severity", "relevant"],
    "additionalProperties": False,
}

def load_docs():
    rows = list(csv.DictReader(open(IN)))
    return [{"doc_id": i, "date": r["date"], "title": r["clean_title"]}
            for i, r in enumerate(rows) if r.get("clean_title", "").strip()]

def build_requests(docs):
    reqs = []
    for d in docs:
        reqs.append({
            "custom_id": f"doc-{d['doc_id']}",
            "params": {
                "model": MODEL,
                "max_tokens": 120,      # plain JSON is ~35 tokens; no constrained-decoder runaway
                "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": f"Headline: {d['title']}"}],
            },
        })
    return reqs

def main():
    os.makedirs("results", exist_ok=True)
    with open(PROMPT_LOG, "w") as f:
        f.write(f"MODEL: {MODEL}\napproach: Message Batches API, 1 headline/request\n\n=== SYSTEM ===\n{SYSTEM}\n")

    client = anthropic.Anthropic()
    docs = load_docs()
    by_id = {d["doc_id"]: d for d in docs}
    print(f"submitting {len(docs)} requests to the Batches API...", flush=True)

    batch = client.messages.batches.create(requests=build_requests(docs))
    bid = batch.id
    print(f"batch id: {bid} | status: {batch.processing_status}", flush=True)

    while True:
        b = client.messages.batches.retrieve(bid)
        rc = b.request_counts
        print(f"  status={b.processing_status} done={rc.succeeded} err={rc.errored} "
              f"proc={rc.processing}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(30)

    # collect results
    fields = ["date", "doc_id", "category", "severity", "relevant", "clean_title"]
    n_ok = n_err = 0
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for res in client.messages.batches.results(bid):
            doc_id = int(res.custom_id.split("-")[1])
            d = by_id.get(doc_id)
            if res.result.type != "succeeded":
                n_err += 1
                continue
            text = next(bl.text for bl in res.result.message.content if bl.type == "text")
            obj = json.loads(text)
            w.writerow({"date": d["date"], "doc_id": doc_id, "category": obj["category"],
                        "severity": obj["severity"], "relevant": obj["relevant"],
                        "clean_title": d["title"]})
            n_ok += 1
    print(f"DONE: {n_ok} labeled, {n_err} errored -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
