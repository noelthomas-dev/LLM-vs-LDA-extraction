#!/usr/bin/env python3
"""
Preprocess the Suez news-headline corpus into ONE shared cleaned document set with two views:
  - clean_title : light-touch text for the LLM (casing/punctuation kept, boilerplate removed)
  - lda_tokens  : normalized bag-of-words for LDA (lowercase, stopworded, lemmatized)
Driven entirely by scripts/preprocessing_config.yaml so every decision is documented in one place.

Usage:  ./.venv/bin/python scripts/preprocess.py
"""
import csv, re, sys, yaml
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

CONFIG = "scripts/preprocessing_config.yaml"

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def latin_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if ord(c) < 128) / len(letters)

def strip_boilerplate(title, delims, max_tail, min_head, max_passes):
    t = title.strip()
    for _ in range(max_passes):
        best = -1
        for d in delims:
            idx = t.rfind(d)
            if idx > best:
                cand_idx, cand_d = idx, d
                best = idx
        if best == -1:
            break
        head, tail = t[:best].strip(), t[best + len(cand_d):].strip()
        if head and len(tail.split()) <= max_tail and len(head.split()) >= min_head:
            t = head
        else:
            break
    return t

def norm_key(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def make_lda_tokens(text, stop, min_len, lemm):
    toks = re.findall(r"[a-z]+", text.lower())
    out = []
    for w in toks:
        if len(w) < min_len or w in stop:
            continue
        w = lemm.lemmatize(lemm.lemmatize(w, "n"), "v")   # noun then verb
        if len(w) < min_len or w in stop:
            continue
        out.append(w)
    return out

def main():
    cfg = load_config(CONFIG)
    inp = cfg["corpus"]["input"]; outp = cfg["corpus"]["output"]
    tf = cfg["corpus"]["text_field"]; df = cfg["corpus"]["date_field"]

    bl = cfg["boilerplate"]
    lda = cfg["lda_view"]
    stop = set(stopwords.words("english")) | set(lda.get("extra_stopwords", []))
    lemm = WordNetLemmatizer()
    min_ratio = cfg["language"]["min_latin_char_ratio"]

    rows = list(csv.DictReader(open(inp)))
    n_in = len(rows)

    stats = Counter()
    seen_per_day = set()
    empty_lda = 0
    kept = []
    vocab = Counter()
    tokcounts = []

    for r in rows:
        title = (r.get(tf) or "").strip()
        if not title:
            stats["dropped_empty"] += 1; continue
        # language safety net
        if latin_ratio(title) < min_ratio:
            stats["dropped_nonenglish"] += 1; continue
        # boilerplate
        clean = strip_boilerplate(title, bl["delimiters"], bl["max_trailing_tokens"],
                                  bl["min_head_tokens"], bl["max_passes"])
        if clean != title:
            stats["boilerplate_stripped"] += 1
        if not clean:
            stats["dropped_empty"] += 1; continue
        # within-day near-duplicate dedup
        key = (r[df], norm_key(clean))
        if key in seen_per_day:
            stats["dedup_removed"] += 1; continue
        seen_per_day.add(key)
        # lda view
        toks = make_lda_tokens(clean, stop, lda["min_token_len"], lemm)
        if not toks:
            empty_lda += 1
        vocab.update(toks); tokcounts.append(len(toks))
        kept.append({
            "date": r[df], "seendate": r.get("seendate", ""),
            "clean_title": clean, "lda_tokens": " ".join(toks),
            "domain": r.get("domain", ""), "sourcecountry": r.get("sourcecountry", ""),
            "url": r.get("url", ""),
        })

    # write output
    import os; os.makedirs(os.path.dirname(outp), exist_ok=True)
    fields = ["date","seendate","clean_title","lda_tokens","domain","sourcecountry","url"]
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(kept)

    # report
    per_day = Counter(k["date"] for k in kept)
    print("="*60)
    print("PREPROCESSING REPORT")
    print("="*60)
    print(f"input documents .............. {n_in}")
    print(f"  dropped: empty title ....... {stats['dropped_empty']}")
    print(f"  dropped: non-English ....... {stats['dropped_nonenglish']}")
    print(f"  boilerplate suffix stripped  {stats['boilerplate_stripped']}")
    print(f"  near-dup (within-day) removed {stats['dedup_removed']}")
    print(f"SURVIVING documents .......... {len(kept)}")
    print(f"days covered ................. {len(per_day)} of 61  (min/day {min(per_day.values())}, max/day {max(per_day.values())})")
    print(f"docs with EMPTY lda_tokens ... {empty_lda}  (LDA-unusable; LLM still fine)")
    print(f"LDA vocabulary size .......... {len(vocab)} unique lemmas")
    print(f"avg tokens/doc (LDA view) .... {sum(tokcounts)/len(tokcounts):.1f}")
    print(f"top 15 lemmas ................ {', '.join(w for w,_ in vocab.most_common(15))}")
    print(f"\noutput -> {outp}")

if __name__ == "__main__":
    main()
