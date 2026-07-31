#!/usr/bin/env python3
"""
Week 2, Day 8-9 — LDA with an NPMI coherence-score sweep to pick k.

- Input : data/processed/suez_corpus_clean.csv  (uses the `lda_tokens` view)
- Sweep : fits scikit-learn LDA for several k, scores each by mean NPMI topic coherence
- Output: results/lda_coherence_by_k.csv     (the sweep, for the "how we picked k" sentence)
          results/lda_topics_k{K}.csv         (top words per topic, for manual labelling)
          results/lda_doc_topics.csv          (per-doc topic weights + dominant topic, for daily severity later)

NPMI coherence is computed intrinsically from document (headline) co-occurrence in this corpus.
Reproducible: fixed random_state, batch learning.

Usage: ./.venv/bin/python scripts/run_lda.py
"""
import csv, os, math, sys
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

IN = "data/processed/suez_corpus_clean.csv"
RESULTS = "results"
SEED = 42
K_GRID = [4, 5, 6, 7, 8, 9, 10, 12, 14]
TOPN = 10                 # top words per topic used for both coherence and labelling
MIN_DF = 5                # a term must appear in >=5 headlines
MAX_DF = 0.40             # drop terms in >40% of headlines (corpus-ubiquitous)

def load_tokens(path):
    rows = list(csv.DictReader(open(path)))
    docs, meta = [], []
    for r in rows:
        toks = (r.get("lda_tokens") or "").strip()
        if not toks:
            continue                      # LDA-unusable doc (LLM still uses it)
        docs.append(toks)
        meta.append({"date": r["date"], "clean_title": r["clean_title"]})
    return docs, meta

def npmi_coherence(topics_word_idx, Xbin, D, eps=1e-12):
    """Mean pairwise NPMI over the top words of each topic, averaged across topics."""
    # co-doc-frequency only for the words we need
    needed = sorted({w for t in topics_word_idx for w in t})
    pos = {w: i for i, w in enumerate(needed)}
    sub = Xbin[:, needed]                              # D x |needed| binary
    cooc = (sub.T @ sub).toarray().astype(float)       # |needed| x |needed|
    df = np.asarray(sub.sum(axis=0)).ravel().astype(float)
    scores = []
    for t in topics_word_idx:
        pairs, s = 0, 0.0
        for a in range(len(t)):
            for b in range(a + 1, len(t)):
                wa, wb = pos[t[a]], pos[t[b]]
                p_ab = cooc[wa, wb] / D
                if p_ab <= 0:
                    npmi = -1.0                        # never co-occur -> worst
                else:
                    p_a, p_b = df[wa] / D, df[wb] / D
                    npmi = (math.log(p_ab / (p_a * p_b + eps) + eps)) / (-math.log(p_ab + eps))
                s += npmi; pairs += 1
        scores.append(s / pairs if pairs else 0.0)
    return float(np.mean(scores))

def top_words(model, feature_names, topn):
    out = []
    for comp in model.components_:
        idx = comp.argsort()[::-1][:topn]
        out.append(list(idx))
    return out

def main():
    os.makedirs(RESULTS, exist_ok=True)
    docs, meta = load_tokens(IN)
    print(f"LDA-usable documents: {len(docs)}")

    vec = CountVectorizer(min_df=MIN_DF, max_df=MAX_DF, token_pattern=r"[a-z]+")
    X = vec.fit_transform(docs)
    Xbin = (X > 0).astype(int)
    D = X.shape[0]
    vocab = vec.get_feature_names_out()
    print(f"document-term matrix: {X.shape[0]} docs x {X.shape[1]} terms\n")

    # ---- coherence sweep ----
    sweep = []
    for k in K_GRID:
        lda = LatentDirichletAllocation(n_components=k, random_state=SEED,
                                        learning_method="batch", max_iter=30)
        lda.fit(X)
        tw = top_words(lda, vocab, TOPN)
        coh = npmi_coherence(tw, Xbin, D)
        sweep.append((k, coh))
        print(f"  k={k:2d}   NPMI coherence = {coh:+.4f}")

    with open(f"{RESULTS}/lda_coherence_by_k.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["k", "npmi_coherence"]); w.writerows(sweep)

    best_k = max(sweep, key=lambda x: x[1])[0]
    print(f"\n>>> best k by NPMI coherence: {best_k}")

    # ---- fit final model at best k ----
    lda = LatentDirichletAllocation(n_components=best_k, random_state=SEED,
                                    learning_method="batch", max_iter=50)
    W = lda.fit_transform(X)                     # doc-topic weights (unnormalized)
    W = W / W.sum(axis=1, keepdims=True)         # normalize to distribution
    tw = top_words(lda, vocab, 12)

    print(f"\n=== TOP WORDS PER TOPIC (k={best_k}) — for manual labelling ===")
    with open(f"{RESULTS}/lda_topics_k{best_k}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["topic", "top_words", "n_docs_dominant"])
        dom = W.argmax(axis=1)
        for t in range(best_k):
            words = ", ".join(vocab[i] for i in tw[t])
            ndom = int((dom == t).sum())
            print(f"  Topic {t}: {words}   [{ndom} docs]")
            w.writerow([t, words, ndom])

    # ---- per-doc topic weights + dominant topic (for daily severity aggregation) ----
    with open(f"{RESULTS}/lda_doc_topics.csv", "w", newline="") as f:
        cols = ["date", "dominant_topic"] + [f"topic_{t}" for t in range(best_k)] + ["clean_title"]
        w = csv.writer(f); w.writerow(cols)
        for i, m in enumerate(meta):
            w.writerow([m["date"], int(W[i].argmax())] +
                       [f"{W[i][t]:.4f}" for t in range(best_k)] + [m["clean_title"]])

    print(f"\nsaved -> {RESULTS}/lda_coherence_by_k.csv, lda_topics_k{best_k}.csv, lda_doc_topics.csv")

if __name__ == "__main__":
    main()
