# Paper Summary — LDA vs. LLM Risk Extraction, 2021 Suez Canal Crisis
*Complete reference for the paper. Everything paper-relevant, as of 2026-07-30. Target: IEEE BDCAT short (4-page) track.*
*All analysis complete and frozen. Remaining work = writing only.*

## 1. Research question & framing
An **audit**: much published supply-chain-risk (SCM) crisis-text research runs on **LDA topic modeling**. Do the risk topics and **severity** an LLM extracts from the same crisis text agree with LDA — and where they diverge, which better tracks what physically happened? Framed as an audit of a widely-used method, not a tool bake-off.

## 2. Novel contribution
First to pair an LDA-vs-LLM extraction comparison with a **severity-calibration check against a real, external, physical ground truth** (daily Suez transit volume, IMF PortWatch) — rather than judging the two methods only against each other.

## 3. Event & window
Ever Given grounding, **Mar 23–29 2021**. Analysis window **Mar 1 – Apr 30 2021 = 61 daily points.**

## 4. Data
**Corpus (text):** GDELT DOC 2.0 English **news headlines** (tweet plan abandoned — no usable public dataset; X full-archive paywalled in 2026). Query `("Suez Canal" OR "Ever Given") sourcelang:english`. Headlines only, no article bodies.
- Raw: **4,682** distinct headlines, 61 days gap-free.
- After the frozen preprocessing pipeline: **4,529** (899 outlet-boilerplate suffixes stripped, 152 within-day syndication near-dups removed, 1 non-English).
- Bonus: daily news-volume series (used as a baseline).

**Neutral relevance gate** (fixed keyword rule, independent of both methods) → **2,510 of 4,529 relevant (55%)**. Relevance by period: **Mar 1–22 = 6%, Mar 23–31 = 95%, Apr = 50%** (quantifies the off-topic confound).

**Ground truth:** IMF PortWatch daily Suez transit (`portid=chokepoint1`), 61 days.
- **`capacity`** = primary (daily transit trade volume; ~98% drop, **2 ships on Mar 25** vs ~55–65/day baseline).
- **`n_total`** = secondary (daily transit count).
- AIS-derived **modeled estimate**, not official SCA counts (stated limitation). Cite IMF PortWatch + Arslanalp et al.; ship a fetch script, don't re-host raw.

## 5. Methods
**Shared frozen preprocessing** (one config, both methods). Two views/doc: `clean_title` (LLM), `lda_tokens` (LDA, lemmatized).

**LDA:** scikit-learn (gensim won't build on Python 3.14), seed 42, min_df=5, max_df=0.40. **NPMI coherence sweep k=4–14 → k=7** (NPMI −0.081; all k negative — expected/deliberate for ~7-token headlines). 7 topics hand-labeled category+severity; per-doc severity = Σ topic_weight×topic_severity, daily mean.

**LLM:** Claude Opus 4.8, one fixed cached prompt, **one headline/request via Message Batches API** (50% cost), **plain-JSON** output `{category, severity 1–5, relevant}` (constrained-decoder/structured-output caused ~50% max-token runaways — plain JSON fixed it; reproducibility footnote). All **4,529 labeled**; **self-abstained on 55%** (matches the neutral gate). Prompt frozen in `results/llm_prompt.txt`.

**Shared 6-category taxonomy** + explicit **"Off-topic / Not supply-chain"** (low-risk) class: Port/Terminal Congestion & Delay; Freight Rate & Cost Escalation; Vessel Rerouting & Capacity Loss; Inventory & Goods Shortage; Regulatory-Legal-Geopolitical; Downstream Economic/Market Impact.

**Two corpus conditions:** (a) **full** — LDA can't abstain, LLM can (abstention = a real capability); (b) **filtered** — neutral gate keeps only on-topic docs (isolates severity calibration from junk-filtering).

## 6. HEADLINE RESULT — severity calibration (Pearson **and** Spearman; bootstrap 95% CI)

**Filtered corpus (fair test), vs capacity (n=54):**
| Method | Pearson [95% CI] | Spearman |
|---|---|---|
| **LLM** | **−0.419 [−0.633, −0.098]** ✅ excl. 0 | **−0.211** |
| LDA | −0.306 [−0.571, +0.064] ✗ | −0.072 |
| Volume baseline | −0.171 [−0.502, +0.242] ✗ | +0.026 |

**Filtered, vs n_total (n=54):** LLM **−0.494 [−0.675, −0.207], Sp −0.334** · LDA −0.333 [−0.586, +0.019], Sp −0.129 · Volume −0.284 [crosses 0], Sp −0.071.

**Full corpus, vs capacity (n=61):** Volume −0.510 [−0.733, −0.111] · LLM −0.431 [−0.679, −0.036] · LDA −0.399 [−0.688, +0.066] (all Spearman ≈ 0).

**Reading:** On the fair corpus the **LLM is the only method whose CI excludes zero** and **the only one tracking day-to-day severity ordering** (Spearman). LDA & article-count detect only the event **spike**; the LLM additionally reads **gradation** — the thesis. Volume "wins" full-corpus (−0.51) but **collapses filtered (−0.17)** → its edge was off-topic salience, validating the two-condition design. **Severity dynamic range: LLM sd 0.93 (range 1.0–4.3) vs LDA sd 0.17** (LLM uses the scale).

## 7. Topic agreement (RQ part 1)
- **Filtered-corpus exact category agreement (LDA vs LLM): 60%** (1,209/2,010) — methods assign materially different topics ~40% of the time.
- **Abstention asymmetry:** LLM labels **53% Off-topic**, LDA **0%** (bag-of-words force-assigns).
- **LDA never uses "Freight Rate & Cost Escalation"**; the LLM does (72 docs) — a topic the LDA model missed.
- Confusion matrix in `results/week3_topic_agreement.txt`. (LDA 7 topics → canonical: T0 Inventory, T1 Vessel, T2 Regulatory, T3/T4 Downstream, T5/T6 Port.)

## 8. Reliability & robustness (all validation passed)
- **Stability (test-retest, 100 docs):** category 96% exact; severity 90% exact / **100% within ±1**; run-to-run **Pearson +0.971**. → numbers not run-to-run noise.
- **Robustness (reworded prompt, 900 docs):** severity 83.4% exact / **99.3% within ±1**, Pearson **+0.943**; daily correlation essentially unchanged (capacity −0.438→−0.427; n_total −0.515→−0.518); category 77.2%. → not a prompt artifact; **prompt-sensitivity closed**.
- **Second coder (independent LLM annotator on 7 LDA topics, blind):** category 2/7 (κ=+0.22 — low, evidence LDA topics are hard to categorize); severity 7/7 within ±1, Pearson +0.42. **LDA correlation holds under BOTH coders** (capacity −0.306/−0.237; n_total −0.333/−0.296) → single-coder attack defused; LLM still leads.
- **Identical doc set:** LLM 4,529 = LDA 4,528 + 1 empty-token doc (expected). **0 hallucinated categories** (171 casing variants normalized).

## 9. Qualitative examples (Day 20)
- **"Egypt's first female ship captain Marwa Elselehdar blamed for blocking the Suez Canal [despite being nowhere near it]"** → LLM Off-topic/sev1; LDA Port Congestion/sev4.9. A misinformation/human-interest story with trigger words — LDA's bag-of-words takes the bait, the LLM doesn't. (Standout example.)
- **"Greek and U.S. Naval Forces conduct passing exercise in Persian Gulf"** → LLM Off-topic; LDA forced Regulatory/Geopolitical sev4 (matched "naval/gulf").
- More divergence cases in `results/week3_topic_agreement.txt`.

## 10. Limitations (state plainly)
Single event; n=54–61 days (wide CIs); headlines-only + English-only; PortWatch is a modeled AIS estimate; LDA modest coherence on short text; Spearman modest (−0.21/−0.33) = "only method with non-trivial rank signal," not "strong"; single severity proxy.

## 11. Status & housekeeping
- **DONE & FROZEN:** data, ground truth, preprocessing, LDA, LLM extraction (4,529), head-to-head, topic agreement, stability, robustness, second coder, qualitative examples.
- **REMAINING:** writing only (Weeks 4–5) to the section budget in `docs/research_plan_revised.md`.
- Housekeeping: **not under git** (recommend `git init`); BDCAT page-limit/template/anonymization unconfirmed; **rotate the API key** (pasted in chat); ~$3 credits left (writing needs no API).

## Key files (all under /Users/mac/suez-lda-vs-llm/)
- Ground truth: `data/ground_truth/portwatch_suez_transits_daily.csv`
- Corpus: `data/processed/suez_corpus_clean.csv`; filtered: `data/processed/suez_corpus_filtered.csv`; relevance: `data/processed/corpus_relevance.csv`
- LLM: `results/llm_doc_labels.csv`, `results/llm_daily_severity*.csv`, `results/llm_prompt.txt`, `results/llm_spotcheck_50.csv`, `results/llm_stability.txt`, `results/llm_robustness.txt`
- LDA: `results/lda_*` (topics, doc_topics, labels, coder2 labels, 3 severity variants, coherence)
- Analysis: `results/week3_topic_agreement.txt`; reproduce head-to-head via `scripts/analyze_severity.py`
- Baselines: `data/raw/gdelt_daily_news_volume.csv`, `results/relevance_daily_counts.csv`
