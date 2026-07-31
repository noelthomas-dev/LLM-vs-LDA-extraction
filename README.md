# LDA vs. LLM Risk Extraction — 2021 Suez Canal Crisis

Short (4-page) paper for IEEE BDCAT. Tests whether an LLM extracts a better-calibrated
supply-chain-risk **severity** signal than LDA from the same news text, validated against
an external physical ground truth (daily Suez Canal transit volume, IMF PortWatch).

**Event:** Ever Given grounding, Mar 23–29 2021 · **Window:** Mar 1 – Apr 30 2021 (61 daily points)

## Layout
```
data/
  raw/        suez_corpus.csv              4,682 GDELT English news headlines, 61 days
              gdelt_daily_news_volume.csv  daily news-coverage count (bonus signal)
              harvest.log
  ground_truth/
              portwatch_suez_transits_daily.csv   61-day transit ground truth (capacity, n_total)
  processed/  suez_corpus_clean.csv        4,529 docs, two views: clean_title (LLM) + lda_tokens (LDA)
scripts/
  harvest_gdelt_suez.py       reproducible corpus fetcher (GDELT DOC 2.0 API)
  preprocess.py               config-driven preprocessing pipeline
  preprocessing_config.yaml   every preprocessing decision, documented
docs/
  research_plan_revised.md    full 5-week plan (current state)
  week1_protocol_revised.md   week-1 protocol (current state)
```

## Run (from this folder)
```bash
./.venv/bin/python scripts/preprocess.py        # raw -> processed
# ./.venv/bin/python scripts/harvest_gdelt_suez.py   # re-fetch corpus (slow; rate-limited)
```
All scripts use paths relative to this project root, so run them from here.

## Data provenance / terms
- **PortWatch** (ground truth): free, use **with attribution** (cite IMF PortWatch + Arslanalp et al.).
  Do NOT re-host the raw CSV — regenerate via the API. AIS-derived estimate, not official SCA counts.
- **GDELT** (corpus): headlines + metadata only (no article bodies), English-only.

## Status
Week 1 (data + preprocessing) done. Next: Week 2 — LDA coherence sweep for k, then LLM extraction.
