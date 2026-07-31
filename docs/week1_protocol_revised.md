# Week 1 Research Protocol: LDA vs. LLM Risk Extraction — 2021 Suez Canal Crisis

## 1. Event Lock-In
| Field | Detail |
|---|---|
| Event | 2021 Suez Canal Crisis (Ever Given grounding) |
| Start/End | March 23–29, 2021 |
| Analysis window | March 1 – April 30, 2021 (61 daily points) |
| Why it fits | Bounded 6-day event, high global news volume (GDELT English coverage peaks at ~4,756 articles on Mar 29), clean external physical ground truth (IMF PortWatch daily Suez Canal transit data moved directly in response to the blockage — daily transits collapsed to just 2 ships on Mar 25, 2021) |

## 2. Scope Statement
This study compares LDA topic modeling against LLM-based risk extraction on English-language **news headlines** collected during the 2021 Suez Canal blockage (March 1 – April 30, 2021), to determine whether the two methods identify materially different supply chain risk topics and severity levels from the same disruption. We measure daily severity signals derived from each method against IMF PortWatch daily Suez Canal transit calls (n_total) and transit trade volume (capacity) as an external ground truth — capturing the physical throughput disruption severity of the blockage rather than freight-rate or cost movements.

## 3. Text Corpus
| Field | Detail |
|---|---|
| Source | GDELT DOC 2.0 API — English news headlines (the original X/Twitter plan was abandoned: no usable public dataset exists and X full-archive access is paywalled/enterprise-only in 2026) |
| Existing dataset found? | N — checked Kaggle / Zenodo / HuggingFace / GitHub; nothing usable (tweet-ID sets can't be rehydrated without the paid X API) |
| Query | `("Suez Canal" OR "Ever Given") sourcelang:english`, Mar 1 – Apr 30 2021; one call/day capped at 250 relevance-ranked headlines |
| Document unit | Article **headline (title)** + metadata — no article body text (deliberate, reproducible choice) |
| Actual doc count | **4,682 distinct headlines, all 61 days gap-free** (target was 3,000–8,000 clean docs) |
| Format/location | CSV, `/data/raw/suez_corpus.csv` (columns: date, seendate, title, domain, sourcecountry, url) |
| Bonus signal | Daily news-coverage volume series → `/data/raw/gdelt_daily_news_volume.csv` (candidate second severity signal) |
| Reproducible fetcher | `/scripts/harvest_gdelt_suez.py` |
| Status | ✅ Done |

## 4. Severity Ground-Truth Data
| Field | Detail |
|---|---|
| Signal | IMF PortWatch daily Suez Canal transit calls (n_total) and daily transit trade volume (capacity), portid = 'chokepoint1', portname = 'Suez Canal' |
| Source | "Daily Chokepoint Transit Calls and Trade Volume Estimates", IMF PortWatch (item id 42132aa4e2fc4d41bdaf9a445f688931). Dataset page: portwatch.imf.org/datasets/42132aa4e2fc4d41bdaf9a445f688931_0 · API: services9.arcgis.com/weJ1QsnbMYJlCHdG/ArcGIS/rest/services/Daily_Chokepoints_Data/FeatureServer/0/query — free, usable **with attribution** (cite IMF PortWatch + Arslanalp et al.); do NOT re-host the raw CSV — ship a fetch script instead |
| Granularity | Daily, since 2019-01-01 — analysis window now spans March 1 – April 30, 2021 = **61 daily points**, no gaps (baseline ~55–65 transits/day, collapsing to 2 ships on Mar 25 with capacity from ~2.9M down to 43K, then an above-baseline rebound Mar 30–Apr 4 as the backlog cleared) |
| Variables | capacity is the primary severity variable (~98% drop, continuous); n_total is the secondary/robustness signal |
| Nature / limitation | AIS-derived modeled estimate, not official Suez Canal Authority counts (note in Limitations) |
| Status | ✅ Done → `/data/ground_truth/portwatch_suez_transits_daily.csv` (61 rows) |

## 5. Preprocessing Pipeline
> Rewritten for the news-headline corpus. The original tweet-era pipeline (RT/emoji/bot rules) is obsolete and does not apply.

| Step | Detail |
|---|---|
| Dedup | Exact within-day normalized-title dedup already applied during harvest; **still to add**: collapse near-duplicate syndicated headlines across outlets (same wire story) |
| Language filter | Already English-only via GDELT `sourcelang:english`; spot-check with langdetect |
| Boilerplate removal | Strip outlet suffixes/branding (e.g. " \| Reuters", " - The Guardian"), aggregator tags; handle blank-country aggregator rows |
| LLM input | Light-touch — keep casing/punctuation, drop boilerplate suffixes only |
| LDA input | Lowercase → tokenize → remove stopwords (incl. corpus-ubiquitous terms if the coherence sweep demands) → strip punctuation/numbers → lemmatize → drop rare/short tokens; consider daily pooling if per-headline documents prove too sparse for LDA |
| Config | `/scripts/preprocessing_config.yaml` |
| Same underlying doc set for both? | Y |
| Status | 🟡 IN PROGRESS — immediate next step (config being rewritten from tweet-era to headline-era) |

## 6. Risk Taxonomy
1. Port/Terminal Congestion & Delay
2. Freight Rate & Cost Escalation
3. Vessel Rerouting & Capacity Loss
4. Inventory & Goods Shortage
5. Regulatory, Legal & Geopolitical Risk
6. Downstream Economic/Market Impact (optional)

## 7. End-of-Week 1 Checklist
| Item | Status |
|---|---|
| Frozen dataset | ✅ 4,682 GDELT English news headlines, 61 days gap-free (Mar 1 – Apr 30) |
| Frozen ground-truth series | ✅ PortWatch daily Suez transit CSV, 61 days (capacity + n_total) |
| Bonus daily news-volume series | ✅ Pulled (`gdelt_daily_news_volume.csv`) |
| Preprocessing pipeline/config | 🟡 In progress — headline rewrite (tweet config obsolete) |
| Scope statement | ✅ Done (updated for news corpus + widened window) |
| Risk taxonomy | ✅ Done |
| BDCAT page limit / template / anonymization | ⬜ Still to confirm for current cycle |
