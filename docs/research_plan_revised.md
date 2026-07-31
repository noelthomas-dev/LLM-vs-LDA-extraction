Research question: For a given supply chain disruption (the 2021 Suez Canal blockage), do LLM-extracted risk topics and severity scores from social media/news text actually agree with what an older method like LDA extracts from the same data — and if they diverge, which one better tracks what really happened?

Why it matters: A lot of published supply-chain-risk research (COVID, Ukraine war, etc.) is built on LDA topic modeling, which is known to struggle with nuance, framing, and fast-evolving terminology. Nobody's actually tested whether swapping in a modern LLM would give materially different — or more accurate — risk signals from the same underlying event data. If it does, that raises a real question about how much to trust the existing LDA-based literature.

What makes it a contribution, not just another LDA-vs-LLM bake-off: general LDA-vs-LLM topic comparisons already exist, and LDA-based SCM crisis-text papers already exist — but nobody has combined them with a severity-calibration check against a real external, physical ground truth (daily Suez Canal transit volume from IMF PortWatch, which collapses to near-zero during the blockage and rebounds as the backlog clears). That's your headline result: whose extracted severity signal actually correlates better with what really happened on the ground.

---
LENGTH: 4 page (short track) paper

CURRENT STATUS: Week 1 (data acquisition) COMPLETE. All three data assets collected, verified, and aligned at 61 daily points (Mar 1 – Apr 30, 2021). Corpus is GDELT English news headlines (the tweet plan was abandoned — see Week 1). Next up = adapt the preprocessing config for headlines, then Week 2.

---
Week 1 — Scope, data, freeze design  ✅ DONE

Day 1–2: Lock the event (Suez Canal blockage, Mar 2021 — bounded, high news/social volume, and a clean daily physical ground truth via IMF PortWatch Suez Canal transit volume). ✅ Event locked; scope statement written. STILL OPEN: confirm BDCAT's current short-paper page limit, template, and IEEE/ACM format for this cycle — do this before drafting.

Day 3–4: Corpus acquisition — outcome differs from the original plan. Searched Zenodo/Kaggle/HuggingFace/GitHub for an existing Suez/Ever Given tweet dataset: none usable exists, and X's full-archive API is paywalled/enterprise-only in 2026 (rehydrating tweet-ID datasets also requires the paid API). PIVOTED to GDELT English news headlines — free, reproducible, and in-scope per the RQ's "social media/news." Collected 4,682 distinct headlines across all 61 days, gap-free (Mar 1 – Apr 30, 2021), one API call/day capped at 250 relevance-ranked headlines. Documents = article titles only (no body text). → /data/raw/suez_corpus.csv. Bonus: daily news-coverage volume series pulled in one call → /data/raw/gdelt_daily_news_volume.csv (a second candidate severity signal). Reproducible fetcher: /scripts/harvest_gdelt_suez.py.
In parallel: PortWatch daily transit series pulled and confirmed for the FULL Mar 1 – Apr 30 window at daily granularity (61 points, no gaps, no hand-transcription). Two ground-truth variables retained: capacity (primary — ~98% drop, collapses to 43K on Mar 25) and n_total (transit count, secondary/robustness). → /data/ground_truth/portwatch_suez_transits_daily.csv.
NOTE: window was widened from the original Mar 16 – Apr 5 (~20 points) to Mar 1 – Apr 30 (61 points) to give the severity correlation real statistical footing at a big-data venue.

Day 5–7: Build one frozen preprocessing pipeline used identically by both methods. Document every decision in a short config file — this is your defense against the "unfair comparison" objection, and for a short paper you'll only get one sentence to describe it, so the decisions need to be simple and justifiable. STATUS: 🟡 IMMEDIATE NEXT STEP — the original config was written for tweets (emoji/RT/bot-removal rules); it must be rewritten for news headlines (no RTs, no emojis; instead handle wire-service duplication, outlet boilerplate/suffixes, and near-duplicate syndicated titles).

Deliverable: frozen dataset ✅ (4,682 headlines, 61 days); frozen daily ground-truth series ✅ (61 days, capacity + n_total); documented pipeline 🟡 (needs headline rewrite).

Week 2 — Run both pipelines

Day 8–9: LDA with a coherence-score sweep to pick k (don't skip this — it's cheap to run and immunizes you against a common reviewer nitpick). You + one coder manually label each topic with a category + severity tag from a small fixed taxonomy (5–7 categories max, e.g., port congestion, cost/insurance, delay, rerouting, geopolitical). Note: with headlines as documents, expect topics to be tighter and more entity-driven than they would be on noisy tweets.

Day 10–12: LLM extraction with a single fixed prompt against the same taxonomy, run at document (headline) level, aggregated to a daily severity score. Run a 100-doc subset twice to confirm stability — one sentence in the paper, cheap insurance. Use the latest capable Claude model for extraction and record the exact model ID + prompt for reproducibility.

Day 13–14: Spot-check ~50 LLM outputs for garbage/hallucinated categories. Confirm both methods ran on the identical headline set.

Deliverable: LDA topics + human severity labels; LLM topics + severity labels; both on the shared taxonomy; two daily severity time series.

Week 3 — Analysis (this is now your whole paper's payload)

Day 15–16: Topic-level agreement between the two methods on the shared taxonomy (one confusion matrix or agreement score — pick one metric, not several).

Day 17–18: Severity calibration — correlate both daily severity series against the daily PortWatch transit series. This produces the single headline number: "LLM severity correlates at r=X vs LDA's r=Y with the daily canal-transit disruption, lag of Z days." This is the entire reason the paper exists; don't let it get buried. You now have 61 aligned daily points (not the ~20 of the original narrower window), which is enough for a real correlation and a lead/lag check. Because N is still modest, report the result with effect size + the overlay figure first, and back the correlation with bootstrap/permutation confidence intervals rather than leaning on an asymptotic p-value; comparing the two correlations (LLM vs LDA on the same points) is low-powered, so lead with how each tracks the collapse-and-rebound, not just significance.

Day 19: One robustness check only — rerun LDA at k±3 or the LLM with a lightly reworded prompt, confirm the direction of the result holds. One sentence, one supplementary line in a table. Second robustness signal is already in hand: repeat the correlation against n_total (transit count) as well as capacity, and optionally against the GDELT daily news-volume series — showing the result isn't an artifact of one ground-truth choice, with no extra data collection needed.

Day 20: Pick 2–3 sharp qualitative examples — a headline whose nuance/framing the LLM classified correctly but LDA's bag-of-words missed (e.g., implicit severity, negation, or an entity-specific risk), plus one LLM overreach case. These earn their space by being genuinely illustrative, not decorative. (Headlines carry less sarcasm than tweets, so lean on framing/implicit-severity examples rather than sarcasm.)

Day 21: Freeze every number. No further analysis changes.

Deliverable: final table (topic agreement), final figure (severity overlay plot vs. daily transit volume), 2–3 qualitative examples, one robustness line.

Week 4 — Writing

Day 22: Full outline against the actual 4-page budget. Rough allocation: Intro+motivation (0.5 col), Related work (0.3 col), Data & methods (1 col), Results (1.5 col), Discussion+limitations (0.5 col), Conclusion (0.2 col). Write to this budget from the start — trimming a bloated draft costs more time than writing tight the first time.

Day 23–24: Draft Intro, Related Work, Methods. Intro states the audit framing by sentence 3: LDA underlies a lot of published SCM crisis-risk findings; this paper tests whether a modern LLM extracts materially different, better-calibrated risk signals from the same event. In Methods: (a) state the corpus is GDELT English news headlines (Mar 1 – Apr 30 2021, 4,682 docs), noting headlines-only as a deliberate, reproducible choice; (b) justify the ground truth in one sentence — canal transit volume is a direct, exogenous measure of the physical disruption, not a price index that moves for many macro reasons.

Day 25: Draft Results — lead with the correlation number, then the agreement table, then the qualitative examples in 2–3 sentences each.

Day 26: Discussion + Limitations (single event; transit volume as a physical-disruption proxy rather than a market/cost signal; PortWatch is an AIS-derived modeled estimate, not official SCA counts; corpus is headlines-only and English-only; GDELT 250/day cap and within-day dedup; prompt sensitivity; cost/reproducibility of LLM extraction) + Conclusion.

Day 27: Full pass for coherence, cut anything not load-bearing — a short paper has zero room for throat-clearing sentences.

Deliverable: complete draft at or under 4 pages, formatted.

Week 5 — Review, tighten, submit

Day 29–30: Outside read (advisor/labmate) or a cold 24-hour-later self-read. Check specifically that the abstract's claims match what Results actually shows — easy to overclaim when compressing to 4 pages.

Day 31: Copyedit pass, confirm formatting/page limit compliance, check citation completeness (cite IMF PortWatch + the Arslanalp et al. methodology paper; cite GDELT), anonymize if double-blind is required (verify this for the current BDCAT cycle).

Day 32: If BDCAT allows a supplementary/artifact link, stand up a minimal GitHub repo. IMPORTANT — do NOT re-host the raw PortWatch CSV (IMF terms restrict wholesale redistribution) and do NOT ship raw GDELT article data; instead ship the two fetch scripts (harvest_gdelt_suez.py and a short PortWatch fetch script) plus the LLM prompt, taxonomy, and analysis script. Reviewers re-run the scripts to regenerate identical data — this is more reproducible and sidesteps the redistribution question entirely.

Day 33: Final formatting check — PDF compiles clean, figures legible at print size, references complete, exactly at page limit.

Day 34–35: Buffer days. Submit at least 24–48 hours before the deadline.
