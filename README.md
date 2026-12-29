# LDA vs. LLM Severity Extraction: 2021 Suez Canal Blockage

Code and derived data for a paper auditing two ways of extracting a daily severity signal from
news headlines, LDA and an LLM (Claude Opus 4.8), against daily Suez Canal transits.
It covers one event, the *Ever Given* blockage (23–29 March 2021), over 1 March to 30 April 2021.

The LLM series has a nominally stronger linear association with transits than LDA, but no
correlation's interval excludes zero under a block bootstrap, and a raw count of news articles
does as well.
The audit does not show that either extractor is better calibrated.

## Setup

Tested with Python 3.14.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
```

### PortWatch data (not included)

Get daily Suez Canal transits for 1 March to 30 April 2021 from <https://portwatch.imf.org> and save them as
`data/ground_truth/portwatch_suez_transits_daily.csv`, one row per day (61 rows), with columns:

- `date` (`YYYY-MM-DD`)
- `n_total` (number of transits)
- `capacity` (transiting capacity)

## Run order

Run everything from the repo root, e.g. `python scripts/preprocess.py`. The corpus and all LLM
labels are committed, so you can skip steps 1, 6 and 8–10 and reproduce the analysis without an
API key. Scripts overwrite their outputs in `data/` and `results/`.

**$** = needs `ANTHROPIC_API_KEY` and costs money. **PW** = needs the PortWatch CSV.

| # | Script | Purpose | Needs |
|---|---|---|---|
| 1 | `harvest_gdelt_suez.py` | Fetch headlines from GDELT (slow, rate-limited) | network |
| 2 | `preprocess.py` | Clean and deduplicate; settings in `preprocessing_config.yaml` | |
| 3 | `relevance_gate.py` | Keyword gate for the on-topic corpus | |
| 4 | `run_lda.py` | Choose k by NPMI coherence and fit LDA | |
| 5 | `lda_severity.py` | Daily LDA severity, from the hand labels in `results/lda_topic_labels.csv` | |
| 6 | `llm_extract.py` | Label every headline through the Message Batches API | **$** |
| 7 | `llm_severity.py` | Daily LLM severity | |
| 8 | `second_coder.py` | Second coding of the LDA topics, by the same LLM (not an independent human check) | **$** |
| 9 | `stability.py` | Re-label 100 headlines with the same prompt | **$** |
| 10 | `robustness.py` | Re-label 900 headlines with a reworded prompt | **$** PW |
| 11 | `qa_checks.py` | Check document coverage and labels | |
| 12 | `week3_analysis.py` | Category agreement (Table I) and example headlines | |
| 13 | `analyze_severity.py` | Correlations, lags and bootstrap intervals | PW |
| 14 | `make_fig2.py` | **Fig. 2**, to `fig2_signals.pdf` | PW |

The code that produces Tables II and III is not included in this repository yet.

Two helpers for step 6: `llm_collect.py <batch_id>` downloads the results of a finished batch
(needs the API key, submits nothing new), and `llm_gapfill.py` labels only the missing headlines (**$**).

## License

The [MIT license](LICENSE) covers the code only. It does not cover GDELT or IMF PortWatch data,
which remain subject to their providers' terms.
