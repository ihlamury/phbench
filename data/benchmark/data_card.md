# PHBench Data Card

## Dataset Summary

PHBench is a binary classification benchmark for predicting startup Series A funding from Product Hunt launch signals. It covers 67,292 featured Product Hunt posts (2019–2025), matched to Crunchbase funding data via domain-based linking.

## Task

Given features observable at the time of a Product Hunt launch, predict whether the company will raise a Series A funding round within 18 months of the launch date.

**Input:** Engagement metrics, rank, maker profiles, topics, tagline/description text.
**Output:** `series_a_prob` — probability in [0.0, 1.0].

## Label Definition

```
label_series_a_within_18m = 1  if:
  - The PH post matches a Crunchbase company (exact domain match)
  - AND the company has a Series A round in Crunchbase
  - AND the Series A announcement date is 0–548 days after createdAt

label_series_a_within_18m = 0  if:
  - No Crunchbase match found, OR
  - Matched but no Series A round, OR
  - Series A occurred before or more than 548 days after launch
```

Note that this rate is computed at the post level, not the company level. Because a company can appear multiple times on Product Hunt across different launches, the post-level positive rate is not directly comparable to a real-world company-level Series-A-within-18-months base rate.

## Dataset Statistics

| | Train | Validation | Test |
|---|---|---|---|
| Total posts | 47,071 | 6,753 | 13,468 |
| Positive labels | 372 | 53 | 103 |
| Positive rate | 0.79% | 0.78% | 0.76% |
| Date range | 2019–2025 | 2019–2025 | 2019–2025 |
| Companies (CB-matched) | ~3,300 | ~470 | ~940 |

## Split Methodology

Stratified random split with **company-level grouping**. All posts from the same Crunchbase company (`cb_permalink`) appear in the same split to prevent company-level leakage (e.g., a company's 2020 launch in train and its 2023 relaunch in test).

**Stratification key per group:** `year_bucket | topic_bucket | label`
- `year_bucket`: pre_covid (≤2019), covid_boom (2020–2021), vc_winter (2022–2023), ai_era (2024–2025)
- `topic_bucket`: is_ai, is_fintech, is_devtools, other

**Implementation:** `sklearn.model_selection.StratifiedShuffleSplit` applied at the company group level (not individual post level). Random seed = 42.

## Feature Groups

| Group | Count | Features |
|---|---|---|
| Engagement | 6 | log_votes, log_comments, log_reviews, votes_per_comment, has_reviews, review_rating |
| Rank | 8 | daily_rank, weekly_rank, monthly_rank, has_daily_rank, has_weekly_rank, log_daily_rank, log_weekly_rank, rank_bucket |
| Maker | 4 | maker_count, has_makers, maker_followers_total, log_maker_followers |
| Temporal | 7 | launch_dow, launch_month, launch_year, launch_quarter, is_weekday, is_prime_window, days_since_ph_launch |
| Topics | 24 | 20 binary flags + topic_count + is_ai_topic + is_b2b_topic + is_consumer_topic |
| Text | 8 | tagline_length, tagline_word_count, desc_length, desc_word_count, has_description, tagline_has_number, tagline_has_percent, tagline_has_dollar |
| Interactions | 4 | votes_x_rank_bucket, makers_x_votes, prime_window_x_votes, ai_topic_x_year |
| **Total (used)** | **61** | **(62 released)** |

Total feature count: **61** used in reported experiments (62 released). `maker_tier` is retained in the public dataset for completeness — participants may choose to include or exclude it in their own models. See Known Limitations.

## Evaluation Metrics

**Primary metric: F₀.₅ score.** The F₀.₅ score is the harmonic mean of precision and recall with β = 0.5, weighting precision twice as heavily as recall. F₀.₅ is the primary leaderboard ranking metric at phbench.com.

**Secondary metric: Average Precision (AP).** AP computes the area under the precision-recall curve, providing a threshold-free summary of ranking quality. More stable than F₀.₅ at small positive counts.

Additional reported metrics: AUC-ROC, P@50, P@100, P@200.

## Champion Results

### Validation Set (6,753 posts, 53 positives, 0.78% base rate)

| Model | F₀.₅ | AP | AP Lift | P@50 | P@100 | AUC-ROC | Type |
|---|---|---|---|---|---|---|---|
| **Top-3 Ensemble** (champion) | **0.284** | **0.126** | **16.2×** | 0.10 | 0.08 | 0.840 | ML |
| ENS_ISO | 0.289 | 0.113 | 14.5× | 0.10 | 0.13* | 0.850 | ML |
| LR Baseline | 0.127 | 0.047 | 6.0× | 0.04 | 0.06 | 0.825 | ML |
| Gemini 3 Flash | 0.000 | 0.034 | 4.4× | 0.12 | 0.06 | 0.713 | LLM |
| Gemini 2.5 Flash | 0.000 | 0.022 | 2.8× | 0.00 | 0.06 | 0.697 | LLM |
| Random baseline | — | 0.008 | 1.0× | ~0.01 | ~0.01 | 0.500 | — |

*P@100=0.13 reflects isotonic calibration evaluated on the calibration set. Unbiased estimate: P@100=0.08.

### Test Set (13,468 posts, 103 positives, 0.76% base rate)

| Model | F₀.₅ | AP | 95% CI | P@50 | P@100 | AUC-ROC |
|---|---|---|---|---|---|---|
| **Top-3 Ensemble** | **0.097** | **0.037** | [0.024, 0.072] | 0.10 | 0.06 | 0.806 |
| LR Baseline | 0.045 | 0.024 | [0.018, 0.036] | 0.02 | 0.02 | 0.779 |

Champion outperforms LR baseline on test: 2.2× on F₀.₅, 1.5× on AP, 5× on P@50.

The validation-to-test AP gap (0.126 → 0.037) is consistent with selection bias when choosing among 144 configurations on 53 validation positives.

## Known Limitations

### maker_followers — Temporal Leakage Advisory
Follower counts reflect PH API values scraped in 2025–2026, not counts at launch time. For historical cohorts (2019–2023), founders who raised Series A have accumulated additional followers post-launch, partially encoding post-launch success signals. The feature is retained (AP drops 0.008 without it) but benchmark participants should be aware the signal will attenuate for future cohorts as the scrape-time gap closes.

### maker_tier
`maker_tier` was included in the initial 62-feature set but showed zero gain importance across all tree-based models and its removal improved AP by 0.016. It is excluded from all reported experiments but retained in the public dataset release for completeness.

### Other Limitations

1. **Crunchbase coverage bias.** CB is biased toward US-based, VC-backed companies. International startups are underrepresented in positives. Additionally, Crunchbase itself has incomplete coverage even within its target population — funding rounds and entire companies can be absent from any given snapshot, contributing false negatives beyond the domain-matching step.
2. **Domain matching is conservative.** Exact match only. ~40% of PH posts with live websites have no CB match, and are labeled 0 even if funded. The false-negative rate from this procedure is unknown.
3. **Severe class imbalance (1:126).** Models must handle this explicitly via class weights, resampling, or calibration. The positive rate reflects the actual rarity of Series A outcomes, not a sampling artifact.
4. **Announcement date ≠ close date.** CB funding dates reflect announcement, not actual close. A round closed before launch may be announced 3–6 months later, making it appear as a positive even if the funding decision predates PH.
5. **Engagement is gameable.** PH vote counts reflect marketing investment as much as product quality. Well-funded teams can manufacture high engagement.
6. **Temporal heterogeneity.** The AI era (2023–2025) shows structurally different dynamics (higher AI topic rates, different funding climate) from earlier cohorts. Year bucket features help, but this remains a distribution shift challenge.
7. **Small positive count.** With only 53 validation positives, per-model metric estimates carry wide confidence intervals. Bootstrap 95% CIs for AP: champion [0.052, 0.225], LR baseline [0.025, 0.095]. The private test set (103 positives) provides more reliable estimates.

## Intended Use

Academic research into startup success prediction, social proof dynamics, and VC market structure. Educational use for ML practitioners learning on real-world imbalanced classification problems.

## Prohibited Use

The dataset may not be used to target or solicit specific companies or individuals. The benchmark labels may not be used for commercial investment decisions without independent verification of funding data.

## Data Sources

- **Product Hunt GraphQL API v2** — public posts, 2019 Q1 – 2025 Q4 (288,720 total; 67,292 featured posts used in benchmark)
- **Crunchbase** — organizations and funding rounds tables (374,150 companies). Matched via exact domain join on resolved company website.

## Citation

```bibtex
@article{ihlamur2026phbench,
  title   = {PHBench: A Benchmark for Predicting Startup Series A Funding
              from Product Hunt Launch Signals},
  author  = {Ihlamur, Yagiz and Griffin, Ben and Chen, Rick},
  journal = {arXiv preprint arXiv:2605.02974},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.02974},
}
```

## Contact

Yagiz Ihlamur — github.com/ihlamury/vc-market
