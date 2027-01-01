# ML Review -- 2027-01

Generated from `published_predictions` and `validation_results` history. 0 predictions resolved this month; 49 resolved all-time.

## 1. Which predictions succeeded?

_No data available yet._

## 2. Which predictions failed?

_No data available yet._

## 3. Which sectors consistently outperform?

(All-time history, sectors with >= 3 resolved predictions.)

| Sector | N | Hit rate | Avg alpha |
| --- | --- | --- | --- |
| Oil Gas & Consumable Fuels | 5 | 20.00% | -7.35% |
| Financial Services | 26 | 23.08% | -9.09% |
| Consumer Durables | 6 | 0.00% | -16.58% |

## 4. Which sectors consistently underperform?

| Sector | N | Hit rate | Avg alpha |
| --- | --- | --- | --- |
| Consumer Durables | 6 | 0.00% | -16.58% |
| Financial Services | 26 | 23.08% | -9.09% |
| Oil Gas & Consumable Fuels | 5 | 20.00% | -7.35% |

## 5. Which features contributed positively?

(Mean SHAP contribution across this month's resolved predictions' Top-N explanations.)

| Feature | Mean contribution | N observations |
| --- | --- | --- |
| pe_ratio_xrank | 0.3690 | 42 |
| net_margin_xrank | 0.3437 | 41 |
| pb_ratio_xrank | 0.2951 | 36 |
| debt_to_equity_xrank | 0.1174 | 39 |
| roa_xrank | 0.1145 | 41 |
| ema_26_xrank | 0.1632 | 45 |
| roe_xrank | 0.1271 | 20 |
| dist_from_52w_high_xrank | 0.0207 | 15 |
| return_120d_xrank | 0.0563 | 25 |
| sma_20_xrank | 0.0382 | 16 |

## 6. Which features had little or no predictive power?

(Mean |SHAP contribution| below 0.3%.)

| Feature | Mean |contribution| | N observations |
| --- | --- | --- |
| bb_width_xrank | 0.0018 | 2 |
| return_20d_xrank | 0.0010 | 2 |

## 7. Did news sentiment improve predictions?

Sentiment features (`features/sentiment.py`) are computed and stored but are **not yet part of `ALL_FEATURE_COLUMNS`** -- the news connector has no historical backfill, so real day-by-day coverage only started accumulating from nightly ingestion (see the project's standing sentiment-readiness follow-up). This question cannot be honestly answered from live model behavior until sentiment is actually folded into the feature set and evaluated out-of-sample.

## 8. Did technical indicators improve predictions?

(Mean SHAP contribution by factor block -- see explain/factors.py -- for this month's resolved predictions; a positive mean contribution suggests the block helped rather than hurt.)

<!-- ANALYSIS: fill in during monthly review -->

## 9. Were false positives concentrated in specific industries?

(Sector distribution of this month's misses.)

_No data available yet._

## 10. Were false negatives concentrated in specific industries?

This system only publishes a Top-N recommendation list -- it never records an explicit "avoid this stock" prediction, so there is no natural false-negative population to measure here. If this question matters going forward, consider also tracking a Bottom-N list (see Part 6, Risk Metrics to Add).

## 11. Is the model becoming stale?

(Information Coefficient -- prediction probability vs. realized return -- by month, last 2 months with >=3 resolved predictions.)

| Month | IC |
| --- | --- |
| 2026-07 | 0.3548 |
| 2026-08 | -0.0439 |


## 12. Is there evidence of overfitting?

Latest committed walk-forward backtest (`top_k_technical_fundamental_v1`, 90d): mean IC = 0.0592, strategy Sharpe = 1.3240. Compare against this month's live figures above -- a live IC persistently far above the backtested mean IC across many months would be the overfitting red flag; a single month is not enough evidence either way.

## 13. Is prediction confidence well calibrated?

(Hit rate by predicted-probability decile, all-time resolved history -- monitoring/accuracy.py.)

| Decile | Hit rate |
| --- | --- |
| 0 | 51.01% |
| 1 | 50.69% |
| 2 | 51.24% |
| 3 | 49.04% |
| 4 | 50.73% |
| 5 | 50.96% |
| 6 | 49.04% |
| 7 | 49.68% |
| 8 | 49.77% |
| 9 | 46.25% |

## 14. Which stocks repeatedly fooled the model?

(All-time, symbols with >= 2 misses.)

| Symbol | Miss count |
| --- | --- |
| RECLTD | 4 |
| ONGC | 4 |
| ICICIAMC | 4 |
| JSWDULUX | 3 |
| PFC | 3 |
| GICRE | 3 |
| NBCC | 2 |
| MMTC | 2 |
| VEDL | 2 |
| IEX | 2 |
| CROMPTON | 2 |

## 15. Which indicators appear redundant?

Candidates are the same low-importance features from Question 6, cross-checked against each other for near-duplicate signal (e.g. two moving-average variants moving together) -- that cross-check is a judgment call, not computable from SHAP alone.

<!-- ANALYSIS: fill in during monthly review -->

## 16. Which new features could improve prediction quality?

| Candidate | Rationale |
| --- | --- |
| Options Open Interest | Derivatives positioning often leads spot price moves. |
| FII/DII activity | Institutional flow is a well-documented Indian-market factor. |
| Quarterly earnings surprise | Post-earnings drift is a documented anomaly. |
| Mutual fund holdings | Ownership concentration/changes can precede re-ratings. |
| Insider trading | SAST disclosures are a public, point-in-time-safe signal source. |
| Analyst upgrades/downgrades | Sell-side revisions are a fast-moving sentiment proxy. |
| Alternative news providers | Broadens beyond Google News RSS's no-historical-backfill limit. |
| Macroeconomic indicators | Rate/inflation/currency regime context, currently unused. |
