# Improvement Proposal -- 2026-12

## Recommendations

### [LOW] Consider removing indicator `realized_vol_20d_xrank`

- **Expected Impact:** Low
- **Implementation Complexity:** Low
- **Confidence:** Medium
- **Reasoning:** Mean |SHAP contribution| (0.0019) is below the 0.3% threshold across 1 observations.
- **Supporting Evidence:** See ML-Review.md Question 6.

---

### [LOW] Consider removing indicator `return_20d_xrank`

- **Expected Impact:** Low
- **Implementation Complexity:** Low
- **Confidence:** Medium
- **Reasoning:** Mean |SHAP contribution| (0.0017) is below the 0.3% threshold across 1 observations.
- **Supporting Evidence:** See ML-Review.md Question 6.

---

### [MEDIUM] Review model behavior in the Financial Services sector

- **Expected Impact:** Medium
- **Implementation Complexity:** Low
- **Confidence:** Low
- **Reasoning:** Average alpha across 6 resolved predictions in this sector is negative (-13.99%).
- **Supporting Evidence:** See ML-Review.md Question 4.


## Model Change Proposal

### Features to Add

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

### Features to Remove

| Feature | Mean |contribution| |
| --- | --- |
| realized_vol_20d_xrank | 0.0019 |
| return_20d_xrank | 0.0017 |

### Hyperparameters to Tune

<!-- ANALYSIS: fill in during monthly review --> -- see `config/model.yaml` for the current base-learner/calibration configuration; no automated hyperparameter search exists yet.

### Models Worth Testing

- Gradient-boosted alternatives to LightGBM (XGBoost, CatBoost) as an additional base learner.
<!-- ANALYSIS: fill in during monthly review -->

### Feature Engineering Improvements

<!-- ANALYSIS: fill in during monthly review -->

### Data Quality Improvements

- Sentiment history depth -- see the project's standing sentiment-readiness follow-up.
- Fundamentals remain sparse/laggy by nature of the free data source (see features/fundamental.py).

### Potential Bugs Detected

None newly detected by this report. Check `run_metadata` (orchestration/run_tracking.py) for any failed pipeline stages this month.

### Ranking Improvements

<!-- ANALYSIS: fill in during monthly review -->

### Probability Calibration Improvements

<!-- ANALYSIS: fill in during monthly review --> -- see ML-Review.md Question 13's decile table.

### Risk Metrics to Add

- Sector/industry concentration limits across the published Top-N.
- A Bottom-N "avoid" list, to make false-negative analysis (Question 10) possible.

### Expected Benefit / Confidence Score

<!-- ANALYSIS: fill in during monthly review -->
