# Improvement Proposal -- 2027-01

## Recommendations

### [LOW] Consider removing indicator `bb_width_xrank`

- **Expected Impact:** Low
- **Implementation Complexity:** Low
- **Confidence:** Medium
- **Reasoning:** Mean |SHAP contribution| (0.0018) is below the 0.3% threshold across 2 observations.
- **Supporting Evidence:** See ML-Review.md Question 6.

---

### [LOW] Consider removing indicator `return_20d_xrank`

- **Expected Impact:** Low
- **Implementation Complexity:** Low
- **Confidence:** Medium
- **Reasoning:** Mean |SHAP contribution| (0.0010) is below the 0.3% threshold across 2 observations.
- **Supporting Evidence:** See ML-Review.md Question 6.

---

### [MEDIUM] Review model behavior in the Oil Gas & Consumable Fuels sector

- **Expected Impact:** Medium
- **Implementation Complexity:** Low
- **Confidence:** Low
- **Reasoning:** Average alpha across 5 resolved predictions in this sector is negative (-7.35%).
- **Supporting Evidence:** See ML-Review.md Question 4.

---

### [MEDIUM] Review model behavior in the Financial Services sector

- **Expected Impact:** Medium
- **Implementation Complexity:** Low
- **Confidence:** Low
- **Reasoning:** Average alpha across 26 resolved predictions in this sector is negative (-9.09%).
- **Supporting Evidence:** See ML-Review.md Question 4.

---

### [MEDIUM] Review model behavior in the Consumer Durables sector

- **Expected Impact:** Medium
- **Implementation Complexity:** Low
- **Confidence:** Low
- **Reasoning:** Average alpha across 6 resolved predictions in this sector is negative (-16.58%).
- **Supporting Evidence:** See ML-Review.md Question 4.

---

### [MEDIUM] Investigate weak probability calibration

- **Expected Impact:** Medium
- **Implementation Complexity:** Medium
- **Confidence:** Medium
- **Reasoning:** Hit rate barely differs between the top and bottom score deciles -- the model may not be adding much ranking value yet.
- **Supporting Evidence:** Decile hit rates: {0: 0.51007326007326, 1: 0.5068744271310724, 2: 0.5123739688359303, 3: 0.4903758020164986, 4: 0.5073260073260073, 5: 0.5096241979835013, 6: 0.4903758020164986, 7: 0.49679193400549954, 8: 0.4977085242896425, 9: 0.4624542124542125}.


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
| bb_width_xrank | 0.0018 |
| return_20d_xrank | 0.0010 |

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
