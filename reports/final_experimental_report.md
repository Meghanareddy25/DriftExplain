# Final Experimental Evaluation

## 1. Experimental Configuration

- **Project:** Understanding Machine Learning Drift Through Feature-Level Analysis and Generative Explanations
- **Dataset:** UCI Adult Income
- **Prediction target:** Income greater than $50K
- **Positive class:** `>50K`
- **Baseline classifier:** Random Forest
- **Scenarios:** No drift and sudden drift
- **Batches:** 10 per scenario
- **Input features:** 14

## 2. Drift Detection Summary

| Scenario | Batches | Total feature detections | Batches with drift | Mean batch PSI |
| --- | --- | --- | --- | --- |
| no_drift | 10 | 0 | 0 | 0.006988 |
| sudden_drift | 10 | 16 | 5 | 0.091251 |

## 3. Scenario-Level Model Performance

| Scenario | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| no_drift | 0.8524 | 0.7243 | 0.6202 | 0.6679 | 0.9008 |
| sudden_drift | 0.8509 | 0.7140 | 0.6310 | 0.6695 | 0.8992 |

These are averages across all 10 batches in each scenario. The
sudden-drift averages include the five unchanged initial batches.

## 4. Batch 6 Drift Findings

- Records: 977
- Features tested: 14
- Features detected: 3
- Detected features: age, hours-per-week, workclass

## 5. Batch 6 Matched-Control Performance

| Metric | No-drift | Sudden drift | Difference (percentage points) |
| --- | --- | --- | --- |
| accuracy | 0.850563 | 0.837257 | -1.3306 |
| precision | 0.716346 | 0.677419 | -3.8927 |
| recall | 0.631356 | 0.622881 | -0.8475 |
| f1_score | 0.671171 | 0.649007 | -2.2165 |
| roc_auc | 0.903434 | 0.892893 | -1.0542 |

The comparison is descriptive and does not establish a causal
relationship between feature drift and performance differences.

## 6. Scenario-Level SHAP Comparison

| Feature | Reference SHAP | Sudden-drift SHAP | Absolute change | Percentage change |
| --- | --- | --- | --- | --- |
| capital-gain | 0.055567 | 0.039141 | -0.016427 | -29.56% |
| age | 0.046975 | 0.033778 | -0.013197 | -28.09% |
| fnlwgt | 0.017799 | 0.009955 | -0.007844 | -44.07% |
| occupation | 0.071868 | 0.064329 | -0.007539 | -10.49% |
| native-country | 0.013392 | 0.007089 | -0.006303 | -47.07% |

These are scenario-level SHAP summaries, not batch-6-only values.
The SHAP analysis used 50 reference observations and 50 observations
per evaluated batch.

## 7. Generative Explanation Claim Verification

- Total checks: 128
- Passed: 95
- Failed: 0
- Not evaluated: 33
- Evaluated-claim pass rate: 100.00%
- Evaluation coverage: 74.22%

The evaluated-claim pass rate applies only to checks that the
rule-based verifier could evaluate. It does not establish complete
semantic correctness. The evaluation covers one generated explanation
for sudden-drift batch 6.

## 8. Experimental Limitations

1. Synthetic feature modifications retained the original labels.
   The experiment therefore represents a synthetic covariate-shift
   stress test, not confirmed concept drift.
2. Performance differences are descriptive and do not establish
   causality.
3. SHAP values are sample-based estimates.
4. SHAP attribution is not a statistical drift detector.
5. Rule-based claim verification cannot establish complete semantic
   correctness or generalizability across multiple explanations.
