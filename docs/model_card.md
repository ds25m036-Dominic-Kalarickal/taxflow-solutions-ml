# Model card: TaxFlow review triage

- **Intended use:** Educational demonstration of routing fictional payments to human review.
- **Prohibited use:** Tax advice, withholding calculation, legal determinations, automated payment approvals, assessment of real vendors.
- **Target:** Synthetic `needs_review` (0/1). Positive class is a simulated human-review need, not a legally established violation.
- **Inputs:** EUR amount; payment type; cross-border flag; certificate status; completeness of contract and vendor data; vendor age; previous exception count; days until payment. All known before inference. No names, nationalities or personal identifiers.
- **Model:** One-hot encoding + standard scaling in a scikit-learn pipeline, logistic regression C=0.1; seed 42. Selection by mean training CV AP; threshold 0.14 selected on validation F2.
- **Data:** 6,000 fictional rows generated from a known probabilistic mechanism. Real-world prevalence and data distribution are unknown. See generator and manifest for versions.
- **Evaluation:** 1,200 held-out rows. AP 0.646, AUC 0.800, recall 0.907, precision 0.350. 339 TN, 540 FP, 30 FN, 291 TP. Model flags 831/1,200 payments; workload is a major limitation.
- **Ethics and risks:** Assumed correlations may be wrong or biased. No jurisdiction-specific tax treatment or tax rates are learned. Human review is essential for all cases; standard queue is not approval. No real-world calibration or fairness analysis has been conducted.
- **Production prerequisites:** Legally permitted expert-labeled data, privacy/security review, temporal/vendor-group split, leakage assessment, calibration, fairness analysis, threshold-cost analysis, human oversight, drift and model monitoring. Review applicable legal rules separately from ML.
- **Versioning:** `artifacts/manifest.json` holds exact model/data hashes and package versions. The selected MLflow run carries the same version metadata and model artifact.
