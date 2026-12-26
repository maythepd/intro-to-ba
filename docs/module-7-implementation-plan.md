# Monitoring and retraining

The monitoring service compares input data and model outputs with fixed training references. Numeric features use PSI, categories use Jensen–Shannon distance, and missingness is tracked separately. Model performance requires mature outcome labels.

The operating policy is defined in `config/monitoring.yaml`. Drift flags use PSI thresholds 0.10/0.25 and category distance thresholds 0.10/0.20. Performance review considers a 0.05 drop, minimum sample/label coverage requirements, and two consecutive eligible windows. These are configurable review thresholds.

The five-model replay uses three normal batches and two simulated stress batches. The normal batches establish the model-specific baseline; clustering metrics include silhouette, DBI, distance and outlier share. See `config/multi_model_monitoring.yaml`.

A review should check data quality, changed customer mix, prediction calibration, and performance on newly labeled customers. Retrain candidates on an updated training cohort, compare them on an independent validation set, and approve a new version before deployment. The current replay does not automatically retrain or promote models.

Run instructions and export paths are in [README](../README.md#7-model-monitoring).
