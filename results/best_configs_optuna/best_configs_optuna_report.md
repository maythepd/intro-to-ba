# Best Configurations After 30-Trial, 10-Fold Optuna Tuning (Target: `PR_AUC`, Threshold: `0.35`, `OMP_NUM_THREADS=1`)

| Model   | Config                               |   Num_Features |   Best_CV_PR_AUC |   Pruned_Trials |   ROC_AUC |   PR_AUC |   F1_Score |   Precision |   Recall |   Accuracy |   Balanced_Accuracy |   Log_Loss |   TP |   FP |   TN |   FN |   D1_Churners | D1_Lift   | D1_Cum_Recall   |   Top200_Churners | Top200_Cum_Recall   | Top200_Cum_Lift   |
|:--------|:-------------------------------------|---------------:|-----------------:|----------------:|----------:|---------:|-----------:|------------:|---------:|-----------:|--------------------:|-----------:|-----:|-----:|-----:|-----:|--------------:|:----------|:----------------|------------------:|:--------------------|:------------------|
| LR      | + Quant + Fisher LDA                 |            425 |           0.666  |               5 |    0.8389 |   0.6408 |     0.5211 |      0.3822 |   0.8186 |      0.693 |              0.7397 |     0.4868 |  167 |  270 |  526 |   37 |            76 | 3.73x     | 37.25%          |               118 | 57.84%              | 2.89x             |
| RF      | Raw Kaggle Only (10 Base)            |             21 |           0.6909 |               4 |    0.8677 |   0.685  |     0.5728 |      0.43   |   0.8578 |      0.739 |              0.7832 |     0.4201 |  175 |  232 |  564 |   29 |            82 | 4.02x     | 40.20%          |               126 | 61.76%              | 3.09x             |
| XGBoost | Post-ETL Base (No Domain/Psych/Geom) |             96 |           0.7059 |               0 |    0.8694 |   0.6944 |     0.6162 |      0.6354 |   0.598  |      0.848 |              0.755  |     0.3356 |  122 |   70 |  726 |   82 |            81 | 3.97x     | 39.71%          |               124 | 60.78%              | 3.04x             |

## Tuned Hyperparameters & Top-10 Features / Decile Lift

### LR (+ Quant + Fisher LDA, d=425)
- **Best CV PR-AUC**: `0.6660` (`25/30` completed, `5` pruned)
- **Best Params**: `{'C': 0.0135174951520703, 'penalty': 'l1'}`

| Feature                             |   Importance |   Coefficient |   Relative_Pct |
|:------------------------------------|-------------:|--------------:|---------------:|
| lda_log_odds                        |    0.791935  |     0.791935  |          38.32 |
| lda_projection_churn                |    0.791935  |     0.791935  |          38.32 |
| quant_inter_germany_x_danger_single |    0.0836437 |    -0.0836437 |           4.05 |
| credit_to_age_ratio                 |    0.066882  |    -0.066882  |           3.24 |
| products_number                     |    0.0602428 |    -0.0602428 |           2.92 |
| cluster_norm_dist_0                 |    0.0554219 |     0.0554219 |           2.68 |
| credit_card                         |    0.0552155 |    -0.0552155 |           2.67 |
| everyday_balance                    |    0.0178228 |     0.0178228 |           0.86 |
| pca_component_2                     |    0.0178219 |     0.0178219 |           0.86 |
| balance                             |    0.0177641 |     0.0177641 |           0.86 |

#### Decile Lift Table

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         76 | 76.00%       | 3.73x         | 37.25%       | 3.73x      |
| D2       |         100 |         42 | 42.00%       | 2.06x         | 57.84%       | 2.89x      |
| D3       |         100 |         25 | 25.00%       | 1.23x         | 70.10%       | 2.34x      |
| D4       |         100 |         21 | 21.00%       | 1.03x         | 80.39%       | 2.01x      |
| D5       |         100 |          9 | 9.00%        | 0.44x         | 84.80%       | 1.70x      |
| D6       |         100 |         18 | 18.00%       | 0.88x         | 93.63%       | 1.56x      |
| D7       |         100 |          2 | 2.00%        | 0.10x         | 94.61%       | 1.35x      |
| D8       |         100 |          6 | 6.00%        | 0.29x         | 97.55%       | 1.22x      |
| D9       |         100 |          3 | 3.00%        | 0.15x         | 99.02%       | 1.10x      |
| D10      |         100 |          2 | 2.00%        | 0.10x         | 100.00%      | 1.00x      |

### RF (Raw Kaggle Only (10 Base), d=21)
- **Best CV PR-AUC**: `0.6909` (`26/30` completed, `4` pruned)
- **Best Params**: `{'max_depth': 8, 'max_features': '0.5', 'min_samples_leaf': 7, 'min_samples_split': 12, 'n_estimators': 250}`

| Feature              |   Importance |   Relative_Pct |
|:---------------------|-------------:|---------------:|
| products_number      |    0.227814  |          22.78 |
| age                  |    0.205057  |          20.51 |
| std_age              |    0.199676  |          19.97 |
| active_member        |    0.0614995 |           6.15 |
| log_positive_balance |    0.0612456 |           6.12 |
| balance              |    0.0593002 |           5.93 |
| country_Germany      |    0.0267082 |           2.67 |
| country_target_enc   |    0.0254389 |           2.54 |
| estimated_salary     |    0.0214336 |           2.14 |
| std_estimated_salary |    0.0198623 |           1.99 |

#### Decile Lift Table

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         82 | 82.00%       | 4.02x         | 40.20%       | 4.02x      |
| D2       |         100 |         44 | 44.00%       | 2.16x         | 61.76%       | 3.09x      |
| D3       |         100 |         27 | 27.00%       | 1.32x         | 75.00%       | 2.50x      |
| D4       |         100 |         18 | 18.00%       | 0.88x         | 83.82%       | 2.10x      |
| D5       |         100 |         12 | 12.00%       | 0.59x         | 89.71%       | 1.79x      |
| D6       |         100 |          9 | 9.00%        | 0.44x         | 94.12%       | 1.57x      |
| D7       |         100 |          6 | 6.00%        | 0.29x         | 97.06%       | 1.39x      |
| D8       |         100 |          3 | 3.00%        | 0.15x         | 98.53%       | 1.23x      |
| D9       |         100 |          3 | 3.00%        | 0.15x         | 100.00%      | 1.11x      |
| D10      |         100 |          0 | 0.00%        | 0.00x         | 100.00%      | 1.00x      |

### XGBoost (Post-ETL Base (No Domain/Psych/Geom), d=96)
- **Best CV PR-AUC**: `0.7059` (`30/30` completed, `0` pruned)
- **Best Params**: `{'colsample_bytree': 0.6, 'gamma': 2.8000000000000003, 'learning_rate': 0.0881629959462108, 'max_depth': 6, 'min_child_weight': 3, 'n_estimators': 250, 'reg_alpha': 0.0011325344312564, 'reg_lambda': 0.1749991562087256, 'subsample': 1.0}`

| Feature            |   Importance |   Relative_Pct |
|:-------------------|-------------:|---------------:|
| products_number    |      70.2164 |           9.44 |
| active_member      |      61.6056 |           8.28 |
| trans_count_3m     |      42.1851 |           5.67 |
| age                |      38.8821 |           5.22 |
| std_age            |      33.2061 |           4.46 |
| trans_amount_3m    |      26.9762 |           3.63 |
| country_Germany    |      24.8049 |           3.33 |
| yj_trans_amount_3m |      17.3665 |           2.33 |
| is_zero_balance    |      16.3288 |           2.19 |
| country_target_enc |      15.7549 |           2.12 |

#### Decile Lift Table

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         81 | 81.00%       | 3.97x         | 39.71%       | 3.97x      |
| D2       |         100 |         43 | 43.00%       | 2.11x         | 60.78%       | 3.04x      |
| D3       |         100 |         31 | 31.00%       | 1.52x         | 75.98%       | 2.53x      |
| D4       |         100 |         18 | 18.00%       | 0.88x         | 84.80%       | 2.12x      |
| D5       |         100 |         10 | 10.00%       | 0.49x         | 89.71%       | 1.79x      |
| D6       |         100 |         10 | 10.00%       | 0.49x         | 94.61%       | 1.58x      |
| D7       |         100 |          7 | 7.00%        | 0.34x         | 98.04%       | 1.40x      |
| D8       |         100 |          2 | 2.00%        | 0.10x         | 99.02%       | 1.24x      |
| D9       |         100 |          1 | 1.00%        | 0.05x         | 99.51%       | 1.11x      |
| D10      |         100 |          1 | 1.00%        | 0.05x         | 100.00%      | 1.00x      |
