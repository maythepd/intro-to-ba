# BÁO CÁO TỐI ƯU HÓA SIÊU THAM SỐ (OPTUNA TUNING REPORT)
## MÔ HÌNH: XGBOOST CHURN PREDICTION

**Thời gian thực hiện:** `2026-12-22 18:30:03`  
**Mục tiêu tối ưu:** `PR_AUC` (Cross-Validation Folds: `10`)  
**Tổng số trials:** `30` (Hoàn thành: `30`, Cắt tỉa sớm - Pruned: `0`)  
**CV Score cao nhất (PR_AUC):** `0.7059`  

---

## 1. TIẾN TRÌNH TỐI ƯU HÓA (OPTIMIZATION PROGRESS)

![Tiến trình tối ưu hóa](xgboost_tuning_history.png)

---

## 2. BỘ SIÊU THAM SỐ TỐI ƯU (BEST HYPERPARAMETERS)

| Hyperparameter   |   Optimal Value |
|:-----------------|----------------:|
| n_estimators     |    250          |
| max_depth        |      6          |
| learning_rate    |      0.088163   |
| subsample        |      1          |
| colsample_bytree |      0.6        |
| gamma            |      2.8        |
| min_child_weight |      3          |
| reg_alpha        |      0.00113253 |
| reg_lambda       |      0.174999   |

---

## 3. HIỆU NĂNG ĐÁNH GIÁ TRÊN TẬP TEST ĐỘC LẬP (GENERALIZATION TEST SET)

Được đánh giá trên tập kiểm thử độc lập (1000 mẫu) hoàn toàn không rò rỉ trong quá trình tuning:

| Metric            |   Score |
|:------------------|--------:|
| ROC_AUC           |  0.8694 |
| PR_AUC            |  0.6944 |
| F1_Score          |  0.6162 |
| Precision         |  0.6354 |
| Recall            |  0.598  |
| Accuracy          |  0.848  |
| Balanced_Accuracy |  0.755  |
| Log_Loss          |  0.3356 |

### Ma trận nhầm lẫn (Confusion Matrix):
- **True Positives (Bắt đúng churn):** `122`
- **False Negatives (Bỏ sót churn):** `82`
- **True Negatives (Khách hàng ở lại):** `726`
- **False Positives (Báo nhầm churn):** `70`

---

## 4. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT (TUNED MODEL)

![Đặc trưng quan trọng](xgboost_feature_importance_tuned.png)

| Feature             |   Importance |   Relative_Pct |
|:--------------------|-------------:|---------------:|
| products_number     |      70.2164 |           9.44 |
| active_member       |      61.6056 |           8.28 |
| trans_count_3m      |      42.1851 |           5.67 |
| age                 |      38.8821 |           5.22 |
| std_age             |      33.2061 |           4.46 |
| trans_amount_3m     |      26.9762 |           3.63 |
| country_Germany     |      24.8049 |           3.33 |
| yj_trans_amount_3m  |      17.3665 |           2.33 |
| is_zero_balance     |      16.3288 |           2.19 |
| country_target_enc  |      15.7549 |           2.12 |
| log_recency_days    |      12.2721 |           1.65 |
| balance             |      11.3911 |           1.53 |
| log_trans_amount_3m |      11.2807 |           1.52 |
| gender_Male         |      10.7852 |           1.45 |
| everyday_balance    |       9.9961 |           1.34 |


---

## 5. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 5.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 3.97x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 3.04x**.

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

### 5.2. So sánh với các Baselines & Điểm vận hành tối ưu:
| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |   0.204  | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |   0.204  | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 85.80%     | 72.79%      | 48.53%   |     0.5824 |    0.8694 |   0.6944 | 3.57x            | 2.38x         | 3.40x         |
| Model @ Optimal F1                         | 0.27        | 82.50%     | 55.87%      | 67.65%   |     0.612  |    0.8694 |   0.6944 | 2.74x            | 3.32x         | 3.40x         |
| Model @ Optimal F2 (High Recall)           | 0.18        | 78.20%     | 47.90%      | 78.43%   |     0.5948 |    0.8694 |   0.6944 | 2.35x            | 3.84x         | 3.40x         |
| Model @ Target Recall (>=75%)              | 0.25        | 81.60%     | 53.82%      | 69.12%   |     0.6052 |    0.8694 |   0.6944 | 2.64x            | 3.39x         | 3.40x         |
| Model @ Manual (0.35)                      | 0.35        | 84.80%     | 63.54%      | 59.80%   |     0.6162 |    0.8694 |   0.6944 | 3.11x            | 2.93x         | 3.40x         |


---
*Báo cáo được sinh tự động bởi Optuna Tuner Engine - Digital Bank Churn Prediction.*
