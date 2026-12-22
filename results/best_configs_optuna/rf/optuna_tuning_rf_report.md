# BÁO CÁO TỐI ƯU HÓA SIÊU THAM SỐ (OPTUNA TUNING REPORT)
## MÔ HÌNH: RF CHURN PREDICTION

**Thời gian thực hiện:** `2026-12-22 17:22:54`  
**Mục tiêu tối ưu:** `PR_AUC` (Cross-Validation Folds: `10`)  
**Tổng số trials:** `30` (Hoàn thành: `26`, Cắt tỉa sớm - Pruned: `4`)  
**CV Score cao nhất (PR_AUC):** `0.6909`  

---

## 1. TIẾN TRÌNH TỐI ƯU HÓA (OPTIMIZATION PROGRESS)

![Tiến trình tối ưu hóa](rf_tuning_history.png)

---

## 2. BỘ SIÊU THAM SỐ TỐI ƯU (BEST HYPERPARAMETERS)

| Hyperparameter    |   Optimal Value |
|:------------------|----------------:|
| n_estimators      |           250   |
| max_depth         |             8   |
| min_samples_split |            12   |
| min_samples_leaf  |             7   |
| max_features      |             0.5 |

---

## 3. HIỆU NĂNG ĐÁNH GIÁ TRÊN TẬP TEST ĐỘC LẬP (GENERALIZATION TEST SET)

Được đánh giá trên tập kiểm thử độc lập (1000 mẫu) hoàn toàn không rò rỉ trong quá trình tuning:

| Metric            |   Score |
|:------------------|--------:|
| ROC_AUC           |  0.8677 |
| PR_AUC            |  0.685  |
| F1_Score          |  0.5728 |
| Precision         |  0.43   |
| Recall            |  0.8578 |
| Accuracy          |  0.739  |
| Balanced_Accuracy |  0.7832 |
| Log_Loss          |  0.4201 |

### Ma trận nhầm lẫn (Confusion Matrix):
- **True Positives (Bắt đúng churn):** `175`
- **False Negatives (Bỏ sót churn):** `29`
- **True Negatives (Khách hàng ở lại):** `564`
- **False Positives (Báo nhầm churn):** `232`

---

## 4. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT (TUNED MODEL)

![Đặc trưng quan trọng](rf_feature_importance_tuned.png)

| Feature              |   Importance |   Relative_Pct |
|:---------------------|-------------:|---------------:|
| products_number      |   0.227814   |          22.78 |
| age                  |   0.205057   |          20.51 |
| std_age              |   0.199676   |          19.97 |
| active_member        |   0.0614995  |           6.15 |
| log_positive_balance |   0.0612456  |           6.12 |
| balance              |   0.0593002  |           5.93 |
| country_Germany      |   0.0267082  |           2.67 |
| country_target_enc   |   0.0254389  |           2.54 |
| estimated_salary     |   0.0214336  |           2.14 |
| std_estimated_salary |   0.0198623  |           1.99 |
| credit_score         |   0.0198356  |           1.98 |
| std_credit_score     |   0.019389   |           1.94 |
| is_zero_balance      |   0.00976061 |           0.98 |
| std_tenure           |   0.00915764 |           0.92 |
| tenure               |   0.00866754 |           0.87 |


---

## 5. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 5.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 4.02x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 3.09x**.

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

### 5.2. So sánh với các Baselines & Điểm vận hành tối ưu:
| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |    0.204 | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |    0.204 | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 80.50%     | 51.59%      | 71.57%   |     0.5996 |    0.8677 |    0.685 | 2.53x            | 3.51x         | 3.36x         |
| Model @ Optimal F1                         | 0.58        | 84.20%     | 60.75%      | 63.73%   |     0.622  |    0.8677 |    0.685 | 2.98x            | 3.12x         | 3.36x         |
| Model @ Optimal F2 (High Recall)           | 0.32        | 71.30%     | 40.50%      | 86.76%   |     0.5523 |    0.8677 |    0.685 | 1.99x            | 4.25x         | 3.36x         |
| Model @ Target Recall (>=75%)              | 0.47        | 79.40%     | 49.68%      | 75.00%   |     0.5977 |    0.8677 |    0.685 | 2.44x            | 3.68x         | 3.36x         |
| Model @ Manual (0.35)                      | 0.35        | 73.90%     | 43.00%      | 85.78%   |     0.5728 |    0.8677 |    0.685 | 2.11x            | 4.21x         | 3.36x         |


---
*Báo cáo được sinh tự động bởi Optuna Tuner Engine - Digital Bank Churn Prediction.*
