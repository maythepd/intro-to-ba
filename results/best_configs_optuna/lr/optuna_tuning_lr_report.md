# BÁO CÁO TỐI ƯU HÓA SIÊU THAM SỐ (OPTUNA TUNING REPORT)
## MÔ HÌNH: LR CHURN PREDICTION

**Thời gian thực hiện:** `2026-12-22 18:20:56`  
**Mục tiêu tối ưu:** `PR_AUC` (Cross-Validation Folds: `10`)  
**Tổng số trials:** `30` (Hoàn thành: `25`, Cắt tỉa sớm - Pruned: `5`)  
**CV Score cao nhất (PR_AUC):** `0.6660`  

---

## 1. TIẾN TRÌNH TỐI ƯU HÓA (OPTIMIZATION PROGRESS)

![Tiến trình tối ưu hóa](lr_tuning_history.png)

---

## 2. BỘ SIÊU THAM SỐ TỐI ƯU (BEST HYPERPARAMETERS)

| Hyperparameter   | Optimal Value        |
|:-----------------|:---------------------|
| penalty          | l1                   |
| C                | 0.013517495152070328 |

---

## 3. HIỆU NĂNG ĐÁNH GIÁ TRÊN TẬP TEST ĐỘC LẬP (GENERALIZATION TEST SET)

Được đánh giá trên tập kiểm thử độc lập (1000 mẫu) hoàn toàn không rò rỉ trong quá trình tuning:

| Metric            |   Score |
|:------------------|--------:|
| ROC_AUC           |  0.8389 |
| PR_AUC            |  0.6408 |
| F1_Score          |  0.5211 |
| Precision         |  0.3822 |
| Recall            |  0.8186 |
| Accuracy          |  0.693  |
| Balanced_Accuracy |  0.7397 |
| Log_Loss          |  0.4868 |

### Ma trận nhầm lẫn (Confusion Matrix):
- **True Positives (Bắt đúng churn):** `167`
- **False Negatives (Bỏ sót churn):** `37`
- **True Negatives (Khách hàng ở lại):** `526`
- **False Positives (Báo nhầm churn):** `270`

---

## 4. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT (TUNED MODEL)

![Đặc trưng quan trọng](lr_feature_importance_tuned.png)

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
| quant_multiscale_inflow_30d         |    0.0167023 |     0.0167023 |           0.81 |
| gender_target_enc                   |    0.01514   |     0.01514   |           0.73 |
| gender_Male                         |    0.01514   |    -0.01514   |           0.73 |
| gender_Female                       |    0.01514   |     0.01514   |           0.73 |
| trans_amount_prior_3m               |    0.0147605 |    -0.0147605 |           0.71 |


---

## 5. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 5.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 3.73x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 2.89x**.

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

### 5.2. So sánh với các Baselines & Điểm vận hành tối ưu:
| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |   0.204  | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |   0.204  | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 79.10%     | 49.12%      | 68.63%   |     0.5726 |    0.8389 |   0.6408 | 2.41x            | 3.36x         | 3.14x         |
| Model @ Optimal F1                         | 0.48        | 78.50%     | 48.15%      | 70.10%   |     0.5709 |    0.8389 |   0.6408 | 2.36x            | 3.44x         | 3.14x         |
| Model @ Optimal F2 (High Recall)           | 0.28        | 61.20%     | 33.03%      | 87.75%   |     0.4799 |    0.8389 |   0.6408 | 1.62x            | 4.30x         | 3.14x         |
| Model @ Target Recall (>=75%)              | 0.41        | 75.40%     | 44.10%      | 76.96%   |     0.5607 |    0.8389 |   0.6408 | 2.16x            | 3.77x         | 3.14x         |
| Model @ Manual (0.35)                      | 0.35        | 69.30%     | 38.22%      | 81.86%   |     0.5211 |    0.8389 |   0.6408 | 1.87x            | 4.01x         | 3.14x         |


---
*Báo cáo được sinh tự động bởi Optuna Tuner Engine - Digital Bank Churn Prediction.*
