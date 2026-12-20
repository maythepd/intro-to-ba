# BÁO CÁO HUẤN LUYỆN MÔ HÌNH XGBOOST (TRAINING REPORT)
## DỰ BÁO RỦI RO RỜI BỎ KHÁCH HÀNG (CUSTOMER CHURN PREDICTION)

**Thời gian huấn luyện:** `2026-12-20 00:47:57`  
**Mô hình:** `XGBoost`  
**Artifact đã lưu:** `models/saved/xgboost_churn.json`  
**Cấu hình:** [`config/config.yaml`](../config/config.yaml)  

---

## 1. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST

### 1.1. Chỉ số hiệu năng phân loại (Performance Metrics)

| Chỉ số (Metric)   |   Giá trị | Ý nghĩa Nghiệp vụ                                                    |
|:------------------|----------:|:---------------------------------------------------------------------|
| ROC_AUC           |    0.8588 | Khả năng phân biệt tổng thể giữa khách hàng rời bỏ và ở lại          |
| PR_AUC            |    0.6713 | Độ chính xác trung bình trên dữ liệu mất cân bằng (Baseline: ~20.4%) |
| F1_Score          |    0.5554 | Trung bình điều hòa giữa Precision và Recall                         |
| Precision         |    0.4129 | Tỷ lệ khách hàng cảnh báo rời bỏ thực sự rời bỏ                      |
| Recall            |    0.848  | Tỷ lệ nhận diện thành công khách hàng rời bỏ thực tế                 |
| Accuracy          |    0.723  | Tỷ lệ dự báo đúng trên toàn bộ tập kiểm thử                          |
| Balanced_Accuracy |    0.7695 | Trung bình cộng độ nhạy của 2 lớp (giảm thiên lệch đa số)            |
| Log_Loss          |    0.4342 | Độ mất mát entropy chéo và chất lượng xác suất hiệu chuẩn            |

### 1.2. Thông tin mẫu và cấu hình huấn luyện

| Tham số                                         | Giá trị   |
|:------------------------------------------------|:----------|
| Mô hình thuật toán                              | XGBOOST   |
| Ngưỡng quyết định phân lớp (Decision Threshold) | 0.35      |
| Số lượng đặc trưng đầu vào                      | 253       |
| Áp dụng kỹ thuật cân bằng mẫu SMOTE             | False     |
| Kích thước tập huấn luyện ban đầu               | 8000x253  |
| Kích thước tập validation                       | 1000x253  |
| Kích thước tập kiểm thử độc lập                 | 1000x253  |

---

## 2. MA TRẬN NHẦM LẪN (CONFUSION MATRIX)

- **True Positives (TP - Bắt đúng khách hàng rời bỏ):** `173` (84.80% tổng khách hàng rời bỏ)
- **False Negatives (FN - Bỏ sót khách hàng rời bỏ):** `31` (15.20% khách hàng rời bỏ bị bỏ sót)
- **True Negatives (TN - Nhận diện đúng khách hàng ở lại):** `550` (69.10% khách hàng ở lại nhận diện đúng)
- **False Positives (FP - Cảnh báo nhầm khách hàng ở lại):** `246` (30.90% khách hàng ở lại bị cảnh báo nhầm)

---

## 3. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT

![Biểu đồ đặc trưng quan trọng](xgboost_feature_importance.png)

| Feature                       |   Importance | Relative_Pct   |
|:------------------------------|-------------:|:---------------|
| is_middle_aged_vulnerable     |     363.643  | 6.81%          |
| std_age                       |     131.527  | 2.46%          |
| psych_financial_runway_months |      98.7284 | 1.85%          |
| products_number               |      98.7162 | 1.85%          |
| age                           |      84.1949 | 1.58%          |
| germany_high_balance          |      67.8567 | 1.27%          |
| country_Germany               |      66.549  | 1.25%          |
| country_target_enc            |      65.6186 | 1.23%          |
| gender_Female                 |      57.4589 | 1.08%          |
| log_trans_amount_3m           |      56.7107 | 1.06%          |
| total_accounts_ever           |      47.1465 | 0.88%          |
| log_positive_balance          |      46.8846 | 0.88%          |
| wealth_deceleration_risk      |      46.7555 | 0.88%          |
| pca_component_16              |      46.6014 | 0.87%          |
| std_estimated_salary          |      45.1583 | 0.85%          |


---

## 4. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 4.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 3.82x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 2.97x**.

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         78 | 78.00%       | 3.82x         | 38.24%       | 3.82x      |
| D2       |         100 |         43 | 43.00%       | 2.11x         | 59.31%       | 2.97x      |
| D3       |         100 |         30 | 30.00%       | 1.47x         | 74.02%       | 2.47x      |
| D4       |         100 |         18 | 18.00%       | 0.88x         | 82.84%       | 2.07x      |
| D5       |         100 |         13 | 13.00%       | 0.64x         | 89.22%       | 1.78x      |
| D6       |         100 |         10 | 10.00%       | 0.49x         | 94.12%       | 1.57x      |
| D7       |         100 |          4 | 4.00%        | 0.20x         | 96.08%       | 1.37x      |
| D8       |         100 |          6 | 6.00%        | 0.29x         | 99.02%       | 1.24x      |
| D9       |         100 |          1 | 1.00%        | 0.05x         | 99.51%       | 1.11x      |
| D10      |         100 |          1 | 1.00%        | 0.05x         | 100.00%      | 1.00x      |

### 4.2. So sánh với các Baselines & Điểm vận hành tối ưu:

| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |   0.204  | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |   0.204  | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 81.20%     | 53.08%      | 67.65%   |     0.5948 |    0.8588 |   0.6713 | 2.60x            | 3.32x         | 3.29x         |
| Model @ Optimal F1                         | 0.48        | 80.60%     | 51.77%      | 71.57%   |     0.6008 |    0.8588 |   0.6713 | 2.54x            | 3.51x         | 3.29x         |
| Model @ Optimal F2 (High Recall)           | 0.27        | 63.20%     | 34.81%      | 92.16%   |     0.5054 |    0.8588 |   0.6713 | 1.71x            | 4.52x         | 3.29x         |
| Model @ Target Recall (>=75%)              | 0.39        | 76.30%     | 45.45%      | 80.88%   |     0.582  |    0.8588 |   0.6713 | 2.23x            | 3.96x         | 3.29x         |
| Model @ Manual (0.35)                      | 0.35        | 72.30%     | 41.29%      | 84.80%   |     0.5554 |    0.8588 |   0.6713 | 2.02x            | 4.16x         | 3.29x         |


---
*Báo cáo được sinh tự động bởi hệ thống Digital Bank Churn Prediction Pipeline — Module 5: Model Development.*
