# BÁO CÁO HUẤN LUYỆN MÔ HÌNH LOGISTIC REGRESSION (TRAINING REPORT)
## DỰ BÁO RỦI RO RỜI BỎ KHÁCH HÀNG (CUSTOMER CHURN PREDICTION)

**Thời gian huấn luyện:** `2026-12-20 00:46:10`  
**Mô hình:** `Logistic Regression`  
**Artifact đã lưu:** `models/saved/lr_churn.pkl`  
**Cấu hình:** [`config/config.yaml`](../config/config.yaml)  

---

## 1. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST

### 1.1. Chỉ số hiệu năng phân loại (Performance Metrics)

| Chỉ số (Metric)   |   Giá trị | Ý nghĩa Nghiệp vụ                                                    |
|:------------------|----------:|:---------------------------------------------------------------------|
| ROC_AUC           |    0.7736 | Khả năng phân biệt tổng thể giữa khách hàng rời bỏ và ở lại          |
| PR_AUC            |    0.5074 | Độ chính xác trung bình trên dữ liệu mất cân bằng (Baseline: ~20.4%) |
| F1_Score          |    0.4422 | Trung bình điều hòa giữa Precision và Recall                         |
| Precision         |    0.2997 | Tỷ lệ khách hàng cảnh báo rời bỏ thực sự rời bỏ                      |
| Recall            |    0.8431 | Tỷ lệ nhận diện thành công khách hàng rời bỏ thực tế                 |
| Accuracy          |    0.566  | Tỷ lệ dự báo đúng trên toàn bộ tập kiểm thử                          |
| Balanced_Accuracy |    0.6691 | Trung bình cộng độ nhạy của 2 lớp (giảm thiên lệch đa số)            |
| Log_Loss          |    0.5696 | Độ mất mát entropy chéo và chất lượng xác suất hiệu chuẩn            |

### 1.2. Thông tin mẫu và cấu hình huấn luyện

| Tham số                                         | Giá trị   |
|:------------------------------------------------|:----------|
| Mô hình thuật toán                              | LR        |
| Ngưỡng quyết định phân lớp (Decision Threshold) | 0.35      |
| Số lượng đặc trưng đầu vào                      | 253       |
| Áp dụng kỹ thuật cân bằng mẫu SMOTE             | False     |
| Kích thước tập huấn luyện ban đầu               | 8000x253  |
| Kích thước tập validation                       | 1000x253  |
| Kích thước tập kiểm thử độc lập                 | 1000x253  |

---

## 2. MA TRẬN NHẦM LẪN (CONFUSION MATRIX)

- **True Positives (TP - Bắt đúng khách hàng rời bỏ):** `172` (84.31% tổng khách hàng rời bỏ)
- **False Negatives (FN - Bỏ sót khách hàng rời bỏ):** `32` (15.69% khách hàng rời bỏ bị bỏ sót)
- **True Negatives (TN - Nhận diện đúng khách hàng ở lại):** `394` (49.50% khách hàng ở lại nhận diện đúng)
- **False Positives (FP - Cảnh báo nhầm khách hàng ở lại):** `402` (50.50% khách hàng ở lại bị cảnh báo nhầm)

---

## 3. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT

![Biểu đồ đặc trưng quan trọng](lr_feature_importance.png)

| Feature                      |   Importance |   Coefficient | Relative_Pct   |
|:-----------------------------|-------------:|--------------:|:---------------|
| is_product_danger_zone       |       1.0295 |     1.02952   | 16.50%         |
| credit_to_age_ratio          |       0.5167 |    -0.516664  | 8.28%          |
| is_middle_aged_vulnerable    |       0.483  |     0.48303   | 7.74%          |
| portfolio_health_score       |       0.2607 |     0.260702  | 4.18%          |
| psych_terminal_failure_shock |       0.1721 |    -0.17214   | 2.76%          |
| active_member                |       0.1631 |     0.163071  | 2.61%          |
| avg_ticket_size              |       0.1338 |    -0.133793  | 2.14%          |
| germany_high_balance         |       0.1329 |     0.132933  | 2.13%          |
| has_unresolved_complaint     |       0.1296 |    -0.129616  | 2.08%          |
| cluster_relative_margin      |       0.1114 |    -0.111436  | 1.79%          |
| country_Germany              |       0.1067 |     0.106681  | 1.71%          |
| country_target_enc           |       0.1017 |     0.101674  | 1.63%          |
| gender_Female                |       0.096  |     0.0960364 | 1.54%          |
| gender_target_enc            |       0.096  |     0.0960364 | 1.54%          |
| gender_Male                  |       0.096  |    -0.0960364 | 1.54%          |


---

## 4. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 4.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 3.19x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 2.50x**.

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         65 | 65.00%       | 3.19x         | 31.86%       | 3.19x      |
| D2       |         100 |         37 | 37.00%       | 1.81x         | 50.00%       | 2.50x      |
| D3       |         100 |         24 | 24.00%       | 1.18x         | 61.76%       | 2.06x      |
| D4       |         100 |         22 | 22.00%       | 1.08x         | 72.55%       | 1.81x      |
| D5       |         100 |         16 | 16.00%       | 0.78x         | 80.39%       | 1.61x      |
| D6       |         100 |          9 | 9.00%        | 0.44x         | 84.80%       | 1.41x      |
| D7       |         100 |         13 | 13.00%       | 0.64x         | 91.18%       | 1.30x      |
| D8       |         100 |          9 | 9.00%        | 0.44x         | 95.59%       | 1.19x      |
| D9       |         100 |          6 | 6.00%        | 0.29x         | 98.53%       | 1.09x      |
| D10      |         100 |          3 | 3.00%        | 0.15x         | 100.00%      | 1.00x      |

### 4.2. So sánh với các Baselines & Điểm vận hành tối ưu:

| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |   0.204  | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |   0.204  | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 70.60%     | 37.77%      | 68.14%   |     0.486  |    0.7736 |   0.5074 | 1.85x            | 3.34x         | 2.49x         |
| Model @ Optimal F1                         | 0.54        | 73.80%     | 40.94%      | 64.22%   |     0.5    |    0.7736 |   0.5074 | 2.01x            | 3.15x         | 2.49x         |
| Model @ Optimal F2 (High Recall)           | 0.28        | 48.10%     | 27.07%      | 91.18%   |     0.4175 |    0.7736 |   0.5074 | 1.33x            | 4.47x         | 2.49x         |
| Model @ Target Recall (>=75%)              | 0.42        | 65.60%     | 34.65%      | 77.45%   |     0.4788 |    0.7736 |   0.5074 | 1.70x            | 3.80x         | 2.49x         |
| Model @ Manual (0.35)                      | 0.35        | 56.60%     | 29.97%      | 84.31%   |     0.4422 |    0.7736 |   0.5074 | 1.47x            | 4.13x         | 2.49x         |


---
*Báo cáo được sinh tự động bởi hệ thống Digital Bank Churn Prediction Pipeline — Module 5: Model Development.*
