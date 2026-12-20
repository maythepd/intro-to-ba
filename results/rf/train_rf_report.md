# BÁO CÁO HUẤN LUYỆN MÔ HÌNH RANDOM FOREST (TRAINING REPORT)
## DỰ BÁO RỦI RO RỜI BỎ KHÁCH HÀNG (CUSTOMER CHURN PREDICTION)

**Thời gian huấn luyện:** `2026-12-20 00:47:12`  
**Mô hình:** `Random Forest`  
**Artifact đã lưu:** `models/saved/rf_churn.pkl`  
**Cấu hình:** [`config/config.yaml`](../config/config.yaml)  

---

## 1. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST

### 1.1. Chỉ số hiệu năng phân loại (Performance Metrics)

| Chỉ số (Metric)   |   Giá trị | Ý nghĩa Nghiệp vụ                                                    |
|:------------------|----------:|:---------------------------------------------------------------------|
| ROC_AUC           |    0.8212 | Khả năng phân biệt tổng thể giữa khách hàng rời bỏ và ở lại          |
| PR_AUC            |    0.5873 | Độ chính xác trung bình trên dữ liệu mất cân bằng (Baseline: ~20.4%) |
| F1_Score          |    0.5507 | Trung bình điều hòa giữa Precision và Recall                         |
| Precision         |    0.4368 | Tỷ lệ khách hàng cảnh báo rời bỏ thực sự rời bỏ                      |
| Recall            |    0.7451 | Tỷ lệ nhận diện thành công khách hàng rời bỏ thực tế                 |
| Accuracy          |    0.752  | Tỷ lệ dự báo đúng trên toàn bộ tập kiểm thử                          |
| Balanced_Accuracy |    0.7494 | Trung bình cộng độ nhạy của 2 lớp (giảm thiên lệch đa số)            |
| Log_Loss          |    0.4373 | Độ mất mát entropy chéo và chất lượng xác suất hiệu chuẩn            |

### 1.2. Thông tin mẫu và cấu hình huấn luyện

| Tham số                                         | Giá trị   |
|:------------------------------------------------|:----------|
| Mô hình thuật toán                              | RF        |
| Ngưỡng quyết định phân lớp (Decision Threshold) | 0.35      |
| Số lượng đặc trưng đầu vào                      | 253       |
| Áp dụng kỹ thuật cân bằng mẫu SMOTE             | False     |
| Kích thước tập huấn luyện ban đầu               | 8000x253  |
| Kích thước tập validation                       | 1000x253  |
| Kích thước tập kiểm thử độc lập                 | 1000x253  |

---

## 2. MA TRẬN NHẦM LẪN (CONFUSION MATRIX)

- **True Positives (TP - Bắt đúng khách hàng rời bỏ):** `152` (74.51% tổng khách hàng rời bỏ)
- **False Negatives (FN - Bỏ sót khách hàng rời bỏ):** `52` (25.49% khách hàng rời bỏ bị bỏ sót)
- **True Negatives (TN - Nhận diện đúng khách hàng ở lại):** `600` (75.38% khách hàng ở lại nhận diện đúng)
- **False Positives (FP - Cảnh báo nhầm khách hàng ở lại):** `196` (24.62% khách hàng ở lại bị cảnh báo nhầm)

---

## 3. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT

![Biểu đồ đặc trưng quan trọng](rf_feature_importance.png)

| Feature                   |   Importance | Relative_Pct   |
|:--------------------------|-------------:|:---------------|
| std_age                   |       0.049  | 4.90%          |
| age                       |       0.0483 | 4.83%          |
| products_number           |       0.0469 | 4.69%          |
| is_middle_aged_vulnerable |       0.0405 | 4.05%          |
| credit_to_age_ratio       |       0.0338 | 3.38%          |
| germany_high_balance      |       0.0174 | 1.74%          |
| pca_component_16          |       0.0135 | 1.35%          |
| pca_component_17          |       0.013  | 1.30%          |
| pca_component_18          |       0.0107 | 1.07%          |
| balance_per_product       |       0.01   | 1.00%          |
| pca_component_19          |       0.0098 | 0.98%          |
| cluster_prob_3            |       0.0079 | 0.79%          |
| cluster_prob_risky        |       0.0079 | 0.79%          |
| pca_component_14          |       0.0073 | 0.73%          |
| country_Germany           |       0.0073 | 0.73%          |


---

## 4. ĐÁNH GIÁ HỆ SỐ LIFT & 10 PHÂN VỊ RỦI RO (DECILE LIFT & GAINS)

![Lift and Cumulative Gains Curve](lift_and_gains_curve.png)

### 4.1. Bảng 10 phân vị rủi ro (Decile Lift Analysis):
* **Top 10% rủi ro cao nhất (Decile D1):** Đạt hệ số **Lift 3.33x** so với chọn ngẫu nhiên.
* **Top 20% rủi ro cao nhất (Decile D1 + D2):** Đạt hệ số **Cumulative Lift 2.82x**.

| Decile   |   Customers |   Churners | Churn_Rate   | Decile_Lift   | Cum_Recall   | Cum_Lift   |
|:---------|------------:|-----------:|:-------------|:--------------|:-------------|:-----------|
| D1       |         100 |         68 | 68.00%       | 3.33x         | 33.33%       | 3.33x      |
| D2       |         100 |         47 | 47.00%       | 2.30x         | 56.37%       | 2.82x      |
| D3       |         100 |         25 | 25.00%       | 1.23x         | 68.63%       | 2.29x      |
| D4       |         100 |         22 | 22.00%       | 1.08x         | 79.41%       | 1.99x      |
| D5       |         100 |         12 | 12.00%       | 0.59x         | 85.29%       | 1.71x      |
| D6       |         100 |         12 | 12.00%       | 0.59x         | 91.18%       | 1.52x      |
| D7       |         100 |          4 | 4.00%        | 0.20x         | 93.14%       | 1.33x      |
| D8       |         100 |          8 | 8.00%        | 0.39x         | 97.06%       | 1.21x      |
| D9       |         100 |          4 | 4.00%        | 0.20x         | 99.02%       | 1.10x      |
| D10      |         100 |          2 | 2.00%        | 0.10x         | 100.00%      | 1.00x      |

### 4.2. So sánh với các Baselines & Điểm vận hành tối ưu:

| Configuration                              | Threshold   | Accuracy   | Precision   | Recall   |   F1_Score |   ROC_AUC |   PR_AUC | Precision_Lift   | Recall_Lift   | PR_AUC_Lift   |
|:-------------------------------------------|:------------|:-----------|:------------|:---------|-----------:|----------:|---------:|:-----------------|:--------------|:--------------|
| 1. Random Guess Baseline                   | -           | 67.52%     | 20.40%      | 20.40%   |     0.204  |    0.5    |   0.204  | 1.00x            | 1.00x         | 1.00x         |
| 2. Majority Class Baseline (All Non-Churn) | 1.00        | 79.60%     | 0.00%       | 0.00%    |     0      |    0.5    |   0.204  | 0.00x            | 0.00x         | 1.00x         |
| Model @ Default (0.50)                     | 0.50        | 83.70%     | 62.42%      | 50.49%   |     0.5583 |    0.8212 |   0.5873 | 3.06x            | 2.48x         | 2.88x         |
| Model @ Optimal F1                         | 0.43        | 80.20%     | 51.24%      | 60.78%   |     0.5561 |    0.8212 |   0.5873 | 2.51x            | 2.98x         | 2.88x         |
| Model @ Optimal F2 (High Recall)           | 0.28        | 63.40%     | 34.12%      | 85.29%   |     0.4874 |    0.8212 |   0.5873 | 1.67x            | 4.18x         | 2.88x         |
| Model @ Target Recall (>=75%)              | 0.32        | 71.10%     | 39.76%      | 80.88%   |     0.5331 |    0.8212 |   0.5873 | 1.95x            | 3.96x         | 2.88x         |
| Model @ Manual (0.35)                      | 0.35        | 75.20%     | 43.68%      | 74.51%   |     0.5507 |    0.8212 |   0.5873 | 2.14x            | 3.65x         | 2.88x         |


---
*Báo cáo được sinh tự động bởi hệ thống Digital Bank Churn Prediction Pipeline — Module 5: Model Development.*
