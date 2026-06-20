# Dự đoán bệnh tiểu đường bằng các thuật toán khai phá dữ liệu

![Preview app dự đoán bệnh tiểu đường](screenshots/app_overview.png)

## 1. Mục tiêu

Project này xây dựng quy trình hoàn chỉnh để phân tích dữ liệu, tiền xử lý, huấn luyện và đánh giá các mô hình dự đoán nguy cơ mắc bệnh tiểu đường. Kết quả có thể dùng để nộp bài và demo nhanh bằng Streamlit.

## 2. Dataset sử dụng

Dataset: `diabetes.csv`

File dữ liệu được đặt trực tiếp trong thư mục gốc của project. Chương trình chỉ đọc file này, không xóa hoặc ghi đè dữ liệu gốc.

## 3. Ý nghĩa các cột

| Cột | Ý nghĩa |
| --- | --- |
| Pregnancies | Số lần mang thai |
| Glucose | Chỉ số đường huyết |
| BloodPressure | Huyết áp |
| SkinThickness | Độ dày nếp gấp da |
| Insulin | Chỉ số insulin |
| BMI | Chỉ số khối cơ thể |
| DiabetesPedigreeFunction | Chỉ số di truyền liên quan đến tiểu đường |
| Age | Tuổi |
| Outcome | Nhãn kết quả: `0` = không mắc bệnh, `1` = mắc bệnh |

## 4. Thuật toán sử dụng

Project huấn luyện và so sánh các mô hình:

- Logistic Regression
- Decision Tree
- Random Forest kết hợp `GridSearchCV`
- K-Nearest Neighbors (KNN)

Random Forest được tinh chỉnh tham số bằng `GridSearchCV` với `StratifiedKFold` 5-fold và tiêu chí `F1-score`.

Mô hình tốt nhất được chọn theo `F1-score`. Nếu hai mô hình có cùng `F1-score`, chương trình ưu tiên mô hình có `Accuracy` cao hơn. Lý do ưu tiên `F1-score` là bài toán dự đoán bệnh có nhãn `Outcome` không cân bằng hoàn toàn, nên cần cân bằng giữa `Precision` và `Recall` thay vì chỉ nhìn vào `Accuracy`.

## 5. Các bước tiền xử lý dữ liệu

Chương trình thực hiện các bước tiền xử lý sau:

- Tách đặc trưng `X` và nhãn `y`.
- Chia dữ liệu train/test theo tỷ lệ 80/20 bằng `stratify=y`, giúp tập train và test giữ tỷ lệ nhãn `Outcome` gần giống dữ liệu gốc.
- Xử lý các giá trị `0` bất thường ở các cột `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`.
- Các giá trị `0` bất thường được thay bằng median tính trên tập train để tránh rò rỉ dữ liệu từ tập test.
- Chuẩn hóa dữ liệu bằng `StandardScaler`, giúp các đặc trưng có cùng thang đo. Bước này quan trọng với Logistic Regression và KNN vì các thuật toán này nhạy với độ lớn của đặc trưng.
- Lưu median và scaler để app demo xử lý dữ liệu nhập mới giống quy trình huấn luyện.

## 6. Cách cài đặt

Mở terminal tại thư mục project, sau đó chạy:

```bash
pip install -r requirements.txt
```

## 7. Cách chạy chương trình huấn luyện

```bash
python train_models.py
```

Khi chạy, chương trình sẽ:

- Đọc dữ liệu từ `diabetes.csv`
- Hiển thị số dòng, số cột, tên cột
- Kiểm tra dữ liệu thiếu
- In thống kê mô tả
- Kiểm tra phân bố nhãn `Outcome`
- Chia dữ liệu train/test theo tỷ lệ 80/20
- Xử lý các giá trị `0` bất thường bằng median
- Chuẩn hóa dữ liệu bằng `StandardScaler`
- Huấn luyện các mô hình
- Tinh chỉnh Random Forest bằng `GridSearchCV`
- In các chỉ số đánh giá ra terminal
- Tạo biểu đồ feature importance của Random Forest
- Lưu biểu đồ và kết quả vào thư mục `outputs/`

## 8. Cách chạy app demo

Sau khi đã chạy `python train_models.py`, chạy tiếp:

```bash
streamlit run app.py
```

Nếu máy chưa nhận lệnh `streamlit`, có thể chạy:

```bash
python -m streamlit run app.py
```

App có giao diện tiếng Việt và cho phép nhập các thông tin:

- Số lần mang thai
- Đường huyết
- Huyết áp
- Độ dày nếp gấp da
- Insulin
- Chỉ số BMI
- Chỉ số di truyền tiểu đường
- Tuổi

Sau đó app hiển thị kết quả dự đoán:

- Nguy cơ mắc tiểu đường thấp
- Có nguy cơ mắc tiểu đường
- Xác suất dự đoán nếu mô hình hỗ trợ `predict_proba`

## 9. Cấu trúc thư mục

```text
.
├── diabetes.csv
├── train_models.py
├── app.py
├── requirements.txt
├── README.md
├── screenshots/
│   └── app_overview.png
├── .streamlit/
│   └── config.toml
└── outputs/
    ├── metrics.csv
    ├── feature_importance.csv
    ├── grid_search_random_forest.csv
    ├── median_values.csv
    ├── best_model.pkl
    ├── scaler.pkl
    ├── median_values.pkl
    └── figures/
        ├── outcome_distribution.png
        ├── accuracy_comparison.png
        ├── precision_recall_f1_comparison.png
        ├── feature_importance_random_forest.png
        ├── confusion_matrix_logistic_regression.png
        ├── confusion_matrix_decision_tree.png
        ├── confusion_matrix_random_forest.png
        ├── confusion_matrix_knn.png
        └── roc_curve.png
```

## 10. Kết quả đầu ra

Sau khi chạy `train_models.py`, project tạo các file:

- `outputs/metrics.csv`: bảng Accuracy, Precision, Recall, F1-score, ROC AUC của từng mô hình
- `outputs/grid_search_random_forest.csv`: kết quả thử nghiệm các bộ tham số của Random Forest
- `outputs/feature_importance.csv`: mức độ quan trọng của từng đặc trưng theo Random Forest
- `outputs/median_values.csv`: median dùng để thay thế các giá trị `0` bất thường
- `outputs/best_model.pkl`: mô hình tốt nhất để dùng cho app demo
- `outputs/scaler.pkl`: bộ chuẩn hóa dữ liệu dùng lại khi dự đoán dữ liệu mới
- `outputs/median_values.pkl`: median dùng lại trong app demo khi dữ liệu nhập mới có giá trị `0` bất thường
- `outputs/figures/`: thư mục chứa các biểu đồ đánh giá

## 11. Biểu đồ được tạo

Các biểu đồ được lưu trong `outputs/figures/`:

- Phân bố nhãn `Outcome`
- So sánh `Accuracy` giữa các mô hình
- So sánh `Precision`, `Recall`, `F1-score`
- Confusion Matrix cho từng mô hình
- ROC Curve
- Feature importance của Random Forest

## 12. Ghi chú

Kết quả dự đoán chỉ phục vụ mục đích học tập môn Nhập môn Data Mining, không dùng thay thế chẩn đoán y khoa thực tế.
