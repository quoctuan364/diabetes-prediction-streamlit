# Dàn ý báo cáo 5 chương

Đề tài: Dự đoán bệnh tiểu đường bằng các thuật toán khai phá dữ liệu

## Chương 1. Mở đầu

### 1.1. Lý do chọn đề tài

Bệnh tiểu đường là một vấn đề sức khỏe phổ biến, có thể gây nhiều biến chứng nếu không được phát hiện sớm. Trong thực tế, dữ liệu y tế có thể được sử dụng để hỗ trợ đánh giá nguy cơ mắc bệnh. Vì vậy, đề tài này áp dụng các thuật toán khai phá dữ liệu để dự đoán nguy cơ mắc tiểu đường dựa trên các chỉ số sức khỏe cơ bản.

### 1.2. Mục tiêu đề tài

- Tìm hiểu quy trình xây dựng mô hình phân loại trong Data Mining.
- Phân tích dataset `diabetes.csv`.
- Tiền xử lý dữ liệu, đặc biệt là các giá trị `0` bất thường.
- Huấn luyện và so sánh nhiều thuật toán phân loại.
- Chọn mô hình phù hợp nhất dựa trên các chỉ số đánh giá.
- Xây dựng app demo bằng Streamlit để dự đoán dữ liệu mới.

### 1.3. Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu là dữ liệu bệnh tiểu đường gồm 8 thuộc tính đầu vào và nhãn `Outcome`.

Phạm vi đề tài tập trung vào bài toán phân loại nhị phân:

- `Outcome = 0`: không mắc bệnh.
- `Outcome = 1`: mắc bệnh hoặc có nguy cơ mắc bệnh.

### 1.4. Phương pháp thực hiện

- Đọc và phân tích dữ liệu bằng `pandas`.
- Trực quan hóa dữ liệu bằng `matplotlib` và `seaborn`.
- Tiền xử lý dữ liệu bằng median imputation và `StandardScaler`.
- Chia dữ liệu train/test theo tỷ lệ 80/20 bằng Stratified split.
- Huấn luyện các mô hình Logistic Regression, Decision Tree, Random Forest và KNN.
- Tối ưu Random Forest bằng `GridSearchCV`.
- Đánh giá mô hình bằng Accuracy, Precision, Recall, F1-score, Confusion Matrix và ROC AUC.

### 1.5. Công cụ sử dụng

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- joblib
- Streamlit

## Chương 2. Cơ sở lý thuyết

### 2.1. Khai phá dữ liệu

Khai phá dữ liệu là quá trình trích xuất tri thức có ích từ dữ liệu. Trong đề tài này, khai phá dữ liệu được áp dụng để xây dựng mô hình dự đoán nguy cơ mắc bệnh tiểu đường.

### 2.2. Bài toán phân loại

Phân loại là bài toán học có giám sát, trong đó mô hình học từ dữ liệu đã có nhãn để dự đoán nhãn cho dữ liệu mới. Đề tài này là bài toán phân loại nhị phân vì nhãn chỉ có hai giá trị: không mắc bệnh hoặc mắc bệnh.

### 2.3. Các thuật toán sử dụng

Logistic Regression:

- Phù hợp với bài toán phân loại nhị phân.
- Dễ giải thích.
- Nhạy với thang đo dữ liệu nên cần chuẩn hóa.

Decision Tree:

- Mô hình dạng cây quyết định.
- Dễ hiểu, dễ trực quan hóa.
- Có thể bị overfitting nếu cây quá sâu.

Random Forest:

- Kết hợp nhiều cây quyết định.
- Giảm overfitting so với một cây đơn lẻ.
- Có thể tính feature importance.
- Trong project này được tối ưu bằng `GridSearchCV`.

KNN:

- Dự đoán dựa trên các điểm dữ liệu gần nhất.
- Nhạy với thang đo dữ liệu nên cần chuẩn hóa.
- Có thể hoạt động tốt nhưng chi phí dự đoán tăng khi dữ liệu lớn.

### 2.4. Các chỉ số đánh giá

- Accuracy: tỷ lệ dự đoán đúng trên toàn bộ tập test.
- Precision: trong các mẫu dự đoán mắc bệnh, có bao nhiêu mẫu thật sự mắc bệnh.
- Recall: trong các mẫu thật sự mắc bệnh, mô hình phát hiện được bao nhiêu mẫu.
- F1-score: trung bình điều hòa giữa Precision và Recall.
- Confusion Matrix: bảng thể hiện số lượng dự đoán đúng/sai theo từng lớp.
- ROC AUC: đo khả năng phân biệt giữa hai lớp.

Trong bài toán y tế, chỉ dùng Accuracy là chưa đủ. Nếu mô hình bỏ sót nhiều người có bệnh thì kết quả không phù hợp, dù Accuracy có thể cao. Vì vậy đề tài ưu tiên F1-score và xem xét thêm Recall.

## Chương 3. Phân tích và tiền xử lý dữ liệu

### 3.1. Dataset sử dụng

Dataset: `diabetes.csv`

Dataset gồm 768 mẫu dữ liệu và 9 cột:

- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`
- `Outcome`

### 3.2. Phân bố nhãn

Phân bố nhãn trong dữ liệu:

- `Outcome = 0`: 500 mẫu, chiếm 65.10%.
- `Outcome = 1`: 268 mẫu, chiếm 34.90%.

Dữ liệu không cân bằng hoàn toàn, vì lớp không mắc bệnh nhiều hơn lớp mắc bệnh.

### 3.3. Kiểm tra dữ liệu thiếu

Kết quả kiểm tra bằng `df.isnull().sum()` cho thấy dataset không có giá trị thiếu theo dạng `NaN`.

Tuy nhiên, một số cột y tế có giá trị `0` bất thường. Ví dụ, `Glucose`, `BloodPressure` hoặc `BMI` bằng 0 thường không hợp lý trong ngữ cảnh y tế.

Số lượng giá trị `0` bất thường:

| Cột | Số lượng giá trị 0 |
| --- | ---: |
| Glucose | 5 |
| BloodPressure | 35 |
| SkinThickness | 227 |
| Insulin | 374 |
| BMI | 11 |

### 3.4. Xử lý giá trị 0 bất thường

Các giá trị `0` bất thường được thay bằng median của từng cột.

Điểm quan trọng: median được tính trên tập train, sau đó áp dụng cho cả train và test. Cách này tránh rò rỉ thông tin từ tập test vào quá trình huấn luyện.

Median đã sử dụng:

| Cột | Median |
| --- | ---: |
| Glucose | 117.0 |
| BloodPressure | 72.0 |
| SkinThickness | 29.0 |
| Insulin | 125.0 |
| BMI | 32.4 |

### 3.5. Chia dữ liệu train/test

Dữ liệu được chia theo tỷ lệ:

- Train: 80%.
- Test: 20%.

Project dùng `stratify=y` trong `train_test_split` để giữ tỷ lệ người mắc và không mắc bệnh giữa train và test gần giống dữ liệu gốc.

### 3.6. Chuẩn hóa dữ liệu

Project dùng `StandardScaler` để chuẩn hóa dữ liệu.

Lý do cần chuẩn hóa:

- Các cột có đơn vị và thang đo khác nhau.
- Logistic Regression và KNN nhạy với độ lớn của đặc trưng.
- Chuẩn hóa giúp mô hình học ổn định hơn.

## Chương 4. Xây dựng và đánh giá mô hình

### 4.1. Các mô hình huấn luyện

Project huấn luyện 4 mô hình:

- Logistic Regression
- Decision Tree
- Random Forest
- KNN

Random Forest được tối ưu bằng `GridSearchCV` với `StratifiedKFold` 5-fold và scoring là `F1-score`.

### 4.2. Tham số tốt nhất của Random Forest

Tham số tốt nhất sau GridSearchCV:

```text
class_weight = balanced
max_depth = 5
min_samples_leaf = 1
min_samples_split = 5
n_estimators = 200
```

### 4.3. Kết quả đánh giá

| Mô hình | Accuracy | Precision | Recall | F1-score | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| Decision Tree | 0.6818 | 0.5532 | 0.4815 | 0.5149 | 0.6357 |
| Random Forest | 0.7468 | 0.6056 | 0.7963 | 0.6880 | 0.8200 |
| KNN | 0.7532 | 0.6600 | 0.6111 | 0.6346 | 0.7899 |

### 4.4. Lý do chọn Random Forest

KNN có Accuracy cao nhất với 0.7532, nhưng Random Forest có F1-score cao nhất với 0.6880 và Recall cao nhất với 0.7963.

Trong bài toán y tế, mục tiêu không chỉ là dự đoán đúng tổng thể mà còn cần hạn chế bỏ sót người có nguy cơ mắc bệnh. Recall cao nghĩa là mô hình phát hiện được nhiều trường hợp thật sự có nguy cơ hơn. Vì vậy, Random Forest phù hợp hơn với mục tiêu đề tài.

Câu trả lời ngắn khi bảo vệ:

```text
Trong bài toán y tế, Accuracy không phải chỉ số quan trọng nhất vì mô hình có thể đoán đúng nhiều trường hợp không bệnh nhưng bỏ sót người có bệnh. Em ưu tiên F1-score và Recall. Random Forest có F1-score và Recall cao hơn KNN, nên em chọn Random Forest làm mô hình tốt nhất.
```

### 4.5. Feature importance

Random Forest cho phép xem mức độ quan trọng của các đặc trưng.

Top đặc trưng quan trọng nhất:

| Đặc trưng | Importance |
| --- | ---: |
| Glucose | 0.3308 |
| BMI | 0.1858 |
| Age | 0.1239 |
| Insulin | 0.1149 |
| DiabetesPedigreeFunction | 0.0818 |

Kết quả này hợp lý vì `Glucose`, `BMI` và `Age` là các yếu tố thường liên quan đến nguy cơ tiểu đường.

## Chương 5. Demo, kết luận và hướng phát triển

### 5.1. App demo Streamlit

Project có app demo tại `app.py`.

Người dùng nhập 8 thông tin:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

App sẽ:

- Xử lý giá trị `0` bất thường bằng median đã lưu.
- Chuẩn hóa dữ liệu bằng scaler đã lưu.
- Dự đoán bằng mô hình tốt nhất.
- Hiển thị kết quả không mắc hoặc có nguy cơ mắc tiểu đường.
- Hiển thị xác suất nếu mô hình hỗ trợ `predict_proba`.

### 5.2. Kết luận

Đề tài đã xây dựng được quy trình Data Mining hoàn chỉnh từ phân tích dữ liệu, tiền xử lý, huấn luyện, đánh giá đến demo app. Kết quả cho thấy Random Forest sau khi tối ưu tham số là mô hình phù hợp nhất vì có F1-score và Recall tốt nhất.

### 5.3. Hạn chế

- Dataset có số lượng mẫu chưa lớn.
- Một số giá trị `0` bất thường có thể là dữ liệu thiếu nhưng không được ghi rõ.
- Mô hình chỉ phục vụ mục đích học tập, không thay thế chẩn đoán y khoa.
- Chưa thử các kỹ thuật nâng cao như SMOTE, XGBoost hoặc cross-validation cho toàn bộ mô hình.

### 5.4. Hướng phát triển

- Thử thêm các mô hình như SVM, XGBoost, LightGBM.
- Dùng SMOTE hoặc các kỹ thuật xử lý mất cân bằng dữ liệu.
- Tối ưu tham số cho nhiều mô hình hơn.
- Bổ sung giao diện app đẹp hơn và lưu lịch sử dự đoán.
- Kiểm thử mô hình trên dataset lớn hơn.

