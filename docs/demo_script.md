# Kịch bản demo app Streamlit

## 1. Chuẩn bị trước khi demo

Mở terminal tại thư mục project:

```bash
cd d:\Study\HK3\nhapmonkhaithacdulieu
```

Cài thư viện nếu máy chưa có:

```bash
pip install -r requirements.txt
```

Chạy huấn luyện lại mô hình:

```bash
python train_models.py
```

Chạy app demo:

```bash
streamlit run app.py
```

Nếu máy không nhận lệnh `streamlit`, dùng:

```bash
python -m streamlit run app.py
```

## 2. Các màn hình nên chụp để đưa vào báo cáo

- Cấu trúc thư mục project.
- Terminal sau khi chạy `python train_models.py`.
- File `outputs/metrics.csv`.
- Biểu đồ `outcome_distribution.png`.
- Biểu đồ `accuracy_comparison.png`.
- Biểu đồ `precision_recall_f1_comparison.png`.
- Confusion Matrix của Random Forest.
- Biểu đồ `roc_curve.png`.
- Biểu đồ `feature_importance_random_forest.png`.
- Giao diện app Streamlit trước khi nhập dữ liệu.
- Giao diện app sau khi bấm dự đoán.

## 3. Kịch bản nói khi mở project

Em xin trình bày project "Dự đoán bệnh tiểu đường bằng các thuật toán khai phá dữ liệu".

Trong thư mục project có:

- `diabetes.csv`: file dữ liệu gốc.
- `train_models.py`: file phân tích dữ liệu, tiền xử lý, huấn luyện và đánh giá mô hình.
- `app.py`: app demo bằng Streamlit.
- `outputs/`: thư mục lưu kết quả, mô hình, scaler, median và biểu đồ.
- `docs/`: thư mục hỗ trợ báo cáo và bảo vệ.

File dữ liệu gốc chỉ được đọc, không bị xóa hoặc ghi đè.

## 4. Kịch bản nói khi chạy train_models.py

Chạy lệnh:

```bash
python train_models.py
```

Khi script chạy, em giải thích theo thứ tự:

1. Chương trình đọc dataset `diabetes.csv`.
2. Dataset có 768 dòng và 9 cột.
3. Kiểm tra dữ liệu thiếu dạng `NaN` thì không có.
4. Kiểm tra phân bố nhãn:
   - Không mắc bệnh: 500 mẫu.
   - Mắc bệnh: 268 mẫu.
5. Dữ liệu có một số giá trị `0` bất thường ở các cột y tế như `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`.
6. Chương trình chia train/test theo tỷ lệ 80/20 bằng Stratified split.
7. Các giá trị `0` bất thường được thay bằng median tính trên tập train.
8. Dữ liệu được chuẩn hóa bằng `StandardScaler`.
9. Chương trình huấn luyện Logistic Regression, Decision Tree, Random Forest và KNN.
10. Random Forest được tối ưu bằng `GridSearchCV`.

## 5. Kịch bản nói khi xem kết quả terminal

Sau khi huấn luyện, em nói:

Kết quả cho thấy KNN có Accuracy cao nhất là 0.7532, nhưng Random Forest có F1-score cao nhất là 0.6880 và Recall cao nhất là 0.7963.

Trong bài toán y tế, em ưu tiên F1-score và Recall vì cần hạn chế bỏ sót người có nguy cơ mắc bệnh. Vì vậy em chọn Random Forest làm mô hình tốt nhất.

Thông số tốt nhất của Random Forest sau GridSearchCV là:

```text
class_weight = balanced
max_depth = 5
min_samples_leaf = 1
min_samples_split = 5
n_estimators = 200
```

## 6. Kịch bản nói khi mở thư mục outputs

Trong thư mục `outputs/`, chương trình đã lưu:

- `metrics.csv`: kết quả đánh giá các mô hình.
- `best_model.pkl`: mô hình tốt nhất.
- `scaler.pkl`: bộ chuẩn hóa dữ liệu.
- `median_values.pkl`: median dùng để xử lý giá trị 0 bất thường khi dự đoán dữ liệu mới.
- `feature_importance.csv`: mức độ quan trọng của các đặc trưng.
- `grid_search_random_forest.csv`: kết quả thử các bộ tham số Random Forest.
- `figures/`: các biểu đồ phục vụ báo cáo.

## 7. Kịch bản nói khi xem biểu đồ

Biểu đồ phân bố Outcome:

```text
Biểu đồ này cho thấy dữ liệu có nhiều mẫu không mắc bệnh hơn mẫu mắc bệnh, nên em dùng Stratified split để giữ tỷ lệ nhãn khi chia train/test.
```

Biểu đồ so sánh Accuracy:

```text
KNN có Accuracy cao nhất, nhưng Accuracy không phải tiêu chí duy nhất trong bài toán y tế.
```

Biểu đồ Precision, Recall, F1-score:

```text
Random Forest có F1-score và Recall tốt nhất, nên phù hợp hơn với mục tiêu phát hiện nguy cơ mắc bệnh.
```

Confusion Matrix của Random Forest:

```text
Random Forest phát hiện được 43 trường hợp mắc bệnh trong tập test và bỏ sót 11 trường hợp. Recall đạt khoảng 0.7963.
```

Feature importance:

```text
Các đặc trưng quan trọng nhất là Glucose, BMI và Age. Điều này hợp lý vì các chỉ số này có liên quan đến nguy cơ tiểu đường.
```

## 8. Kịch bản demo app Streamlit

Mở app bằng lệnh:

```bash
streamlit run app.py
```

Hoặc:

```bash
python -m streamlit run app.py
```

Khi trình duyệt mở, em nói:

```text
Đây là app demo dùng mô hình tốt nhất đã lưu. Người dùng nhập 8 chỉ số sức khỏe, sau đó app xử lý dữ liệu giống lúc huấn luyện và đưa ra kết quả dự đoán.
```

Nhập thử một bộ dữ liệu nguy cơ vừa:

| Trường | Giá trị |
| --- | ---: |
| Pregnancies | 2 |
| Glucose | 130 |
| BloodPressure | 75 |
| SkinThickness | 30 |
| Insulin | 120 |
| BMI | 33.5 |
| DiabetesPedigreeFunction | 0.5 |
| Age | 40 |

Bấm nút `Dự đoán`, sau đó giải thích:

```text
App hiển thị kết quả dự đoán không mắc hoặc có nguy cơ mắc tiểu đường. Nếu mô hình hỗ trợ predict_proba, app hiển thị thêm xác suất nguy cơ mắc bệnh.
```

## 9. Tình huống nếu thầy hỏi nhập 0 thì sao

Trả lời:

```text
Nếu người dùng nhập 0 ở các cột như Glucose, BloodPressure, SkinThickness, Insulin hoặc BMI, app sẽ thay giá trị đó bằng median đã lưu từ tập train. Điều này giúp dữ liệu mới được xử lý giống quy trình huấn luyện.
```

## 10. Câu kết thúc demo

```text
Như vậy project đã hoàn thành quy trình khai phá dữ liệu cơ bản: đọc dữ liệu, phân tích, tiền xử lý, huấn luyện nhiều mô hình, đánh giá, chọn mô hình tốt nhất và xây dựng app demo. Kết quả chỉ phục vụ mục đích học tập, không thay thế chẩn đoán y khoa thực tế.
```

