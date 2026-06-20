# 20 câu hỏi bảo vệ và câu trả lời ngắn gọn

## 1. Đề tài của em giải quyết bài toán gì?

Đề tài giải quyết bài toán phân loại nhị phân, dự đoán một người không mắc hoặc có nguy cơ mắc tiểu đường dựa trên 8 chỉ số sức khỏe trong dataset `diabetes.csv`.

## 2. Vì sao em chọn đề tài này?

Vì đây là bài toán có ý nghĩa thực tế trong y tế và phù hợp để áp dụng các bước cơ bản của Data Mining như phân tích dữ liệu, tiền xử lý, huấn luyện mô hình, đánh giá và demo dự đoán.

## 3. Dataset của em có bao nhiêu dòng và bao nhiêu cột?

Dataset có 768 dòng dữ liệu và 9 cột. Trong đó có 8 cột đặc trưng đầu vào và 1 cột nhãn là `Outcome`.

## 4. Cột `Outcome` có ý nghĩa gì?

`Outcome` là nhãn cần dự đoán. `Outcome = 0` nghĩa là không mắc bệnh, `Outcome = 1` nghĩa là mắc bệnh hoặc có nguy cơ mắc bệnh.

## 5. Dữ liệu có bị thiếu không?

Nếu kiểm tra bằng `isnull()` thì không có giá trị thiếu dạng `NaN`. Tuy nhiên, một số cột y tế có giá trị `0` bất thường như `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`.

## 6. Vì sao giá trị 0 ở các cột đó là bất thường?

Vì trong ngữ cảnh y tế, các chỉ số như đường huyết, huyết áp hoặc BMI bằng 0 thường không hợp lý. Do đó em xem các giá trị này là dữ liệu thiếu được mã hóa bằng số 0.

## 7. Em xử lý giá trị 0 bất thường như thế nào?

Em thay các giá trị 0 bất thường bằng median của từng cột. Median được tính trên tập train rồi áp dụng cho train và test.

## 8. Vì sao dùng median thay vì mean?

Median ít bị ảnh hưởng bởi ngoại lệ hơn mean. Với dữ liệu y tế có thể có các giá trị rất cao hoặc rất thấp, median là lựa chọn ổn định hơn.

## 9. Vì sao phải tính median trên tập train?

Để tránh rò rỉ dữ liệu. Nếu dùng cả tập test để tính median thì thông tin từ test đã ảnh hưởng đến quá trình tiền xử lý, làm kết quả đánh giá không khách quan.

## 10. Vì sao dùng Stratified train/test split?

Vì nhãn `Outcome` không cân bằng hoàn toàn. Stratified split giúp tập train và test giữ tỷ lệ người mắc và không mắc bệnh gần giống dữ liệu gốc.

## 11. Vì sao cần chuẩn hóa dữ liệu?

Các cột có thang đo khác nhau. Chuẩn hóa bằng `StandardScaler` giúp đưa dữ liệu về cùng thang đo, đặc biệt quan trọng với Logistic Regression và KNN.

## 12. Em dùng những thuật toán nào?

Em dùng Logistic Regression, Decision Tree, Random Forest và KNN. Trong đó Random Forest được tinh chỉnh thêm bằng `GridSearchCV`.

## 13. Vì sao thêm GridSearchCV cho Random Forest?

GridSearchCV giúp thử nhiều bộ tham số khác nhau và chọn bộ tham số tốt nhất theo F1-score, thay vì chọn tham số thủ công.

## 14. Random Forest tốt nhất có tham số nào?

Tham số tốt nhất là `class_weight='balanced'`, `max_depth=5`, `min_samples_leaf=1`, `min_samples_split=5`, `n_estimators=200`.

## 15. Vì sao chọn F1-score làm tiêu chí chính?

Vì bài toán y tế không chỉ cần Accuracy cao mà còn cần cân bằng giữa Precision và Recall. F1-score giúp đánh giá sự cân bằng đó tốt hơn Accuracy.

## 16. Vì sao không chọn KNN dù Accuracy cao hơn?

KNN có Accuracy là 0.7532, cao hơn Random Forest một chút. Tuy nhiên Random Forest có F1-score 0.6880 và Recall 0.7963, đều cao hơn KNN. Trong bài toán y tế, em ưu tiên phát hiện người có nguy cơ bệnh, nên chọn Random Forest.

## 17. Recall cao có ý nghĩa gì trong bài toán này?

Recall cao nghĩa là trong số những người thật sự có bệnh, mô hình phát hiện được nhiều người hơn. Điều này quan trọng vì bỏ sót người có bệnh là rủi ro lớn trong bài toán y tế.

## 18. Feature importance cho thấy điều gì?

Feature importance cho thấy các đặc trưng ảnh hưởng mạnh đến dự đoán của Random Forest. Trong project này, các đặc trưng quan trọng nhất là `Glucose`, `BMI`, `Age`, `Insulin` và `DiabetesPedigreeFunction`.

## 19. App Streamlit hoạt động như thế nào?

App cho người dùng nhập 8 chỉ số sức khỏe, sau đó xử lý giá trị 0 bất thường bằng median đã lưu, chuẩn hóa bằng scaler đã lưu, rồi dùng mô hình tốt nhất để dự đoán kết quả.

## 20. Hạn chế của đề tài là gì?

Dataset còn nhỏ, một số giá trị thiếu được mã hóa bằng 0 chưa có giải thích chính thức, và mô hình chỉ dùng cho mục đích học tập. Kết quả không thay thế chẩn đoán y khoa thực tế.

## Câu trả lời quan trọng nên học thuộc

Nếu thầy hỏi vì sao không chọn mô hình có Accuracy cao nhất:

```text
Trong bài toán y tế, Accuracy không phải chỉ số quan trọng nhất vì mô hình có thể đoán đúng nhiều trường hợp không bệnh nhưng bỏ sót người có bệnh. Vì vậy em ưu tiên F1-score và Recall. Random Forest có F1-score tốt hơn và Recall cao hơn KNN, nên phù hợp hơn với mục tiêu phát hiện nguy cơ tiểu đường.
```

