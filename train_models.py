from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

TARGET_COLUMN = "Outcome"
FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_AS_MISSING_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

RANDOM_STATE = 42


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def tao_thu_muc_output():
    """Tạo thư mục lưu kết quả, không tác động tới file dữ liệu gốc."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def doc_du_lieu():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Không tìm thấy file diabetes.csv trong thư mục project.")

    return pd.read_csv(DATA_PATH)


def kiem_tra_cot_du_lieu(df):
    cot_bat_buoc = FEATURE_COLUMNS + [TARGET_COLUMN]
    cot_thieu = [cot for cot in cot_bat_buoc if cot not in df.columns]

    if cot_thieu:
        raise ValueError(f"Dataset đang thiếu các cột bắt buộc: {cot_thieu}")


def phan_tich_du_lieu(df):
    print("\n" + "=" * 70)
    print("1. PHÂN TÍCH DỮ LIỆU")
    print("=" * 70)

    print(f"Số dòng: {df.shape[0]}")
    print(f"Số cột: {df.shape[1]}")
    print("Tên cột:")
    print(", ".join(df.columns))

    print("\nSố lượng dữ liệu thiếu theo từng cột:")
    print(df.isnull().sum().to_string())

    print("\nThống kê mô tả dữ liệu:")
    print(df.describe().round(3).to_string())

    print("\nSố lượng giá trị 0 bất thường cần xử lý:")
    zero_counts = (df[ZERO_AS_MISSING_COLUMNS] == 0).sum()
    print(zero_counts.to_string())

    print("\nPhân bố nhãn Outcome:")
    outcome_counts = df[TARGET_COLUMN].value_counts().sort_index()
    outcome_ratios = df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100

    for label, count in outcome_counts.items():
        y_nghia = "Không mắc bệnh" if label == 0 else "Mắc bệnh"
        print(f"Outcome = {label} ({y_nghia}): {count} mẫu ({outcome_ratios[label]:.2f}%)")


def ve_bieu_do_phan_bo_outcome(df):
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, palette="Set2", legend=False)

    for container in ax.containers:
        ax.bar_label(container)

    plt.title("Phân bố nhãn Outcome")
    plt.xlabel("Outcome (0 = Không mắc, 1 = Mắc)")
    plt.ylabel("Số lượng")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "outcome_distribution.png", dpi=300)
    plt.close()


def thay_the_zero_bang_median(X_train, X_test):
    X_train_processed = X_train.copy().astype(float)
    X_test_processed = X_test.copy().astype(float)
    median_values = {}

    for column in ZERO_AS_MISSING_COLUMNS:
        valid_values = X_train_processed.loc[X_train_processed[column] != 0, column]
        if valid_values.empty:
            raise ValueError(f"Không thể tính median cho cột {column} vì toàn bộ giá trị đều bằng 0.")

        median_value = float(valid_values.median())
        median_values[column] = median_value

        X_train_processed.loc[X_train_processed[column] == 0, column] = median_value
        X_test_processed.loc[X_test_processed[column] == 0, column] = median_value

    return X_train_processed, X_test_processed, median_values


def tien_xu_ly_du_lieu(df):
    print("\n" + "=" * 70)
    print("2. TIỀN XỬ LÝ DỮ LIỆU")
    print("=" * 70)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train_imputed, X_test_imputed, median_values = thay_the_zero_bang_median(X_train, X_test)
    scaler = StandardScaler()

    # Chuẩn hóa giúp các cột có cùng thang đo, đặc biệt hữu ích cho
    # Logistic Regression và KNN vì các thuật toán này nhạy với độ lớn đặc trưng.
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_imputed),
        columns=FEATURE_COLUMNS,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_imputed),
        columns=FEATURE_COLUMNS,
        index=X_test.index,
    )

    print(f"Tập train: {X_train_scaled.shape[0]} mẫu")
    print(f"Tập test: {X_test_scaled.shape[0]} mẫu")
    print("Đã chia train/test theo Stratified split để giữ tỷ lệ nhãn Outcome.")
    print("Đã thay thế giá trị 0 bất thường bằng median tính trên tập train:")
    for column, median_value in median_values.items():
        print(f"- {column}: {median_value:.3f}")
    print("Đã chuẩn hóa dữ liệu bằng StandardScaler.")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, median_values


def tao_danh_sach_mo_hinh():
    stratified_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    random_forest_grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "class_weight": [None, "balanced"],
        },
        scoring="f1",
        cv=stratified_cv,
        n_jobs=-1,
    )

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": random_forest_grid,
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def ten_file_an_toan(ten_mo_hinh):
    return ten_mo_hinh.lower().replace(" ", "_").replace("-", "_")


def ve_confusion_matrix(ten_mo_hinh, cm):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Không mắc", "Mắc"],
        yticklabels=["Không mắc", "Mắc"],
    )
    plt.title(f"Confusion Matrix - {ten_mo_hinh}")
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"confusion_matrix_{ten_file_an_toan(ten_mo_hinh)}.png", dpi=300)
    plt.close()


def huan_luyen_va_danh_gia(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 70)
    print("3. HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 70)

    models = tao_danh_sach_mo_hinh()
    ket_qua = []
    mo_hinh_da_train = {}
    roc_data = {}
    grid_search_results = {}

    for ten_mo_hinh, model in models.items():
        model.fit(X_train, y_train)

        fitted_model = model
        best_params = ""
        best_cv_f1 = None

        if isinstance(model, GridSearchCV):
            fitted_model = model.best_estimator_
            best_params = model.best_params_
            best_cv_f1 = model.best_score_
            grid_search_results[ten_mo_hinh] = pd.DataFrame(model.cv_results_)

        y_pred = fitted_model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        roc_auc = None
        if hasattr(fitted_model, "predict_proba"):
            y_prob = fitted_model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
            roc_data[ten_mo_hinh] = y_prob

        ket_qua.append(
            {
                "Model": ten_mo_hinh,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1_score": f1,
                "ROC_AUC": roc_auc,
                "Best_CV_F1": best_cv_f1,
                "Best_params": best_params,
            }
        )
        mo_hinh_da_train[ten_mo_hinh] = fitted_model

        print(f"\nMô hình: {ten_mo_hinh}")
        if best_params:
            print(f"Best CV F1: {best_cv_f1:.4f}")
            print(f"Best params: {best_params}")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")
        if roc_auc is not None:
            print(f"ROC AUC  : {roc_auc:.4f}")
        print("Confusion Matrix:")
        print(cm)

        ve_confusion_matrix(ten_mo_hinh, cm)

    metrics_df = pd.DataFrame(ket_qua)
    return metrics_df, mo_hinh_da_train, roc_data, grid_search_results


def ve_bieu_do_so_sanh_accuracy(metrics_df):
    data_plot = metrics_df.sort_values("Accuracy", ascending=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=data_plot, x="Accuracy", y="Model", hue="Model", palette="viridis", legend=False)
    ax.set_xlim(0, 1)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f")

    plt.title("So sánh Accuracy của các mô hình")
    plt.xlabel("Accuracy")
    plt.ylabel("Mô hình")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "accuracy_comparison.png", dpi=300)
    plt.close()


def ve_bieu_do_precision_recall_f1(metrics_df):
    data_plot = metrics_df.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1_score"],
        var_name="Metric",
        value_name="Score",
    )
    data_plot["Metric"] = data_plot["Metric"].replace({"F1_score": "F1-score"})

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=data_plot, x="Score", y="Model", hue="Metric", palette="Set1")
    ax.set_xlim(0, 1)
    plt.title("So sánh Precision, Recall và F1-score")
    plt.xlabel("Điểm số")
    plt.ylabel("Mô hình")
    plt.legend(title="Chỉ số")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "precision_recall_f1_comparison.png", dpi=300)
    plt.close()


def ve_roc_curve(y_test, roc_data):
    if not roc_data:
        print("\nKhông có mô hình hỗ trợ predict_proba nên bỏ qua ROC Curve.")
        return

    plt.figure(figsize=(8, 6))

    for ten_mo_hinh, y_prob in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{ten_mo_hinh} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ngẫu nhiên")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=300)
    plt.close()


def ve_feature_importance_random_forest(random_forest_model):
    if random_forest_model is None or not hasattr(random_forest_model, "feature_importances_"):
        print("\nKhông tạo được feature importance vì Random Forest không hỗ trợ thuộc tính này.")
        return

    importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Importance": random_forest_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")

    plot_df = importance_df.sort_values("Importance", ascending=True)
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(
        data=plot_df,
        x="Importance",
        y="Feature",
        color="#A3BEFA",
        edgecolor="#2E4780",
        linewidth=1,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=4)

    ax.set_xlim(0, max(plot_df["Importance"].max() * 1.18, 0.01))
    plt.title("Feature Importance - Random Forest")
    plt.xlabel("Mức độ quan trọng")
    plt.ylabel("Đặc trưng")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_importance_random_forest.png", dpi=300)
    plt.close()


def luu_ket_qua(metrics_df, mo_hinh_da_train, scaler, median_values, grid_search_results):
    metrics_path = OUTPUT_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [{"Feature": column, "Median": value} for column, value in median_values.items()]
    ).to_csv(OUTPUT_DIR / "median_values.csv", index=False, encoding="utf-8-sig")

    for ten_mo_hinh, grid_df in grid_search_results.items():
        grid_df.to_csv(
            OUTPUT_DIR / f"grid_search_{ten_file_an_toan(ten_mo_hinh)}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # Chọn mô hình tốt nhất theo F1-score, nếu bằng nhau thì ưu tiên Accuracy.
    best_row = metrics_df.sort_values(["F1_score", "Accuracy"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = mo_hinh_da_train[best_model_name]

    joblib.dump(best_model, OUTPUT_DIR / "best_model.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    joblib.dump(median_values, OUTPUT_DIR / "median_values.pkl")

    print("\n" + "=" * 70)
    print("4. LƯU KẾT QUẢ")
    print("=" * 70)
    print(f"Đã lưu metrics: {metrics_path.relative_to(BASE_DIR)}")
    print(f"Đã lưu mô hình tốt nhất: {(OUTPUT_DIR / 'best_model.pkl').relative_to(BASE_DIR)}")
    print(f"Đã lưu scaler: {(OUTPUT_DIR / 'scaler.pkl').relative_to(BASE_DIR)}")
    print(f"Đã lưu median xử lý giá trị 0: {(OUTPUT_DIR / 'median_values.pkl').relative_to(BASE_DIR)}")
    print(f"Mô hình tốt nhất theo F1-score: {best_model_name}")

    return best_model_name


def main():
    sns.set_theme(style="whitegrid")
    tao_thu_muc_output()

    df = doc_du_lieu()
    kiem_tra_cot_du_lieu(df)
    phan_tich_du_lieu(df)
    ve_bieu_do_phan_bo_outcome(df)

    X_train, X_test, y_train, y_test, scaler, median_values = tien_xu_ly_du_lieu(df)
    metrics_df, mo_hinh_da_train, roc_data, grid_search_results = huan_luyen_va_danh_gia(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    ve_bieu_do_so_sanh_accuracy(metrics_df)
    ve_bieu_do_precision_recall_f1(metrics_df)
    ve_roc_curve(y_test, roc_data)
    ve_feature_importance_random_forest(mo_hinh_da_train.get("Random Forest"))
    luu_ket_qua(metrics_df, mo_hinh_da_train, scaler, median_values, grid_search_results)

    print("\nHoàn tất. Các biểu đồ đã được lưu trong thư mục outputs/figures.")


if __name__ == "__main__":
    main()
