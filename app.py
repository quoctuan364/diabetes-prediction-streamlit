from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_model.pkl"
SCALER_PATH = OUTPUT_DIR / "scaler.pkl"
MEDIAN_PATH = OUTPUT_DIR / "median_values.pkl"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"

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

FEATURE_LABELS = {
    "Pregnancies": "Số lần mang thai",
    "Glucose": "Đường huyết",
    "BloodPressure": "Huyết áp",
    "SkinThickness": "Độ dày nếp gấp da",
    "Insulin": "Insulin",
    "BMI": "Chỉ số BMI",
    "DiabetesPedigreeFunction": "Chỉ số di truyền tiểu đường",
    "Age": "Tuổi",
}

FEATURE_HELP = {
    "Pregnancies": "Số lần mang thai của người được kiểm tra.",
    "Glucose": "Nồng độ đường huyết. Đây thường là chỉ số có ảnh hưởng lớn trong bài toán.",
    "BloodPressure": "Huyết áp tâm trương.",
    "SkinThickness": "Độ dày nếp gấp da, liên quan đến tình trạng mỡ dưới da.",
    "Insulin": "Nồng độ insulin.",
    "BMI": "Chỉ số khối cơ thể.",
    "DiabetesPedigreeFunction": "Chỉ số thể hiện yếu tố di truyền liên quan đến tiểu đường.",
    "Age": "Tuổi của người được kiểm tra.",
}

MODEL_NAME_VI = {
    "Logistic Regression": "Hồi quy Logistic",
    "Decision Tree": "Cây quyết định",
    "Random Forest": "Rừng ngẫu nhiên",
    "KNN": "K láng giềng gần nhất",
    "K-Nearest Neighbors": "K láng giềng gần nhất",
}


def add_custom_css():
    st.markdown(
        """
        <style>
            :root {
                color-scheme: light;
            }

            html, body, .stApp {
                background: #f6f8fb !important;
                color: #111827 !important;
                font-family: "Inter", "Segoe UI", sans-serif;
            }

            [data-testid="stHeader"],
            [data-testid="stToolbar"],
            [data-testid="stDecoration"] {
                display: none !important;
            }

            [data-testid="stAppViewContainer"] {
                background:
                    radial-gradient(circle at 10% 0%, rgba(14, 165, 233, 0.12), transparent 28rem),
                    radial-gradient(circle at 90% 12%, rgba(16, 185, 129, 0.12), transparent 30rem),
                    linear-gradient(180deg, #f8fbff 0%, #f3f7fb 45%, #ffffff 100%) !important;
            }

            [data-testid="stAppViewBlockContainer"],
            .main .block-container {
                max-width: 1180px;
                padding-top: 1.2rem !important;
                padding-bottom: 2.8rem !important;
            }

            h1, h2, h3, p, label, span, div {
                letter-spacing: 0 !important;
            }

            h1, h2, h3 {
                color: #0f172a !important;
            }

            .hero {
                position: relative;
                overflow: hidden;
                border: 1px solid #dbe7f3;
                background:
                    linear-gradient(135deg, rgba(255,255,255,0.96) 0%, rgba(239,247,255,0.94) 100%);
                border-radius: 8px;
                padding: 1.3rem 1.45rem;
                box-shadow: 0 18px 42px rgba(15, 23, 42, 0.08);
                margin-bottom: 1rem;
            }

            .hero:after {
                content: "";
                position: absolute;
                right: -6rem;
                top: -8rem;
                width: 19rem;
                height: 19rem;
                background: radial-gradient(circle, rgba(37, 99, 235, 0.12), transparent 64%);
            }

            .hero-label {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.3rem 0.6rem;
                border-radius: 999px;
                border: 1px solid #cfe1f3;
                background: #ffffff;
                color: #1d4ed8 !important;
                font-size: 0.84rem;
                font-weight: 700;
                margin-bottom: 0.55rem;
            }

            .hero h1 {
                margin: 0;
                max-width: 780px;
                font-size: 2.15rem;
                line-height: 1.14;
                font-weight: 850;
            }

            .hero p {
                margin: 0.55rem 0 0;
                max-width: 820px;
                color: #475569 !important;
                font-size: 1rem;
                line-height: 1.55;
            }

            .section-title {
                color: #0f172a !important;
                margin: 0.15rem 0 0.65rem;
                font-size: 1.08rem;
                font-weight: 800;
            }

            .soft-card {
                border: 1px solid #dbe7f3;
                background: rgba(255, 255, 255, 0.96);
                border-radius: 8px;
                padding: 1rem 1.05rem;
                box-shadow: 0 14px 30px rgba(15, 23, 42, 0.06);
            }

            [data-testid="stForm"] {
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid #dbe7f3;
                border-radius: 8px;
                padding: 1.1rem 1.1rem 1.2rem;
                box-shadow: 0 14px 30px rgba(15, 23, 42, 0.06);
            }

            div[data-testid="stNumberInput"] label,
            div[data-testid="stNumberInput"] label p {
                color: #1f2937 !important;
                font-weight: 700 !important;
            }

            div[data-testid="stNumberInput"] input {
                min-height: 2.6rem;
                background: #ffffff !important;
                color: #111827 !important;
                border: 1px solid #cbd5e1 !important;
                border-radius: 8px 0 0 8px !important;
                font-weight: 700 !important;
                box-shadow: none !important;
            }

            div[data-testid="stNumberInput"] button {
                background: #f1f5f9 !important;
                border-color: #cbd5e1 !important;
                color: #0f172a !important;
                box-shadow: none !important;
            }

            div[data-testid="stFormSubmitButton"] button {
                height: 3rem;
                border-radius: 8px;
                border: 0 !important;
                background: linear-gradient(135deg, #2563eb 0%, #0f766e 100%) !important;
                color: #ffffff !important;
                font-weight: 800;
                box-shadow: 0 14px 24px rgba(37, 99, 235, 0.22);
            }

            div[data-testid="stFormSubmitButton"] button:hover {
                filter: brightness(0.98);
                color: #ffffff !important;
            }

            div[data-testid="stAlert"] {
                border-radius: 8px;
                border: 1px solid #dbe7f3;
            }

            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid #dbe7f3;
                border-radius: 8px;
                padding: 0.8rem 0.9rem;
                box-shadow: 0 10px 22px rgba(15, 23, 42, 0.05);
            }

            div[data-testid="stMetric"] * {
                color: #111827 !important;
            }

            [data-testid="stSidebar"] {
                background: #0f172a !important;
                border-right: 1px solid rgba(255, 255, 255, 0.12);
            }

            [data-testid="stSidebarContent"] {
                padding-top: 1.5rem !important;
            }

            [data-testid="stSidebar"] * {
                color: #f8fafc !important;
            }

            [data-testid="stSidebar"] div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.08) !important;
                border: 1px solid rgba(255, 255, 255, 0.16) !important;
                box-shadow: none !important;
            }

            [data-testid="stDataFrame"] {
                border: 1px solid #dbe7f3;
                border-radius: 8px;
                overflow: hidden;
            }

            .status-card {
                border-radius: 8px;
                padding: 1rem 1.05rem;
                border: 1px solid #dbe7f3;
                background: #ffffff;
                box-shadow: 0 14px 30px rgba(15, 23, 42, 0.06);
            }

            .result-good {
                border-left: 6px solid #10b981;
                background: linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%);
            }

            .result-risk {
                border-left: 6px solid #f59e0b;
                background: linear-gradient(135deg, #ffffff 0%, #fffbeb 100%);
            }

            .result-label {
                color: #475569 !important;
                font-weight: 700;
                font-size: 0.9rem;
                margin-bottom: 0.25rem;
            }

            .result-main {
                color: #0f172a !important;
                font-size: 1.35rem;
                line-height: 1.25;
                font-weight: 850;
                margin-bottom: 0.35rem;
            }

            .muted {
                color: #64748b !important;
                font-size: 0.93rem;
                line-height: 1.55;
            }

            .pill {
                display: inline-flex;
                padding: 0.28rem 0.55rem;
                border-radius: 999px;
                background: #eff6ff;
                color: #1d4ed8 !important;
                border: 1px solid #bfdbfe;
                font-weight: 800;
                font-size: 0.82rem;
            }

            .stProgress [data-testid="stProgressBar"] > div {
                background: linear-gradient(90deg, #10b981 0%, #f59e0b 55%, #ef4444 100%) !important;
            }

            @media (max-width: 768px) {
                .hero {
                    padding: 1rem;
                }

                .hero h1 {
                    font-size: 1.55rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    median_values = joblib.load(MEDIAN_PATH)
    return model, scaler, median_values


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(METRICS_PATH)


def thay_the_zero_bang_median(input_df, median_values):
    processed_df = input_df.copy()
    replaced_columns = []

    for column in ZERO_AS_MISSING_COLUMNS:
        if processed_df.loc[0, column] == 0:
            processed_df.loc[0, column] = median_values[column]
            replaced_columns.append(column)

    return processed_df, replaced_columns


def get_best_model_metrics():
    metrics_df = load_metrics()
    if metrics_df.empty:
        return None
    return metrics_df.sort_values(["F1_score", "Accuracy"], ascending=False).iloc[0]


def get_best_model_name():
    best_metrics = get_best_model_metrics()
    if best_metrics is None:
        return "Mô hình đã huấn luyện"
    model_name = best_metrics["Model"]
    return MODEL_NAME_VI.get(model_name, model_name)


def get_risk_level(probability):
    if probability < 0.3:
        return "Thấp"
    if probability < 0.7:
        return "Trung bình"
    return "Cao"


def get_risk_text(probability):
    level = get_risk_level(probability)
    if level == "Thấp":
        return "Nguy cơ thấp", "Các chỉ số hiện tại được mô hình đánh giá là ít có dấu hiệu nguy cơ."
    if level == "Trung bình":
        return "Cần theo dõi thêm", "Mô hình nhận thấy một số tín hiệu cần được kiểm tra kỹ hơn."
    return "Nguy cơ cao", "Mô hình đánh giá dữ liệu đầu vào có nhiều dấu hiệu liên quan đến nguy cơ tiểu đường."


def hien_thi_sidebar():
    best_metrics = get_best_model_metrics()

    with st.sidebar:
        st.markdown("### Thông tin mô hình")
        st.caption("Mô hình được chọn theo F1-score, phù hợp hơn với bài toán phát hiện nguy cơ bệnh.")
        st.markdown(f"**Mô hình đang dùng:** {get_best_model_name()}")

        if best_metrics is not None:
            st.metric("Accuracy", f"{best_metrics['Accuracy']:.2%}")
            st.metric("Recall", f"{best_metrics['Recall']:.2%}")
            st.metric("F1-score", f"{best_metrics['F1_score']:.2%}")

        st.divider()
        st.markdown("### Ghi chú")
        st.caption(
            "Ứng dụng chỉ phục vụ học tập và demo môn học. Kết quả không thay thế chẩn đoán y khoa."
        )


def tao_bang_thong_so(input_df):
    return pd.DataFrame(
        {
            "Thông số": [FEATURE_LABELS[column] for column in FEATURE_COLUMNS],
            "Giá trị": [input_df.loc[0, column] for column in FEATURE_COLUMNS],
        }
    )


def tao_input_dataframe(values):
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def hien_thi_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">Data Mining Demo</div>
            <h1>Dự đoán nguy cơ bệnh tiểu đường</h1>
            <p>
                Ứng dụng sử dụng mô hình học máy đã huấn luyện từ bộ dữ liệu diabetes.csv
                để hỗ trợ phân loại nguy cơ dựa trên 8 chỉ số đầu vào.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hien_thi_form():
    st.markdown('<div class="section-title">Nhập thông tin kiểm tra</div>', unsafe_allow_html=True)

    with st.form("diabetes_form"):
        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input(
                FEATURE_LABELS["Pregnancies"],
                min_value=0,
                max_value=20,
                value=1,
                step=1,
                help=FEATURE_HELP["Pregnancies"],
            )
            glucose = st.number_input(
                FEATURE_LABELS["Glucose"],
                min_value=0.0,
                max_value=300.0,
                value=120.0,
                step=1.0,
                help=FEATURE_HELP["Glucose"],
            )
            blood_pressure = st.number_input(
                FEATURE_LABELS["BloodPressure"],
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0,
                help=FEATURE_HELP["BloodPressure"],
            )
            skin_thickness = st.number_input(
                FEATURE_LABELS["SkinThickness"],
                min_value=0.0,
                max_value=100.0,
                value=20.0,
                step=1.0,
                help=FEATURE_HELP["SkinThickness"],
            )

        with col2:
            insulin = st.number_input(
                FEATURE_LABELS["Insulin"],
                min_value=0.0,
                max_value=900.0,
                value=80.0,
                step=1.0,
                help=FEATURE_HELP["Insulin"],
            )
            bmi = st.number_input(
                FEATURE_LABELS["BMI"],
                min_value=0.0,
                max_value=80.0,
                value=30.0,
                step=0.1,
                help=FEATURE_HELP["BMI"],
            )
            diabetes_pedigree = st.number_input(
                FEATURE_LABELS["DiabetesPedigreeFunction"],
                min_value=0.0,
                max_value=3.0,
                value=0.5,
                step=0.01,
                help=FEATURE_HELP["DiabetesPedigreeFunction"],
            )
            age = st.number_input(
                FEATURE_LABELS["Age"],
                min_value=1,
                max_value=120,
                value=30,
                step=1,
                help=FEATURE_HELP["Age"],
            )

        submitted = st.form_submit_button("Dự đoán kết quả", type="primary", use_container_width=True)

    values = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age,
    }
    return submitted, tao_input_dataframe(values)


def hien_thi_result_placeholder():
    st.markdown('<div class="section-title">Kết quả dự đoán</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="status-card">
            <div class="result-label">Trạng thái</div>
            <div class="result-main">Chưa có kết quả</div>
            <div class="muted">
                Nhập đầy đủ thông tin ở khung bên trái rồi bấm dự đoán.
                Kết quả sẽ hiển thị tại đây để anh chụp màn hình đưa vào báo cáo.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hien_thi_result(input_df, input_processed, replaced_columns, prediction, probability):
    st.markdown('<div class="section-title">Kết quả dự đoán</div>', unsafe_allow_html=True)

    if probability is not None:
        title, description = get_risk_text(probability)
        probability_text = f"{probability:.2%}"
    else:
        title = "Không mắc tiểu đường" if prediction == 0 else "Có nguy cơ mắc tiểu đường"
        description = "Mô hình hiện tại không hỗ trợ hiển thị xác suất dự đoán."
        probability_text = "Không có"

    card_class = "result-good" if prediction == 0 else "result-risk"
    st.markdown(
        f"""
        <div class="status-card {card_class}">
            <div class="result-label">Kết luận mô hình</div>
            <div class="result-main">{title}</div>
            <div class="muted">{description}</div>
            <div style="margin-top: .7rem;">
                <span class="pill">Xác suất nguy cơ: {probability_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if probability is not None:
        st.progress(min(max(float(probability), 0.0), 1.0), text=f"Mức nguy cơ: {get_risk_level(probability)}")

    if replaced_columns:
        replaced_labels = [FEATURE_LABELS[column] for column in replaced_columns]
        st.info("Đã thay giá trị 0 bất thường bằng trung vị tập huấn luyện: " + ", ".join(replaced_labels))

    with st.expander("Xem dữ liệu đã nhập và dữ liệu sau tiền xử lý", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Dữ liệu người dùng nhập")
            st.dataframe(tao_bang_thong_so(input_df), hide_index=True, use_container_width=True)
        with c2:
            st.caption("Dữ liệu sau xử lý median")
            st.dataframe(tao_bang_thong_so(input_processed), hide_index=True, use_container_width=True)


def hien_thi_tab_giai_thich():
    st.markdown("#### Ý nghĩa các thông số đầu vào")
    explanation_df = pd.DataFrame(
        {
            "Thông số": [FEATURE_LABELS[column] for column in FEATURE_COLUMNS],
            "Cột dữ liệu": FEATURE_COLUMNS,
            "Ý nghĩa": [FEATURE_HELP[column] for column in FEATURE_COLUMNS],
        }
    )
    st.dataframe(explanation_df, hide_index=True, use_container_width=True)

    st.markdown("#### Vì sao dùng F1-score và Recall?")
    st.write(
        "Trong bài toán y tế, nếu chỉ nhìn Accuracy thì mô hình có thể dự đoán đúng nhiều ca không bệnh "
        "nhưng vẫn bỏ sót người có nguy cơ. Vì vậy project ưu tiên F1-score và Recall để cân bằng hơn "
        "giữa việc dự đoán đúng và phát hiện người có nguy cơ."
    )


def hien_thi_tab_mo_hinh():
    st.markdown("#### Kết quả các mô hình")
    metrics_df = load_metrics()
    if metrics_df.empty:
        st.warning("Chưa có file metrics.csv. Hãy chạy python train_models.py trước.")
        return

    display_df = metrics_df.copy()
    display_df["Tên mô hình"] = display_df["Model"].map(lambda x: MODEL_NAME_VI.get(x, x))
    cols = ["Tên mô hình", "Accuracy", "Precision", "Recall", "F1_score", "ROC_AUC"]
    st.dataframe(display_df[cols], hide_index=True, use_container_width=True)

    best_metrics = get_best_model_metrics()
    if best_metrics is not None:
        st.success(
            f"Mô hình được chọn: {MODEL_NAME_VI.get(best_metrics['Model'], best_metrics['Model'])} "
            f"với F1-score = {best_metrics['F1_score']:.2%}."
        )


def main():
    st.set_page_config(page_title="Dự đoán bệnh tiểu đường", layout="wide")
    add_custom_css()
    hien_thi_hero()

    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not MEDIAN_PATH.exists():
        st.error("Chưa tìm thấy mô hình. Hãy chạy `python train_models.py` trước.")
        st.stop()

    model, scaler, median_values = load_artifacts()
    hien_thi_sidebar()

    tab_du_doan, tab_giai_thich, tab_mo_hinh = st.tabs(
        ["Dự đoán", "Giải thích dữ liệu", "Kết quả mô hình"]
    )

    with tab_du_doan:
        form_col, result_col = st.columns([1.08, 0.92], gap="large")

        with form_col:
            submitted, input_df = hien_thi_form()

        with result_col:
            if not submitted:
                hien_thi_result_placeholder()
            else:
                input_processed, replaced_columns = thay_the_zero_bang_median(input_df, median_values)
                input_scaled = pd.DataFrame(scaler.transform(input_processed), columns=FEATURE_COLUMNS)
                prediction = int(model.predict(input_scaled)[0])

                probability = None
                if hasattr(model, "predict_proba"):
                    probability = float(model.predict_proba(input_scaled)[0][1])

                hien_thi_result(input_df, input_processed, replaced_columns, prediction, probability)

    with tab_giai_thich:
        hien_thi_tab_giai_thich()

    with tab_mo_hinh:
        hien_thi_tab_mo_hinh()


if __name__ == "__main__":
    main()
