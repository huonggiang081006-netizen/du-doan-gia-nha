import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ", page_icon="🏠", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/Komalharini237/Housing-Case-Study-Multiple-Linear-Regression/main/Housing.csv"
DATA_FILE = Path("housing_data.csv")
MODEL_FILE = Path("house_price_pipeline.joblib")
HISTORY_FILE = Path("prediction_history.json")

NUM_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
CAT_FEATURES = ["mainroad", "airconditioning", "furnishingstatus"]
FEATURES = NUM_FEATURES + CAT_FEATURES

@st.cache_data
def load_data():
    if DATA_FILE.exists():
        data = pd.read_csv(DATA_FILE)
    else:
        data = pd.read_csv(DATA_URL)
        data.to_csv(DATA_FILE, index=False)
    required = FEATURES + ["price"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Thiếu cột dữ liệu: " + ", ".join(missing))
    data = data[required].dropna().copy()
    return data

@st.cache_resource
def train_models(data):
    X = data[FEATURES]
    # Quy đổi price về đơn vị triệu theo cách trình bày số liệu trong báo cáo.
    y = data["price"].astype(float) / 1_000_000
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    results = {}
    for name, regressor in models.items():
        pipeline = Pipeline([("prep", preprocessor), ("reg", regressor)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results[name] = {
            "pipeline": pipeline,
            "y_test": y_test,
            "pred": pred,
            "mae": mean_absolute_error(y_test, pred),
            "rmse": np.sqrt(mean_squared_error(y_test, pred)),
            "r2": r2_score(y_test, pred),
        }
    return results

def save_history(record):
    try:
        history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(history, list):
            history = []
    except (FileNotFoundError, json.JSONDecodeError):
        history = []
    history.append(record)
    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

st.title("🏠 HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ")
st.caption("Ứng dụng học máy với Linear Regression và Random Forest Regressor")
st.info("Dữ liệu mẫu gồm 545 bản ghi. Lần chạy đầu cần có kết nối Internet để tải CSV; các lần sau ứng dụng dùng tệp CSV đã lưu.")

try:
    df = load_data()
    results = train_models(df)
except Exception as exc:
    st.error(f"Không thể tải hoặc xử lý dữ liệu: {exc}")
    st.stop()

with st.sidebar:
    st.header("Thiết lập mô hình")
    model_name = st.selectbox("Chọn mô hình AI", ["Random Forest", "Linear Regression"])
    st.markdown("---")
    st.write(f"Số bản ghi dữ liệu: **{len(df)}**")
    st.write("Tỷ lệ Train/Test: **80% / 20%**")
    st.write("Random state: **42**")

result = results[model_name]
left, right = st.columns([1, 1])
with left:
    st.subheader("Nhập thông số căn nhà")
    area_m2 = st.number_input("Diện tích (m²)", min_value=20, max_value=2000, value=120, step=5)
    bedrooms = st.number_input("Số phòng ngủ", min_value=1, max_value=10, value=3, step=1)
    bathrooms = st.number_input("Số phòng tắm / WC", min_value=1, max_value=6, value=2, step=1)
    stories = st.number_input("Số tầng", min_value=1, max_value=5, value=2, step=1)
    parking = st.number_input("Số chỗ đỗ xe", min_value=0, max_value=5, value=1, step=1)
    mainroad = st.selectbox("Nhà nằm trên đường chính?", ["yes", "no"], format_func=lambda x: "Có" if x == "yes" else "Không")
    airconditioning = st.selectbox("Có điều hòa?", ["yes", "no"], format_func=lambda x: "Có" if x == "yes" else "Không")
    furnishingstatus = st.selectbox("Tình trạng nội thất", ["furnished", "semi-furnished", "unfurnished"], format_func=lambda x: {"furnished":"Đầy đủ", "semi-furnished":"Cơ bản", "unfurnished":"Không có"}[x])
    predict_clicked = st.button("🔮 DỰ ĐOÁN GIÁ NHÀ", type="primary", use_container_width=True)

with right:
    st.subheader("Kết quả đánh giá mô hình")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (Sai số tuyệt đối TB)", f"{result['mae']:.3f}", help="Độ lệch trung bình giữa giá thực tế và giá dự đoán")
    m2.metric("RMSE (Căn bậc 2 sai số TB)", f"{result['rmse']:.3f}", help="Phạt nặng hơn các dự đoán lệch xa")
    m3.metric("R² (Hệ số xác định)", f"{result['r2']:.3f}", help="Mức độ giải thích biến động giá (càng gần 1 càng tốt)")
    st.caption("MAE: Sai số tuyệt đối TB · RMSE: Căn bậc 2 sai số bình phương TB · R²: Hệ số xác định (càng gần 1 càng tốt).")

if predict_clicked:
    house = pd.DataFrame([{
        "area": area_m2 * 10.7639104,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "parking": parking,
        "mainroad": mainroad,
        "airconditioning": airconditioning,
        "furnishingstatus": furnishingstatus,
    }], columns=FEATURES)
    predicted = float(result["pipeline"].predict(house)[0])
    price_vnd = predicted * 1_000_000_000
    if price_vnd >= 1_000_000_000:
        gia_str = f"{price_vnd / 1_000_000_000:.2f} tỷ VNĐ"
    else:
        gia_str = f"{price_vnd / 1_000_000:.0f} triệu VNĐ"
    st.success(f"Giá dự đoán (tham khảo): {gia_str}")
    st.caption("Lưu ý: Bộ dữ liệu Housing.csv phổ biến không xác nhận đây là giá nhà tại Việt Nam.")
    save_history({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "input_house": house.iloc[0].to_dict(),
        "predicted_price_million_units": round(predicted, 3),
    })
    joblib.dump(result["pipeline"], MODEL_FILE)
    st.caption("Đã lưu mô hình vào house_price_pipeline.joblib và lịch sử vào prediction_history.json.")

st.markdown("---")
st.subheader("Biểu đồ đánh giá")
chart1, chart2 = st.columns(2)
with chart1:
    fig, ax = plt.subplots()
    names = list(results.keys())
    scores = [results[n]["r2"] for n in names]
    ax.bar(names, scores)
    ax.set_ylabel("R²")
    ax.set_title("So sánh hệ số xác định")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)
with chart2:
    fig, ax = plt.subplots()
    ax.scatter(result["y_test"], result["pred"], alpha=0.65)
    low = min(float(result["y_test"].min()), float(np.min(result["pred"])))
    high = max(float(result["y_test"].max()), float(np.max(result["pred"])))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Giá thực tế (đơn vị triệu)")
    ax.set_ylabel("Giá dự đoán (đơn vị triệu)")
    ax.set_title("Giá thực tế và giá dự đoán")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Dữ liệu mẫu")
df_show = df.head(10).copy()
df_show["area"] = (df_show["area"] / 10.7639104).round(1)
df_show["mainroad"] = df_show["mainroad"].map({"yes": "Có", "no": "Không"})
df_show["airconditioning"] = df_show["airconditioning"].map({"yes": "Có", "no": "Không"})
df_show["furnishingstatus"] = df_show["furnishingstatus"].map({
    "furnished": "Đầy đủ nội thất",
    "semi-furnished": "Bán nội thất",
    "unfurnished": "Không nội thất",
})

df_show = df_show.rename(columns={
    "area": "Diện tích (m²)",
    "bedrooms": "Số phòng ngủ",
    "bathrooms": "Số phòng tắm / WC",
    "stories": "Số tầng",
    "parking": "Số chỗ đỗ xe",
    "mainroad": "Đường chính",
    "airconditioning": "Điều hòa",
    "furnishingstatus": "Tình trạng nội thất",
    "price": "Giá nhà",
})
df_show.index = range(1, len(df_show) + 1)
st.dataframe(df_show, use_container_width=True)
if HISTORY_FILE.exists():
    with st.expander("Xem lịch sử dự đoán"):
        try:
            hist = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if hist:
                hist_df = pd.DataFrame(hist)
                hist_df.index = range(1, len(hist_df) + 1)
                st.dataframe(hist_df, use_container_width=True)
            else:
                st.write("Chưa có lịch sử dự đoán.")
        except json.JSONDecodeError:
            st.warning("Tệp lịch sử hiện không đọc được.")
