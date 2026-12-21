
import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load("diabetes_random_forest_pipeline.joblib")

model = load_model()

# Judul aplikasi
st.title("Diabetes Prediction System")

st.write(
    "Aplikasi demonstrasi prediksi diabetes "
    "menggunakan Machine Learning Random Forest."
)

st.divider()

# Form input
st.subheader("Input Data")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=2
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0,
            max_value=250,
            value=120
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0,
            max_value=150,
            value=70
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0,
            max_value=100,
            value=20
        )

    with col2:
        insulin = st.number_input(
            "Insulin",
            min_value=0,
            max_value=1000,
            value=79
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=80.0,
            value=30.0
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=30
        )

    submitted = st.form_submit_button(
        "Predict",
        use_container_width=True
    )

# Proses prediksi
if submitted:

    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    # Menyamakan perlakuan nilai nol dengan training
    missing_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in missing_columns:
        if input_data.loc[0, column] == 0:
            input_data.loc[0, column] = float("nan")

    # Prediksi
    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.warning("Model memprediksi: Diabetes")
    else:
        st.success("Model memprediksi: Non-Diabetes")

    st.metric(
        "Probabilitas Prediksi Kelas Diabetes",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "Catatan: Hasil ini merupakan demonstrasi model "
        "Machine Learning, bukan diagnosis medis."
    )
