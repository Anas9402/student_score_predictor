import streamlit as st
import numpy as np
import pandas as pd
import joblib
from keras.models import load_model
import plotly.express as px

# -------------------------------
# Load ANN model and preprocessing pipeline
# -------------------------------
@st.cache_resource
def load_artifacts():
    model_ = load_model("score_model.keras")
    preprocessor_ = joblib.load("preprocessor.pkl")
    return model_, preprocessor_

model, preprocessor = load_artifacts()

# -------------------------------
# App configuration
# -------------------------------
st.set_page_config(page_title="Score Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Score Prediction")
st.markdown("Fill in the details below and get the predicted exam score instantly.")

# -------------------------------
# Inputs on the main page
# -------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=15, max_value=30, value=20)
    sleep_hours = st.number_input("Sleep hours", min_value=0.0, max_value=12.0, value=7.0)
    internet_access = st.selectbox("Internet access", ["yes", "no"])

with col2:
    gender = st.selectbox("Gender", ["male", "female", "other"])
    study_hours = st.number_input("Study hours per day", min_value=0.0, max_value=12.0, value=3.0)
    sleep_quality = st.selectbox("Sleep quality", ["poor", "average", "good"])

with col3:
    class_attendance = st.slider("Class attendance (%)", min_value=0.0, max_value=100.0, value=75.0)
    study_method = st.selectbox("Study method", ["coaching", "online videos", "self-study", "group study", "mixed"])
    facility_rating = st.selectbox("Facility rating", ["low", "medium", "high"])

exam_difficulty = st.radio("Exam difficulty", ["easy", "moderate", "hard"], horizontal=True)

# -------------------------------
# Prepare Input DataFrame
# -------------------------------
raw_data = {
    "age": age,
    "study_hours": study_hours,
    "class_attendance": class_attendance,
    "sleep_hours": sleep_hours,
    "gender": gender,
    "internet_access": internet_access,
    "sleep_quality": sleep_quality,
    "study_method": study_method,
    "facility_rating": facility_rating,
    "exam_difficulty": exam_difficulty,
}
input_df = pd.DataFrame([raw_data])

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict score"):
    processed_input = preprocessor.transform(input_df).astype(np.float32)
    pred = model.predict(processed_input) # type: ignore
    score = float(pred[0][0])

    # Display result
    st.success(f"✨ Predicted score: {score:.2f}")

    # -------------------------------
    # Pie Chart Visualization
    # -------------------------------
    st.subheader("📊 Score Percentage Visualization")
    values = [score, max(0, 100 - score)]
    labels = ["Predicted Score", "Remaining"]
    colors = ["skyblue", "lightgray"]

    fig = px.pie(
        names=labels,
        values=values,
        color=labels,
        color_discrete_map={"Predicted Score": "skyblue", "Remaining": "lightgray"},
        hole=0.4
    )
    fig.update_traces(textinfo="label+percent")
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# Footer credit with Gmail
# -------------------------------
st.markdown("---")
st.markdown("👨‍💻 **Created & Developed by Anas Athar**")
st.markdown("📧 Contact: [anasathar9139@gmail.com](mailto:anasathar9139@gmail.com)")