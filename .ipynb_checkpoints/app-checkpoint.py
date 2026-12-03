import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Project file paths relative to app.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_grade_model.joblib"
DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"
VIZ_DIR = BASE_DIR / "visualizations"

@st.cache_resource
def load_model_bundle(path: Path):
    """Load the saved model and encoded feature column list."""
    return joblib.load(path)

@st.cache_data
def load_dataset(path: Path):
    """Load student-mat.csv for dashboard previews."""
    return pd.read_csv(path, sep=";")

# Stop with a clear message if the model file is missing
if not MODEL_PATH.exists():
    st.error(f"Model file not found at: {MODEL_PATH}. Run Step 15 in your notebook first.")
    st.stop()

bundle = load_model_bundle(MODEL_PATH)
model = bundle["model"]
feature_columns = bundle["feature_columns"]

# Default student values stored in session_state across pages
default_student = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Medu": 2,
    "Fedu": 2,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "absences": 4,
    "G1": 12,
    "G2": 12,
}
for key, val in default_student.items():
    if key not in st.session_state:
        st.session_state[key] = val

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to section:",
    ["Home Page", "Student Details", "Prediction Page", "Analytics Dashboard"]
)

def build_encoded_input(student_dict: dict, expected_cols: list) -> pd.DataFrame:
    """Convert raw inputs into one-hot encoded columns matching training."""
    input_df = pd.DataFrame([student_dict])
    encoded = pd.get_dummies(input_df, drop_first=True)
    return encoded.reindex(columns=expected_cols, fill_value=0)

# 1. Home Page
if page == "Home Page":
    st.title("Student Performance Prediction Using Machine Learning")
    st.markdown(
        """
        Estimate a student's final examination grade (**G3**, scored **0–20**) using
        supervised regression models trained on the UCI Mathematics dataset (`student-mat.csv`).
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", "395 Students")
    col2.metric("Selected Inputs", "14 Features")
    col3.metric("Grade Scale", "0 – 20 (G3)")

    st.subheader("How to Use This App")
    st.markdown(
        """
        1. **Student Details:** Enter student background, study time, absences, and prior grades (`G1`, `G2`).
        2. **Prediction Page:** Click **Predict Final Grade** to view the estimated final score (`G3`).
        3. **Analytics Dashboard:** View saved EDA charts and sample dataset rows.
        """
    )
    st.info("Note: Predictions are estimates and should not be used alone for high-stakes academic decisions.")

# 2. Student Details
elif page == "Student Details":
    st.title("Student Details")
    st.write("Enter or adjust student attributes below.")

    col1, col2 = st.columns(2)

    with col1:
        st.session_state["school"] = st.selectbox(
            "School ('GP' = Gabriel Pereira, 'MS' = Mousinho da Silveira)",
            options=["GP", "MS"],
            index=["GP", "MS"].index(st.session_state["school"])
        )
        st.session_state["sex"] = st.selectbox(
            "Sex ('F' = Female, 'M' = Male)",
            options=["F", "M"],
            index=["F", "M"].index(st.session_state["sex"])
        )
        st.session_state["age"] = st.slider(
            "Age", min_value=15, max_value=22, value=st.session_state["age"]
        )
        st.session_state["address"] = st.selectbox(
            "Address Type ('U' = Urban, 'R' = Rural)",
            options=["U", "R"],
            index=["U", "R"].index(st.session_state["address"])
        )
        st.session_state["famsize"] = st.selectbox(
            "Family Size ('LE3' = <=3 members, 'GT3' = >3 members)",
            options=["LE3", "GT3"],
            index=["LE3", "GT3"].index(st.session_state["famsize"])
        )
        st.session_state["Medu"] = st.selectbox(
            "Mother's Education (0=none, 1=primary, 2=5th-9th, 3=secondary, 4=higher)",
            options=[0, 1, 2, 3, 4],
            index=[0, 1, 2, 3, 4].index(st.session_state["Medu"])
        )
        st.session_state["Fedu"] = st.selectbox(
            "Father's Education (0=none, 1=primary, 2=5th-9th, 3=secondary, 4=higher)",
            options=[0, 1, 2, 3, 4],
            index=[0, 1, 2, 3, 4].index(st.session_state["Fedu"])
        )

    with col2:
        st.session_state["studytime"] = st.selectbox(
            "Weekly Study Time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(st.session_state["studytime"])
        )
        st.session_state["failures"] = st.selectbox(
            "Past Class Failures (0=none, 1, 2, 3=3 or more)",
            options=[0, 1, 2, 3],
            index=[0, 1, 2, 3].index(st.session_state["failures"])
        )
        st.session_state["schoolsup"] = st.selectbox(
            "Extra Educational Support (schoolsup)",
            options=["no", "yes"],
            index=["no", "yes"].index(st.session_state["schoolsup"])
        )
        st.session_state["famsup"] = st.selectbox(
            "Family Educational Support (famsup)",
            options=["no", "yes"],
            index=["no", "yes"].index(st.session_state["famsup"])
        )
        st.session_state["absences"] = st.number_input(
            "School Absences", min_value=0, max_value=100, value=st.session_state["absences"]
        )
        st.session_state["G1"] = st.slider(
            "First Period Grade (G1, 0–20)", min_value=0, max_value=20, value=st.session_state["G1"]
        )
        st.session_state["G2"] = st.slider(
            "Second Period Grade (G2, 0–20)", min_value=0, max_value=20, value=st.session_state["G2"]
        )

    st.success("Student details updated. Switch to **Prediction Page** in the sidebar.")

# 3. Prediction Page
elif page == "Prediction Page":
    st.title("Final Grade Prediction (G3)")
    st.write("Review the student profile below and click **Predict Final Grade**.")

    current_student = {k: st.session_state[k] for k in default_student}
    st.dataframe(pd.DataFrame([current_student]), use_container_width=True)

    if st.button("Predict Final Grade", type="primary"):
        X_input = build_encoded_input(current_student, feature_columns)
        raw_pred = float(model.predict(X_input)[0])
        clipped_pred = float(np.clip(raw_pred, 0.0, 20.0))

        st.metric(
            label="Estimated Final Grade (G3)",
            value=f"{clipped_pred:.2f} / 20"
        )
        st.caption("Predictions are estimates and should not be used alone for high-stakes academic decisions.")

# 4. Analytics Dashboard
elif page == "Analytics Dashboard":
    st.title("Analytics Dashboard")
    st.write("Charts saved during Exploratory Data Analysis on `student-mat.csv`.")

    plot_files = [
        ("g3_distribution.png", "Final Grade (G3) Distribution"),
        ("numeric_correlation.png", "Numeric Feature Correlation Heatmap"),
        ("g2_vs_g3.png", "Second Period Grade (G2) vs. Final Grade (G3)"),
    ]

    for filename, caption in plot_files:
        img_path = VIZ_DIR / filename
        if img_path.exists():
            st.image(str(img_path), caption=caption, use_container_width=True)
        else:
            st.warning(f"Chart not found: {img_path}")

    if DATA_PATH.exists():
        with st.expander("Preview Dataset (student-mat.csv)"):
            st.dataframe(load_dataset(DATA_PATH).head(20), use_container_width=True)