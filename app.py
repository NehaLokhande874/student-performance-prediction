from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
)

# Project file paths relative to app.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_grade_model.joblib"
DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"
VIZ_DIR = BASE_DIR / "visualizations"

# Custom dark UI styling aligned with the 3-card layout
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .nav-breadcrumb {
        font-size: 0.82rem;
        color: #8b949e;
        margin-bottom: 0.35rem;
    }
    .page-subtitle {
        color: #9ba3b4;
        font-size: 0.98rem;
        margin-top: -0.4rem;
        margin-bottom: 1.1rem;
    }
    .preset-label {
        font-weight: 600;
        color: #f5b041;
        font-size: 0.92rem;
        padding-top: 0.45rem;
        white-space: nowrap;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f0f6fc;
        margin-bottom: 0.85rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(139, 148, 158, 0.2);
    }
    .helper-hint {
        font-size: 0.78rem;
        color: #8b949e;
        margin-top: -0.35rem;
        margin-bottom: 0.65rem;
    }
    .status-note {
        color: #7ee787;
        font-weight: 600;
        font-size: 0.92rem;
    }
    .status-sub {
        color: #9ba3b4;
        font-size: 0.82rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(22, 27, 34, 0.72);
        border: 1px solid rgba(139, 148, 158, 0.22);
        border-radius: 12px;
        padding: 0.25rem 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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

PRESETS = {
    "High Achiever": {
        "school": "GP",
        "sex": "F",
        "age": 16,
        "address": "U",
        "famsize": "LE3",
        "Medu": 4,
        "Fedu": 4,
        "studytime": 4,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "absences": 1,
        "G1": 17,
        "G2": 18,
    },
    "Average Student": {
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
    },
    "At-Risk Student": {
        "school": "MS",
        "sex": "M",
        "age": 18,
        "address": "R",
        "famsize": "GT3",
        "Medu": 1,
        "Fedu": 1,
        "studytime": 1,
        "failures": 2,
        "schoolsup": "yes",
        "famsup": "no",
        "absences": 14,
        "G1": 7,
        "G2": 6,
    },
    "Clear Form": {
        "school": "GP",
        "sex": "F",
        "age": 15,
        "address": "U",
        "famsize": "GT3",
        "Medu": 0,
        "Fedu": 0,
        "studytime": 1,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "no",
        "absences": 0,
        "G1": 0,
        "G2": 0,
    },
}


def apply_preset(preset_name: str):
    """Update student session_state values and sync widget keys."""
    values = PRESETS[preset_name]
    for k, v in values.items():
        st.session_state[k] = v
        st.session_state[f"widget_{k}"] = v


def grade_band_label(score: float) -> str:
    if score >= 16:
        return "Excellent (16–20)"
    if score >= 14:
        return "Good (14–15.9)"
    if score >= 10:
        return "Pass / Satisfactory (10–13.9)"
    return "Needs Support (< 10)"


# Sidebar navigation synced with session_state
nav_pages = ["Home Page", "Student Details", "Prediction Page", "Analytics Dashboard"]
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Student Details"

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to section:",
    nav_pages,
    key="nav_page",
)


def build_encoded_input(student_dict: dict, expected_cols: list) -> pd.DataFrame:
    """Convert raw inputs into one-hot encoded columns matching training."""
    input_df = pd.DataFrame([student_dict])
    encoded = pd.get_dummies(input_df, drop_first=True)
    return encoded.reindex(columns=expected_cols, fill_value=0)


# 1. Home Page
if page == "Home Page":
    st.markdown('<div class="nav-breadcrumb">Navigation / Home Page</div>', unsafe_allow_html=True)
    st.title("🎓 Student Performance Prediction Using Machine Learning")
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
    st.markdown('<div class="nav-breadcrumb">Navigation / Student Details</div>', unsafe_allow_html=True)
    st.title("🎓 Student Details")
    st.markdown(
        '<div class="page-subtitle">Configure student attributes to analyze and predict final academic grade (G3).</div>',
        unsafe_allow_html=True,
    )

    # Quick Fill Presets bar
    preset_cols = st.columns([1.4, 1.15, 1.25, 1.2, 1.05])
    with preset_cols[0]:
        st.markdown('<div class="preset-label">⚡ Quick Fill Presets:</div>', unsafe_allow_html=True)
    for idx, preset_name in enumerate(["High Achiever", "Average Student", "At-Risk Student", "Clear Form"], start=1):
        with preset_cols[idx]:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                use_container_width=True,
                on_click=apply_preset,
                args=(preset_name,),
            )

    st.write("")

    # Three-column card layout
    c1, c2, c3 = st.columns(3, gap="medium")

    # Card 1: School & Demographics
    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">🏫 School & Demographics</div>', unsafe_allow_html=True)

            school_labels = {
                "GP": "Gabriel Pereira (GP)",
                "MS": "Mousinho da Silveira (MS)",
            }
            school_choice = st.selectbox(
                "School",
                options=list(school_labels.keys()),
                format_func=lambda k: school_labels[k],
                index=list(school_labels.keys()).index(st.session_state["school"]),
                key="widget_school",
            )
            st.session_state["school"] = school_choice

            sex_labels = {"F": "Female (F)", "M": "Male (M)"}
            sex_choice = st.segmented_control(
                "Student Sex",
                options=list(sex_labels.keys()),
                format_func=lambda k: sex_labels[k],
                default=st.session_state["sex"],
                key="widget_sex",
            )
            if sex_choice is not None:
                st.session_state["sex"] = sex_choice

            age_val = st.slider(
                "Student Age",
                min_value=15,
                max_value=22,
                value=int(st.session_state["age"]),
                key="widget_age",
            )
            st.session_state["age"] = age_val
            st.markdown('<div class="helper-hint">Range: 15 – 22 years</div>', unsafe_allow_html=True)

            addr_labels = {"U": "Urban (U)", "R": "Rural (R)"}
            addr_choice = st.segmented_control(
                "Address Type",
                options=list(addr_labels.keys()),
                format_func=lambda k: addr_labels[k],
                default=st.session_state["address"],
                key="widget_address",
            )
            if addr_choice is not None:
                st.session_state["address"] = addr_choice

    # Card 2: Family & Support Environment
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">👨‍👩‍👧 Family & Support Environment</div>', unsafe_allow_html=True)

            famsize_labels = {
                "GT3": "> 3 members (GT3)",
                "LE3": "≤ 3 members (LE3)",
            }
            famsize_choice = st.segmented_control(
                "Family Size",
                options=list(famsize_labels.keys()),
                format_func=lambda k: famsize_labels[k],
                default=st.session_state["famsize"],
                key="widget_famsize",
            )
            if famsize_choice is not None:
                st.session_state["famsize"] = famsize_choice

            edu_labels = {
                0: "0 – None",
                1: "1 – Primary (4th grade)",
                2: "2 – 5th to 9th grade",
                3: "3 – Secondary education",
                4: "4 – Higher education",
            }
            medu_choice = st.selectbox(
                "Mother's Education",
                options=list(edu_labels.keys()),
                format_func=lambda k: edu_labels[k],
                index=list(edu_labels.keys()).index(st.session_state["Medu"]),
                key="widget_Medu",
            )
            st.session_state["Medu"] = medu_choice

            fedu_choice = st.selectbox(
                "Father's Education",
                options=list(edu_labels.keys()),
                format_func=lambda k: edu_labels[k],
                index=list(edu_labels.keys()).index(st.session_state["Fedu"]),
                key="widget_Fedu",
            )
            st.session_state["Fedu"] = fedu_choice

            yn_labels = {"no": "No", "yes": "Yes"}
            schoolsup_choice = st.segmented_control(
                "Extra Educational Support",
                options=["no", "yes"],
                format_func=lambda k: yn_labels[k],
                default=st.session_state["schoolsup"],
                key="widget_schoolsup",
            )
            if schoolsup_choice is not None:
                st.session_state["schoolsup"] = schoolsup_choice

            famsup_choice = st.segmented_control(
                "Family Educational Support",
                options=["no", "yes"],
                format_func=lambda k: yn_labels[k],
                default=st.session_state["famsup"],
                key="widget_famsup",
            )
            if famsup_choice is not None:
                st.session_state["famsup"] = famsup_choice

    # Card 3: Study Habits & Academic History
    with c3:
        with st.container(border=True):
            st.markdown('<div class="card-title">📚 Study Habits & Academic History</div>', unsafe_allow_html=True)

            study_labels = {
                1: "1 – < 2 hours / week",
                2: "2 – 2 to 5 hours / week",
                3: "3 – 5 to 10 hours / week",
                4: "4 – > 10 hours / week",
            }
            study_choice = st.selectbox(
                "Weekly Study Time",
                options=list(study_labels.keys()),
                format_func=lambda k: study_labels[k],
                index=list(study_labels.keys()).index(st.session_state["studytime"]),
                key="widget_studytime",
            )
            st.session_state["studytime"] = study_choice

            fail_labels = {
                0: "0 failures (None)",
                1: "1 past failure",
                2: "2 past failures",
                3: "3+ past failures",
            }
            fail_choice = st.selectbox(
                "Past Class Failures",
                options=list(fail_labels.keys()),
                format_func=lambda k: fail_labels[k],
                index=list(fail_labels.keys()).index(st.session_state["failures"]),
                key="widget_failures",
            )
            st.session_state["failures"] = fail_choice

            abs_val = st.number_input(
                "School Absences",
                min_value=0,
                max_value=100,
                value=int(st.session_state["absences"]),
                step=1,
                key="widget_absences",
            )
            st.session_state["absences"] = abs_val

            g1_val = st.slider(
                "First Period Grade (G1, 0–20)",
                min_value=0,
                max_value=20,
                value=int(st.session_state["G1"]),
                key="widget_G1",
            )
            st.session_state["G1"] = g1_val
            st.markdown(
                f'<div class="helper-hint">Status: {grade_band_label(float(g1_val))}</div>',
                unsafe_allow_html=True,
            )

            g2_val = st.slider(
                "Second Period Grade (G2, 0–20)",
                min_value=0,
                max_value=20,
                value=int(st.session_state["G2"]),
                key="widget_G2",
            )
            st.session_state["G2"] = g2_val
            st.markdown(
                f'<div class="helper-hint">Status: {grade_band_label(float(g2_val))}</div>',
                unsafe_allow_html=True,
            )

    st.write("")

    # Bottom validation banner + navigation CTA
    with st.container(border=True):
        b_col1, b_col2 = st.columns([3.5, 1.3], vertical_alignment="center")
        with b_col1:
            st.markdown(
                '<div class="status-note">✅ All 14 student attributes ready in session state.</div>'
                '<div class="status-sub">Next step: Generate G3 grade prediction on the Prediction Page.</div>',
                unsafe_allow_html=True,
            )
        with b_col2:
            if st.button("Proceed to Prediction Page →", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Prediction Page"
                st.rerun()

# 3. Prediction Page
elif page == "Prediction Page":
    st.markdown('<div class="nav-breadcrumb">Navigation / Prediction Page</div>', unsafe_allow_html=True)
    st.title("Final Grade Prediction (G3)")
    st.write("Review the student profile below and click **Predict Final Grade**.")

    current_student = {k: st.session_state[k] for k in default_student}
    st.dataframe(pd.DataFrame([current_student]), use_container_width=True)

    if st.button("Predict Final Grade", type="primary"):
        X_input = build_encoded_input(current_student, feature_columns)
        raw_pred = float(model.predict(X_input)[0])
        clipped_pred = float(np.clip(raw_pred, 0.0, 20.0))

        m1, m2 = st.columns(2)
        m1.metric(
            label="Estimated Final Grade (G3)",
            value=f"{clipped_pred:.2f} / 20",
        )
        m2.metric(
            label="Performance Band",
            value=grade_band_label(clipped_pred),
        )
        st.caption("Predictions are estimates and should not be used alone for high-stakes academic decisions.")

# 4. Analytics Dashboard
elif page == "Analytics Dashboard":
    st.markdown('<div class="nav-breadcrumb">Navigation / Analytics Dashboard</div>', unsafe_allow_html=True)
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