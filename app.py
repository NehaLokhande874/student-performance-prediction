from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="GradeScope — Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
)

# Project file paths relative to app.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_grade_model.joblib"

# Styling tailored to match the dark maroon/charcoal Home Page mockup while keeping all pages clean
st.markdown(
    """
    <style>
    .stApp {
        background-color: #120d0d;
        color: #f4ecec;
    }
    section[data-testid="stSidebar"] {
        background-color: #241414;
        border-right: 1px solid rgba(255, 138, 128, 0.14);
    }
    section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label {
        background: transparent;
        border-radius: 10px;
        padding: 8px 12px;
        margin-bottom: 4px;
        transition: background-color 0.2s ease, transform 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:hover {
        background-color: rgba(155, 44, 54, 0.25);
        transform: translateX(2px);
    }
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.2rem;
        max-width: 1220px;
    }
    .sb-brand {
        text-align: center;
        padding: 0.2rem 0.2rem 0.9rem 0.2rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .sb-brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
        margin-top: 0.35rem;
    }
    .sb-brand-sub {
        font-size: 0.82rem;
        font-style: italic;
        color: #c7b2b2;
        margin-top: 0.25rem;
    }
    .sb-footer-art {
        margin-top: 2.2rem;
        padding-top: 1rem;
        text-align: center;
        font-size: 2.6rem;
        line-height: 1.1;
        opacity: 0.92;
    }

    /* Home Page Mockup Cards */
    .hp-hero {
        display: flex;
        align-items: center;
        gap: 18px;
        background: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .hp-hero-icon {
        width: 58px;
        height: 58px;
        min-width: 58px;
        border-radius: 50%;
        background: radial-gradient(circle at 30% 30%, #ff5252, #8e1b24);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.75rem;
        box-shadow: 0 0 18px rgba(255, 82, 82, 0.25);
    }
    .hp-hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
        margin: 0;
    }
    .hp-hero-sub {
        font-size: 0.94rem;
        color: #d0c2c2;
        margin-top: 5px;
    }

    .hp-metrics-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 12px;
    }
    .hp-metric-card {
        display: flex;
        align-items: center;
        gap: 14px;
        background: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 14px 16px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .hp-metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 110, 110, 0.35);
    }
    .hp-m-icon {
        width: 46px;
        height: 46px;
        min-width: 46px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        color: #ffffff;
    }
    .hp-m-icon.red { background: linear-gradient(135deg, #e53935, #8e1518); }
    .hp-m-icon.purple { background: linear-gradient(135deg, #7e57c2, #4527a0); }
    .hp-m-icon.green { background: linear-gradient(135deg, #43a047, #1b5e20); }
    .hp-m-label {
        font-size: 0.86rem;
        color: #c7b5b5;
        line-height: 1.25;
    }
    .hp-m-val {
        font-size: 1.32rem;
        font-weight: 700;
        line-height: 1.25;
        margin-top: 2px;
    }
    .hp-m-val.red { color: #ff5252; }
    .hp-m-val.white { color: #ffffff; }
    .hp-m-val.green { color: #69f0ae; }

    .hp-factors-bar {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 11px 16px;
        margin-bottom: 16px;
        font-size: 0.92rem;
        color: #e8dede;
    }

    .hp-guide-box {
        background: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px 20px 20px 20px;
        margin-bottom: 16px;
    }
    .hp-guide-heading {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.22rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 16px;
    }
    .hp-steps-row {
        display: grid;
        grid-template-columns: 1fr auto 1fr auto 1fr;
        align-items: center;
        gap: 10px;
    }
    .hp-step-card {
        position: relative;
        background: #241818;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px 14px 16px 14px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .hp-step-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 110, 110, 0.35);
    }
    .hp-step-badge {
        position: absolute;
        top: -11px;
        left: 50%;
        transform: translateX(-50%);
        width: 22px;
        height: 22px;
        border-radius: 50%;
        background: #d32f2f;
        color: #ffffff;
        font-size: 0.78rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.45);
    }
    .hp-step-icon {
        font-size: 1.45rem;
        margin-bottom: 6px;
    }
    .hp-step-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hp-step-desc {
        font-size: 0.82rem;
        color: #c7b5b5;
        margin-top: 3px;
    }
    .hp-arrow {
        font-size: 1.3rem;
        color: #b8a3a3;
        text-align: center;
        user-select: none;
    }

    .hp-note-bar {
        display: flex;
        align-items: center;
        gap: 12px;
        background: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 0.9rem;
        color: #dfd3d3;
    }
    .hp-note-badge {
        width: 24px;
        height: 24px;
        min-width: 24px;
        border-radius: 50%;
        background: #1e88e5;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    @media (max-width: 900px) {
        .hp-metrics-grid {
            grid-template-columns: 1fr;
        }
        .hp-steps-row {
            grid-template-columns: 1fr;
        }
        .hp-arrow {
            transform: rotate(90deg);
        }
    }

    /* Shared Inner Page Styling */
    .nav-breadcrumb {
        font-size: 0.82rem;
        color: #9e8c8c;
        margin-bottom: 0.35rem;
    }
    .page-subtitle {
        color: #c7b5b5;
        font-size: 0.96rem;
        margin-top: -0.35rem;
        margin-bottom: 1.1rem;
    }
    .preset-label {
        font-weight: 600;
        color: #ff8a80;
        font-size: 0.92rem;
        padding-top: 0.45rem;
        white-space: nowrap;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 0.85rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .helper-hint {
        font-size: 0.78rem;
        color: #b5a3a3;
        margin-top: -0.35rem;
        margin-bottom: 0.65rem;
    }
    .status-note {
        color: #69f0ae;
        font-weight: 600;
        font-size: 0.92rem;
    }
    .status-sub {
        color: #c7b5b5;
        font-size: 0.82rem;
    }
    .summary-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
        padding: 8px 6px;
        border-radius: 6px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
        font-size: 0.92rem;
        transition: background-color 0.2s ease, transform 0.15s ease;
    }
    .summary-row:hover {
        background-color: rgba(255, 82, 82, 0.08);
        transform: translateX(3px);
    }
    .summary-row:last-child {
        border-bottom: none;
    }
    .summary-key {
        color: #c7b5b5;
        flex: 0 0 46%;
    }
    .summary-val {
        color: #ffffff;
        font-weight: 600;
        text-align: right;
        flex: 1;
    }
    .result-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #69f0ae;
        margin-bottom: 0.85rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .result-label {
        font-size: 0.88rem;
        color: #c7b5b5;
        margin-bottom: 0.25rem;
    }
    .result-score {
        font-size: 2.1rem;
        font-weight: 700;
        color: #ff5252;
        line-height: 1.15;
    }
    .result-band {
        font-size: 1.35rem;
        font-weight: 700;
        color: #82b1ff;
        line-height: 1.25;
    }
    .result-pass {
        font-size: 1.35rem;
        font-weight: 700;
        color: #69f0ae;
        line-height: 1.25;
    }
    .result-fail {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ff5252;
        line-height: 1.25;
    }
    .result-disclaimer {
        margin-top: 0.9rem;
        padding-top: 0.65rem;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        font-size: 0.84rem;
        color: #c7b5b5;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1b1212;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.35rem 0.5rem;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 110, 110, 0.35);
    }
    .stButton > button {
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle(path: Path):
    """Load the saved model and encoded feature column list."""
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error(f"Model file not found at: {MODEL_PATH}. Run Step 15 in your notebook first.")
    st.stop()

bundle = load_model_bundle(MODEL_PATH)
model = bundle["model"]
feature_columns = bundle["feature_columns"]

# Full 14 features required by the model; background attributes remain in session_state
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

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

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

STUDY_LABELS = {
    1: "< 2 hours / week (Level 1)",
    2: "2 to 5 hours / week (Level 2)",
    3: "5 to 10 hours / week (Level 3)",
    4: "> 10 hours / week (Level 4)",
}
FAIL_LABELS = {
    0: "0 failures (None)",
    1: "1 failure",
    2: "2 failures",
    3: "3+ failures",
}


def apply_preset(preset_name: str):
    """Update student session_state values and sync main academic widget keys."""
    values = PRESETS[preset_name]
    for k, v in values.items():
        st.session_state[k] = v
        widget_key = f"widget_{k}"
        if widget_key in st.session_state:
            st.session_state[widget_key] = v
    st.session_state["prediction_result"] = None


def go_to_prediction_page():
    """Queue navigation switch before sidebar radio instantiates on rerun."""
    st.session_state["pending_nav"] = "Prediction Page"


def go_to_analytics_dashboard():
    """Queue navigation switch to Analytics Dashboard."""
    st.session_state["pending_nav"] = "Analytics Dashboard"


def pass_fail_label(score: float) -> str:
    return "Pass (G3 ≥ 10/20)" if score >= 10.0 else "Fail (G3 < 10/20)"


def grade_band_label(score: float) -> str:
    if score >= 16:
        return "Excellent (16–20)"
    if score >= 14:
        return "Good (14–15.9)"
    if score >= 10:
        return "Satisfactory (10–13.9)"
    return "Needs Support (< 10)"


def format_grade_with_band(val: int) -> str:
    return f"{int(val)} / 20 ({grade_band_label(float(val))})"


def render_summary_rows(rows: list[tuple[str, str]]) -> str:
    html_rows = [
        f'<div class="summary-row"><span class="summary-key">{label}</span><span class="summary-val">{value}</span></div>'
        for label, value in rows
    ]
    return "".join(html_rows)


def build_encoded_input(student_dict: dict, expected_cols: list) -> pd.DataFrame:
    """Convert all 14 raw inputs into one-hot encoded columns matching training."""
    input_df = pd.DataFrame([student_dict])
    encoded = pd.get_dummies(input_df, drop_first=True)
    return encoded.reindex(columns=expected_cols, fill_value=0)


def build_simple_grade_journey_chart(student: dict, pred_score: float, outcome: str):
    """Simple chart showing Period 1 (G1), Period 2 (G2), and Predicted G3 vs Pass Mark (10)."""
    is_pass = pred_score >= 10.0
    final_color = "#69f0ae" if is_pass else "#ff5252"
    short_status = "PASS" if is_pass else "FAIL"

    df_journey = pd.DataFrame([
        {
            "Step": "Period 1 (G1)",
            "Score": float(student["G1"]),
            "BarText": f"{float(student['G1']):.1f} / 20",
            "Color": "#82b1ff",
            "HoverInfo": f"First Period Grade: {int(student['G1'])} / 20",
        },
        {
            "Step": "Period 2 (G2)",
            "Score": float(student["G2"]),
            "BarText": f"{float(student['G2']):.1f} / 20",
            "Color": "#64b5f6",
            "HoverInfo": f"Second Period Grade: {int(student['G2'])} / 20",
        },
        {
            "Step": f"Predicted G3 ({short_status})",
            "Score": round(float(pred_score), 2),
            "BarText": f"{pred_score:.1f} / 20 • {short_status}",
            "Color": final_color,
            "HoverInfo": f"Predicted Final Grade: {pred_score:.2f} / 20 ({outcome})",
        },
    ])

    step_order = ["Period 1 (G1)", "Period 2 (G2)", f"Predicted G3 ({short_status})"]
    hover = alt.selection_point(on="pointerover", fields=["Step"], empty=False)

    bars = (
        alt.Chart(df_journey)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=64)
        .encode(
            x=alt.X("Step:N", sort=step_order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=0, labelFontSize=12)),
            y=alt.Y("Score:Q", title="Marks out of 20", scale=alt.Scale(domain=[0, 23])),
            color=alt.Color("Color:N", scale=None),
            opacity=alt.condition(hover, alt.value(1.0), alt.value(0.88)),
            stroke=alt.condition(hover, alt.value("#ffffff"), alt.value("transparent")),
            strokeWidth=alt.condition(hover, alt.value(2), alt.value(0)),
            tooltip=[alt.Tooltip("HoverInfo:N", title="Grade Summary")],
        )
        .add_params(hover)
    )

    labels = (
        alt.Chart(df_journey)
        .mark_text(dy=-10, fontSize=11.5, fontWeight="bold", color="#ffffff")
        .encode(
            x=alt.X("Step:N", sort=step_order),
            y=alt.Y("Score:Q"),
            text="BarText:N",
        )
    )

    pass_line = (
        alt.Chart(pd.DataFrame({"PassMark": [10.0], "Note": ["Pass Mark = 10.0 / 20"]}))
        .mark_rule(color="#ffd54f", strokeDash=[6, 4], strokeWidth=2)
        .encode(y="PassMark:Q", tooltip=[alt.Tooltip("Note:N", title="Pass Requirement")])
    )

    return (
        (bars + labels + pass_line)
        .properties(height=310)
        .configure_view(strokeWidth=0, fill="#1b1212")
        .configure_axis(gridColor="#2d1f1f", labelColor="#f4ecec", titleColor="#f4ecec")
    )


def build_simple_academic_factors_chart(student: dict, pred_score: float, outcome: str):
    """Simple chart focused only on the main academic factors and predicted G3."""
    is_pass = pred_score >= 10.0
    outcome_color = "#69f0ae" if is_pass else "#ff5252"

    rows = [
        {
            "Factor": "Study Time",
            "Magnitude": float(student["studytime"]),
            "Meaning": STUDY_LABELS[int(student["studytime"])],
            "Color": "#82b1ff",
        },
        {
            "Factor": "Past Failures",
            "Magnitude": float(student["failures"]),
            "Meaning": FAIL_LABELS[int(student["failures"])],
            "Color": "#82b1ff",
        },
        {
            "Factor": "Absences",
            "Magnitude": float(student["absences"]),
            "Meaning": f"{int(student['absences'])} days absent",
            "Color": "#64b5f6",
        },
        {
            "Factor": "Result (G3)",
            "Magnitude": round(float(pred_score), 2),
            "Meaning": f"{pred_score:.2f} / 20 — {outcome}",
            "Color": outcome_color,
        },
    ]

    df_in = pd.DataFrame(rows)
    order = ["Study Time", "Past Failures", "Absences", "Result (G3)"]
    max_x = max(float(df_in["Magnitude"].max()), 15.0) * 1.95
    hover = alt.selection_point(on="pointerover", fields=["Factor"], empty=False)

    bars = (
        alt.Chart(df_in)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=28)
        .encode(
            y=alt.Y("Factor:N", sort=order, title=None, axis=alt.Axis(labelLimit=0, labelFontSize=12)),
            x=alt.X("Magnitude:Q", title="Numeric Value", scale=alt.Scale(domain=[0, max_x])),
            color=alt.Color("Color:N", scale=None),
            opacity=alt.condition(hover, alt.value(1.0), alt.value(0.88)),
            stroke=alt.condition(hover, alt.value("#ffffff"), alt.value("transparent")),
            strokeWidth=alt.condition(hover, alt.value(1.5), alt.value(0)),
            tooltip=[
                alt.Tooltip("Factor:N", title="Academic Factor"),
                alt.Tooltip("Meaning:N", title="Details"),
            ],
        )
        .add_params(hover)
    )

    text_labels = (
        alt.Chart(df_in)
        .mark_text(align="left", dx=8, fontSize=11.5, fontWeight="bold", color="#ffffff")
        .encode(
            y=alt.Y("Factor:N", sort=order),
            x=alt.X("Magnitude:Q"),
            text="Meaning:N",
        )
    )

    return (
        (bars + text_labels)
        .properties(height=310)
        .configure_view(strokeWidth=0, fill="#1b1212")
        .configure_axis(gridColor="#2d1f1f", labelColor="#f4ecec", titleColor="#f4ecec")
    )


# Apply any pending page redirect BEFORE creating st.sidebar.radio
nav_pages = ["Home Page", "Student Details", "Prediction Page", "Analytics Dashboard"]
if st.session_state.get("pending_nav"):
    st.session_state["nav_page"] = st.session_state["pending_nav"]
    st.session_state["pending_nav"] = None
elif "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Home Page"

with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div style="font-size: 2.1rem; line-height: 1;">🎓</div>
            <div class="sb-brand-title">GradeScope</div>
            <div class="sb-brand-sub">Predict • Analyze • Improve</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Go to section:",
        nav_pages,
        key="nav_page",
    )
    st.markdown('<div class="sb-footer-art">🎓<br>📚</div>', unsafe_allow_html=True)


# 1. Home Page
if page == "Home Page":
    st.markdown(
        """
        <div class="hp-hero">
            <div class="hp-hero-icon">🎯</div>
            <div>
                <h1 class="hp-hero-title">Student Performance Prediction Using Machine Learning</h1>
                <div class="hp-hero-sub">Estimate a student's final examination grade (G3, scored 0–20) and Pass / Fail status using key academic factors.</div>
            </div>
        </div>

        <div class="hp-metrics-grid">
            <div class="hp-metric-card">
                <div class="hp-m-icon red">📊</div>
                <div>
                    <div class="hp-m-label">Main Academic Factors:</div>
                    <div class="hp-m-val red">5 Main Factors</div>
                </div>
            </div>
            <div class="hp-metric-card">
                <div class="hp-m-icon purple">🧮</div>
                <div>
                    <div class="hp-m-label">Grading Scale:</div>
                    <div class="hp-m-val white">0 – 20 (G3)</div>
                </div>
            </div>
            <div class="hp-metric-card">
                <div class="hp-m-icon green">✓</div>
                <div>
                    <div class="hp-m-label">Pass Threshold:</div>
                    <div class="hp-m-val green">G3 ≥ 10 / 20</div>
                </div>
            </div>
        </div>

        <div class="hp-factors-bar">
            <span>☰</span>
            <span>G1, G2, Weekly Study Time, Past Failures, School Absences</span>
        </div>

        <div class="hp-guide-box">
            <div class="hp-guide-heading">
                <span>☀️</span>
                <span>How to Use This App</span>
            </div>
            <div class="hp-steps-row">
                <div class="hp-step-card">
                    <div class="hp-step-badge">1</div>
                    <div class="hp-step-icon">📋</div>
                    <div class="hp-step-title">Student Details</div>
                    <div class="hp-step-desc">(enter main academic inputs)</div>
                </div>
                <div class="hp-arrow">→</div>
                <div class="hp-step-card">
                    <div class="hp-step-badge">2</div>
                    <div class="hp-step-icon">✨</div>
                    <div class="hp-step-title">Prediction Page</div>
                    <div class="hp-step-desc">(predict final grade G3 and Pass/Fail status)</div>
                </div>
                <div class="hp-arrow">→</div>
                <div class="hp-step-card">
                    <div class="hp-step-badge">3</div>
                    <div class="hp-step-icon">📈</div>
                    <div class="hp-step-title">Analytics Dashboard</div>
                    <div class="hp-step-desc">(view grade progression and academic factor charts)</div>
                </div>
            </div>
        </div>

        <div class="hp-note-bar">
            <div class="hp-note-badge">i</div>
            <div>Note: Predictions are estimates and should not be used alone for high-stakes academic decisions.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# 2. Student Details (Focused on Main Academic Factors only)
elif page == "Student Details":
    st.markdown('<div class="nav-breadcrumb">Navigation / Student Details</div>', unsafe_allow_html=True)
    st.title("🎓 Student Details")
    st.markdown(
        '<div class="page-subtitle">Enter key academic factors (G1, G2, study time, failures, and absences) to predict final grade (G3).</div>',
        unsafe_allow_html=True,
    )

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

    left_col, right_col = st.columns(2, gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">📝 Period Grades (G1 & G2)</div>', unsafe_allow_html=True)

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

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">📚 Study Habits & Attendance</div>', unsafe_allow_html=True)

            study_choice = st.selectbox(
                "Weekly Study Time",
                options=list(STUDY_LABELS.keys()),
                format_func=lambda k: STUDY_LABELS[k],
                index=list(STUDY_LABELS.keys()).index(st.session_state["studytime"]),
                key="widget_studytime",
            )
            st.session_state["studytime"] = study_choice

            fail_choice = st.selectbox(
                "Past Class Failures",
                options=list(FAIL_LABELS.keys()),
                format_func=lambda k: FAIL_LABELS[k],
                index=list(FAIL_LABELS.keys()).index(st.session_state["failures"]),
                key="widget_failures",
            )
            st.session_state["failures"] = fail_choice

            abs_val = st.number_input(
                "School Absences (Days)",
                min_value=0,
                max_value=100,
                value=int(st.session_state["absences"]),
                step=1,
                key="widget_absences",
            )
            st.session_state["absences"] = abs_val

    st.write("")

    with st.container(border=True):
        b_col1, b_col2 = st.columns([3.5, 1.3], vertical_alignment="center")
        with b_col1:
            st.markdown(
                '<div class="status-note">✅ Main academic inputs ready (background features handled automatically).</div>'
                '<div class="status-sub">Next step: Generate G3 grade and Pass/Fail prediction on the Prediction Page.</div>',
                unsafe_allow_html=True,
            )
        with b_col2:
            st.button(
                "Proceed to Prediction Page →",
                type="primary",
                use_container_width=True,
                on_click=go_to_prediction_page,
            )


# 3. Prediction Page (Focused on Main Academic Factors only)
elif page == "Prediction Page":
    st.markdown('<div class="nav-breadcrumb">Navigation / Prediction Page</div>', unsafe_allow_html=True)
    st.title("🎯 Final Grade Prediction (G3)")
    st.markdown(
        '<div class="page-subtitle">Review main academic inputs below and click Predict Final Grade to get G3 and Pass/Fail status.</div>',
        unsafe_allow_html=True,
    )

    current_student = {k: st.session_state[k] for k in default_student}

    p_left, p_right = st.columns(2, gap="medium")

    with p_left:
        with st.container(border=True):
            st.markdown('<div class="card-title">📝 Period Grades (G1 & G2)</div>', unsafe_allow_html=True)
            grade_rows = [
                ("First Period Grade (G1)", format_grade_with_band(int(current_student["G1"]))),
                ("Second Period Grade (G2)", format_grade_with_band(int(current_student["G2"]))),
            ]
            st.markdown(render_summary_rows(grade_rows), unsafe_allow_html=True)

    with p_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">📚 Study Habits & Attendance</div>', unsafe_allow_html=True)
            acad_rows = [
                ("Weekly Study Time", STUDY_LABELS[int(current_student["studytime"])]),
                ("Past Class Failures", FAIL_LABELS[int(current_student["failures"])]),
                ("School Absences", f"{int(current_student['absences'])} days absent"),
            ]
            st.markdown(render_summary_rows(acad_rows), unsafe_allow_html=True)

    st.write("")
    btn_cols = st.columns([2, 1.5, 2])
    with btn_cols[1]:
        if st.button("✨ Predict Final Grade", type="primary", use_container_width=True):
            X_input = build_encoded_input(current_student, feature_columns)
            raw_pred = float(model.predict(X_input)[0])
            clipped_pred = float(np.clip(raw_pred, 0.0, 20.0))
            st.session_state["prediction_result"] = {
                "score": clipped_pred,
                "pass_fail": pass_fail_label(clipped_pred),
                "is_pass": clipped_pred >= 10.0,
                "band": grade_band_label(clipped_pred),
                "student_snapshot": dict(current_student),
            }

    if st.session_state["prediction_result"] is not None:
        res = st.session_state["prediction_result"]
        pred_score = res["score"]
        pred_pass_fail = res["pass_fail"]
        pred_band = res["band"]
        outcome_css = "result-pass" if res["is_pass"] else "result-fail"

        st.write("")
        with st.container(border=True):
            st.markdown('<div class="result-header">✅ Prediction Result</div>', unsafe_allow_html=True)
            r_col1, r_col2, r_col3 = st.columns(3)
            with r_col1:
                st.markdown(
                    f'<div class="result-label">Estimated Final Grade (G3):</div>'
                    f'<div class="result-score">{pred_score:.2f} / 20</div>',
                    unsafe_allow_html=True,
                )
            with r_col2:
                st.markdown(
                    f'<div class="result-label">Pass / Fail Status:</div>'
                    f'<div class="{outcome_css}">{pred_pass_fail}</div>',
                    unsafe_allow_html=True,
                )
            with r_col3:
                st.markdown(
                    f'<div class="result-label">Performance Band:</div>'
                    f'<div class="result-band">{pred_band}</div>',
                    unsafe_allow_html=True,
                )
            st.write("")
            nav_col1, nav_col2 = st.columns([3.5, 1.5], vertical_alignment="center")
            with nav_col1:
                st.markdown(
                    '<div class="result-disclaimer">ℹ️ Predictions are estimates and should not be used alone for high-stakes academic decisions.</div>',
                    unsafe_allow_html=True,
                )
            with nav_col2:
                st.button(
                    "View Analytics →",
                    use_container_width=True,
                    on_click=go_to_analytics_dashboard,
                )


# 4. Analytics Dashboard (Focused on Main Academic Factors only, without dataset preview)
elif page == "Analytics Dashboard":
    st.markdown('<div class="nav-breadcrumb">Navigation / Analytics Dashboard</div>', unsafe_allow_html=True)
    st.title("📊 Analytics Dashboard")
    st.markdown(
        '<div class="page-subtitle">Clean visual breakdown of key academic factors and Pass/Fail prediction.</div>',
        unsafe_allow_html=True,
    )

    res = st.session_state.get("prediction_result")
    if res is None:
        st.warning("No prediction has been run yet. Go to **Prediction Page** and click **Predict Final Grade** first to see Pass/Fail analytics.")
        st.button("Go to Prediction Page →", type="primary", on_click=go_to_prediction_page)
    else:
        snap = res["student_snapshot"]
        pred_score = res["score"]
        pred_pass_fail = res["pass_fail"]
        pred_band = res["band"]
        is_pass = res["is_pass"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Final Grade (G3)", f"{pred_score:.2f} / 20")
        m2.metric("Pass / Fail Status", "PASS" if is_pass else "FAIL", delta="≥ 10 Pass Mark" if is_pass else "< 10 Pass Mark")
        m3.metric("Performance Band", pred_band.split(" (")[0], delta=pred_band.split(" (")[1].rstrip(")") if " (" in pred_band else None)

        st.write("")
        g_col1, g_col2 = st.columns(2, gap="medium")

        with g_col1:
            with st.container(border=True):
                st.markdown('<div class="card-title">📈 Grade Journey (G1 → G2 → Predicted G3)</div>', unsafe_allow_html=True)
                st.caption("Yellow dashed line = 10.0 / 20 Pass threshold. Green = Pass, Red = Fail.")
                st.altair_chart(build_simple_grade_journey_chart(snap, pred_score, pred_pass_fail), use_container_width=True)

        with g_col2:
            with st.container(border=True):
                st.markdown('<div class="card-title">🧩 Main Academic Factors & Predicted Result</div>', unsafe_allow_html=True)
                st.caption("Hover over any bar for details; clear labels are shown beside each bar.")
                st.altair_chart(build_simple_academic_factors_chart(snap, pred_score, pred_pass_fail), use_container_width=True)

        st.write("")
        with st.container(border=True):
            st.markdown('<div class="card-title">📌 Academic Summary</div>', unsafe_allow_html=True)
            s_rows = [
                ("First & Second Period Grades", f"G1: {int(snap['G1'])}/20 • G2: {int(snap['G2'])}/20"),
                ("Weekly Study Time", STUDY_LABELS[int(snap["studytime"])]),
                ("Past Class Failures", FAIL_LABELS[int(snap["failures"])]),
                ("School Absences", f"{int(snap['absences'])} days absent"),
                ("Predicted Final Grade (G3)", f"{pred_score:.2f} / 20"),
                ("Pass / Fail Outcome", f"{pred_pass_fail} — {pred_band}"),
            ]
            st.markdown(render_summary_rows(s_rows), unsafe_allow_html=True)