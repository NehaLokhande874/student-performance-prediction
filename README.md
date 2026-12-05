# Student Performance Prediction Using Machine Learning

An end-to-end machine learning project and interactive four-page Streamlit web application that predicts a student's final mathematics grade (**G3**, scored **0–20**) using the UCI Student Performance dataset (`student-mat.csv`).

- **Live Web App:** https://student-performance-prediction-neha.streamlit.app
- **GitHub Repository:** https://github.com/NehaLokhande874/student-performance-prediction

---

## Project Overview
Educational institutions often identify struggling students only after final exams are over. This project uses supervised regression models trained on student demographic, study habit, attendance, and prior exam attributes (`G1`, `G2`) to estimate final mathematics performance (`G3`) early and present insights through an interactive web dashboard.

---

## End-to-End Development Workflow (Task Breakdown)

### Phase 1: Project Setup & Data Exploration
- **Workspace Organization:** Structured the repository into dedicated directories (`dataset/`, `notebooks/`, `models/`, and `visualizations/`) alongside the root application files.
- **Data Loading & Inspection:** Loaded the UCI Mathematics dataset (`dataset/student-mat.csv`, **395** student records and **33** original attributes; `student-por.csv` retained for reference) and checked data types, summary statistics, and missing values.
- **Exploratory Data Analysis (EDA):** Analyzed target grade distribution (`G3`), numeric feature correlations, and the linear relationship between intermediate grades (`G1`, `G2`) and final scores, exporting static visualizations to `visualizations/`.

### Phase 2: Feature Engineering & Preprocessing
- **Feature Selection:** Narrowed the 33 original attributes down to **14 key predictors**: `school`, `sex`, `age`, `address`, `famsize`, `Medu`, `Fedu`, `studytime`, `failures`, `schoolsup`, `famsup`, `absences`, `G1`, and `G2`, with `G3` as the target variable.
- **Categorical Encoding:** Converted categorical features into numerical indicator columns using one-hot encoding (`pd.get_dummies`).
- **Train-Test Split:** Partitioned the preprocessed dataset using an **80/20** split for model training and unbiased evaluation.

### Phase 3: Model Training, Evaluation & Serialization
- **Multi-Model Benchmarking:** Trained four supervised regression algorithms on the training set:
  1. **Linear Regression**
  2. **Decision Tree Regressor**
  3. **Random Forest Regressor**
  4. **Support Vector Regressor (SVR)**
- **Performance Evaluation:** Compared models across **MAE**, **MSE**, **RMSE**, and **$R^2$** on the test set to select the best-performing regressor.
- **Model Export:** Serialized the selected model together with the encoded feature column list into `models/student_grade_model.joblib` using `Joblib` so inference inputs align cleanly during deployment.

### Phase 4: Streamlit Web Application Development
- **Multi-Page Architecture (`app.py`):** Built a four-page Streamlit interface with sidebar navigation and `st.session_state` persistence:
  1. **Home Page:** Displays project scope, key metrics (`395 Students`, `14 Features`, `0 – 20 (G3)`), usage instructions, and an estimate disclaimer.
  2. **Student Details:** Two-column interactive form capturing all 14 student attributes and saving updates to session state.
  3. **Prediction Page:** Displays the active student profile, aligns inputs to the saved one-hot encoded schema, and generates the predicted final grade (`G3`).
  4. **Analytics Dashboard:** Renders saved EDA plots (`g3_distribution.png`, `numeric_correlation.png`, `g2_vs_g3.png`) and an interactive dataset preview.

### Phase 5: Testing, Version Control & Cloud Deployment
- **Local Testing:** Verified all four pages, session state transitions, model predictions, and asset paths locally (`streamlit run app.py`).
- **Dependency & Repository Management:** Created `requirements.txt` and pushed the project cleanly to GitHub (`NehaLokhande874/student-performance-prediction`).
- **Cloud Hosting:** Connected the GitHub repository (`main` branch, `app.py`) to **Streamlit Community Cloud** and verified the live app across desktop and mobile browsers.

---

## Dataset & Feature Reference
- **Dataset:** UCI Mathematics Student Performance Dataset (`dataset/student-mat.csv`, 395 records)
- **Target Variable:** `G3` — Final grade (`0` to `20`)
- **Input Features (14):**
  - **Demographic & Family:** `school`, `sex`, `age`, `address`, `famsize`, `Medu`, `Fedu`
  - **Academic & Support:** `studytime`, `failures`, `schoolsup`, `famsup`, `absences`
  - **Prior Period Grades:** `G1` (first period, `0–20`), `G2` (second period, `0–20`)

> **Disclaimer:** Predictions are statistical estimates generated from historical data and should not be used alone for high-stakes academic decisions.

---

## Tech Stack
- **Language & Data Analysis:** Python, Pandas, NumPy
- **Machine Learning & Serialization:** Scikit-learn, Joblib
- **Data Visualization:** Matplotlib, Seaborn
- **Frontend & Deployment:** Streamlit, Git/GitHub, Streamlit Community Cloud

---

## Project Structure
```text
Student_Performance_Prediction/
├── app.py                                      # 4-page Streamlit web application
├── requirements.txt                            # Python dependencies for deployment
├── README.md                                   # Project documentation & workflow
├── dataset/
│   ├── student-mat.csv                         # Primary UCI Mathematics dataset (395 rows)
│   └── student-por.csv                         # Reference UCI Portuguese dataset (649 rows)
├── models/
│   └── student_grade_model.joblib              # Trained model & encoded feature columns
├── notebooks/
│   └── Student_Performance_Analysis.ipynb      # EDA, preprocessing & model evaluation notebook
└── visualizations/
    ├── g2_vs_g3.png                            # Second-period vs. final grade scatter/trend plot
    ├── g3_distribution.png                     # Target grade (G3) distribution plot
    └── numeric_correlation.png                 # Feature correlation heatmap
