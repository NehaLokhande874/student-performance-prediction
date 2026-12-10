# 🎓 GradeScope — Student Performance Prediction

**Predict • Analyze • Improve**

This is a machine learning project and a four-page Streamlit web app that predicts a student's final math grade (**G3**, out of `20`) using the UCI Student Performance dataset (`student-mat.csv`).

* **Live App:** https://student-performance-prediction-neha.streamlit.app
* **GitHub Repo:** https://github.com/NehaLokhande874/student-performance-prediction

---

## 📌 About the Project

Schools often find out a student is struggling only after final exams end. This app uses machine learning models trained on student details, study habits, attendance, and earlier marks (`G1`, `G2`) to predict the final grade (`G3`) early and show clear charts.

---

## 🛠️ How the Project Was Built

### 1. Project Setup & Data Check
* Organized files into folders: `dataset/`, `notebooks/`, `models/`, and `visualizations/`.
* Loaded `dataset/student-mat.csv` (`395` students and `33` columns; `student-por.csv` kept for reference) and checked data types, basic stats, and missing values.
* Explored grade patterns (`G3`), correlations, and how `G1` and `G2` relate to `G3`, saving charts in `visualizations/`.

### 2. Preparing the Data
* Selected `14` input columns (`school`, `sex`, `age`, `address`, `famsize`, `Medu`, `Fedu`, `studytime`, `failures`, `schoolsup`, `famsup`, `absences`, `G1`, `G2`) and `G3` as the target score.
* Converted text/category columns into numbers using one-hot encoding (`pd.get_dummies`).
* Split the data into `80%` for training and `20%` for testing.

### 3. Training & Saving the Model
* Trained and compared four regression models:
  1. Linear Regression
  2. Decision Tree Regressor
  3. Random Forest Regressor
  4. Support Vector Regressor (SVR)
* Compared them using `MAE`, `MSE`, `RMSE`, and `R²` on the test data to pick the best model.
* Saved the chosen model and feature column list in `models/student_grade_model.joblib` using Joblib.

### 4. Building the Streamlit App (`app.py`)
* Created the **GradeScope** app with four pages and `st.session_state`:
  1. **Home Page:** Shows project info, key details, how to use the app, and a short note.
  2. **Student Details:** Lets users enter key academic inputs and use quick presets while keeping all `14` model features ready in the background.
  3. **Prediction Page:** Shows the selected inputs and predicts the final grade (`G3`), Pass/Fail status (`G3 ≥ 10 / 20`), and performance band.
  4. **Analytics Dashboard:** Shows charts for grade progress (`G1 → G2 → Predicted G3`) and main academic factors.

### 5. Testing, GitHub & Deployment
* Tested the app locally with `streamlit run app.py`.
* Added `requirements.txt` and pushed the code to GitHub (`NehaLokhande874/student-performance-prediction`).
* Connected the GitHub repo (`main` branch, `app.py`) to Streamlit Community Cloud and checked the live app.

---

## 📊 Dataset & Inputs

* **Dataset:** UCI Math Student Dataset (`dataset/student-mat.csv`, `395` rows; `dataset/student-por.csv`, `649` rows for reference)
* **Target:** `G3` — Final grade (`0` to `20`; Pass mark is `10 / 20`)
* **14 Input Features:**
  * **Student & Family:** `school`, `sex`, `age`, `address`, `famsize`, `Medu`, `Fedu`
  * **Study & Attendance:** `studytime`, `failures`, `schoolsup`, `famsup`, `absences`
  * **Test Grades:** `G1` (Period 1, `0–20`), `G2` (Period 2, `0–20`)

---

## 💻 Tools Used

* **Python, Pandas, NumPy:** Data handling and analysis
* **Scikit-learn, Joblib:** Model training, evaluation, and saving
* **Matplotlib, Seaborn, Altair:** Charts and graphs
* **Streamlit, Git/GitHub, Streamlit Community Cloud:** Web app and hosting

---

## 📁 Folder Structure

```text
Student_Performance_Prediction/
├── app.py                                      # Streamlit app (GradeScope)
├── requirements.txt                            # Required Python packages
├── .gitignore                                  # Ignored cache and checkpoint files
├── README.md                                   # Project guide
├── dataset/
│   ├── student-mat.csv                         # Main math dataset (395 rows)
│   └── student-por.csv                         # Portuguese dataset for reference (649 rows)
├── models/
│   └── student_grade_model.joblib              # Saved model and feature columns
├── notebooks/
│   └── Student_Performance_Analysis.ipynb      # Notebook for EDA, prep, and modeling
└── visualizations/
    ├── g2_vs_g3.png                            # G2 vs. G3 chart
    ├── g3_distribution.png                     # G3 score distribution chart
    └── numeric_correlation.png                   # Numeric correlation chart
```

---



## ⚠️ Note

Predictions are estimates based on past data and should not be the only factor used for important academic decisions.
