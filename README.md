# Livestock Disease Prediction & Clinical Triage Assessment

**Live App:** https://livestock-disease-predictor.streamlit.app

A machine learning and Streamlit decision support web application built to predict livestock diseases from clinical symptoms, evaluate triage risk levels, flag critical warning signs, and provide actionable recommendations for farmers and field workers.

## Overview
Early detection of livestock illnesses helps reduce herd mortality and prevent outbreaks. This project trains supervised machine learning models on clinical symptom data and deploys the trained pipeline through an interactive Streamlit dashboard (`app.py`) for fast symptom screening and clinical risk triage.

## Key Features
- **Farmer Input Interface:** Captures animal species, age, body temperature (°F), clinical symptoms, and optional farm notes (such as herd exposure, housing, and feed intake).
- **Disease Classification & Confidence:** Predicts the most likely livestock disease (using trained models such as `Logistic Regression` / `Random Forest` / `XGBoost`) alongside class probability breakdowns.
- **Clinical Risk Triage:** Categorizes cases into clear risk score bands (**Low Risk: 0–2**, **Mid Risk: 3–4**, **High Risk: 5+**) and flags matched clinical warning signs.
- **Actionable Recommendations:** Provides structured next-step care guidance alongside predicted conditions.

## Repository Structure
- `app.py` — Streamlit web application for interactive disease prediction, risk scoring, and recommendations.
- `project_group_11.ipynb` — Jupyter Notebook covering data exploration, preprocessing, feature engineering, model training, evaluation, and model export.
- `best_animal_disease_model.joblib` — Serialized best-performing disease classification model.
- `group2_disease_rf_pipeline.joblib` — Trained Random Forest preprocessing and classification pipeline.
- `animal_disease_dataset_with_severity.csv` — Dataset containing clinical symptom features and severity labels.
- `animal_disease_dataset_with_severity_recommendation.csv` — Dataset extended with clinical recommendations.
- `requirements.txt` — Python dependencies required to run the notebook and Streamlit app.

## Tech Stack
- **Language:** Python
- **Data Processing & ML:** Pandas, NumPy, Scikit-learn, XGBoost, SciPy, Joblib
- **Data Visualization:** Seaborn, Matplotlib, Altair
- **Web App Framework:** Streamlit


## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/OlarBanks/Project_Group_11.git
   cd Project_Group_11

2. **Create and activate a virtual environment**
   
   `python -m venv workenv`

   On Windows (PowerShell): `workenv\Scripts\Activate.ps1`

   On macOS/Linux: `source workenv/bin/activate`
   

3. **Install dependencies**

   `pip install -r requirements.txt`


4. Launch the Streamlit app

   `streamlit run app.py`


**Author & Contributors**

• Olawale Odubanjo (@OlarBanks)

• TechCrush AI & ML Cohort — Group 11

_Disclaimer: Decision-support tool for farmers and field workers. Always confirm diagnoses and treatments with a licensed veterinarian._
