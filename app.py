import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dataclasses import dataclass
from typing import Any, Dict, List

st.set_page_config(
    page_title="Livestock Disease Prediction & Risk Triage",
    page_icon="🐄",
    layout="wide",
)

### 7. Research the Five Livestock Diseases
Disease_Research: Dict[str, Dict[str, Any]] = {
    "anthrax": {
        "disease": "Anthrax",
        "overview": "Acute infectious disease caused by Bacillus anthracis affecting livestock and wildlife, posing severe zoonotic and environmental spore risks.",
        "species": ["cow", "buffalo", "goat", "sheep"],
    },
    "blackleg": {
        "disease": "Blackleg",
        "overview": "Acute clostridial disease caused by Clostridium chauvoei, characterized by muscle swelling, crepitus, and rapid toxemia.",
        "species": ["cow", "buffalo", "sheep", "goat"],
    },
    "foot and mouth": {
        "disease": "Foot and Mouth Disease (FMD)",
        "overview": "Highly contagious viral disease of cloven-hoofed animals causing oral/hoof lesions, lameness, and productivity loss.",
        "species": ["cow", "buffalo", "goat", "sheep"],
    },
    "pneumonia": {
        "disease": "Pneumonia",
        "overview": "Inflammation of the lungs and respiratory tract driven by bacterial, viral, or environmental stressors, causing breathing difficulty and weakness.",
        "species": ["cow", "buffalo", "goat", "sheep"],
    },
    "lumpy virus": {
        "disease": "Lumpy Skin Disease (LSD)",
        "overview": "Capripoxvirus infection transmitted mainly by arthropod vectors, causing firm skin nodules, reduced feed intake, and production losses.",
        "species": ["cow", "buffalo", "sheep", "goat"],
    },
}

### 8. Identify clinical warning signs and disease-specific complications
Signs_Complications: Dict[str, Dict[str, List[str]]] = {
    "anthrax": {
        "warning_signs": [
            "shortness of breath",
            "chest discomfort",
            "sweats",
            "chills",
            "fatigue",
            "swelling in neck",
            "swelling in abdomen",
            "swelling in extremities",
        ],
        "complications": [
            "Rapid septicemia, toxemia, and sudden death",
            "Severe respiratory distress and circulatory collapse",
            "Environmental spore contamination if a carcass is opened",
        ],
    },
    "blackleg": {
        "warning_signs": [
            "swelling in muscle",
            "swelling in limb",
            "crackling sound",
            "lameness",
            "difficulty walking",
        ],
        "complications": [
            "Emphysematous myositis/gangrene with gas crepitus in heavy muscles",
            "Rapid progression to toxemia and high mortality",
            "Severe lameness and localized tissue necrosis",
        ],
    },
    "foot and mouth": {
        "warning_signs": [
            "blisters on mouth",
            "blisters on tongue",
            "blisters on gums",
            "blisters on hooves",
            "sores on mouth",
            "sores on tongue",
            "sores on gums",
            "sores on hooves",
            "lameness",
            "difficulty walking",
        ],
        "complications": [
            "Painful oral and hoof lesions causing reduced grazing and weight loss",
            "Secondary bacterial infections of ruptured blisters or sores",
            "Rapid herd-wide transmission among susceptible livestock",
        ],
    },
    "pneumonia": {
        "warning_signs": [
            "shortness of breath",
            "chest discomfort",
            "chills",
            "sweats",
            "depression",
            "loss of appetite",
        ],
        "complications": [
            "Acute or chronic respiratory compromise and reduced growth or milk output",
            "Secondary bacterial infection and pleuritis",
            "Severe debilitation or mortality if untreated",
        ],
    },
    "lumpy virus": {
        "warning_signs": [
            "painless lumps",
            "swelling in extremities",
            "swelling in limb",
            "loss of appetite",
            "depression",
        ],
        "complications": [
            "Skin nodules that may ulcerate or develop secondary infections",
            "Decline in body condition, milk yield, or draft performance",
            "Continued vector-borne spread via biting insects",
        ],
    },
}

### 9. Develop a Low, Medium and High Risk Classification Framework
Framework: Dict[str, Dict[str, Any]] = {
    "Low Risk": {
        "score_range": "0 to 2",
        "criteria": "Mild clinical signs, lower immediate escalation priority, and supportive management suitability.",
        "next_actions": [
            "Monitor the animal closely and check temperature, feed intake, and behavior regularly",
            "Provide supportive care (clean water, good nutrition, and fly/vector control)",
            "Consult a veterinarian for confirmation or if symptoms worsen",
        ],
    },
    "Mid Risk": {
        "score_range": "3 to 4",
        "criteria": "Moderate signs, elevated temperature, or contagious/respiratory indicators needing timely care.",
        "next_actions": [
            "Consult a veterinarian soon and isolate the animal from healthy stock if possible",
            "Keep the animal in a clean, dry, well ventilated, low stress area with water and feed",
            "Monitor clinical signs and temperature frequently for progression",
        ],
    },
    "High Risk": {
        "score_range": "5+",
        "criteria": "Severe/high consequence disease signs, high fever, or high acuity symptoms requiring urgent response.",
        "next_actions": [
            "Isolate the animal immediately and contact a veterinarian urgently",
            "Wear protective gear and avoid handling or opening carcasses if death occurs",
            "Enforce strict biosecurity, movement control, and veterinary treatment guidance",
        ],
    },
}

### 10. Research veterinary approved precautionary measures
Veterinary_Precautions: Dict[str, List[str]] = {
    "anthrax": [
        "Isolate the animal immediately and contact a veterinarian",
        "Do not open or handle the carcass if the animal dies; wear protective gear",
        "Follow veterinary guidance for quarantine, safe disposal, and vaccination",
    ],
    "blackleg": [
        "Seek urgent veterinary attention and isolate the affected animal",
        "Keep the animal calm on soft bedding and avoid forcing exercise",
        "Use antibiotics/antitoxin only under veterinary direction and vaccinate at risk stock",
    ],
    "foot and mouth": [
        "Contact a veterinarian promptly and isolate from the rest of the herd",
        "Provide soft feed, clean water, and antiseptic care only if advised by a vet",
        "Restrict animal movement and disinfect boots, tools, and vehicles",
    ],
    "pneumonia": [
        "Consult a veterinarian and house the animal in a clean, dry, well ventilated area",
        "Ensure easy access to clean water and nutritious feed while minimizing stress",
        "Monitor breathing and temperature closely and follow veterinary treatment plans",
    ],
    "lumpy virus": [
        "Monitor closely, isolate if possible, and consult a veterinarian for confirmation",
        "Provide good nutrition, clean water, and fly/insect control",
        "Follow veterinary vaccination schedules and herd biosecurity practices",
    ],
}


@dataclass
class AssessmentResult:
    animal: str
    age: int
    temperature_f: float
    observed_symptoms: List[str]
    predicted_disease: str
    disease_overview: str
    disease_confidence: float
    assessed_risk: str
    risk_score: int
    matched_warning_signs: List[str]
    complications: List[str]
    precautions: List[str]
    dataset_recommendation: str
    next_actions: List[str]
    rationale: List[str]
    input_severity: str | None = None


### 13. Integrate the Trained Machine Learning Model from Member 1
Feature_Cols = ["Animal", "Age", "Temperature", "Symptom 1", "Symptom 2", "Symptom 3"]
Animal_Options = ["cow", "buffalo", "sheep", "goat"]
Symptom_Options = [
    "loss of appetite",
    "depression",
    "painless lumps",
    "difficulty walking",
    "lameness",
    "crackling sound",
    "shortness of breath",
    "fatigue",
    "chest discomfort",
    "sweats",
    "chills",
    "swelling in muscle",
    "swelling in limb",
    "swelling in extremities",
    "swelling in neck",
    "swelling in abdomen",
    "blisters on tongue",
    "blisters on hooves",
    "sores on tongue",
    "sores on gums",
    "blisters on mouth",
    "sores on mouth",
    "blisters on gums",
    "sores on hooves",
]
Model_Path = "best_animal_disease_model.joblib"


@st.cache_resource
def load_model_artifact(path: str) -> dict:
    loaded = joblib.load(path)
    if isinstance(loaded, dict) and "pipeline" in loaded:
        loaded.setdefault("feature_columns", Feature_Cols)
        loaded.setdefault("model_name", "Trained Disease Classifier")
        return loaded
    return {
        "model_name": "Trained Disease Pipeline",
        "pipeline": loaded,
        "label_encoder": None,
        "feature_columns": Feature_Cols,
    }


def predict_disease(artifact: dict, input_df: pd.DataFrame):
    pipeline = artifact["pipeline"]
    feature_cols = artifact.get("feature_columns", Feature_Cols)
    X = input_df[feature_cols].copy()

    raw_pred = pipeline.predict(X)[0]
    le = artifact.get("label_encoder")

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)[0]
        if le is not None and hasattr(le, "classes_"):
            class_names = [str(c) for c in le.classes_]
        elif hasattr(pipeline, "classes_"):
            class_names = [str(c) for c in pipeline.classes_]
        else:
            class_names = [str(i) for i in range(len(probs))]

        predicted_disease = (
            str(le.inverse_transform([int(raw_pred)])[0])
            if le is not None and np.issubdtype(np.asarray([raw_pred]).dtype, np.integer)
            else str(raw_pred)
        ).strip().lower()

        prob_df = (
            pd.DataFrame({"Disease": class_names, "Confidence": probs})
            .sort_values("Confidence", ascending=False)
            .reset_index(drop=True)
        )
        match = prob_df.loc[prob_df["Disease"].str.lower() == predicted_disease, "Confidence"]
        confidence = float(match.iloc[0]) if not match.empty else float(prob_df["Confidence"].iloc[0])
    else:
        predicted_disease = (
            str(le.inverse_transform([int(raw_pred)])[0])
            if le is not None and np.issubdtype(np.asarray([raw_pred]).dtype, np.integer)
            else str(raw_pred)
        ).strip().lower()
        confidence = 1.0
        prob_df = pd.DataFrame({"Disease": [predicted_disease], "Confidence": [1.0]})

    return predicted_disease, confidence, prob_df


### 14. Integrate the severity assessment function from Member 2
Default_Rec_Lookup: Dict[str, str] = {
    "anthrax": "visit a veterinary doctor",
    "blackleg": "visit a veterinary doctor",
    "foot and mouth": "visit a veterinary doctor",
    "pneumonia": "visit a veterinary doctor",
    "lumpy virus": "take first aid",
}


def assess_animal(
    record: Dict[str, Any],
    predicted_disease: str,
    confidence: float,
    rec_lookup: Dict[str, str] | None = None,
) -> AssessmentResult:
    rec_map = rec_lookup or Default_Rec_Lookup
    animal = str(record["Animal"]).strip().lower()
    age = int(record["Age"])
    temp_f = float(record["Temperature"])
    symptoms = [
        " ".join(str(record.get(col, "")).strip().lower().split())
        for col in ["Symptom 1", "Symptom 2", "Symptom 3"]
        if str(record.get(col, "")).strip()
    ]
    pred_disease = str(predicted_disease).strip().lower()

    research_info = Disease_Research.get(pred_disease, {})
    clinical_info = Signs_Complications.get(
        pred_disease,
        {"warning_signs": [], "complications": ["Veterinary evaluation recommended."]},
    )
    precautions = Veterinary_Precautions.get(
        pred_disease,
        ["Isolate the animal and consult a veterinarian."],
    )
    matched_warnings = [s for s in symptoms if s in clinical_info["warning_signs"]]

    score = 0
    rationale: List[str] = []

    if temp_f >= 103.5:
        score += 2
        rationale.append(f"High temperature ({temp_f:.1f}°F >= 103.5°F) (+2).")
    elif temp_f >= 102.5:
        score += 1
        rationale.append(f"Elevated temperature ({temp_f:.1f}°F >= 102.5°F) (+1).")

    if len(matched_warnings) >= 2:
        score += 2
        rationale.append(f"Multiple warning signs matched ({', '.join(matched_warnings)}) (+2).")
    elif len(matched_warnings) == 1:
        score += 1
        rationale.append(f"Warning sign matched ({matched_warnings[0]}) (+1).")

    if pred_disease in {"anthrax", "blackleg"}:
        score += 2
        rationale.append(f"High-consequence disease '{pred_disease}' (+2).")

    if score >= 5:
        assessed_risk = "High Risk"
    elif score >= 3:
        assessed_risk = "Mid Risk"
    else:
        assessed_risk = "Low Risk"

    return AssessmentResult(
        animal=animal,
        age=age,
        temperature_f=temp_f,
        observed_symptoms=symptoms,
        predicted_disease=pred_disease,
        disease_overview=research_info.get("overview", ""),
        disease_confidence=round(float(confidence), 4),
        assessed_risk=assessed_risk,
        risk_score=score,
        matched_warning_signs=matched_warnings,
        complications=clinical_info["complications"],
        precautions=precautions,
        dataset_recommendation=rec_map.get(pred_disease, "visit a veterinary doctor"),
        next_actions=Framework[assessed_risk]["next_actions"],
        rationale=rationale or ["Baseline temperature and no high-consequence escalation triggers."],
    )


### 11. Sidebar & Header
artifact = load_model_artifact(Model_Path)

with st.sidebar:
    st.header("Model & Triage Info")
    st.markdown(f"**Active Model:** {artifact.get('model_name', 'Trained Classifier')}")
    st.markdown("**Risk Score Bands**")
    st.markdown("- **Low Risk:** 0 to 2")
    st.markdown("- **Mid Risk:** 3 to 4")
    st.markdown("- **High Risk:** 5+")
    st.divider()
    st.caption(
        "Disclaimer: Decision-support tool for farmers and field workers. "
        "Always confirm diagnoses and treatments with a licensed veterinarian."
    )

st.title("Livestock Disease Prediction & Risk Triage")
st.write(
    "Log animal details and observed clinical signs to estimate likely disease risk, "
    "review warning signs, and follow recommended triage actions."
)

### 12. Create the farmer input interface
with st.form("farmer_input_form"):
    st.subheader("1. Farmer Input Interface")
    c1, c2, c3, c4, c5, c6 = st.columns(6)

    with c1:
        animal = st.selectbox("Animal", options=Animal_Options, index=0)
    with c2:
        age = st.number_input("Age (yrs)", min_value=1, max_value=15, value=3, step=1)
    with c3:
        temperature = st.number_input(
            "Temp (°F)",
            min_value=100.0,
            max_value=105.0,
            value=102.2,
            step=0.1,
        )
    with c4:
        symptom_1 = st.selectbox("Symptom 1", options=Symptom_Options, index=0)
    with c5:
        symptom_2 = st.selectbox("Symptom 2", options=Symptom_Options, index=1)
    with c6:
        symptom_3 = st.selectbox("Symptom 3", options=Symptom_Options, index=2)

    notes = st.text_input("Optional Farm Notes (e.g., herd exposure, housing, feed intake)")
    submitted = st.form_submit_button("Run Disease & Risk Assessment", type="primary")

### 15, 16 & 17. Display Results (Indented inside `if submitted:`)
if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Animal": animal,
                "Age": age,
                "Temperature": temperature,
                "Symptom 1": symptom_1,
                "Symptom 2": symptom_2,
                "Symptom 3": symptom_3,
            }
        ]
    )

    predicted_disease, confidence, prob_df = predict_disease(artifact, input_df)
    result = assess_animal(
        record=input_df.iloc[0].to_dict(),
        predicted_disease=predicted_disease,
        confidence=confidence,
    )

    # 15. Predicted disease, confidence & probability breakdown
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Disease", result.predicted_disease.title())
    m2.metric("Prediction Confidence", f"{result.disease_confidence * 100:.1f}%")
    m3.metric("Risk Level", result.assessed_risk)
    m4.metric("Risk Score", f"{result.risk_score} ({Framework[result.assessed_risk]['score_range']})")

    st.bar_chart(prob_df.set_index("Disease")[["Confidence"]])
    st.dataframe(
        prob_df.assign(Confidence_Pct=lambda d: (d["Confidence"] * 100).round(2)),
        use_container_width=True,
        hide_index=True,
    )

    # 16. Display Risk Level, Criteria, Recommended Next Actions & Guidance
    st.subheader("Risk Assessment & Recommended Next Actions")
    st.markdown(
        f"**Risk Level:** {result.assessed_risk} "
        f"(Score: {result.risk_score} | Range: {Framework[result.assessed_risk]['score_range']})"
    )
    st.markdown(f"**Risk Criteria:** {Framework[result.assessed_risk]['criteria']}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Recommended Next Actions**")
        for action in result.next_actions:
            st.markdown(f"- {action}")

        st.markdown("**Veterinary Precautions**")
        for precaution in result.precautions:
            st.markdown(f"- {precaution}")

    with col_right:
        st.markdown("**Disease Overview & Dataset Guidance**")
        if result.disease_overview:
            st.write(result.disease_overview)
        if result.dataset_recommendation:
            st.markdown(f"**Dataset Recommendation:** {result.dataset_recommendation.title()}")

        st.markdown("**Potential Complications**")
        for comp in result.complications:
            st.markdown(f"- {comp}")

    if notes.strip():
        st.caption(f"Farm Notes: {notes.strip()}")

    # 17. High-risk & clinical warning banners
    if result.assessed_risk == "High Risk":
        st.error(
            f"**HIGH RISK ALERT ({result.predicted_disease.title()} — Score {result.risk_score}):** "
            "Urgent veterinary attention and immediate isolation/biosecurity measures are required."
        )
    elif result.assessed_risk == "Mid Risk":
        st.warning(
            f"**MODERATE RISK ({result.predicted_disease.title()} — Score {result.risk_score}):** "
            "Isolate if possible, monitor closely, and consult a veterinarian promptly."
        )
    else:
        st.info(
            f"**LOW RISK ({result.predicted_disease.title()} — Score {result.risk_score}):** "
            "Continue routine monitoring and supportive care."
        )

    if result.matched_warning_signs:
        st.warning(
            "**Matched Clinical Warning Signs:** "
            + ", ".join(s.title() for s in result.matched_warning_signs)
        )
        