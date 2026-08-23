from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# IRISVECTOR API
# Uses the SAVED .joblib pipelines from ./models
# No model is retrained when the API starts.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "irisvector01" if (BASE_DIR / "irisvector01").exists() else BASE_DIR
MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "datasets"

app = FastAPI(
    title="IrisVector API",
    version="3.1.0",
    description="IrisVector six-disease educational ML prediction API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODEL
# ============================================================

class PredictionRequest(BaseModel):
    condition: str
    values: dict[str, Any]
    name: str | None = Field(default=None, max_length=100)


# ============================================================
# CONDITIONS
# ============================================================

CONDITIONS = [
    "Diabetes",
    "Heart Disease",
    "Parkinson's Disease",
    "Liver Disease",
    "Chronic Kidney Disease",
    "Breast Cancer",
]


MODEL_FILES = {
    "Diabetes": "diabetes_best_model.joblib",
    "Heart Disease": "heart_disease_best_model.joblib",
    "Parkinson's Disease": "parkinsons_best_model.joblib",
    "Liver Disease": "liver_best_model.joblib",
    "Chronic Kidney Disease": "kidney_best_model.joblib",
    "Breast Cancer": "breast_cancer_best_model.joblib",
}


MODEL_NAMES = {
    "Diabetes": "Logistic Regression",
    "Heart Disease": "AdaBoost",
    "Parkinson's Disease": "Extra Trees",
    "Liver Disease": "Random Forest",
    "Chronic Kidney Disease": "Logistic Regression",
    "Breast Cancer": "Logistic Regression",
}


POSITIVE_LABELS = {
    "Diabetes": "Higher predicted diabetes risk",
    "Heart Disease": "Higher predicted heart disease risk",
    "Parkinson's Disease": "Higher predicted Parkinson's risk",
    "Liver Disease": "Higher predicted liver disease risk",
    "Chronic Kidney Disease": "Higher predicted CKD risk",
    "Breast Cancer": "Higher predicted malignancy risk",
}


NEGATIVE_LABELS = {
    "Diabetes": "Lower predicted diabetes risk",
    "Heart Disease": "Lower predicted heart disease risk",
    "Parkinson's Disease": "Lower predicted Parkinson's risk",
    "Liver Disease": "Lower predicted liver disease risk",
    "Chronic Kidney Disease": "Lower predicted CKD risk",
    "Breast Cancer": "Lower predicted malignancy risk",
}


# ============================================================
# FRONTEND FIELD SCHEMAS
# ============================================================

FIELD_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "Diabetes": [
        {"key": "Pregnancies", "label": "Pregnancies", "type": "integer", "min": 0, "max": 20, "step": 1, "default": 1},
        {"key": "Glucose", "label": "Glucose", "type": "integer", "min": 1, "max": 400, "step": 1, "default": 120, "unit": "mg/dL"},
        {"key": "BloodPressure", "label": "Blood pressure", "type": "integer", "min": 1, "max": 250, "step": 1, "default": 72, "unit": "mmHg"},
        {"key": "SkinThickness", "label": "Skin thickness", "type": "integer", "min": 0, "max": 100, "step": 1, "default": 20, "unit": "mm"},
        {"key": "Insulin", "label": "Insulin", "type": "integer", "min": 0, "max": 900, "step": 1, "default": 79, "unit": "µU/mL"},
        {"key": "BMI", "label": "BMI", "type": "number", "min": 1, "max": 70, "step": 0.1, "default": 30},
        {"key": "DiabetesPedigreeFunction", "label": "Diabetes pedigree function", "type": "number", "min": 0, "max": 3, "step": 0.001, "default": 0.35},
        {"key": "Age", "label": "Age", "type": "integer", "min": 1, "max": 120, "step": 1, "default": 33, "unit": "years"},
    ],

    "Heart Disease": [
        {"key": "age", "label": "Age", "type": "integer", "min": 1, "max": 120, "step": 1, "default": 54, "unit": "years"},
        {"key": "sex", "label": "Sex", "type": "select", "options": [{"value": 0, "label": "Female"}, {"value": 1, "label": "Male"}], "default": 1},
        {"key": "cp", "label": "Chest pain type", "type": "select", "options": [{"value": 0, "label": "Typical angina"}, {"value": 1, "label": "Atypical angina"}, {"value": 2, "label": "Non-anginal pain"}, {"value": 3, "label": "Asymptomatic"}], "default": 0},
        {"key": "trestbps", "label": "Resting blood pressure", "type": "integer", "min": 50, "max": 250, "step": 1, "default": 130, "unit": "mmHg"},
        {"key": "chol", "label": "Serum cholesterol", "type": "integer", "min": 100, "max": 700, "step": 1, "default": 240, "unit": "mg/dL"},
        {"key": "fbs", "label": "Fasting blood sugar > 120 mg/dl", "type": "select", "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}], "default": 0},
        {"key": "restecg", "label": "Resting ECG", "type": "select", "options": [{"value": 0, "label": "Normal"}, {"value": 1, "label": "ST-T wave abnormality"}, {"value": 2, "label": "Left ventricular hypertrophy"}], "default": 0},
        {"key": "thalach", "label": "Maximum heart rate achieved", "type": "integer", "min": 50, "max": 250, "step": 1, "default": 150, "unit": "bpm"},
        {"key": "exang", "label": "Exercise induced angina", "type": "select", "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}], "default": 0},
        {"key": "oldpeak", "label": "ST depression", "type": "number", "min": 0, "max": 10, "step": 0.1, "default": 1},
        {"key": "slope", "label": "Slope", "type": "select", "options": [{"value": 0, "label": "Upsloping"}, {"value": 1, "label": "Flat"}, {"value": 2, "label": "Downsloping"}], "default": 1},
        {"key": "ca", "label": "Number of major vessels", "type": "select", "options": [{"value": 0, "label": "0"}, {"value": 1, "label": "1"}, {"value": 2, "label": "2"}, {"value": 3, "label": "3"}, {"value": 4, "label": "4"}], "default": 0},
        {"key": "thal", "label": "Thalassemia", "type": "select", "options": [{"value": 0, "label": "Unknown"}, {"value": 1, "label": "Normal"}, {"value": 2, "label": "Fixed defect"}, {"value": 3, "label": "Reversible defect"}], "default": 2},
    ],

    "Parkinson's Disease": [
        {"key": "MDVP:Fo(Hz)", "label": "MDVP:Fo", "type": "number", "min": 0, "step": 0.1, "default": 120, "unit": "Hz"},
        {"key": "MDVP:Fhi(Hz)", "label": "MDVP:Fhi", "type": "number", "min": 0, "step": 0.1, "default": 150, "unit": "Hz"},
        {"key": "MDVP:Flo(Hz)", "label": "MDVP:Flo", "type": "number", "min": 0, "step": 0.1, "default": 70, "unit": "Hz"},
        {"key": "MDVP:Jitter(%)", "label": "MDVP:Jitter", "type": "number", "min": 0, "step": 0.0001, "default": 0.008},
        {"key": "MDVP:Jitter(Abs)", "label": "MDVP:Jitter absolute", "type": "number", "min": 0, "step": 0.00001, "default": 0.00007},
        {"key": "MDVP:RAP", "label": "MDVP:RAP", "type": "number", "min": 0, "step": 0.0001, "default": 0.004},
        {"key": "MDVP:PPQ", "label": "MDVP:PPQ", "type": "number", "min": 0, "step": 0.0001, "default": 0.006},
        {"key": "Jitter:DDP", "label": "Jitter:DDP", "type": "number", "min": 0, "step": 0.0001, "default": 0.012},
        {"key": "MDVP:Shimmer", "label": "MDVP:Shimmer", "type": "number", "min": 0, "step": 0.0001, "default": 0.04},
        {"key": "MDVP:Shimmer(dB)", "label": "MDVP:Shimmer dB", "type": "number", "min": 0, "step": 0.001, "default": 0.4},
        {"key": "Shimmer:APQ3", "label": "Shimmer:APQ3", "type": "number", "min": 0, "step": 0.0001, "default": 0.02},
        {"key": "Shimmer:APQ5", "label": "Shimmer:APQ5", "type": "number", "min": 0, "step": 0.0001, "default": 0.03},
        {"key": "MDVP:APQ", "label": "MDVP:APQ", "type": "number", "min": 0, "step": 0.0001, "default": 0.03},
        {"key": "Shimmer:DDA", "label": "Shimmer:DDA", "type": "number", "min": 0, "step": 0.0001, "default": 0.06},
        {"key": "NHR", "label": "NHR", "type": "number", "min": 0, "step": 0.0001, "default": 0.02},
        {"key": "HNR", "label": "HNR", "type": "number", "min": 0, "step": 0.1, "default": 21},
        {"key": "RPDE", "label": "RPDE", "type": "number", "min": 0, "step": 0.0001, "default": 0.42},
        {"key": "DFA", "label": "DFA", "type": "number", "min": 0, "step": 0.0001, "default": 0.82},
        {"key": "spread1", "label": "Spread 1", "type": "number", "step": 0.0001, "default": -4.8},
        {"key": "spread2", "label": "Spread 2", "type": "number", "min": 0, "step": 0.0001, "default": 0.27},
        {"key": "D2", "label": "D2", "type": "number", "min": 0, "step": 0.0001, "default": 2.3},
        {"key": "PPE", "label": "PPE", "type": "number", "min": 0, "step": 0.0001, "default": 0.28},
    ],

    "Liver Disease": [
        {"key": "age", "label": "Age", "type": "integer", "min": 1, "max": 110, "step": 1, "default": 45, "unit": "years"},
        {"key": "gender", "label": "Gender", "type": "select", "options": [{"value": "Female", "label": "Female"}, {"value": "Male", "label": "Male"}], "default": "Female"},
        {"key": "total_bilirubin", "label": "Total bilirubin", "type": "number", "min": 0, "step": 0.1, "default": 1},
        {"key": "direct_bilirubin", "label": "Direct bilirubin", "type": "number", "min": 0, "step": 0.1, "default": 0.2},
        {"key": "alkaline_phosphotase", "label": "Alkaline phosphotase", "type": "number", "min": 0, "step": 1, "default": 200},
        {"key": "alanine_aminotransferase", "label": "ALT / SGPT", "type": "number", "min": 0, "step": 1, "default": 25},
        {"key": "aspartate_aminotransferase", "label": "AST / SGOT", "type": "number", "min": 0, "step": 1, "default": 30},
        {"key": "total_proteins", "label": "Total proteins", "type": "number", "min": 0, "step": 0.1, "default": 6.5},
        {"key": "albumin", "label": "Albumin", "type": "number", "min": 0, "step": 0.1, "default": 3.5},
        {"key": "ag_ratio", "label": "A/G ratio", "type": "number", "min": 0, "step": 0.01, "default": 1},
    ],

    "Chronic Kidney Disease": [
        {"key": "age", "label": "Age", "type": "integer", "min": 1, "max": 120, "step": 1, "default": 45, "unit": "years"},
        {"key": "bp", "label": "Blood pressure", "type": "number", "min": 0, "step": 1, "default": 80, "unit": "mmHg"},
        {"key": "sg", "label": "Specific gravity", "type": "number", "min": 0, "step": 0.01, "default": 1.02},
        {"key": "al", "label": "Albumin", "type": "number", "min": 0, "step": 0.1, "default": 1},
        {"key": "su", "label": "Sugar", "type": "number", "min": 0, "step": 0.1, "default": 0},
        {"key": "rbc", "label": "RBC", "type": "select", "options": [{"value": "normal", "label": "Normal"}, {"value": "abnormal", "label": "Abnormal"}], "default": "normal"},
        {"key": "pc", "label": "Pus cell", "type": "select", "options": [{"value": "normal", "label": "Normal"}, {"value": "abnormal", "label": "Abnormal"}], "default": "normal"},
        {"key": "pcc", "label": "Pus cell clumps", "type": "select", "options": [{"value": "notpresent", "label": "Not present"}, {"value": "present", "label": "Present"}], "default": "notpresent"},
        {"key": "ba", "label": "Bacteria", "type": "select", "options": [{"value": "notpresent", "label": "Not present"}, {"value": "present", "label": "Present"}], "default": "notpresent"},
        {"key": "bgr", "label": "Random blood glucose", "type": "number", "min": 0, "step": 1, "default": 120, "unit": "mg/dL"},
        {"key": "bu", "label": "Blood urea", "type": "number", "min": 0, "step": 1, "default": 36},
        {"key": "sc", "label": "Serum creatinine", "type": "number", "min": 0, "step": 0.1, "default": 1.2},
        {"key": "sod", "label": "Sodium", "type": "number", "min": 0, "step": 0.1, "default": 137},
        {"key": "pot", "label": "Potassium", "type": "number", "min": 0, "step": 0.1, "default": 4.5},
        {"key": "hemo", "label": "Hemoglobin", "type": "number", "min": 0, "step": 0.1, "default": 15},
        {"key": "pcv", "label": "Packed cell volume", "type": "number", "min": 0, "step": 1, "default": 44},
        {"key": "wc", "label": "White blood cell count", "type": "number", "min": 0, "step": 100, "default": 7800},
        {"key": "rc", "label": "Red blood cell count", "type": "number", "min": 0, "step": 0.1, "default": 5.2},
        {"key": "htn", "label": "Hypertension", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no"},
        {"key": "dm", "label": "Diabetes mellitus", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no"},
        {"key": "cad", "label": "Coronary artery disease", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no"},
        {"key": "appet", "label": "Appetite", "type": "select", "options": [{"value": "good", "label": "Good"}, {"value": "poor", "label": "Poor"}], "default": "good"},
        {"key": "pe", "label": "Pedal edema", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no"},
        {"key": "ane", "label": "Anemia", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no"},
    ],
}


BREAST_KEYS = [
    ("radius_mean", "Radius mean", 14.0, 0.01),
    ("texture_mean", "Texture mean", 19.0, 0.01),
    ("perimeter_mean", "Perimeter mean", 90.0, 0.01),
    ("area_mean", "Area mean", 600.0, 0.1),
    ("smoothness_mean", "Smoothness mean", 0.10, 0.0001),
    ("compactness_mean", "Compactness mean", 0.10, 0.0001),
    ("concavity_mean", "Concavity mean", 0.08, 0.0001),
    ("concave points_mean", "Concave points mean", 0.04, 0.0001),
    ("symmetry_mean", "Symmetry mean", 0.18, 0.0001),
    ("fractal_dimension_mean", "Fractal dimension mean", 0.06, 0.0001),
    ("radius_se", "Radius SE", 0.40, 0.0001),
    ("texture_se", "Texture SE", 1.20, 0.0001),
    ("perimeter_se", "Perimeter SE", 2.80, 0.0001),
    ("area_se", "Area SE", 24.0, 0.1),
    ("smoothness_se", "Smoothness SE", 0.006, 0.0001),
    ("compactness_se", "Compactness SE", 0.02, 0.0001),
    ("concavity_se", "Concavity SE", 0.03, 0.0001),
    ("concave points_se", "Concave points SE", 0.01, 0.0001),
    ("symmetry_se", "Symmetry SE", 0.02, 0.0001),
    ("fractal_dimension_se", "Fractal dimension SE", 0.003, 0.0001),
    ("radius_worst", "Radius worst", 20.0, 0.01),
    ("texture_worst", "Texture worst", 25.0, 0.01),
    ("perimeter_worst", "Perimeter worst", 130.0, 0.01),
    ("area_worst", "Area worst", 1000.0, 0.1),
    ("smoothness_worst", "Smoothness worst", 0.13, 0.0001),
    ("compactness_worst", "Compactness worst", 0.25, 0.0001),
    ("concavity_worst", "Concavity worst", 0.30, 0.0001),
    ("concave points_worst", "Concave points worst", 0.10, 0.0001),
    ("symmetry_worst", "Symmetry worst", 0.27, 0.0001),
    ("fractal_dimension_worst", "Fractal dimension worst", 0.09, 0.0001),
]

FIELD_SCHEMAS["Breast Cancer"] = [
    {"key": key, "label": label, "type": "number", "min": 0, "step": step, "default": default}
    for key, label, default, step in BREAST_KEYS
]


# ============================================================
# MODEL CACHE
# ============================================================

MODEL_CACHE: dict[str, Any] = {}
METRICS_CACHE: dict[str, dict[str, float | None]] = {}


# ============================================================
# HELPERS
# ============================================================

def model_path(condition: str) -> Path:
    path = MODEL_DIR / MODEL_FILES[condition]

    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found: {path}. "
            f"Make sure the .joblib file is inside the models folder."
        )

    return path


def load_saved_model(condition: str):
    """Load the already-trained pipeline. Never retrains the model."""
    if condition not in MODEL_CACHE:
        MODEL_CACHE[condition] = joblib.load(model_path(condition))

    return MODEL_CACHE[condition]


def validate_values(condition: str, values: dict[str, Any]) -> dict[str, Any]:
    """
    Validate only the user-facing fields.
    Engineered features are generated automatically below.
    """
    if condition not in FIELD_SCHEMAS:
        raise ValueError(f"Unsupported condition: {condition}")

    schema = FIELD_SCHEMAS[condition]
    expected = [field["key"] for field in schema]

    missing = [
        key for key in expected
        if key not in values or values[key] is None or values[key] == ""
    ]

    if missing:
        labels = {
            field["key"]: field["label"]
            for field in schema
        }
        readable = [labels.get(key, key) for key in missing]
        raise ValueError(
            "Please complete all required fields: " + ", ".join(readable)
        )

    normalized: dict[str, Any] = {}

    for field in schema:
        key = field["key"]
        value = values[key]

        try:
            if field["type"] == "integer":
                value = int(float(value))
            elif field["type"] == "number":
                value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{field['label']} must be a valid number."
            ) from None

        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"{field['label']} must be finite.")

        if "min" in field and value < field["min"]:
            raise ValueError(
                f"{field['label']} must be at least {field['min']}."
            )

        if "max" in field and value > field["max"]:
            raise ValueError(
                f"{field['label']} must be at most {field['max']}."
            )

        if field["type"] == "select":
            allowed = [option["value"] for option in field["options"]]

            if value not in allowed:
                # HTML forms sometimes send numeric select values as strings.
                try:
                    numeric_value = int(value)
                    if numeric_value in allowed:
                        value = numeric_value
                except (TypeError, ValueError):
                    pass

            if value not in allowed:
                raise ValueError(
                    f"Invalid value for {field['label']}."
                )

        normalized[key] = value

    return normalized


# ============================================================
# EXACT FEATURE ENGINEERING FROM YOUR NOTEBOOKS
# ============================================================

def engineer_features(condition: str, values: dict[str, Any]) -> pd.DataFrame:

    # -------------------------
    # DIABETES
    # -------------------------
    if condition == "Diabetes":
        row = pd.DataFrame([values])

        row["glucose_bmi_ratio"] = (
            row["Glucose"] / (row["BMI"] + 1e-6)
        )

        row["pressure_age_ratio"] = (
            row["BloodPressure"] / (row["Age"] + 1e-6)
        )

        row["metabolic_score"] = (
            row["Glucose"]
            + row["BMI"]
            + row["DiabetesPedigreeFunction"] * 10
        )

        row["risk_index"] = (
            0.35 * row["Glucose"]
            + 0.20 * row["BMI"]
            + 0.15 * row["Age"]
            + 0.10 * row["Pregnancies"]
            + 0.20 * row["DiabetesPedigreeFunction"] * 10
        )

        return row

    # -------------------------
    # HEART DISEASE
    # -------------------------
    if condition == "Heart Disease":
        row = pd.DataFrame([values])

        age = float(values["age"])

        if age <= 39:
            age_group = "<40"
        elif age <= 49:
            age_group = "40s"
        elif age <= 59:
            age_group = "50s"
        elif age <= 69:
            age_group = "60s"
        else:
            age_group = "70+"

        row["age_group"] = age_group

        row["bp_chol_ratio"] = (
            row["trestbps"] / (row["chol"] + 1)
        )

        row["thalach_age_ratio"] = (
            row["thalach"] / (row["age"] + 1)
        )

        row["pressure_exercise_gap"] = (
            row["trestbps"] - row["thalach"] / 2
        )

        row["risk_score"] = (
            0.30 * row["age"]
            + 0.20 * row["trestbps"]
            + 0.15 * row["chol"]
            + 3.00 * row["oldpeak"]
            + 4.00 * row["exang"]
            - 0.20 * row["thalach"]
        )

        return row

    # -------------------------
    # PARKINSON'S
    # -------------------------
    if condition == "Parkinson's Disease":
        row = pd.DataFrame([values])

        row["freq_range"] = (
            row["MDVP:Fhi(Hz)"] - row["MDVP:Flo(Hz)"]
        )

        row["freq_ratio"] = (
            row["MDVP:Fo(Hz)"]
            / (row["MDVP:Fhi(Hz)"] + 1e-6)
        )

        row["jitter_shimmer_index"] = (
            row["MDVP:Jitter(%)"]
            + row["MDVP:Shimmer"]
        )

        row["harmonic_ratio"] = (
            row["HNR"] / (row["NHR"] + 1e-6)
        )

        row["stability_index"] = (
            (row["HNR"] - row["NHR"])
            / (row["PPE"] + 1e-6)
        )

        row["spread_balance"] = (
            row["spread1"] + row["spread2"]
        )

        return row

    # -------------------------
    # LIVER
    # -------------------------
    if condition == "Liver Disease":
        return pd.DataFrame([values])

    # -------------------------
    # CHRONIC KIDNEY DISEASE
    # -------------------------
    if condition == "Chronic Kidney Disease":
        row = pd.DataFrame([values])

        row["age_bp_ratio"] = (
            row["age"] / (row["bp"] + 1e-6)
        )

        row["bu_sc_ratio"] = (
            row["bu"] / (row["sc"] + 1e-6)
        )

        row["hemo_sc_ratio"] = (
            row["hemo"] / (row["sc"] + 1e-6)
        )

        row["electrolyte_balance"] = (
            row["sod"] - row["pot"]
        )

        row["kidney_load_index"] = (
            0.25 * row["bu"]
            + 0.30 * row["sc"]
            + 0.20 * row["al"]
            + 0.15 * row["su"]
            + 0.10 * row["bp"]
        )

        row["protein_risk"] = (
            row["al"] + row["su"]
        )

        return row

    # -------------------------
    # BREAST CANCER
    # -------------------------
    if condition == "Breast Cancer":
        return pd.DataFrame([values])

    raise ValueError(f"Unsupported condition: {condition}")


# ============================================================
# MODEL FEATURE ALIGNMENT
# ============================================================

def align_to_saved_model(condition: str, row: pd.DataFrame) -> pd.DataFrame:
    """
    Make absolutely sure the DataFrame has the same columns expected
    by the saved sklearn pipeline.
    """
    model = load_saved_model(condition)

    expected = getattr(model, "feature_names_in_", None)

    if expected is None:
        # Fallback for pipelines where the feature names are stored inside
        # the preprocessing transformer.
        try:
            expected = model[0].feature_names_in_
        except Exception:
            expected = None

    if expected is not None:
        expected = list(expected)

        missing = [col for col in expected if col not in row.columns]

        if missing:
            raise ValueError(
                "Internal feature mismatch. Missing model features: "
                + ", ".join(missing)
            )

        row = row[expected]

    return row


# ============================================================
# DATASETS FOR ASSESSMENT METRICS
# ============================================================

def load_dataset_for_assessment(condition: str) -> tuple[pd.DataFrame, pd.Series]:

    if condition == "Diabetes":
        path = DATA_DIR / "diabetes.csv"
        df = pd.read_csv(path)

        for col in [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        ]:
            df.loc[df[col] == 0, col] = np.nan

        X = df.drop(columns=["Outcome"])
        y = df["Outcome"].astype(int)

    elif condition == "Heart Disease":
        path = DATA_DIR / "heart.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        X = df.drop(columns=["target"])
        y = df["target"].astype(int)

    elif condition == "Parkinson's Disease":
        path = DATA_DIR / "parkinsons.csv"
        df = pd.read_csv(path)
        X = df.drop(columns=["name", "status"])
        y = df["status"].astype(int)

    elif condition == "Liver Disease":
        path = DATA_DIR / "Liver Patient Dataset (LPD)_train.csv"
        df = pd.read_csv(path, encoding="latin1")

        df.columns = (
            df.columns
            .astype(str)
            .str.replace("\xa0", "", regex=False)
            .str.strip()
        )

        rename_map = {
            "Age of the patient": "age",
            "Gender of the patient": "gender",
            "Total Bilirubin": "total_bilirubin",
            "Direct Bilirubin": "direct_bilirubin",
            "Alkphos Alkaline Phosphotase": "alkaline_phosphotase",
            "Sgpt Alamine Aminotransferase": "alanine_aminotransferase",
            "Sgot Aspartate Aminotransferase": "aspartate_aminotransferase",
            "Total Protiens": "total_proteins",
            "ALB Albumin": "albumin",
            "A/G Ratio Albumin and Globulin Ratio": "ag_ratio",
            "Result": "result",
        }

        df = df.rename(columns=rename_map)
        df = df.drop_duplicates().reset_index(drop=True)

        numeric_columns = [
            "age",
            "total_bilirubin",
            "direct_bilirubin",
            "alkaline_phosphotase",
            "alanine_aminotransferase",
            "aspartate_aminotransferase",
            "total_proteins",
            "albumin",
            "ag_ratio",
            "result",
        ]

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["gender"] = (
            df["gender"]
            .astype("string")
            .str.strip()
            .str.title()
            .replace({"": pd.NA, "Nan": pd.NA})
        )

        target_values = set(df["result"].dropna().unique().tolist())
        if target_values and target_values <= {1, 2}:
            df["target"] = df["result"].map({1: 1, 2: 0})
        elif target_values and target_values <= {0, 1}:
            df["target"] = df["result"].astype("Int64")
        else:
            df["target"] = pd.to_numeric(df["result"], errors="coerce")

        feature_columns = [
            "age",
            "gender",
            "total_bilirubin",
            "direct_bilirubin",
            "alkaline_phosphotase",
            "alanine_aminotransferase",
            "aspartate_aminotransferase",
            "total_proteins",
            "albumin",
            "ag_ratio",
        ]

        df = df.loc[
            df["target"].notna()
            & df[feature_columns].notna().any(axis=1)
        ].copy()

        df["target"] = df["target"].astype(int)
        df = df.dropna(subset=feature_columns + ["target"]).reset_index(drop=True)

        X = df[feature_columns]
        y = df["target"]

    elif condition == "Chronic Kidney Disease":
        path = DATA_DIR / "kidney_disease.csv"
        df = pd.read_csv(path, encoding="latin1")

        df = df.replace("?", np.nan)

        string_cols = [
            "rbc", "pc", "pcc", "ba", "htn", "dm",
            "cad", "appet", "pe", "ane"
        ]

        for col in string_cols:
            df[col] = df[col].map(
                lambda v: np.nan
                if pd.isna(v)
                else str(v).strip().lower()
            )

        for col in ["pcv", "wc", "rc"]:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        df["classification"] = (
            df["classification"]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace("\t", "", regex=False)
        )

        X = df.drop(columns=["classification", "id"])
        y = (df["classification"] == "ckd").astype(int)

    elif condition == "Breast Cancer":
        path = DATA_DIR / "data.csv"
        df = pd.read_csv(path)

        df.columns = [str(col).strip() for col in df.columns]
        df = df.loc[:, df.columns != ""]
        df = df.drop_duplicates().reset_index(drop=True)

        if "id" in df.columns:
            df = df.drop(columns=["id"])

        if "Unnamed: 32" in df.columns:
            df = df.drop(columns=["Unnamed: 32"])

        X = df.drop(columns=["diagnosis"])
        y = (
            df["diagnosis"]
            .astype(str)
            .str.strip()
            .str.upper()
            .eq("M")
            .astype(int)
        )

    else:
        raise ValueError(f"Unsupported condition: {condition}")

    return X, y


def build_assessment_frame(
    condition: str,
    X: pd.DataFrame
) -> pd.DataFrame:

    # Clean raw dataset and reproduce the same feature engineering.
    X = X.copy()

    if condition == "Diabetes":
        engineered = X.copy()

        engineered["glucose_bmi_ratio"] = (
            engineered["Glucose"]
            / (engineered["BMI"] + 1e-6)
        )
        engineered["pressure_age_ratio"] = (
            engineered["BloodPressure"]
            / (engineered["Age"] + 1e-6)
        )
        engineered["metabolic_score"] = (
            engineered["Glucose"]
            + engineered["BMI"]
            + engineered["DiabetesPedigreeFunction"] * 10
        )
        engineered["risk_index"] = (
            0.35 * engineered["Glucose"]
            + 0.20 * engineered["BMI"]
            + 0.15 * engineered["Age"]
            + 0.10 * engineered["Pregnancies"]
            + 0.20 * engineered["DiabetesPedigreeFunction"] * 10
        )
        return engineered

    if condition == "Heart Disease":
        engineered = X.copy()

        engineered["age_group"] = pd.cut(
            engineered["age"],
            bins=[0, 39, 49, 59, 69, 120],
            labels=["<40", "40s", "50s", "60s", "70+"],
            include_lowest=True,
        )

        engineered["bp_chol_ratio"] = (
            engineered["trestbps"]
            / (engineered["chol"] + 1)
        )

        engineered["thalach_age_ratio"] = (
            engineered["thalach"]
            / (engineered["age"] + 1)
        )

        engineered["pressure_exercise_gap"] = (
            engineered["trestbps"]
            - engineered["thalach"] / 2
        )

        engineered["risk_score"] = (
            0.30 * engineered["age"]
            + 0.20 * engineered["trestbps"]
            + 0.15 * engineered["chol"]
            + 3.00 * engineered["oldpeak"]
            + 4.00 * engineered["exang"]
            - 0.20 * engineered["thalach"]
        )

        return engineered

    if condition == "Parkinson's Disease":
        engineered = X.copy()

        engineered["freq_range"] = (
            engineered["MDVP:Fhi(Hz)"]
            - engineered["MDVP:Flo(Hz)"]
        )
        engineered["freq_ratio"] = (
            engineered["MDVP:Fo(Hz)"]
            / (engineered["MDVP:Fhi(Hz)"] + 1e-6)
        )
        engineered["jitter_shimmer_index"] = (
            engineered["MDVP:Jitter(%)"]
            + engineered["MDVP:Shimmer"]
        )
        engineered["harmonic_ratio"] = (
            engineered["HNR"]
            / (engineered["NHR"] + 1e-6)
        )
        engineered["stability_index"] = (
            (engineered["HNR"] - engineered["NHR"])
            / (engineered["PPE"] + 1e-6)
        )
        engineered["spread_balance"] = (
            engineered["spread1"]
            + engineered["spread2"]
        )

        return engineered

    if condition == "Liver Disease":
        return X.copy()

    if condition == "Chronic Kidney Disease":
        engineered = X.copy()

        engineered["age_bp_ratio"] = (
            engineered["age"]
            / (engineered["bp"] + 1e-6)
        )
        engineered["bu_sc_ratio"] = (
            engineered["bu"]
            / (engineered["sc"] + 1e-6)
        )
        engineered["hemo_sc_ratio"] = (
            engineered["hemo"]
            / (engineered["sc"] + 1e-6)
        )
        engineered["electrolyte_balance"] = (
            engineered["sod"]
            - engineered["pot"]
        )
        engineered["kidney_load_index"] = (
            0.25 * engineered["bu"]
            + 0.30 * engineered["sc"]
            + 0.20 * engineered["al"]
            + 0.15 * engineered["su"]
            + 0.10 * engineered["bp"]
        )
        engineered["protein_risk"] = (
            engineered["al"]
            + engineered["su"]
        )

        return engineered

    if condition == "Breast Cancer":
        return X.copy()

    raise ValueError(f"Unsupported condition: {condition}")


# ============================================================
# ASSESSMENT / MODEL PERFORMANCE
# ============================================================

def get_assessment(condition: str) -> dict[str, Any]:

    if condition in METRICS_CACHE:
        return METRICS_CACHE[condition]

    try:
        X, y = load_dataset_for_assessment(condition)
        X = build_assessment_frame(condition, X)

        model = load_saved_model(condition)

        # Align the assessment frame with the saved pipeline's exact feature
        # names. This prevents harmless column-order/name differences from
        # breaking /api/conditions.
        X = align_to_saved_model(condition, X)

        # Reproduce the notebook's 80/20 random_state=42 split.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        # The saved model is already fitted. We evaluate it only on the
        # held-out split, without fitting it again.
        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        metrics: dict[str, Any] = {
            "accuracy": float(
                accuracy_score(y_test, y_pred)
            ),
            "precision": float(
                precision_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                )
            ),
            "roc_auc": None,
            "test_samples": int(len(X_test)),
        }

        if y_prob is not None:
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_test, y_prob)
                )
            except Exception:
                pass

        METRICS_CACHE[condition] = metrics
        return metrics

    except Exception as exc:
        # Prediction should still work even if assessment data is absent.
        return {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "test_samples": None,
            "available": False,
            "message": str(exc),
        }


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup_check() -> None:
    print("=" * 60)
    print("IrisVector API")
    print("Loading saved models...")
    print("=" * 60)

    for condition in CONDITIONS:
        try:
            model = load_saved_model(condition)

            feature_count = getattr(
                model,
                "n_features_in_",
                "unknown",
            )

            classes = getattr(
                model,
                "classes_",
                None,
            )

            assessment = get_assessment(condition)
            assessment_status = (
                "assessment=OK"
                if assessment.get("available", True) is not False
                else f"assessment=UNAVAILABLE ({assessment.get('message', 'unknown error')})"
            )

            print(
                f"[OK] {condition}: "
                f"{MODEL_FILES[condition]} | "
                f"features={feature_count} | "
                f"classes={classes} | "
                f"{assessment_status}"
            )

        except Exception as exc:
            print(f"[ERROR] {condition}: {exc}")

    print("=" * 60)


# ============================================================
# API ROUTES
# ============================================================

@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "IrisVector API",
        "version": "3.1.0",
        "status": "running",
        "saved_models": list(MODEL_FILES.values()),
        "endpoints": [
            "/api/health",
            "/api/conditions",
            "/api/predict",
        ],
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    # Prevent the harmless browser 404 when it requests favicon.ico.
    return {"status": "ok"}


@app.get("/api/health")
def health() -> dict[str, Any]:
    model_status = {}

    for condition in CONDITIONS:
        try:
            path = model_path(condition)
            model_status[condition] = path.exists()
        except Exception:
            model_status[condition] = False

    return {
        "status": "ok",
        "service": "IrisVector API",
        "version": "3.1.0",
        "models": model_status,
    }


@app.get("/api/conditions")
def conditions() -> dict[str, Any]:

    result = []

    for condition in CONDITIONS:
        try:
            model = load_saved_model(condition)

            feature_names = getattr(
                model,
                "feature_names_in_",
                None,
            )

            assessment = get_assessment(condition)

            result.append({
                "name": condition,
                "slug": (
                    condition.lower()
                    .replace("'", "")
                    .replace(" ", "-")
                ),
                "model": MODEL_NAMES[condition],
                "model_file": MODEL_FILES[condition],
                "feature_count": (
                    int(model.n_features_in_)
                    if hasattr(model, "n_features_in_")
                    else len(feature_names)
                    if feature_names is not None
                    else None
                ),
                "metrics": assessment,
                "assessment": assessment,
                "fields": FIELD_SCHEMAS[condition],
            })

        except Exception as exc:
            result.append({
                "name": condition,
                "slug": (
                    condition.lower()
                    .replace("'", "")
                    .replace(" ", "-")
                ),
                "model": MODEL_NAMES[condition],
                "model_file": MODEL_FILES[condition],
                "metrics": None,
                "assessment": {
                    "available": False,
                    "message": str(exc),
                },
                "fields": FIELD_SCHEMAS[condition],
            })

    return {"conditions": result}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:

    if request.condition not in CONDITIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported health condition.",
        )

    try:
        # 1. Validate frontend fields.
        normalized = validate_values(
            request.condition,
            request.values,
        )

        # 2. Create the exact engineered features used during training.
        row = engineer_features(
            request.condition,
            normalized,
        )

        # 3. Load the actual saved pipeline.
        model = load_saved_model(
            request.condition
        )

        # 4. Align columns with feature_names_in_ from the saved model.
        row = align_to_saved_model(
            request.condition,
            row,
        )

        # 5. Predict using the saved model.
        prediction = int(
            model.predict(row)[0]
        )

        # 6. Probability.
        probability = None

        if hasattr(model, "predict_proba"):
            probability = float(
                model.predict_proba(row)[0, 1]
            )

        elif hasattr(model, "decision_function"):
            score = float(
                model.decision_function(row)[0]
            )

            probability = float(
                1.0 / (1.0 + np.exp(-np.clip(score, -50, 50)))
            )

        if probability is not None:
            probability = float(
                np.clip(probability, 0.0, 1.0)
            )

        assessment = get_assessment(
            request.condition
        )

        return {
            "success": True,
            "condition": request.condition,
            "prediction": prediction,
            "label": (
                POSITIVE_LABELS[request.condition]
                if prediction == 1
                else NEGATIVE_LABELS[request.condition]
            ),
            "probability": probability,
            "probability_percent": (
                round(probability * 100, 1)
                if probability is not None
                else None
            ),
            "model": MODEL_NAMES[request.condition],
            "model_file": MODEL_FILES[request.condition],
            "assessment": assessment,
            "metrics": assessment,
            "educational_notice": (
                "This machine-learning result is for educational "
                "and informational purposes only and is not a "
                "medical diagnosis."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(
            f"[PREDICTION ERROR] {request.condition}: "
            f"{repr(exc)}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed. "
                "Check the terminal for the exact error."
            ),
        ) from exc
