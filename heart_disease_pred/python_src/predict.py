"""
Heart Disease Prediction - command line version
Run:  python python_src/predict.py          (type values yourself)
      python python_src/predict.py --demo   (use a sample patient)
"""

import os
import sys
import argparse
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "heart_model.joblib")

# (column, question, type, min, max)
QUESTIONS = [
    ("age",      "Age (years)",                                          int,   1,   120),
    ("sex",      "Sex (1 = Male, 0 = Female)",                           int,   0,   1),
    ("cp",       "Chest pain (1=Typical, 2=Atypical, 3=Non-anginal, 4=Asymptomatic)", int, 1, 4),
    ("trestbps", "Resting blood pressure (mm Hg)",                       int,   60,  250),
    ("chol",     "Cholesterol (mg/dl)",                                  int,   50,  700),
    ("fbs",      "Fasting blood sugar > 120 (1 = Yes, 0 = No)",          int,   0,   1),
    ("restecg",  "Resting ECG (0=Normal, 1=ST-T abnormality, 2=LV hypertrophy)", int, 0, 2),
    ("thalach",  "Maximum heart rate (bpm)",                             int,   50,  250),
    ("exang",    "Exercise induced angina (1 = Yes, 0 = No)",            int,   0,   1),
    ("oldpeak",  "ST depression (oldpeak)",                              float, -3,  10),
    ("slope",    "ST slope (1=Upsloping, 2=Flat, 3=Downsloping)",        int,   1,   3),
]

DEMO_PATIENT = {"age": 58, "sex": 1, "cp": 4, "trestbps": 140, "chol": 289, "fbs": 0,
                "restecg": 0, "thalach": 120, "exang": 1, "oldpeak": 2.0, "slope": 2}


def ask_user():
    data = {}
    for column, question, kind, low, high in QUESTIONS:
        while True:
            try:
                value = kind(input(f"{question}: "))
                if low <= value <= high:
                    data[column] = value
                    break
                print(f"  Please enter a value between {low} and {high}")
            except ValueError:
                print("  Please enter a valid number")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="use a sample patient")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print("Model not found. Run  python python_src/train_models.py  first.")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)

    patient = DEMO_PATIENT if args.demo else ask_user()
    row = pd.DataFrame([patient], columns=[q[0] for q in QUESTIONS])
    probability = model.predict_proba(row)[0][1] * 100

    print("\n----- RESULT -----")
    print("Heart disease likely" if probability >= 50 else "Heart disease not likely")
    print(f"Disease probability: {probability:.1f}%")
    print("(College project only - not a medical diagnosis)")


if __name__ == "__main__":
    main()
