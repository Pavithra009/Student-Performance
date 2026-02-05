import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import numpy as np

model = joblib.load("model/student_model.pkl")
scaler = joblib.load("model/scaler.pkl")

def predict_student(attendance, study_hours, internal_marks, previous_grade, assignments):
    input_data = np.array([[attendance, study_hours, internal_marks, previous_grade, assignments]])
    input_scaled = scaler.transform(input_data)

    probability = model.predict_proba(input_scaled)[0][1]
    prediction = 1 if probability >= 0.5 else 0

    if probability < 0.4:
        risk = "High Risk"
    elif probability < 0.7:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"

    return prediction, round(probability * 100, 2), risk
