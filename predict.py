import joblib
import pandas as pd

print("=" * 70)
print("LIVER DISEASE PREDICTION")
print("=" * 70)

# ======================================================
# LOAD MODEL
# ======================================================

model = joblib.load("models/liver_pipeline.pkl")

default_values = joblib.load("models/default_values.pkl")

# ======================================================
# WEBSITE INPUTS
# ======================================================

patient_name = "Rahul Sharma"

user_data = default_values.copy()

user_data["Age"] = 45
user_data["Gender"] = "Male"
user_data["BMI"] = 29.5
user_data["Smoking_Status"] = "Former Smoker"
user_data["Alcohol_Consumption"] = "Occasional"
user_data["ALT"] = 78
user_data["AST"] = 65
user_data["Bilirubin"] = 2.4
user_data["Albumin"] = 3.6
user_data["Alk_Phosphatase"] = 185

# ======================================================
# PREDICTION
# ======================================================

input_df = pd.DataFrame([user_data])

prediction = model.predict(input_df)[0]

confidence = round(

    model.predict_proba(input_df).max() * 100,

    2

)

print("\nPatient Name :", patient_name)

print("Prediction   :", prediction)

print("Confidence   :", confidence, "%")

# ======================================================
# RISK LEVEL
# ======================================================

if prediction == "Liver Disease":

    risk = "HIGH"

    recommendation = [

        "Consult a Hepatologist immediately.",

        "Avoid alcohol consumption.",

        "Follow a balanced liver-friendly diet.",

        "Perform Liver Function Test (LFT).",

        "Schedule regular medical follow-up."

    ]

else:

    risk = "LOW"

    recommendation = [

        "Maintain a healthy lifestyle.",

        "Exercise regularly.",

        "Eat nutritious food.",

        "Avoid smoking and excessive alcohol.",

        "Continue annual health check-ups."

    ]

print("\nRisk Level :", risk)

print("\nRecommendation")

for item in recommendation:

    print("-", item)

print("\n" + "=" * 70)