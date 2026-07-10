from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ==========================================================
# LOAD MODEL
# ==========================================================

model = joblib.load("models/liver_pipeline.pkl")
default_values = joblib.load("models/default_values.pkl")

# ==========================================================
# HOME PAGE
# ==========================================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================================
# PREDICTION
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    patient_name = request.form["patient_name"]

    user_data = default_values.copy()

    # Website Inputs

    user_data["Age"] = int(request.form["age"])
    user_data["Gender"] = request.form["gender"]
    user_data["BMI"] = float(request.form["bmi"])
    user_data["Smoking_Status"] = request.form["smoking_status"]
    user_data["Alcohol_Consumption"] = request.form["alcohol_consumption"]
    user_data["ALT"] = float(request.form["alt"])
    user_data["AST"] = float(request.form["ast"])
    user_data["Bilirubin"] = float(request.form["bilirubin"])
    user_data["Albumin"] = float(request.form["albumin"])
    user_data["Alk_Phosphatase"] = float(request.form["alk_phosphatase"])

    input_df = pd.DataFrame([user_data])

    prediction = model.predict(input_df)[0]

    confidence = round(
        model.predict_proba(input_df).max() * 100,
        2
    )

    # --------------------------------------------------

    if prediction == "Liver Disease":

        display_prediction = "Liver Disease Detected"

        prediction_color = "red"

        risk = "HIGH"

        recommendation = [

            "Consult a Hepatologist immediately.",

            "Avoid alcohol consumption.",

            "Follow a balanced liver-friendly diet.",

            "Take a Liver Function Test (LFT).",

            "Schedule regular medical follow-up."

        ]

    else:

        display_prediction = "No Liver Disease"

        prediction_color = "green"

        risk = "LOW"

        recommendation = [

            "Maintain a healthy lifestyle.",

            "Exercise regularly.",

            "Follow a balanced diet.",

            "Avoid excessive alcohol consumption.",

            "Continue annual health check-ups."

        ]

    return render_template(

        "result.html",

        patient_name=patient_name,

        prediction=display_prediction,

        prediction_color=prediction_color,

        confidence=confidence,

        risk=risk,

        recommendation=recommendation

    )


# ==========================================================
# RUN APP
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)