from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and preprocessing objects
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get values from form
        education_level = request.form["education_level"]
        university_tier = request.form["university_tier"]
        company_type = request.form["company_type"]

        cgpa = float(request.form["cgpa"])
        age = float(request.form["age"])
        experience_years = float(request.form["experience_years"])
        skills_score = float(request.form["skills_score"])
        projects = int(request.form["projects"])

        # Encode categorical features
        education_level = encoders["education_level"].transform([education_level])[0]
        university_tier = encoders["university_tier"].transform([university_tier])[0]
        company_type = encoders["company_type"].transform([company_type])[0]

        # Create dataframe
        input_df = pd.DataFrame([{
            "education_level": education_level,
            "university_tier": university_tier,
            "company_type": company_type,
            "cgpa": cgpa,
            "age": age,
            "experience_years": experience_years,
            "skills_score": skills_score,
            "projects": projects
        }])

        # Scale numerical columns
        numerical_cols = [
            "cgpa",
            "age",
            "experience_years",
            "skills_score"
        ]

        input_df[numerical_cols] = scaler.transform(
            input_df[numerical_cols]
        )

        # Prediction
        prediction = model.predict(input_df)[0]

        result = "Hired" if prediction == 1 else "Not Hired"

        return render_template(
            "index.html",
            prediction_text=f"Prediction: {result}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)