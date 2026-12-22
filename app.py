import os
import joblib
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load trained KNN model
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "knn.pkl"
)
model = joblib.load(MODEL_PATH)

# Categorical encodings
EDUCATION = {
    "Bachelor's": 0,
    "Master's": 1,
    "PHD": 2
}

CITY = {
    "Bangalore": 0,
    "New Delhi": 1,
    "Pune": 2
}

GENDER = {
    "Female": 0,
    "Male": 1
}

BENCHED = {
    "No": 0,
    "Yes": 1
}

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Employee Attrition Predictor</title>

<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap" rel="stylesheet">

<style>
:root {
    --navy: #111a35;
    --purple: #7057e8;
    --ink: #202743;
    --muted: #77809a;
    --line: #e8eaf2;
    --bg: #f5f6fb;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

.topbar {
    background: var(--navy);
    color: white;
    padding: 20px 6%;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 800;
}

.brand-icon {
    width: 39px;
    height: 39px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: linear-gradient(135deg, #9b85ff, #6246df);
    font-size: 20px;
}

.hero {
    max-width: 1160px;
    margin: 42px auto 28px;
    padding: 0 22px;
}

.eyebrow {
    color: var(--purple);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.7px;
    text-transform: uppercase;
}

h1 {
    font: 800 clamp(28px, 4vw, 40px) 'Manrope', sans-serif;
    margin: 10px 0;
}

.hero p {
    color: var(--muted);
    line-height: 1.7;
}

.layout {
    max-width: 1160px;
    margin: 0 auto 60px;
    padding: 0 22px;
    display: grid;
    grid-template-columns: 1.55fr 0.8fr;
    gap: 22px;
    align-items: start;
}

.card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 27px;
    box-shadow: 0 10px 35px rgba(28,35,70,.045);
}

.card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 23px;
}

h2 {
    font: 800 19px 'Manrope', sans-serif;
}

.tag {
    background: #f0edff;
    color: #674fe0;
    border-radius: 30px;
    padding: 7px 11px;
    font-size: 11px;
    font-weight: 800;
}

.fields {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 19px 16px;
}

label {
    display: block;
    font-size: 12px;
    color: #535d78;
    font-weight: 700;
    margin-bottom: 8px;
}

input, select {
    width: 100%;
    border: 1px solid #e3e6ef;
    background: #fbfcff;
    border-radius: 10px;
    padding: 12px 13px;
    font: 500 14px 'DM Sans', sans-serif;
    color: var(--ink);
    outline: none;
}

input:focus, select:focus {
    border-color: #8a78ed;
    box-shadow: 0 0 0 3px #eeeaff;
}

.submit {
    width: 100%;
    margin-top: 24px;
    border: 0;
    border-radius: 11px;
    padding: 15px;
    background: linear-gradient(100deg, #7057e8, #8a68ef);
    color: white;
    font: 800 14px 'DM Sans', sans-serif;
    cursor: pointer;
    box-shadow: 0 8px 18px rgba(112,87,232,.22);
}

.submit:hover {
    transform: translateY(-1px);
}

.side {
    display: grid;
    gap: 18px;
}

.info-card {
    background: var(--navy);
    color: white;
    border-radius: 20px;
    padding: 25px;
}

.info-card .small {
    color: #b9c0d8;
    font-size: 12px;
    font-weight: 700;
}

.info-card h3 {
    font: 800 22px 'Manrope', sans-serif;
    line-height: 1.35;
}

.info-card p {
    color: #c1c8df;
    font-size: 13px;
    line-height: 1.7;
}

.steps h3 {
    font: 800 15px 'Manrope', sans-serif;
}

.step {
    display: flex;
    gap: 12px;
    margin: 14px 0;
}

.number {
    min-width: 27px;
    height: 27px;
    border-radius: 9px;
    background: #f0edff;
    color: #7057e8;
    display: grid;
    place-items: center;
    font-size: 12px;
    font-weight: 800;
}

.step strong {
    font-size: 12px;
}

.step span {
    font-size: 11px;
    color: var(--muted);
    line-height: 1.5;
}

.result {
    margin-top: 20px;
    border-radius: 15px;
    padding: 20px;
    border: 1px solid #dcd7ff;
    background: #f7f5ff;
}

.result.leave {
    border-color: #ffd9d9;
    background: #fff6f6;
}

.result.stay {
    border-color: #cceedd;
    background: #f3fcf7;
}

.result-label {
    font-size: 11px;
    font-weight: 800;
    color: #7463c7;
    text-transform: uppercase;
}

.result h3 {
    font: 800 22px 'Manrope', sans-serif;
}

.result p {
    color: #626b82;
    font-size: 13px;
    line-height: 1.6;
}

.error {
    background: #fff1f1;
    color: #b42318;
    border: 1px solid #ffd4d4;
    padding: 13px;
    border-radius: 10px;
    margin-top: 17px;
    font-size: 13px;
}

footer {
    text-align: center;
    color: #9299aa;
    font-size: 11px;
    padding: 0 20px 28px;
}

@media(max-width:800px) {
    .layout {
        grid-template-columns: 1fr;
    }
}

@media(max-width:520px) {
    .fields {
        grid-template-columns: 1fr;
    }

    .card {
        padding: 20px;
    }
}
</style>
</head>

<body>

<header class="topbar">
    <div class="brand">
        <div class="brand-icon">✦</div>
        PeoplePulse / AI Insights
    </div>
</header>

<section class="hero">
    <div class="eyebrow">Workforce Intelligence</div>

    <h1>Employee Attrition Predictor</h1>

    <p>
        Explore an employee's likelihood of leaving
        the organization using your trained KNN model.
    </p>
</section>

<main class="layout">

<section class="card">

<div class="card-head">
    <h2>Employee Information</h2>
    <span class="tag">8 INPUT FEATURES</span>
</div>

<form method="POST">

<div class="fields">

<div>
<label>Education</label>
<select name="education" required>
    <option value="">Select Education</option>
    <option>Bachelor's</option>
    <option>Master's</option>
    <option>PHD</option>
</select>
</div>

<div>
<label>Joining Year</label>
<input type="number" name="joining_year"
       min="2012" max="2018"
       placeholder="e.g. 2018" required>
</div>

<div>
<label>City</label>
<select name="city" required>
    <option value="">Select City</option>
    <option>Bangalore</option>
    <option>New Delhi</option>
    <option>Pune</option>
</select>
</div>

<div>
<label>Payment Tier</label>
<select name="payment_tier" required>
    <option value="">Select Tier</option>
    <option value="1">Tier 1</option>
    <option value="2">Tier 2</option>
    <option value="3">Tier 3</option>
</select>
</div>

<div>
<label>Age</label>
<input type="number" name="age"
       min="22" max="41"
       placeholder="Enter age" required>
</div>

<div>
<label>Gender</label>
<select name="gender" required>
    <option value="">Select Gender</option>
    <option>Female</option>
    <option>Male</option>
</select>
</div>

<div>
<label>Ever Benched?</label>
<select name="ever_benched" required>
    <option value="">Select Answer</option>
    <option>No</option>
    <option>Yes</option>
</select>
</div>

<div>
<label>Experience in Current Domain</label>
<input type="number" name="experience"
       min="0" max="7"
       placeholder="Years (0-7)" required>
</div>

</div>

<button class="submit" type="submit">
    ✦ Predict Employee Attrition
</button>

</form>

{% if result is not none %}

<div class="result {{ 'leave' if result == 1 else 'stay' }}">

    <div class="result-label">Prediction Result</div>

    <h3>
        {{ "Employee may leave" if result == 1
           else "Employee may stay" }}
    </h3>

    <p>
        {{ "The model classified this employee in the attrition class (1)."
           if result == 1
           else "The model classified this employee in the non-attrition class (0)." }}
    </p>

    {% if probability is not none %}
    <p>
        <strong>
            Model probability of leaving:
            {{ "%.1f"|format(probability * 100) }}%
        </strong>
    </p>
    {% endif %}

</div>

{% endif %}

{% if error %}
<div class="error">{{error}}</div>
{% endif %}

</section>

<aside class="side">

<div class="info-card">

<div class="small">SMARTER PEOPLE DECISIONS</div>

<h3>
    Understand workforce patterns with machine learning.
</h3>

<p>
    Enter employee details and let the KNN model
    predict the employee's attrition class.
</p>

</div>

<div class="card steps">

<h3>How It Works</h3>

<div class="step">
    <div class="number">01</div>
    <div>
        <strong>Enter Details</strong><br>
        <span>Fill in all eight employee attributes.</span>
    </div>
</div>

<div class="step">
    <div class="number">02</div>
    <div>
        <strong>Run Prediction</strong><br>
        <span>Your KNN model processes the input.</span>
    </div>
</div>

<div class="step">
    <div class="number">03</div>
    <div>
        <strong>View Result</strong><br>
        <span>See the predicted employee class.</span>
    </div>
</div>

</div>

</aside>

</main>

<footer>
    PeoplePulse · KNN Machine Learning Demo
</footer>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    error = None

    if request.method == "POST":

        try:

            education = EDUCATION[request.form["education"]]
            joining_year = int(request.form["joining_year"])
            city = CITY[request.form["city"]]
            payment_tier = int(request.form["payment_tier"])
            age = int(request.form["age"])
            gender = GENDER[request.form["gender"]]
            ever_benched = BENCHED[request.form["ever_benched"]]
            experience = int(request.form["experience"])

            if joining_year not in range(2012, 2019):
                raise ValueError("Invalid joining year.")

            if payment_tier not in (1, 2, 3):
                raise ValueError("Invalid payment tier.")

            if age < 22 or age > 41:
                raise ValueError("Age must be between 22 and 41.")

            if experience < 0 or experience > 7:
                raise ValueError("Experience must be between 0 and 7.")

            features = np.array([[
                education,
                joining_year,
                city,
                payment_tier,
                age,
                gender,
                ever_benched,
                experience
            ]], dtype=float)

            result = int(model.predict(features)[0])

            if hasattr(model, "predict_proba"):
                classes = list(model.classes_)
                if 1 in classes:
                    probability = float(
                        model.predict_proba(features)[0][classes.index(1)]
                    )

        except (KeyError, TypeError, ValueError) as exc:

            error = str(exc) or "Please check the entered values."

        except Exception:

            error = (
                "Prediction failed. Check model compatibility "
                "and your input feature encoding."
            )

    return render_template_string(
        HTML,
        result=result,
        probability=probability,
        error=error
    )


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )