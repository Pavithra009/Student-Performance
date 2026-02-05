from flask import Flask, render_template, request
from model.predict import predict_student

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    attendance = int(request.form["attendance"])
    study_hours = int(request.form["study_hours"])
    internal_marks = int(request.form["internal_marks"])
    previous_grade = int(request.form["previous_grade"])
    assignments = int(request.form["assignments"])

    result, probability, risk = predict_student(
        attendance,
        study_hours,
        internal_marks,
        previous_grade,
        assignments
    )

    return render_template(
        "result.html",
        result="Pass" if result == 1 else "Fail",
        probability=probability,
        risk=risk
    )
app.run(debug=True)