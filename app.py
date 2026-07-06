from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load Model
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")


@app.route("/")
def home():
    return render_template("index.html", features=features)


@app.route("/predict", methods=["POST"])
def predict():

    values = []

    for feature in features:
        values.append(float(request.form[feature]))

    values = np.array(values).reshape(1, -1)

    values = scaler.transform(values)

    prediction = model.predict(values)[0]

    probability = model.predict_proba(values)[0].max() * 100

    if prediction == 1:
        result = "🔴 Malignant (Cancer)"
    else:
        result = "🟢 Benign (Non-Cancer)"

    return render_template(
        "index.html",
        features=features,
        prediction=result,
        probability=round(probability,2)
    )


if __name__ == "__main__":
    app.run(debug=True)